"""Lidar perception: ground and map-background removal, clustering, box fitting, multi-object tracking.

1. Ground removal: points below 0.3 m (flat city; a real stack fits the ground plane).
2. Static background: points inside the building footprints of the HD map (dilated 0.5 m) are walls.
3. Clustering: the remaining points on a 0.4 m grid, connected components (8-neighbour, one-cell
   dilation to bridge sparse returns at range).
4. Box fitting: minimum-area rectangle (search over orientation), height, class by size
   (pedestrian: < 1.2 m footprint and > 1 m tall; vehicle: longer than 1.2 m; else unknown).
5. Tracking: constant-velocity Kalman filter per object, Hungarian association with a 3 m gate;
   tracks are confirmed after 2 hits and dropped after 0.6 s unseen.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from matplotlib.path import Path
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

GROUND_Z = 0.3
CELL = 0.4


class StaticMap:
    """Raster of building footprints (the static background a lidar stack subtracts)."""

    def __init__(self, rmap, res=0.25, dilate=0.5):
        ex = np.r_[np.min([b.poly.min(0) for b in rmap.buildings], 0) - 5,
                   np.max([b.poly.max(0) for b in rmap.buildings], 0) + 5]
        self.res, self.x0, self.y0 = res, ex[0], ex[1]
        nx, ny = int((ex[2] - ex[0]) / res) + 1, int((ex[3] - ex[1]) / res) + 1
        grid = np.zeros((nx, ny), bool)
        for b in rmap.buildings:
            lo = np.floor((b.poly.min(0) - [self.x0, self.y0]) / res).astype(int)
            hi = np.ceil((b.poly.max(0) - [self.x0, self.y0]) / res).astype(int) + 1
            ix, iy = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
            pts = np.c_[ix.ravel() * res + self.x0, iy.ravel() * res + self.y0]
            inside = Path(b.poly).contains_points(pts)
            grid[ix.ravel()[inside], iy.ravel()[inside]] = True
        self.grid = ndimage.binary_dilation(grid, iterations=max(1, int(round(dilate / res))))

    def contains(self, xy):
        i = np.floor((xy[:, 0] - self.x0) / self.res).astype(int)
        j = np.floor((xy[:, 1] - self.y0) / self.res).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < self.grid.shape[0]) & (j < self.grid.shape[1])
        out = np.zeros(len(xy), bool)
        out[ok] = self.grid[i[ok], j[ok]]
        return out


@dataclass
class Detection:
    pos: np.ndarray
    heading: float
    length: float
    width: float
    height: float
    cls: str
    n: int
    labels: np.ndarray = None       # ground-truth labels of its points (evaluation only)


def _min_area_rect(xy):
    c = xy.mean(0)
    best = None
    for th in np.radians(np.arange(0, 90, 5)):
        R = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
        q = (xy - c) @ R.T
        lo, hi = q.min(0), q.max(0)
        area = np.prod(hi - lo + 0.05)
        if best is None or area < best[0]:
            best = (area, th, lo, hi, R)
    _, th, lo, hi, R = best
    ctr = c + ((lo + hi) / 2) @ R
    ext = hi - lo
    if ext[0] >= ext[1]:
        return ctr, th, ext[0], ext[1]
    return ctr, th + math.pi / 2, ext[1], ext[0]


def detect(scan, static: StaticMap, radius=60.0):
    P = scan["world"]
    lab = scan["label"]
    o = scan["origin"]
    keep = (P[:, 2] > GROUND_Z) & (P[:, 2] < 3.0) & (np.hypot(*(P[:, :2] - o).T) < radius)
    P, lab = P[keep], lab[keep]
    bg = static.contains(P[:, :2])
    P, lab = P[~bg], lab[~bg]
    if len(P) == 0:
        return []
    n = int(2 * radius / CELL) + 1
    ij = np.floor((P[:, :2] - o + radius) / CELL).astype(int)
    ij = np.clip(ij, 0, n - 1)
    occ = np.zeros((n, n), bool)
    occ[ij[:, 0], ij[:, 1]] = True
    grown = ndimage.binary_dilation(occ, structure=np.ones((3, 3), bool))
    lbl, _ = ndimage.label(grown, structure=np.ones((3, 3), int))
    pl = lbl[ij[:, 0], ij[:, 1]]
    dets = []
    for k in np.unique(pl):
        m = pl == k
        if m.sum() < 3:
            continue
        xy = P[m, :2]
        ctr, th, L, W = _min_area_rect(xy)
        H = float(P[m, 2].max())
        if L > 12.0:                       # leftover wall fragments
            continue
        cls = "ped" if (L < 1.2 and H > 1.0) else ("car" if L >= 1.2 else "unknown")
        dets.append(Detection(ctr, th, max(L, 0.4), max(W, 0.4), H, cls, int(m.sum()), lab[m]))
    return dets


@dataclass
class Track:
    id: int
    x: np.ndarray                   # [x, y, vx, vy]
    P: np.ndarray
    cls: str
    length: float
    width: float
    height: float
    heading: float
    hits: int = 1
    last: float = 0.0
    age: float = 0.0
    gt: list = field(default_factory=list)

    @property
    def pos(self):
        return self.x[:2]

    @property
    def vel(self):
        return self.x[2:]

    @property
    def confirmed(self):
        return self.hits >= 2


class Tracker:
    def __init__(self, gate=3.0):
        self.tracks: list[Track] = []
        self.gate = gate
        self._id = 1
        self.t = None

    def update(self, dets, t):
        dt = 0.1 if self.t is None else max(1e-3, t - self.t)
        self.t = t
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        for tr in self.tracks:
            q = 1.0 if tr.cls == "ped" else 3.0
            G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
            tr.x = F @ tr.x
            tr.P = F @ tr.P @ F.T + G @ G.T * q**2
            tr.age += dt
        if self.tracks and dets:
            C = np.array([[np.hypot(*(tr.x[:2] - d.pos)) for d in dets] for tr in self.tracks])
            r, c = linear_sum_assignment(np.where(C < self.gate, C, 1e6))
            pairs = [(i, j) for i, j in zip(r, c) if C[i, j] < self.gate]
        else:
            pairs = []
        used_t, used_d = {i for i, _ in pairs}, {j for _, j in pairs}
        H = np.eye(2, 4)
        R = np.eye(2) * 0.3**2
        for i, j in pairs:
            tr, d = self.tracks[i], dets[j]
            y = d.pos - H @ tr.x
            S = H @ tr.P @ H.T + R
            K = tr.P @ H.T @ np.linalg.inv(S)
            tr.x = tr.x + K @ y
            tr.P = (np.eye(4) - K @ H) @ tr.P
            tr.hits += 1
            tr.last = t
            a = 0.3
            tr.length = (1 - a) * tr.length + a * d.length if d.cls == tr.cls else d.length
            tr.width = (1 - a) * tr.width + a * d.width if d.cls == tr.cls else d.width
            tr.height, tr.cls = d.height, d.cls if tr.hits < 5 else tr.cls
            sp = np.hypot(*tr.x[2:])
            tr.heading = math.atan2(tr.x[3], tr.x[2]) if sp > 1.0 else d.heading
            tr.gt = d.labels
        for j, d in enumerate(dets):
            if j not in used_d:
                P0 = np.diag([0.3**2, 0.3**2, 4.0**2, 4.0**2])
                self.tracks.append(Track(self._id, np.r_[d.pos, 0.0, 0.0], P0, d.cls, d.length, d.width, d.height,
                                         d.heading, last=t, gt=d.labels))
                self._id += 1
        self.tracks = [tr for tr in self.tracks if t - tr.last < 0.6]
        return [tr for tr in self.tracks if tr.confirmed]


class LidarPerception:
    def __init__(self, rmap):
        self.static = StaticMap(rmap)
        self.tracker = Tracker()

    def __call__(self, scan, t):
        dets = detect(scan, self.static)
        return self.tracker.update(dets, t), dets
