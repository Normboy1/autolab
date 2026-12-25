"""Lidar perception: ground and map-background removal, clustering, box fitting, multi-object tracking.

1. Ground removal: points below 0.3 m (flat city; a real stack fits the ground plane).
2. Static background: points inside the building footprints of the HD map (dilated 0.5 m) are walls.
3. Clustering: the remaining points on a 0.4 m grid, connected components (8-neighbour, one-cell
   dilation beyond 25 m to bridge sparse returns). Blobs too big for one vehicle (cars side by side in a
   queue) are split; none are discarded.
4. Box fitting: rectangle whose edges follow the points (search over orientation), completed to a whole vehicle (only the near
   faces are visible), height, class by size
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


_TH = np.radians(np.arange(0, 90, 3))
_CS, _SN = np.cos(_TH)[:, None], np.sin(_TH)[:, None]


def _fit_box(xy):
    """Rectangle whose edges the points lie on (L-shape fitting, after Zhang et al. 2017). The smallest-area
    rectangle will not do: for a side and a front seen together, a box tilted along the diagonal is just as small,
    and puts the car a metre away from where it is. Returns centre, heading, length, width."""
    c = xy.mean(0)
    x, y = (xy - c).T
    if len(x) > 300:                                   # plenty: thin out the many returns of a close car
        x, y = x[::len(x) // 200], y[::len(y) // 200]
    u, v = _CS * x + _SN * y, -_SN * x + _CS * y       # (angles, points)
    ulo, uhi, vlo, vhi = u.min(1), u.max(1), v.min(1), v.max(1)
    du = np.minimum(u - ulo[:, None], uhi[:, None] - u)
    dv = np.minimum(v - vlo[:, None], vhi[:, None] - v)
    off = np.minimum(np.minimum(du, dv), 0.5).mean(1)  # mean distance from the nearest edge
    k = int(np.argmin(off + 0.01 * (uhi - ulo + 0.05) * (vhi - vlo + 0.05)))
    th, eu, ev = float(_TH[k]), float(uhi[k] - ulo[k]), float(vhi[k] - vlo[k])
    mu, mv = (ulo[k] + uhi[k]) / 2, (vlo[k] + vhi[k]) / 2
    ctr = c + np.array([mu * _CS[k, 0] - mv * _SN[k, 0], mu * _SN[k, 0] + mv * _CS[k, 0]])
    return (ctr, th, eu, ev) if eu >= ev else (ctr, th + math.pi / 2, ev, eu)


def _whole_vehicle(ctr, th, L, W, H, origin, rmap):
    """The lidar sees only the faces turned towards it, so the box of the visible points is too small and sits too
    close to us. Align it with the street, keep the faces we see, and extend it away from us to a normal size.
    Without this, a parked car seems to slide towards us as we pass it."""
    if L < 1.2:
        return ctr, th, L, W
    dist, i = rmap._tree.query(ctr, k=12, distance_upper_bound=4.0)
    i = i[np.isfinite(dist)]
    along, across = L, W
    if len(i):
        dh = (rmap._ph[i] - th + math.pi / 4) % (math.pi / 2) - math.pi / 4        # angle to the box, modulo 90 deg
        ok = np.abs(dh) < math.radians(20)
        if ok.any():
            h = float(rmap._ph[i[np.argmax(ok)]])
            if abs(math.cos(h - th)) < 0.7:                    # we see its nose or tail: the long side is across
                along, across = W, L
            th = h
    full_w = 1.9 if (across > 1.3 or along > 2.6) else 0.8     # a car, or a motorcycle / cyclist
    full_l = 4.7 if across > 1.3 else along
    f, n = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
    out = np.array(ctr, float)
    for ax, ext, full in ((f, along, full_l), (n, across, full_w)):
        c = float((out - origin) @ ax)
        if full > ext and abs(c) > ext / 2:                    # (level with us on this axis: no far side to add)
            out = out + ax * math.copysign((full - ext) / 2, c)
    along, across = max(along, full_l), max(across, full_w)
    return (out, th, along, across) if along >= across else (out, th + math.pi / 2, across, along)


def detect(scan, static: StaticMap, radius=60.0, rmap=None):
    P = scan["world"]
    lab = scan["label"]
    o = scan["origin"]
    keep = (P[:, 2] > GROUND_Z) & (P[:, 2] < 3.0) & (np.hypot(*(P[:, :2] - o).T) < radius)
    P, lab = P[keep], lab[keep]
    bg = static.contains(P[:, :2])
    P, lab = P[~bg], lab[~bg]
    if len(P) == 0:
        return []
    far = np.hypot(*(P[:, :2] - o).T) > 25.0          # returns are sparse there: bridge the gaps
    dets = []
    for idx in _group(P[:, :2], CELL, far):
        if len(idx) < 3:
            continue
        for q in _split(P[:, :2], idx):
            if len(q) < 3:
                continue
            ctr, th, L, W = _fit_box(P[q, :2])
            H = float(P[q, 2].max())
            cls = "ped" if (L < 1.2 and H > 1.0) else ("car" if L >= 1.2 else "unknown")
            if rmap is not None:
                ctr, th, L, W = _whole_vehicle(ctr, th, L, W, H, o, rmap)
            dets.append(Detection(ctr, th, max(L, 0.4), max(W, 0.4), H, cls, len(q), lab[q]))
    return dets


def _group(xy, cell, bridge=None):
    """Connected components of the points on a grid; `bridge` marks points whose cells are grown by one."""
    ij = np.floor((xy - xy.min(0)) / cell).astype(int) + 1
    occ = np.zeros(ij.max(0) + 2, bool)
    if bridge is not None and bridge.any():
        occ[ij[bridge, 0], ij[bridge, 1]] = True
        occ = ndimage.binary_dilation(occ, structure=np.ones((3, 3), bool))
    occ[ij[:, 0], ij[:, 1]] = True
    lbl, _ = ndimage.label(occ, structure=np.ones((3, 3), int))
    pl = lbl[ij[:, 0], ij[:, 1]]
    order = np.argsort(pl, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(pl[order])) + 1)


def _split(xy, idx):
    """Cars standing close together come out as one blob. Too big for one vehicle: regroup on a finer grid, and
    cut up what is still too big. Nothing is ever thrown away: a wrong box is better than a missed car."""
    def big(q):
        _, _, L, W = _fit_box(xy[q])
        return L > 13.0 or W > 3.0
    if len(idx) < 6 or not big(idx):
        return [idx]
    out = []
    for g in _group(xy[idx], 0.25):
        q = idx[g]
        if len(q) < 6 or not big(q):
            out.append(q)
            continue
        ctr, th, L, W = _fit_box(xy[q])
        d = xy[q] - ctr
        u, v = d @ [math.cos(th), math.sin(th)], d @ [-math.sin(th), math.cos(th)]
        key = np.floor((u + L / 2) / 5.0).astype(int) * 100 + (np.floor((v + W / 2) / 2.6).astype(int) if W > 3.0 else 0)
        out += [q[key == k] for k in np.unique(key)]
    return out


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
            if tr.length > 1.6:                        # first glimpsed as a sliver, now clearly a vehicle
                tr.cls = "car"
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
        self.static, self.map = StaticMap(rmap), rmap
        self.tracker = Tracker()
        self.obstacles = np.zeros((0, 2))

    def __call__(self, scan, t):
        dets = detect(scan, self.static, rmap=self.map)
        P = scan["world"]
        P = P[(P[:, 2] > GROUND_Z) & (P[:, 2] < 2.5) & (np.hypot(*(P[:, :2] - scan["origin"]).T) < 40.0)]
        self.obstacles = P[~self.static.contains(P[:, :2]), :2]        # everything solid nearby, whatever it is
        return self.tracker.update(dets, t), dets
