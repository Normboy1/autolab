"""Spinning lidar: a Velodyne VLP-16 ("Puck") model, ray cast against the city.

Specification (Velodyne VLP-16 datasheet): 16 channels, vertical field of view +-15 deg (2 deg apart),
horizontal resolution 0.1-0.4 deg (0.2 deg at 10 Hz), range up to 100 m, range accuracy +-3 cm (typical).

The scene is 2.5D, which is what a street is to a roof-mounted lidar: the ground plane, building walls
(OSM footprints extruded to their height) and actors as upright boxes (cars) or prisms (pedestrians).
Each azimuth is cast in 2D against every wall and actor edge; each channel then takes the nearest
intersection whose height range contains the beam height there, or the ground.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

GROUND, BUILDING = -1, -2


@dataclass
class LidarSpec:
    channels: int = 16
    fov_down: float = -15.0
    fov_up: float = 15.0
    h_res: float = 0.2             # deg
    max_range: float = 100.0
    min_range: float = 0.9
    sigma: float = 0.015           # range noise [m]  (+-3 cm ~ 2 sigma)
    dropout: float = 0.01
    mount_height: float = 1.95     # roof mount
    mount_forward: float = 0.3     # ahead of the centre of mass


VLP16 = LidarSpec()


def _box_edges(pos, heading, length, width):
    c, s = math.cos(heading), math.sin(heading)
    hl, hw = length / 2, width / 2
    loc = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    p = pos + loc @ np.array([[c, s], [-s, c]])
    return np.c_[p, np.roll(p, -1, axis=0)]


class Lidar:
    def __init__(self, rmap, spec: LidarSpec = VLP16, seed=0):
        self.spec = spec
        self.walls, self.wall_h = rmap.wall_segments()
        self.rng = np.random.default_rng(seed)
        self.elev = np.radians(np.linspace(spec.fov_down, spec.fov_up, spec.channels))
        self.az = np.radians(np.arange(0.0, 360.0, spec.h_res))

    def scan(self, pose, actors, exclude_id=None):
        """One revolution from pose = (x, y, heading) of the car.

        Returns dict: xyz (n,3) in the sensor frame (x forward, y left, z up from the sensor),
        world (n,3) world-frame points (z above ground), label (n,) actor id, GROUND or BUILDING,
        ring (n,) channel, az (n,) azimuth [rad]."""
        sp = self.spec
        x, y, h = pose
        o = np.array([x + sp.mount_forward * math.cos(h), y + sp.mount_forward * math.sin(h)])
        z0 = sp.mount_height
        # candidate segments within range: walls + actor boxes
        w = self.walls
        mid = (w[:, :2] + w[:, 2:]) / 2
        half = np.hypot(*(w[:, 2:] - w[:, :2]).T) / 2
        near = np.hypot(*(mid - o).T) - half < sp.max_range
        far = np.array([[o[0] + 1e6, o[1] + 1e6, o[0] + 1e6 + 1, o[1] + 1e6]])   # keeps the arrays non-empty
        segs = [w[near], far]
        zlo = [np.zeros(near.sum()), [0.0]]
        zhi = [self.wall_h[near], [0.0]]
        lab = [np.full(near.sum(), BUILDING), [BUILDING]]
        for a in actors:
            if a["id"] == exclude_id or np.hypot(*(a["pos"] - o)) > sp.max_range + 5:
                continue
            l, wd, ht = a["size"]
            e = _box_edges(a["pos"], a["heading"], l, wd)
            segs.append(e)
            zlo.append(np.full(4, 0.15 if a["kind"] == "car" else 0.0))
            zhi.append(np.full(4, ht))
            lab.append(np.full(4, a["id"]))
        S = np.vstack(segs)
        zlo, zhi, lab = np.concatenate(zlo), np.concatenate(zhi), np.concatenate(lab)

        ang = self.az + h                                  # world azimuths
        d = np.c_[np.cos(ang), np.sin(ang)]                # (A, 2)
        p0 = S[:, :2] - o                                  # (S, 2)
        e = S[:, 2:] - S[:, :2]
        den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]      # (A, S)
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        t = (p0[None, :, 0] * e[None, :, 1] - p0[None, :, 1] * e[None, :, 0]) / den
        u = (p0[None, :, 0] * d[:, None, 1] - p0[None, :, 1] * d[:, None, 0]) / den
        valid = ok & (t > sp.min_range) & (t < sp.max_range) & (u >= 0) & (u <= 1)
        t = np.where(valid, t, np.inf)
        K = min(10, t.shape[1])
        idx = np.argpartition(t, K - 1, axis=1)[:, :K]                          # K nearest per azimuth
        tk = np.take_along_axis(t, idx, axis=1)
        order = np.argsort(tk, axis=1)
        idx, tk = np.take_along_axis(idx, order, axis=1), np.take_along_axis(tk, order, axis=1)

        tanE = np.tan(self.elev)                            # (C,)
        zb = z0 + tk[:, None, :] * tanE[None, :, None]      # beam height at each hit (A, C, K)
        inside = (zb >= zlo[idx][:, None, :]) & (zb <= zhi[idx][:, None, :]) & np.isfinite(tk)[:, None, :]
        first = np.where(inside.any(axis=2), inside.argmax(axis=2), -1)           # (A, C)
        A, C = first.shape
        rng_h = np.full((A, C), np.inf)
        label = np.full((A, C), GROUND)
        has = first >= 0
        ai, ci = np.nonzero(has)
        rng_h[ai, ci] = tk[ai, first[ai, ci]]
        label[ai, ci] = lab[idx[ai, first[ai, ci]]]
        tg = np.where(tanE < 0, z0 / np.maximum(-tanE, 1e-9), np.inf)              # ground
        ground = tg[None, :] < rng_h
        rng_h = np.where(ground, tg[None, :], rng_h)
        label = np.where(ground, GROUND, label)
        r = rng_h / np.cos(self.elev)[None, :]                                     # slant range
        keep = np.isfinite(r) & (r < sp.max_range) & (self.rng.random(r.shape) > sp.dropout)
        r = r + self.rng.normal(0.0, sp.sigma, r.shape)
        ai, ci = np.nonzero(keep)
        rr, el, az = r[ai, ci], self.elev[ci], self.az[ai]
        xyz = np.c_[rr * np.cos(el) * np.cos(az), rr * np.cos(el) * np.sin(az), rr * np.sin(el)]
        c, s = math.cos(h), math.sin(h)
        world = np.c_[o[0] + c * xyz[:, 0] - s * xyz[:, 1], o[1] + s * xyz[:, 0] + c * xyz[:, 1], z0 + xyz[:, 2]]
        return dict(xyz=xyz, world=world, label=label[ai, ci], ring=ci, az=az, origin=o)
