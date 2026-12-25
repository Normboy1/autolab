"""Forward cameras for the vision-only driver: a fast column ray-caster for the 2.5D city.

With zero pitch and roll, every column of a pinhole image is a vertical plane, so each column is cast
once in 2D against building walls, actor boxes and traffic-signal heads (each with a height range),
and the ground is looked up per pixel in a painted map: asphalt, lane lines (white dashed between
lanes, double yellow between directions), stop bars, zebra crosswalks, kerbs and pavement.

Two cameras, after Tesla's forward triple (wide / main / narrow): a wide 100 deg camera for the road and
a narrow 40 deg camera for distant objects and traffic lights.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .roadmap import LANE_W
from .world import signal_state

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "runs", "city")

# ground classes and colours (sRGB 0-255)
G_GRASS, G_PAVE, G_ROAD, G_WHITE, G_YELLOW, G_KERB = range(6)
GROUND_RGB = np.array([[86, 112, 70], [168, 166, 160], [62, 64, 68], [225, 225, 220], [215, 180, 40],
                       [190, 188, 182]], np.float32)
SKY_TOP, SKY_HOR = np.array([110, 150, 205], np.float32), np.array([205, 220, 235], np.float32)
CAR_RGB = np.array([[200, 30, 30], [30, 60, 160], [230, 230, 230], [25, 25, 28], [140, 140, 145],
                    [30, 110, 60], [220, 190, 40], [120, 70, 40]], np.float32)
LAMP_RGB = {"R": np.array([255, 40, 30], np.float32), "Y": np.array([255, 190, 0], np.float32),
            "G": np.array([40, 255, 120], np.float32)}
SUN = np.array([0.45, 0.75])
SUN = SUN / np.linalg.norm(SUN)


@dataclass
class CameraSpec:
    width: int = 160
    height: int = 80
    fov: float = 100.0              # horizontal, degrees
    mount_height: float = 1.35
    mount_forward: float = 0.9      # ahead of the centre of mass (windscreen)
    max_range: float = 120.0
    horizon_row: float | None = None    # principal point row (None = centre); smaller = looks higher


WIDE = CameraSpec()
# narrow: 30 deg, principal point low in the frame so it sees +10 deg up (signal heads from ~20 m)
NARROW = CameraSpec(width=160, height=64, fov=30.0, horizon_row=52.5)


class GroundMap:
    """Painted ground raster (0.2 m cells), cached under runs/city/."""

    RES = 0.2

    def __init__(self, rmap):
        path = os.path.join(CACHE, f"ground_{getattr(rmap, 'area', 'map')}_{len(rmap.lanes)}.npz")
        if os.path.exists(path):
            z = np.load(path)
            self.grid, self.x0, self.y0 = z["grid"], float(z["x0"]), float(z["y0"])
            return
        ex = rmap.extent
        self.x0, self.y0 = ex[0] - 30, ex[1] - 30
        nx = int((ex[2] - ex[0] + 60) / self.RES) + 1
        ny = int((ex[3] - ex[1] + 60) / self.RES) + 1
        g = np.full((nx, ny), G_GRASS, np.uint8)
        road = np.zeros((nx, ny), bool)
        paint = []                                       # (cells, class) drawn after the asphalt

        def cells(pts):
            i = np.floor((pts[:, 0] - self.x0) / self.RES).astype(int)
            j = np.floor((pts[:, 1] - self.y0) / self.RES).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < nx) & (j < ny)
            return i[ok], j[ok]

        for ln in rmap.lanes:
            n = max(2, int(ln.length / 0.1))
            s = np.linspace(0, ln.length, n)
            p, h = ln.at(s)
            nrm = np.c_[-np.sin(h), np.cos(h)]          # left normal
            half = LANE_W / 2 + (0.3 if ln.kind == "connector" else 0.05)
            for off in np.arange(-half, half + 1e-9, 0.1):
                road[cells(p + nrm * off)] = True
            if ln.kind != "lane":
                continue
            dashed = (s % 9.0) < 3.0
            # left edge: lane divider (dashed white) or centre line (double yellow) or one-way edge
            if ln.left >= 0:
                q = p + nrm * (LANE_W / 2)
                paint.append((cells(q[dashed]), G_WHITE))
            else:
                two_way = rmap.edges[rmap.dedges[ln.edge]["und"]]["bwd"] > 0 and \
                    rmap.edges[rmap.dedges[ln.edge]["und"]]["fwd"] > 0
                if two_way:                              # each direction paints its half of the double yellow
                    paint.append((cells(p + nrm * (LANE_W / 2 - 0.1)), G_YELLOW))
                else:
                    paint.append((cells(p + nrm * (LANE_W / 2 - 0.15)), G_YELLOW))
            if ln.right < 0:
                paint.append((cells(p - nrm * (LANE_W / 2 - 0.2)), G_WHITE))
            # stop bar
            if ln.control in ("signal", "stop") and ln.succ:
                s_bar = max(0.0, ln.length - ln.stop_back)
                pb, hb = ln.at(np.array([s_bar - 0.2, s_bar - 0.4]))
                for pp, hh in zip(pb, hb):
                    nn = np.array([-math.sin(hh), math.cos(hh)])
                    paint.append((cells(pp + np.outer(np.linspace(-LANE_W / 2, LANE_W / 2, 40), nn)), G_WHITE))
        for c in rmap.crosswalks:
            t = np.array([math.cos(c.heading), math.sin(c.heading)])
            nrm = np.array([-t[1], t[0]])
            for u in np.arange(-c.half_width, c.half_width, 0.1):
                if (u % 1.2) < 0.6:
                    for a in np.arange(-1.5, 1.5, 0.1):
                        paint.append((cells((c.xy + nrm * u + t * a)[None]), G_WHITE))
        g[road] = G_ROAD
        dist = ndimage.distance_transform_edt(~road) * self.RES
        g[(~road) & (dist < 0.3)] = G_KERB
        g[(~road) & (dist >= 0.3) & (dist < 4.5)] = G_PAVE
        for (i, j), cls in paint:
            g[i, j] = cls
        self.grid = g
        os.makedirs(CACHE, exist_ok=True)
        np.savez_compressed(path, grid=g, x0=self.x0, y0=self.y0)

    def lookup(self, xy):
        i = np.floor((xy[..., 0] - self.x0) / self.RES).astype(int)
        j = np.floor((xy[..., 1] - self.y0) / self.RES).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < self.grid.shape[0]) & (j < self.grid.shape[1])
        out = np.full(i.shape, G_GRASS, np.uint8)
        out[ok] = self.grid[i[ok], j[ok]]
        return out


def signal_heads(rmap):
    """One signal head per signalised approach lane: over the lane on the far side of the junction,
    5 m up, facing the approach. Returns list of (lane id, centre xy, facing heading)."""
    heads = []
    for ln in rmap.lanes:
        if ln.kind != "lane" or ln.control != "signal" or not ln.succ:
            continue
        straight = [c for c in ln.succ if rmap.lanes[c].turn == "S"] or ln.succ
        c = rmap.lanes[straight[0]]
        h = math.atan2(*(ln.pts[-1] - ln.pts[-2])[::-1])
        far = c.pts[-1] if c.turn == "S" else ln.pts[-1] + 14.0 * np.array([math.cos(h), math.sin(h)])
        heads.append((ln.id, np.asarray(far, float), h + math.pi))
    return heads


class Camera:
    def __init__(self, rmap, spec: CameraSpec = WIDE, ground: GroundMap | None = None):
        self.map, self.spec = rmap, spec
        self.ground = ground or GroundMap(rmap)
        self.walls, self.wall_h = rmap.wall_segments()
        e = self.walls[:, 2:] - self.walls[:, :2]
        nrm = np.c_[e[:, 1], -e[:, 0]] / np.maximum(np.hypot(*e.T), 1e-9)[:, None]
        shade = 0.55 + 0.45 * np.abs(nrm @ SUN)
        rng = np.random.default_rng(7)
        tone = {}
        base = np.array([[150, 90, 70], [180, 160, 130], [120, 120, 125], [200, 190, 170], [110, 75, 60]], np.float32)
        cols = []
        k = 0
        for b in rmap.buildings:
            t = base[rng.integers(len(base))] * rng.uniform(0.85, 1.1)
            cols.append(np.repeat(t[None], len(b.poly), 0))
        self.wall_rgb = np.vstack(cols) * shade[:, None]
        self.heads = signal_heads(rmap)
        W, H = spec.width, spec.height
        self.f = (W / 2) / math.tan(math.radians(spec.fov) / 2)
        u = np.arange(W) + 0.5
        v = np.arange(H) + 0.5
        self.xn = -(u - W / 2) / self.f                      # left positive
        cy = H / 2 if spec.horizon_row is None else spec.horizon_row
        self.yn = -(v - cy) / self.f                         # up positive
        self.nh = np.sqrt(1 + self.xn**2)
        self.col_ang = np.arctan(self.xn)
        sky_w = np.clip((self.yn[:, None] * np.ones(W)[None]) * 3, 0, 1)[..., None]
        self.sky = SKY_HOR * (1 - sky_w) + SKY_TOP * sky_w

    def _segments(self, o, h, actors, t, exclude_id=None):
        R = self.spec.max_range
        w = self.walls
        mid = (w[:, :2] + w[:, 2:]) / 2
        half = np.hypot(*(w[:, 2:] - w[:, :2]).T) / 2
        rel = mid - o
        near = (np.hypot(*rel.T) - half < R)
        segs, zlo, zhi, rgb = [w[near]], [np.zeros(near.sum())], [self.wall_h[near]], [self.wall_rgb[near]]
        for a in actors:
            if a["id"] == exclude_id or np.hypot(*(a["pos"] - o)) > R:
                continue
            L, Wd, Ht = a["size"]
            c, s = math.cos(a["heading"]), math.sin(a["heading"])
            loc = np.array([[L / 2, Wd / 2], [L / 2, -Wd / 2], [-L / 2, -Wd / 2], [-L / 2, Wd / 2]])
            p = a["pos"] + loc @ np.array([[c, s], [-s, c]])
            e = np.c_[p, np.roll(p, -1, 0)]
            if a["kind"] == "car":
                col = CAR_RGB[a.get("color", 0) % len(CAR_RGB)]
                segs.append(e)
                zlo.append(np.full(4, 0.25))
                zhi.append(np.full(4, Ht))
                shade = 0.6 + 0.4 * np.abs(np.r_[s, c, s, c] * SUN[0] + np.r_[-c, s, -c, s] * SUN[1])
                rgb.append(col[None] * shade[:, None])
                segs.append(e)                               # dark wheels / lower body
                zlo.append(np.zeros(4))
                zhi.append(np.full(4, 0.25))
                rgb.append(np.tile([[20, 20, 22]], (4, 1)).astype(np.float32))
            else:
                segs.append(e)
                zlo.append(np.full(4, 0.85))
                zhi.append(np.full(4, Ht))
                rgb.append(np.tile([[60, 70, 120]], (4, 1)).astype(np.float32))
                segs.append(e)
                zlo.append(np.zeros(4))
                zhi.append(np.full(4, 0.85))
                rgb.append(np.tile([[40, 40, 50]], (4, 1)).astype(np.float32))
        for lid, xy, face in self.heads:
            if np.hypot(*(xy - o)) > 80:
                continue
            st = signal_state(self.map, lid, t)
            c, s = math.cos(face), math.sin(face)
            f = np.array([c, s]) * 0.15
            n = np.array([-s, c]) * 0.3
            front = np.r_[xy + f + n, xy + f - n]
            lamp = np.r_[xy + 1.15 * f + 0.8 * n, xy + 1.15 * f - 0.8 * n]
            back = np.r_[xy - f - n, xy - f + n]
            sides = np.array([np.r_[xy + f - n, xy - f - n], np.r_[xy - f + n, xy + f + n]])
            housing = (4.3, 5.6)
            third = {"R": (5.17, 5.6), "Y": (4.73, 5.17), "G": (4.3, 4.73)}[st]
            for e, col in ((back, None), (sides[0], None), (sides[1], None)):
                segs.append(e[None]); zlo.append([housing[0]]); zhi.append([housing[1]])
                rgb.append(np.array([[30, 30, 28]], np.float32))
            # front face: dark housing with the lit lamp
            segs.append(lamp[None]); zlo.append([third[0] + 0.02]); zhi.append([third[1] - 0.02])
            rgb.append(LAMP_RGB[st][None])
            segs.append(front[None]); zlo.append([housing[0]]); zhi.append([housing[1]])
            rgb.append(np.array([[30, 30, 28]], np.float32))
            pole = np.r_[xy - n * 0.1, xy + n * 0.1]
            segs.append(pole[None]); zlo.append([0.0]); zhi.append([4.4])
            rgb.append(np.array([[90, 90, 85]], np.float32))
        return (np.vstack(segs), np.concatenate([np.ravel(z) for z in zlo]),
                np.concatenate([np.ravel(z) for z in zhi]), np.vstack(rgb))

    def render(self, pose, actors, t, exclude_id=None):
        """RGB uint8 image (H, W, 3) from pose (x, y, heading) of the car."""
        sp = self.spec
        x, y, h = pose
        o = np.array([x + sp.mount_forward * math.cos(h), y + sp.mount_forward * math.sin(h)])
        zc = sp.mount_height
        S, zlo, zhi, rgb = self._segments(o, h, actors, t, exclude_id)
        ang = h + self.col_ang
        d = np.c_[np.cos(ang), np.sin(ang)]                       # (W, 2) unit horizontal directions
        p0 = S[:, :2] - o
        e = S[:, 2:] - S[:, :2]
        den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        tt = (p0[None, :, 0] * e[None, :, 1] - p0[None, :, 1] * e[None, :, 0]) / den
        uu = (p0[None, :, 0] * d[:, None, 1] - p0[None, :, 1] * d[:, None, 0]) / den
        valid = ok & (tt > 0.3) & (uu >= 0) & (uu <= 1) & (tt < sp.max_range)
        tt = np.where(valid, tt, np.inf)
        K = min(12, tt.shape[1])
        idx = np.argpartition(tt, K - 1, axis=1)[:, :K]
        tk = np.take_along_axis(tt, idx, axis=1)                  # (W, K) horizontal distance along d
        H, W = sp.height, sp.width
        # depth of a hit along the pixel ray, per (row, col, k): pixel elevation via yn/nh
        yn_r = self.yn[:, None, None]                              # (H,1,1)
        zray = zc + np.where(np.isfinite(tk), tk, 1e9)[None] * yn_r / self.nh[None, :, None]  # ray height at hit
        inside = (zray >= zlo[idx][None]) & (zray <= zhi[idx][None]) & np.isfinite(tk)[None]
        tk_b = np.where(inside, tk[None], np.inf)
        kmin = np.argmin(tk_b, axis=2)                             # (H, W)
        tmin = np.take_along_axis(tk_b, kmin[..., None], axis=2)[..., 0]
        seg = np.take_along_axis(np.broadcast_to(idx[None], (H, W, K)), kmin[..., None], axis=2)[..., 0]
        # ground
        below = self.yn[:, None] < 0
        tg = np.where(below, zc * self.nh[None, :] / np.maximum(-self.yn[:, None], 1e-9), np.inf)
        ground_first = tg < tmin
        img = self.sky.copy()
        gpix = ground_first & np.isfinite(tg)
        if gpix.any():
            ii, jj = np.nonzero(gpix)
            pts = o + d[jj] * tg[ii, jj, None]
            cls = self.ground.lookup(pts)
            img[ii, jj] = GROUND_RGB[cls]
        hit = (~ground_first) & np.isfinite(tmin)
        img[hit] = rgb[seg[hit]]
        dist = np.where(gpix, tg, np.where(hit, tmin, np.inf))
        fog = np.clip((dist - 40.0) / 160.0, 0, 0.6)[..., None]
        img = img * (1 - fog) + SKY_HOR * fog
        return np.clip(img, 0, 255).astype(np.uint8)


class CameraRig:
    def __init__(self, rmap):
        g = GroundMap(rmap)
        self.wide = Camera(rmap, WIDE, g)
        self.narrow = Camera(rmap, NARROW, g)

    def render(self, pose, actors, t):
        return self.wide.render(pose, actors, t), self.narrow.render(pose, actors, t)
