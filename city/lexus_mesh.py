"""Build the 3D Lexus ES 350 for the viewers: an original model, made from numbers only.

    .venv/bin/python -m city.lexus_mesh            # writes runs/city/lexus.glb; the viewers also do this by themselves

The body is lofted: smooth curves along the car (half width, belt line, roof rail, centre line) give a cross-section
every 1.5 cm. Windows, lamps, grille and wheel arches are then cut out of that surface along outlines. The curves were
measured from the photographs in NHTSA's crash test report TR-P27001-01-NC (2007 ES 350, the same generation), scaled
by the wheelbase. Overall size is the published one. It is a likeness, good to a few centimetres, not a CAD model:
no lettering, and the interior is only suggested.

Here X is metres behind the front axle, y to the side, z up. Output axes (glTF): x forward, y up, z right; origin on
the ground below the centre of mass. Wheels are separate nodes (wheel_FL, FR, RL, RR) centred on their hubs.
"""
from __future__ import annotations

import argparse
import json
import os
import struct

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from .lexus import FRONT, LEXUS_ES350 as P, TRACK

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "city", "lexus.glb")
TYRE_R, TYRE_W, RIM_R = 0.3342, 0.215, 0.2159                         # P215/55R17 [m]
WB = P.wheelbase
NOSE, TAIL, HALF = WB - FRONT, WB - FRONT + P.length, P.width / 2
ARCH = 0.368

# material -> (r, g, b, alpha), metallic, roughness (linear colour)
LOOK = {
    "paint": ((0.27, 0.285, 0.30, 1), 0.6, 0.30),
    "chrome": ((0.88, 0.88, 0.88, 1), 1.0, 0.16),
    "alloy": ((0.68, 0.69, 0.71, 1), 0.75, 0.32),
    "glass": ((0.02, 0.025, 0.03, 0.55), 0.0, 0.04),
    "lamp": ((0.05, 0.055, 0.06, 1), 0.5, 0.10),
    "lens": ((0.92, 0.94, 0.97, 1), 0.3, 0.06),
    "amber": ((0.8, 0.28, 0.02, 1), 0.0, 0.25),
    "red": ((0.42, 0.006, 0.008, 1), 0.0, 0.12),
    "trim": ((0.014, 0.014, 0.015, 1), 0.0, 0.45),
    "dark": ((0.008, 0.008, 0.009, 1), 0.0, 0.9),
    "seam": ((0.05, 0.05, 0.055, 1), 0.0, 0.8),
    "seat": ((0.30, 0.27, 0.23, 1), 0.0, 0.8),
    "dash": ((0.035, 0.034, 0.033, 1), 0.0, 0.85),
    "disc": ((0.30, 0.30, 0.31, 1), 0.8, 0.45),
    "tyre": ((0.018, 0.018, 0.018, 1), 0.0, 0.92),
}


def curve(*pts):
    x, y = np.array(pts, float).T
    f = PchipInterpolator(x, y)
    return lambda q: f(np.clip(q, x[0], x[-1]))


# ------------------------------------------------------------------ the shape, as curves along the car
centre = curve((NOSE, .60), (-.955, .68), (-.915, .745), (-.82, .825), (-.54, .925), (-.106, 1.0), (.277, 1.05), (.34, 1.062),
               (.557, 1.19), (.813, 1.313), (1.004, 1.384), (1.195, 1.424), (1.45, 1.445), (1.706, 1.450), (1.95, 1.447), (2.216, 1.430),
               (2.471, 1.387), (2.726, 1.322), (2.98, 1.238), (3.211, 1.150), (3.364, 1.088), (3.47, 1.060), (3.735, 1.045),
               (3.775, 1.03), (3.80, .95), (3.825, .78), (3.85, .70), (TAIL, .62))
rail = curve((NOSE, .59), (-.955, .66), (-.915, .715), (-.82, .785), (-.54, .88), (-.106, .962), (.277, 1.005), (.34, 1.012),
             (.557, 1.125), (.813, 1.245), (1.004, 1.322), (1.195, 1.368), (1.45, 1.395), (1.705, 1.402), (2.044, 1.392),
             (2.29, 1.358), (2.53, 1.292), (2.726, 1.220), (2.98, 1.125), (3.211, 1.060), (3.40, 1.030), (3.735, 1.010),
             (3.775, .99), (3.80, .91), (3.825, .75), (3.85, .68), (TAIL, .61))
belt = curve((NOSE, .56), (-.955, .62), (-.915, .67), (-.82, .735), (-.54, .83), (-.106, .91), (.30, .965), (.63, .995), (1.3, 1.025),
             (2.5, 1.045), (2.9, 1.040), (3.3, 1.000), (3.735, .955), (3.80, .86), (3.825, .71), (3.85, .65), (TAIL, .60))
sill = curve((NOSE, .235), (-.95, .215), (-.88, .20), (-.5, .19), (.5, .205), (2.4, .215), (3.2, .235), (3.6, .265), (3.8, .30),
             (TAIL, .32))
rail_w = curve((NOSE, .80), (-.5, .80), (.2, .82), (.34, .815), (.557, .775), (.813, .730), (1.004, .695), (1.195, .675), (1.7, .665),
               (2.3, .672), (2.726, .715), (2.98, .760), (3.3, .80), (3.7, .82), (TAIL, .84))      # share of the half width
belt_w = curve((NOSE, .96), (-.3, .955), (.3, .945), (.8, .925), (2.4, .925), (2.9, .935), (3.5, .955), (TAIL, .97))


def half_width(X):
    a = np.clip((-0.10 - X) / (-0.10 - NOSE), 0, 1)
    b = np.clip((X - 2.9) / (TAIL - 2.9), 0, 1)
    waist = 1 - 0.018 * np.exp(-((X + 0.1) / 0.5)**2) - 0.012 * np.exp(-((X - 2.9) / 0.5)**2)
    return HALF * waist * (1 - a**2.6)**(1 / 2.6) * (1 - b**4.2)**(1 / 4.2)


def section(X, n=110):
    """Half a cross-section, from the sill up over the shoulder to the middle of the roof: (n, 2) of (y, z)."""
    w, z0, zb, zr, zc = half_width(X), sill(X), belt(X), rail(X), centre(X)
    f = np.linspace(0, 1, 60)
    side = PchipInterpolator([0, .07, .18, .48, .74, 1], [.935, .965, .982, 1.0, .990, belt_w(X)])(f)
    low = np.c_[w * side, z0 + f * (zb - z0)]
    g = np.linspace(0, 1, 40)[1:]
    up = np.c_[w * (belt_w(X) + g * (rail_w(X) - belt_w(X)) + .018 * np.sin(np.pi * g)), zb + g * (zr - zb)]
    h = np.linspace(1, 0, 50)[1:]
    top = np.c_[w * rail_w(X) * h, zc - (zc - zr) * h**2.3]
    p = np.vstack([low, up, top])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    q = np.linspace(0, s[-1], 400)
    p = np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]
    ends = p[0].copy(), p[-1].copy()
    mirrored = np.vstack([p, (p * [-1, 1])[-2::-1]])                    # so that the middle stays smooth
    k = max(0.022 / max(s[-1] / 400, 1e-9), 1e-3)                       # round every edge to about 2 cm
    p = gaussian_filter1d(mirrored, min(k, 40), axis=0, mode="nearest")[:400]
    p[0], p[-1] = ends[0], [0.0, p[-1, 1]]
    return p[np.linspace(0, 399, n).round().astype(int)]


def stations():
    """Places along the car, evenly spaced along its outline so that the steep ends get as many as they need."""
    X = np.r_[NOSE + 1e-4 + 0.3 * np.linspace(0, 1, 400)**3, np.linspace(NOSE + .3, TAIL - .3, 2000)[1:-1],
              TAIL - 1e-4 - 0.3 * np.linspace(1, 0, 400)**3]
    s = np.r_[0, np.cumsum(np.hypot(np.hypot(np.diff(X), np.diff(half_width(X))), np.diff(centre(X))))]
    return np.interp(np.arange(0, s[-1], 0.015), s, X)


class Skin:
    """The left half of the body surface, with lookups that put details onto it."""

    def __init__(self):
        self.X = stations()
        S = np.array([section(x) for x in self.X])
        cap = lambda p: [p * [q, 1] for q in np.linspace(0, 1, 8)[:-1]]        # close the flat middle of both ends
        S = np.concatenate([cap(S[0]), S, cap(S[-1])[::-1]])
        self.X = np.r_[np.full(7, self.X[0]), self.X, np.full(7, self.X[-1])]
        self.G = np.dstack([np.repeat(self.X[:, None], S.shape[1], 1), S])
        self.N = self._normals(self.G)

    @staticmethod
    def _normals(G):
        full = np.concatenate([G, (G * [1, -1, 1])[:, -2::-1]], axis=1)
        n = np.cross(np.gradient(full, axis=0), np.gradient(full, axis=1))
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
        n = n[:, :G.shape[1]]
        return n if n[len(n) // 2, 20, 1] > 0 else -n

    def soup(self):
        i, j = (a.ravel() for a in np.meshgrid(np.arange(len(self.X) - 1), np.arange(self.G.shape[1] - 1), indexing="ij"))
        quad = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]
        V = np.stack([self.G[i + a, j + b] for a, b in quad], 1).reshape(-1, 3)
        N = np.stack([self.N[i + a, j + b] for a, b in quad], 1).reshape(-1, 3)
        return V, N

    def side(self, X, z):
        """Points on the flank at (X, z)."""
        out = []
        for x, h in zip(np.atleast_1d(X), np.atleast_1d(z)):
            p = section(x)
            out.append([x, np.interp(h, np.maximum.accumulate(p[:, 1]), p[:, 0]), h])
        return np.array(out)

    def top(self, X, y):
        out = []
        for x, d in zip(np.atleast_1d(X), np.atleast_1d(y)):
            p = section(x)[::-1]
            k = np.argmax(p[:, 0])
            out.append([x, d, np.interp(d, p[:k + 1, 0], p[:k + 1, 1])])
        return np.array(out)

    def front(self, y, z, tail=False):
        """Points on the nose (or tail) at (y, z), looking along the car."""
        xs = np.r_[NOSE + 1e-4 + .7 * np.linspace(0, 1, 160)**2] if not tail else TAIL - 1e-4 - .6 * np.linspace(0, 1, 160)**2
        if not hasattr(self, "_end"):
            self._end = {}
        if tail not in self._end:
            self._end[tail] = [section(x) for x in xs]
        out = []
        for d, h in zip(np.atleast_1d(y), np.atleast_1d(z)):
            hit = xs[-1]
            for x, p in zip(xs, self._end[tail]):
                if p[0, 1] <= h <= p[-1, 1] and np.interp(h, np.maximum.accumulate(p[:, 1]), p[:, 0]) >= d:
                    hit = x
                    break
            out.append([hit, d, h])
        return np.array(out)


# ------------------------------------------------------------------ cutting
def outline(pts, rounds=2):
    """A closed outline with its corners rounded off (Chaikin)."""
    p = np.array(pts, float)
    for _ in range(rounds):
        q = np.roll(p, -1, 0)
        p = np.stack([.8 * p + .2 * q, .2 * p + .8 * q], 1).reshape(-1, 2)
    return p


def inside(poly, a, b):
    """Signed distance to an outline, negative inside."""
    q = np.c_[a, b]
    d, odd = np.full(len(q), np.inf), np.zeros(len(q), bool)
    for u, v in zip(poly, np.roll(poly, -1, 0)):
        e = v - u
        t = np.clip((q - u) @ e / max(e @ e, 1e-12), 0, 1)
        d = np.minimum(d, np.hypot(*(q - u - t[:, None] * e).T))
        cross = (u[1] > q[:, 1]) != (v[1] > q[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            odd ^= cross & (q[:, 0] < e[0] * (q[:, 1] - u[1]) / e[1] + u[0])
    return np.where(odd, -d, d)


def cut(mesh, d):
    """Split triangles along d = 0 (d: one value per vertex). Returns (part with d < 0, the rest)."""
    V, N = (a.reshape(-1, 3, 3) for a in mesh)
    d = d.reshape(-1, 3)
    neg = (d < 0).sum(1)
    got = {True: [(V[neg == 3], N[neg == 3])], False: [(V[neg == 0], N[neg == 0])]}
    for count, lone in ((1, True), (2, False)):
        m = neg == count
        if not m.any():
            continue
        k = np.argmax((d[m] < 0) == lone, 1)                            # the corner that is alone on its side
        ix = (k[:, None] + np.arange(3)) % 3
        r = np.arange(len(k))[:, None]
        v, n, e = V[m][r, ix], N[m][r, ix], d[m][r, ix]
        t1, t2 = (e[:, 0] / (e[:, 0] - e[:, i]) for i in (1, 2))
        mid = lambda a, t, i: a[:, 0] + t[:, None] * (a[:, i] - a[:, 0])
        v1, v2, n1, n2 = mid(v, t1, 1), mid(v, t2, 2), mid(n, t1, 1), mid(n, t2, 2)
        got[lone].append((np.stack([v[:, 0], v1, v2], 1), np.stack([n[:, 0], n1, n2], 1)))
        got[not lone] += [(np.stack([v1, v[:, 1], v[:, 2]], 1), np.stack([n1, n[:, 1], n[:, 2]], 1)),
                          (np.stack([v1, v[:, 2], v2], 1), np.stack([n1, n[:, 2], n2], 1))]
    return tuple(tuple(np.vstack([g[i] for g in got[side]]).reshape(-1, 3) for i in (0, 1)) for side in (True, False))


# ------------------------------------------------------------------ simple shapes
def facets(T):
    T = np.asarray(T, float).reshape(-1, 3, 3)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return T.reshape(-1, 3), np.repeat(n, 3, 0)


def sheet(G, flip=False):
    """Smooth surface through a grid of points (a, b, 3)."""
    G = np.asarray(G, float)
    n = np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1))
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
    n = -n if flip else n
    q = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]
    a, b = G.shape[0] - 1, G.shape[1] - 1
    return tuple(np.stack([M[i:i + a, j:j + b] for i, j in q], 2).reshape(-1, 3) for M in (G, n))


def blob(c, r, p=2.0, n=18):
    """Ellipsoid, or a rounded box for larger p, with middle c and half sizes r."""
    u, v = np.meshgrid(np.linspace(-np.pi, np.pi, 2 * n + 1), np.linspace(-np.pi / 2, np.pi / 2, n + 1), indexing="ij")
    f = lambda a: np.sign(a) * np.abs(a)**(2 / p)
    D = np.dstack([f(np.cos(u)) * f(np.cos(v)), f(np.sin(u)) * f(np.cos(v)), f(np.sin(v))])
    V, N = sheet(D * r + c)
    out = np.einsum("ij,ij->i", N, V - c) < 0
    N[out] *= -1
    return V, N


def ribbon(pts, width, up, lift=0.0015):
    """A flat strip along points; up: the direction it faces at every point."""
    pts, up = np.asarray(pts, float), np.asarray(up, float)
    up = up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)
    w = np.cross(np.gradient(pts, axis=0), up)
    w = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9) * width / 2
    V, N = sheet(np.stack([pts - w, pts + w], 1) + lift * up[:, None])
    return V, N


def dense(pts, step=0.015, closed=False):
    p = np.array(pts, float)
    p = np.vstack([p, p[:1]]) if closed else p
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    q = np.linspace(0, s[-1], max(3, int(s[-1] / step)))
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]


def tube(c, r, length, axis=0, n=28, squash=1.0):
    a = np.linspace(0, 2 * np.pi, n + 1)
    ring = np.zeros((2, n + 1, 3))
    o = [i for i in range(3) if i != axis]
    ring[..., o[0]], ring[..., o[1]] = r * np.cos(a), r * squash * np.sin(a)
    ring[1, :, axis] = length
    V, N = sheet(ring + c)
    mid = np.array(c, float)
    flat = (V - mid) * [i != axis for i in range(3)]
    N[np.einsum("ij,ij->i", N, flat) < 0] *= -1
    return V, N


# ------------------------------------------------------------------ outlines, from the photographs
SIDE_GLASS = outline([(.655, 1.015), (.80, 1.125), (.97, 1.235), (1.18, 1.315), (1.43, 1.353), (1.70, 1.363), (2.04, 1.348), (2.29, 1.305),
                      (2.53, 1.222), (2.69, 1.135), (2.80, 1.065), (2.74, 1.058), (1.7, 1.046), (1.1, 1.036)], 1)
WINDSCREEN = curve((0, .375), (.3, .385), (.55, .42), (.72, .49), (.9, .6))             # its lower edge: X at y
GRILLE = outline([(-.345, .722), (.345, .722), (.335, .69), (.265, .54), (-.265, .54), (-.335, .69)], 1)
INTAKE = outline([(-.58, .385), (.58, .385), (.50, .275), (-.50, .275)], 2)
HEADLAMP = outline([(34, .640), (50, .648), (66, .668), (80, .715), (88, .785), (91.5, .842), (85, .838), (72, .800), (56, .745), (43, .690)], 2)
TAILLAMP = outline([(38, .925), (38, .800), (62, .806), (80, .822), (91, .880), (93.5, .935), (80, .948), (60, .944)], 1)


def azimuth(V, x0):
    """Angle round the nose (or tail) from straight ahead, in degrees: unrolls a lamp that wraps round the corner."""
    return np.degrees(np.arctan2(np.abs(V[:, 1]), np.abs(x0 - V[:, 0]) * np.where((x0 - V[:, 0]) * (1 if x0 < 1 else -1) > 0, 1, -1)))


def body():
    skin = Skin()
    parts = {}

    def add(look, mesh, both=True):
        V, N = mesh
        parts.setdefault(look, []).append((V, N))
        if both:
            parts[look].append((V * [1, -1, 1], N * [1, -1, 1]))
    rest = skin.soup()
    for x0 in (0.0, WB):                                                # wheel arches
        _, rest = cut(rest, np.hypot(rest[0][:, 0] - x0, rest[0][:, 2] - TYRE_R) - ARCH)
        a = np.linspace(-.38, np.pi + .38, 50)
        edge = skin.side(x0 + ARCH * np.cos(a), np.maximum(TYRE_R + ARCH * np.sin(a), .2))
        lip, inner = edge.copy(), edge.copy()
        lip[:, 1] -= .035
        inner[:, 1] = .52
        add("dark", sheet(np.stack([lip, inner], 1)))
        add("paint", sheet(np.stack([edge, lip], 1)))
        disc = np.stack([np.tile([x0, .52, TYRE_R], (50, 1)), inner], 1)
        add("dark", sheet(disc))
    V = rest[0]
    glass, rest = cut(rest, np.maximum(inside(SIDE_GLASS, V[:, 0], V[:, 2]), .45 - V[:, 1]))
    add("glass", glass)
    V = rest[0]                                                         # windscreen and rear window lie inside the pillars
    edge = half_width(V[:, 0]) * rail_w(V[:, 0]) - .045
    d = np.maximum.reduce([WINDSCREEN(V[:, 1]) - V[:, 0], V[:, 0] - (1.06 - .10 * V[:, 1]**2), V[:, 1] - edge,
                           belt(V[:, 0]) + .01 - V[:, 2]])
    glass, rest = cut(rest, d)
    add("glass", glass)
    V = rest[0]
    edge = half_width(V[:, 0]) * rail_w(V[:, 0]) - .055
    d = np.maximum.reduce([2.46 + .10 * V[:, 1]**2 - V[:, 0], V[:, 0] - (3.345 - .28 * V[:, 1]**2), V[:, 1] - edge,
                           belt(V[:, 0]) + .01 - V[:, 2]])
    glass, rest = cut(rest, d)
    add("glass", glass)
    for poly, look in ((GRILLE, "dark"), (INTAKE, "dark")):
        V = rest[0]
        piece, rest = cut(rest, np.maximum(inside(poly, V[:, 1], V[:, 2]), V[:, 0] + .55))
        add(look, piece)
    V = rest[0]
    lamp, rest = cut(rest, np.maximum(inside(HEADLAMP * [.01, 1], azimuth(V, -.35) * .01, V[:, 2]), V[:, 0] + .25))
    az = azimuth(lamp[0], -.35)
    amber, lamp = cut(lamp, 84 - az)
    add("amber", amber)
    add("lamp", lamp)
    for ang, z, r in ((49, .688, .036), (64, .722, .042)):              # main beam and the projector beside it
        t = np.radians(ang)
        d = np.linspace(.2, 1.1, 300)
        ray = np.c_[-.35 - d * np.cos(t), d * np.sin(t)]
        k = np.argmin(np.abs(half_width(np.maximum(ray[:, 0], NOSE)) * .985 - ray[:, 1]) + 9 * (ray[:, 0] < NOSE))
        add("lens", blob(np.array([ray[k, 0] + .012, ray[k, 1] - .006, z]), np.array([.02, r, r])))
    V = rest[0]
    lamp, rest = cut(rest, np.maximum(inside(TAILLAMP * [.01, 1], azimuth(V, 3.35) * .01, V[:, 2]), 3.2 - V[:, 0]))
    az = azimuth(lamp[0], 3.35)
    white, lamp = cut(lamp, np.maximum(np.minimum(np.abs(az - 43) - 2.2, np.abs(az - 60) - 3.5) * .01,
                                       np.abs(lamp[0][:, 2] - .868) - .045))
    add("lens", white)
    add("red", lamp)
    V = rest[0]
    plate, rest = cut(rest, np.maximum.reduce([V[:, 1] - .27, .735 - V[:, 2], V[:, 2] - .875, 3.4 - V[:, 0]]))
    add("trim", plate)
    add("paint", rest)

    # --- lines laid on the surface
    def on_side(p2, look, width, closed=False, lift=.0015):
        q = dense(p2, closed=closed)
        pts = skin.side(q[:, 0], q[:, 1])
        up = np.c_[0 * pts[:, 0], np.ones(len(pts)), np.where(pts[:, 2] > 1.0, .55, .05)]
        add(look, ribbon(pts, width, up, lift))
    on_side(SIDE_GLASS, "chrome", .016, True, .003)
    for x0, x1 in ((1.66, 1.80), (2.50, 2.53)):                         # centre pillar and the quarter-light bar
        g = []
        for z in np.linspace(1.040, 1.365 if x0 < 2 else 1.228, 14):
            g.append(skin.side(np.linspace(x0, x1, 5), np.full(5, z)))
        V, N = sheet(np.array(g))
        add("trim", (V + [0, .003, .001], N))
    on_side([(.53, .955), (.505, .80), (.50, .30), (.54, .262)], "seam", .006)
    on_side([(1.70, 1.045), (1.690, .80), (1.688, .262)], "seam", .006)
    on_side([(2.80, 1.045), (2.79, .88), (2.70, .74), (2.56, .62), (2.44, .45), (2.38, .30), (2.36, .262)], "seam", .006)
    on_side([(.54, .262), (2.36, .262)], "seam", .007)
    on_side([(2.99, .815), (3.11, .815), (3.11, .955), (2.99, .955)], "seam", .005, True)
    on_side([(3.15, .675), (3.45, .668), (3.72, .668)], "seam", .007)       # bumpers
    on_side([(-.335, .665), (-.35, .58), (-.34, .50)], "seam", .006)
    for x in (1.51, 2.57):                                              # door handles
        add("chrome", blob(skin.side(x, .915)[0] + [0, .012, 0], np.array([.115, .014, .016]), 2.4))
        add("seam", blob(skin.side(x - .02, .912)[0] - [0, .006, 0], np.array([.06, .008, .03])))
    y = np.linspace(0, .74, 40)                                         # bonnet and boot openings
    X = np.r_[np.linspace(-.80, .36, 50)]
    pts = skin.top(X, half_width(X) * (.70 + .07 * (X + .8)))
    add("seam", ribbon(pts, .006, np.tile([0, .25, 1.0], (50, 1))))
    X = np.linspace(3.36, 3.76, 24)
    add("seam", ribbon(skin.top(X, half_width(X) * .80), .006, np.tile([0, .2, 1.0], (24, 1))))
    q = np.linspace(-.42, .42, 30)                                      # chrome bar above the number plate
    p = skin.front(np.abs(q), np.full(30, .905), tail=True)
    add("chrome", ribbon(np.c_[p[:, 0], q, p[:, 2]], .026, np.tile([1.0, 0, 0], (30, 1)), .008), False)
    for z, w in zip(np.linspace(.565, .70, 7), np.linspace(.27, .325, 7)):      # grille bars
        q = np.linspace(-w, w, 24)
        p = skin.front(np.abs(q), np.full(24, z))
        add("chrome", ribbon(np.c_[p[:, 0], q, p[:, 2]], .007, np.tile([-1.0, 0, 0], (24, 1)), .004), False)
    g = dense(GRILLE, .02, True)
    p = skin.front(np.abs(g[:, 0]), g[:, 1])
    add("chrome", ribbon(np.c_[p[:, 0], g[:, 0], p[:, 2]], .016, np.tile([-1.0, 0, .2], (len(g), 1)), .004), False)
    q = np.linspace(-.52, .52, 24)
    p = skin.front(np.abs(q), np.full(24, .33))
    add("paint", ribbon(np.c_[p[:, 0], q, p[:, 2]], .016, np.tile([-1.0, 0, 0], (24, 1)), .003), False)
    a = np.linspace(0, 2 * np.pi, 33)                                   # plain oval badges, front and back
    for at, face in ((skin.front([0], [.632])[0] + [-.014, 0, 0], -1.0), (skin.front([0], [.965], True)[0] + [.016, 0, 0], 1.0)):
        size = np.array([.062, .045]) if face < 0 else np.array([.05, .036])
        ring = np.c_[np.full(33, at[0]), size[0] * np.cos(a), at[2] + size[1] * np.sin(a)]
        add("chrome", ribbon(ring, .012, np.tile([face, 0, 0], (33, 1)), .002), False)
    fog = skin.front([.66], [.345])[0]
    add("chrome", blob(fog + [.008, 0, 0], np.array([.02, .05, .030])))
    add("lens", blob(fog + [.002, .002, 0], np.array([.02, .040, .022])))
    add("chrome", tube([3.72, .56, .27], .042, .13, 0, squash=.75))     # exhausts
    add("dark", tube([3.72, .56, .27], .036, .128, 0, squash=.75))
    add("paint", blob(np.array([.80, 1.00, 1.065]), np.array([.075, .115, .070]), 2.6))    # mirrors
    add("trim", blob(np.array([.80, .875, 1.005]), np.array([.04, .07, .022]), 2.2))
    add("chrome", sheet([[[.878, .91, 1.02], [.878, 1.09, 1.02]], [[.878, .91, 1.11], [.878, 1.09, 1.11]]]))

    # --- what shows through the glass, and underneath
    def slab(x0, x1, w, z):
        return sheet([[[x0, -w, z], [x0, w, z]], [[x1, -w, z], [x1, w, z]]])
    add("dark", slab(-.80, -.36, .55, .215), False)
    add("dark", slab(-.40, WB + .4, .52, .215), False)
    add("dark", slab(.38, 2.40, .84, .23), False)
    add("dark", slab(WB + .36, 3.72, .60, .30), False)
    add("dash", blob(np.array([.80, 0, .82]), np.array([.30, .74, .17]), 4), False)
    Y = np.linspace(-.80, .80, 41)                                      # from the dashboard up to the foot of the windscreen
    at = WINDSCREEN(np.abs(Y)) - .03
    foot = np.array([skin.top([x], [min(abs(y), .97 * half_width(x) * rail_w(x))])[0] - [0, 0, .012] for x, y in zip(at, Y)])
    foot[:, 1] = Y
    back = np.c_[np.full(41, .80), Y, np.full(41, .985)]
    down = np.c_[foot[:, 0], Y, np.full(41, .24)]
    add("dash", sheet(np.stack([foot, back], 1)), False)
    add("dash", sheet(np.stack([foot, down], 1)), False)
    add("dash", slab(2.72, 3.40, .66, 1.045), False)
    for s in (-1, 1):
        add("seat", blob(np.array([1.50, .37 * s, .52]), np.array([.27, .25, .10]), 3.5), False)
        add("seat", blob(np.array([1.80, .37 * s, .82]), np.array([.08, .24, .30]), 3.5), False)
        add("seat", blob(np.array([1.86, .37 * s, 1.20]), np.array([.045, .13, .085]), 2.6), False)
        add("seat", blob(np.array([2.76, .37 * s, 1.10]), np.array([.045, .12, .07]), 2.6), False)
    add("seat", blob(np.array([2.42, 0, .54]), np.array([.28, .68, .11]), 4), False)
    add("seat", blob(np.array([2.70, 0, .82]), np.array([.09, .68, .25]), 4), False)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 41), np.linspace(0, 2 * np.pi, 11), indexing="ij")     # steering wheel
    r = .185 + .014 * np.cos(v)
    tilt = np.radians(28)
    wx, wz = .014 * np.sin(v), r * np.sin(u)
    add("trim", sheet(np.dstack([1.13 + wx * np.cos(tilt) + wz * np.sin(tilt), .37 + r * np.cos(u),
                                 .91 - wx * np.sin(tilt) + wz * np.cos(tilt)])), False)
    add("trim", blob(np.array([1.12, .37, .90]), np.array([.03, .17, .03]), 2.4), False)
    return {m: tuple(np.vstack(a) for a in zip(*v)) for m, v in parts.items()}


def lathe(prof, n=48):
    """Turn a profile of (x, radius) about the axle (x points outward)."""
    prof, a = np.array(prof, float), np.linspace(0, 2 * np.pi, n + 1)
    return sheet(np.stack([np.repeat(prof[:, :1], n + 1, 1), prof[:, 1:] * np.cos(a), prof[:, 1:] * np.sin(a)], -1), flip=True)


def wheel(spokes=7):
    """A left wheel about its axle: x outward, seven broad spokes."""
    out = {"tyre": tyre(1.0)}
    R = .224
    rim = lathe([(.088, R), (.094, R - .005), (.088, R - .014), (.060, R - .024), (-.06, R - .034)])
    metal = [rim, blob(np.array([.066, 0, 0]), np.array([.016, .070, .070]), 2.6)]
    for k in range(spokes):
        t = np.linspace(.045, R - .010, 12)
        w = np.interp(t, [.045, .10, R - .01], [.028, .024, .037])
        x = .064 + .018 * (t / R)**2
        q = np.linspace(-1, 1, 7)
        G = np.stack([np.stack([x[i] - .012 * np.abs(q)**4, q * w[i], np.full(7, t[i])], 1) for i in range(12)])
        side = [np.stack([G[:, j], G[:, j] - [.035, 0, 0]], 1) for j in (0, -1)]
        c, s = np.cos(2 * np.pi * k / spokes), np.sin(2 * np.pi * k / spokes)
        rot = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
        for g, want in [(G, [1, 0, 0]), (side[0], [0, -1, 0]), (side[1], [0, 1, 0])]:
            V, N = sheet(g)
            N = N if (N @ want).sum() > 0 else -N
            metal.append((V @ rot, N @ rot))
    out["alloy"] = tuple(np.vstack(a) for a in zip(*metal))
    nuts = [blob(np.array([.080, .050 * np.cos(a), .050 * np.sin(a)]), np.array([.006, .009, .009]), n=6)
            for a in np.arange(5) * 2 * np.pi / 5 + .3]
    out["trim"] = tuple(np.vstack(a) for a in zip(*nuts))
    disc = lambda x, r: lathe([(x, r), (x, 1e-4)])
    out["disc"], out["dark"] = disc(.005, .148), disc(-.03, R - .02)
    return out


def tyre(scale, n=48):
    """A lathed tyre about the x axis, in the mod's units."""
    w, r0, r1 = TYRE_W / 2 / scale, RIM_R * 0.97 / scale, TYRE_R / scale
    prof = np.array([[-0.80 * w, r0], [-w, r0 + 0.35 * (r1 - r0)], [-w, r0 + 0.7 * (r1 - r0)], [-0.82 * w, r1 * 0.985],
                     [-0.6 * w, r1], [0.6 * w, r1], [0.82 * w, r1 * 0.985], [w, r0 + 0.7 * (r1 - r0)],
                     [w, r0 + 0.35 * (r1 - r0)], [0.80 * w, r0]])
    d = np.gradient(prof, axis=0)
    pn = np.c_[-d[:, 1], d[:, 0]]
    pn /= np.linalg.norm(pn, axis=1, keepdims=True)
    a = np.linspace(0, 2 * np.pi, n + 1)

    def ring(q):
        return np.stack([np.repeat(q[:, :1], n + 1, 1), q[:, 1:] * np.cos(a), q[:, 1:] * np.sin(a)], -1)
    P, N = ring(prof), ring(pn)
    quad = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]
    k, n1 = len(prof) - 1, n
    pick = [(slice(i, i + k), slice(j, j + n1)) for i, j in quad]
    V = np.stack([P[p] for p in pick], 2).reshape(-1, 3)
    NN = np.stack([N[p] for p in pick], 2).reshape(-1, 3)
    return V, NN


def orient(V, N):
    """Wind every triangle to agree with its normals."""
    V, N = V.reshape(-1, 3, 3).copy(), N.reshape(-1, 3, 3).copy()
    bad = np.einsum("ij,ij->i", np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), N.sum(1)) < 0
    V[bad], N[bad] = V[bad][:, ::-1], N[bad][:, ::-1]
    return V.reshape(-1, 3), N.reshape(-1, 3)


def write_glb(path, nodes):
    """nodes: [(name, translation, {look: (V, N)})], already in output axes."""
    names = sorted({m for _, _, g in nodes for m in g})
    blob, views, acc = bytearray(), [], []

    def add(a, target, ctype, kind, **kw):
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, target=target))
        blob.extend(a.tobytes())
        acc.append(dict(bufferView=len(views) - 1, componentType=ctype, count=len(a), type=kind, **kw))
        return len(acc) - 1
    J = dict(asset=dict(version="2.0", generator="autolab city.lexus_mesh",
                        copyright="Original model, same licence as this repository"),
             scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=[], meshes=[], materials=[])
    for m in names:
        col, metal, rough = LOOK[m]
        d = dict(name=m, doubleSided=True, pbrMetallicRoughness=dict(
            baseColorFactor=col, metallicFactor=metal, roughnessFactor=rough))
        if col[3] < 1:
            d["alphaMode"] = "BLEND"
        J["materials"].append(d)
    tris = 0
    for name, T, groups in nodes:
        prims = []
        for m, (V, N) in groups.items():
            V, N = orient(V, N)
            N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
            tris += len(V) // 3
            u, inv = np.unique(np.c_[V.round(5), N.round(3)].astype("<f4"), axis=0, return_inverse=True)
            p, q = np.ascontiguousarray(u[:, :3]), np.ascontiguousarray(u[:, 3:])
            prims.append(dict(material=names.index(m), attributes=dict(
                POSITION=add(p, 34962, 5126, "VEC3", min=p.min(0).tolist(), max=p.max(0).tolist()),
                NORMAL=add(q, 34962, 5126, "VEC3")),
                indices=add(inv.ravel().astype("<u4"), 34963, 5125, "SCALAR")))
        J["meshes"].append(dict(name=name, primitives=prims))
        J["nodes"].append(dict(name=name, mesh=len(J["meshes"]) - 1, translation=[float(t) for t in T]))
    J.update(bufferViews=views, accessors=acc, buffers=[dict(byteLength=len(blob))])
    js = json.dumps(J).encode()
    js += b" " * (-len(js) % 4)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(blob)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    return tris


def ensure(path=OUT):
    """The model, built first if it is missing."""
    if not os.path.isfile(path):
        build(path)
    return path


def build(out=OUT):
    Z = np.array([[-1.0, 0, 0], [0, 0, -1], [0, 1, 0]])                  # (X back, y left, z up) -> (forward, up, right)
    conv = lambda V, N, o: ((V - o) @ Z, N @ Z)
    cog = np.array([P.a, 0, 0])
    shell = {m: conv(*vn, cog) for m, vn in body().items()}
    nodes, face = [("body", (0, 0, 0), shell)], wheel()
    for s in ("FL", "FR", "RL", "RR"):
        left = 1.0 if s[1] == "L" else -1.0
        hub = np.array([0.0 if s[0] == "F" else WB, left * TRACK / 2, TYRE_R])
        M = np.array([[0, left, 0], [left, 0, 0], [0, 0, 1.0]])          # wheel axes (out, across, up) -> car axes
        nodes.append((f"wheel_{s}", (hub - cog) @ Z, {m: (v @ M @ Z, n @ M @ Z) for m, (v, n) in face.items()}))
    tris = write_glb(out, nodes)
    V = shell["paint"][0]
    return dict(triangles=tris, length=round(float(np.ptp(V[:, 0])), 3), height=round(float(V[:, 1].max()), 3),
                width=round(2 * float(half_width(np.linspace(NOSE, TAIL, 999)).max()), 3), mb=round(os.path.getsize(out) / 1e6, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    print(a.out, build(a.out))
