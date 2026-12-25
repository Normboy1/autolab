"""Race tracks from the TUM racetrack database (centre line + track widths of real circuits).

Data: https://github.com/TUMFTM/racetrack-database (LGPL-3.0), pinned to one commit and fetched on demand
into runs/motorsport/tracks/ - never committed here. Centre lines come from GPS data, smoothed; widths were
extracted from satellite images, so accuracy varies by circuit (see their README).

A Track is a closed periodic cubic spline through the centre line, parametrised by arc length s:
position, heading, curvature kappa(s) and the left/right boundaries.
"""
from __future__ import annotations

import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

COMMIT = "e59595d1f3573b30d1ded6a08984935b957688e0"
RAW = f"https://raw.githubusercontent.com/TUMFTM/racetrack-database/{COMMIT}/"
CACHE = Path(__file__).resolve().parents[1] / "runs" / "motorsport" / "tracks"
NAMES = ["Austin", "BrandsHatch", "Budapest", "Catalunya", "Hockenheim", "IMS", "Melbourne", "MexicoCity",
         "Montreal", "Monza", "MoscowRaceway", "Norisring", "Nuerburgring", "Oschersleben", "Sakhir", "SaoPaulo",
         "Sepang", "Shanghai", "Silverstone", "Sochi", "Spa", "Spielberg", "Suzuka", "YasMarina", "Zandvoort"]

# Official lap lengths [km] of the layouts the database represents (it dates from ~2019-2020; layouts
# changed since at Melbourne 2022, Yas Marina 2021, Zandvoort 2020, Catalunya 2021).
OFFICIAL_KM = {"Austin": 5.513, "Budapest": 4.381, "Catalunya": 4.655, "Hockenheim": 4.574, "Melbourne": 5.303,
               "MexicoCity": 4.304, "Montreal": 4.361, "Monza": 5.793, "Nuerburgring": 5.148, "Sakhir": 5.412,
               "SaoPaulo": 4.309, "Sepang": 5.543, "Shanghai": 5.451, "Silverstone": 5.891, "Sochi": 5.848,
               "Spa": 7.004, "Spielberg": 4.318, "Suzuka": 5.807, "YasMarina": 5.554, "Norisring": 2.300}


def fetch(name, kind="tracks"):
    """Path to `<kind>/<name>.csv` (kind: tracks | racelines), downloading it once."""
    if name not in NAMES:
        raise KeyError(f"unknown track {name!r}; choose from {NAMES}")
    p = CACHE / kind / f"{name}.csv"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(RAW + f"{kind}/{name}.csv", headers={"User-Agent": "autolab-motorsport/0.1"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                break
            except urllib.error.HTTPError as e:              # GitHub raw throttles with 429/503
                if e.code not in (429, 502, 503, 504) or attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        p.with_suffix(".part").write_bytes(data)
        p.with_suffix(".part").rename(p)
    return p


@dataclass
class Track:
    name: str
    s: np.ndarray            # arc length at the stations [m]
    xy: np.ndarray           # centre line (n, 2) [m]
    w_right: np.ndarray      # width to the right boundary [m]
    w_left: np.ndarray       # width to the left boundary [m]
    length: float            # lap length [m]
    _sx: CubicSpline
    _sy: CubicSpline
    _wr: CubicSpline
    _wl: CubicSpline

    # ------------------------------------------------------------------------------------- build
    @classmethod
    def from_points(cls, name, xy, w_right, w_left, passes=3):
        """Periodic spline through closed centre-line points; re-parametrised by arc length (a few passes,
        since chord length only approximates the arc length)."""
        xy = np.asarray(xy, float)
        if np.linalg.norm(xy[0] - xy[-1]) < 1e-6:
            xy, w_right, w_left = xy[:-1], w_right[:-1], w_left[:-1]
        P = np.vstack([xy, xy[:1]])
        wr = np.append(w_right, w_right[0])
        wl = np.append(w_left, w_left[0])
        t = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        for _ in range(passes):
            sx, sy = CubicSpline(t, P[:, 0], bc_type="periodic"), CubicSpline(t, P[:, 1], bc_type="periodic")
            # arc length of each segment by 8-point Gauss-Legendre quadrature
            g, w = np.polynomial.legendre.leggauss(8)
            a, b = t[:-1], t[1:]
            tm = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * g
            sp = np.hypot(sx(tm, 1), sy(tm, 1))
            seg = 0.5 * (b - a) * (sp @ w)
            t = np.concatenate([[0], np.cumsum(seg)])
        sx, sy = CubicSpline(t, P[:, 0], bc_type="periodic"), CubicSpline(t, P[:, 1], bc_type="periodic")
        return cls(name, t[:-1], xy, np.asarray(w_right, float), np.asarray(w_left, float), float(t[-1]),
                   sx, sy, CubicSpline(t, wr, bc_type="periodic"), CubicSpline(t, wl, bc_type="periodic"))

    @classmethod
    def load(cls, name):
        a = np.loadtxt(fetch(name), delimiter=",", comments="#")
        return cls.from_points(name, a[:, :2], a[:, 2], a[:, 3])

    # ------------------------------------------------------------------------------------- geometry
    def _wrap(self, s):
        return np.mod(s, self.length)

    def position(self, s):
        s = self._wrap(s)
        return np.stack([self._sx(s), self._sy(s)], -1)

    def heading(self, s):
        s = self._wrap(s)
        return np.arctan2(self._sy(s, 1), self._sx(s, 1))

    def curvature(self, s):
        """Signed curvature [1/m], positive turning left."""
        s = self._wrap(s)
        dx, dy, ddx, ddy = self._sx(s, 1), self._sy(s, 1), self._sx(s, 2), self._sy(s, 2)
        return (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5)

    def normal(self, s):
        """Unit normal pointing left."""
        h = self.heading(s)
        return np.stack([-np.sin(h), np.cos(h)], -1)

    def widths(self, s):
        s = self._wrap(s)
        return self._wr(s), self._wl(s)

    def boundaries(self, s):
        p, n = self.position(s), self.normal(s)
        wr, wl = self.widths(s)
        return p - wr[..., None] * n, p + wl[..., None] * n

    def resample(self, ds=2.0):
        n = int(round(self.length / ds))
        return np.linspace(0.0, self.length, n, endpoint=False)

    def winding(self):
        """Total heading change over a lap / 2 pi: +-1 for a simple closed circuit."""
        s = self.resample(1.0)
        return float(np.sum(self.curvature(s)) * (self.length / len(s)) / (2 * np.pi))

    def to_frenet(self, xy, s_guess=None):
        """Project points onto the centre line: returns (s, n) with n positive to the left."""
        xy = np.atleast_2d(xy)
        S = self.resample(1.0)
        P = self.position(S)
        out_s, out_n = [], []
        for q in xy:
            if s_guess is None:
                s0 = S[np.argmin(np.sum((P - q) ** 2, 1))]
            else:
                s0 = s_guess
            for _ in range(6):                                  # Newton on (p(s) - q) . t(s) = 0
                p = self.position(s0)
                d1 = np.array([self._sx(self._wrap(s0), 1), self._sy(self._wrap(s0), 1)])
                d2 = np.array([self._sx(self._wrap(s0), 2), self._sy(self._wrap(s0), 2)])
                f = (p - q) @ d1
                fp = d1 @ d1 + (p - q) @ d2
                s0 = s0 - f / fp
            s0 = self._wrap(s0)
            out_s.append(s0)
            out_n.append(float((q - self.position(s0)) @ self.normal(s0)))
        return np.array(out_s), np.array(out_n)
