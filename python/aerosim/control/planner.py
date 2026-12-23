"""A racing line through the gates, with a speed profile: the reference the racing controllers track.

Waypoints: the start, then for every gate in race order a point `approach` m before it, its
centre and a point `exit` m after it, all on the gate's axis, so the line crosses each gate
square to its opening. A cubic spline (by arc length) joins them; it is resampled every `ds`
metres. Speed: v <= v_max, lateral acceleration v^2 * kappa <= a_lat, then forward / backward
passes limit acceleration and braking, starting and (optionally) ending at rest.

    path = RacingLine(gates, start, laps=1, v_max=12, a_lat=12, a_acc=8, a_brake=10)
    s = path.project(p, s_prev)             # progress along the line nearest to p
    ref = path.ref(s)                       # dict p, t (tangent), v, a (path acceleration), kappa
"""
import math

import numpy as np


class RacingLine:
    def __init__(self, gates, start, laps=1, v_max=12.0, a_lat=12.0, a_acc=8.0, a_brake=10.0, approach=2.0,
                 exit=2.0, ds=0.05, v_end=None):
        self.params = dict(v_max=v_max, a_lat=a_lat, a_acc=a_acc, a_brake=a_brake, approach=approach, exit=exit)
        pts = [np.asarray(start, float)]
        first = np.asarray(gates[0].center, float)
        if pts[0][2] - first[2] > 0.3:                          # on the ground: climb to the first gate's height
            up = pts[0].copy()
            up[2] = first[2]
            pts.append(up + 0.25 * (first - up) * np.array([1.0, 1.0, 0.0]))
        self.gate_s = []
        seq = []
        for lap in range(laps):
            seq += list(range(len(gates)))
        if laps > 1:
            seq.append(0)
        for k in seq:
            g = gates[k]
            c, n = np.asarray(g.center, float), np.asarray(g.normal, float)
            pts += [c - n * approach, c, c + n * exit]
        P = np.array(pts)
        keep = [0]                                              # drop near-duplicates
        for i in range(1, len(P)):
            if np.linalg.norm(P[i] - P[keep[-1]]) > 0.2:
                keep.append(i)
        P = P[keep]
        from scipy.interpolate import CubicSpline
        chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        cs = CubicSpline(chord, P, bc_type="natural")
        u = np.arange(0.0, chord[-1], ds / 2)
        X = cs(u)
        seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
        s_u = np.r_[0.0, np.cumsum(seg)]
        self.length = float(s_u[-1])
        self.s = np.arange(0.0, self.length, ds)
        self.p = np.column_stack([np.interp(self.s, s_u, X[:, i]) for i in range(3)])
        d1 = np.gradient(self.p, self.s, axis=0)
        self.t = d1 / np.linalg.norm(d1, axis=1, keepdims=True)
        dt_ = np.gradient(self.t, self.s, axis=0)
        self.kappa = np.linalg.norm(dt_, axis=1)
        self.normal = dt_ / np.maximum(self.kappa[:, None], 1e-9)
        # where the line crosses each gate's plane
        for k in seq:
            c = np.asarray(gates[k].center, float)
            self.gate_s.append(float(self.s[np.argmin(np.linalg.norm(self.p - c, axis=1))]))
        self.v = self._speed(v_max, a_lat, a_acc, a_brake, v_end)

    def _speed(self, v_max, a_lat, a_acc, a_brake, v_end):
        k = np.convolve(self.kappa, np.ones(9) / 9, mode="same")       # smooth curvature noise
        v = np.minimum(v_max, np.sqrt(a_lat / np.maximum(k, 1e-6)))
        v[0] = 0.0
        ds = np.diff(self.s)
        for i in range(1, len(v)):                                     # acceleration limit
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a_acc * ds[i - 1]))
        if v_end is not None:
            v[-1] = min(v[-1], v_end)
        for i in range(len(v) - 2, -1, -1):                            # braking limit
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_brake * ds[i]))
        return np.maximum(v, 0.5)

    def project(self, p, s_prev=None, window=6.0):
        """Arc length of the nearest point, searched within `window` m ahead/behind s_prev."""
        if s_prev is None:
            i0, i1 = 0, len(self.s)
        else:
            i0 = max(0, int((s_prev - window * 0.3) / (self.s[1] - self.s[0])))
            i1 = min(len(self.s), int((s_prev + window) / (self.s[1] - self.s[0])) + 1)
        d = np.linalg.norm(self.p[i0:i1] - p, axis=1)
        return float(self.s[i0 + int(np.argmin(d))])

    def _i(self, s):
        return int(np.clip(round(s / (self.s[1] - self.s[0])), 0, len(self.s) - 1))

    def ref(self, s):
        i = self._i(s)
        v = float(self.v[i])
        j = min(i + 1, len(self.s) - 1)
        dvds = (self.v[j] - self.v[i]) / max(self.s[j] - self.s[i], 1e-6) if j > i else 0.0
        a = v * v * self.kappa[i] * self.normal[i] + v * dvds * self.t[i]
        return {"p": self.p[i], "t": self.t[i], "v": v * self.t[i], "speed": v, "a": a, "kappa": float(self.kappa[i])}

    def lap_time_estimate(self):
        return float(np.sum(np.diff(self.s) / np.maximum(0.5 * (self.v[1:] + self.v[:-1]), 0.1)))
