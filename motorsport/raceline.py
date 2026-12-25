"""Minimum-curvature racing line (the classic first approximation of the fastest line).

The line is the centre line shifted along its normal: p_i = c_i + a_i n_i, with each offset a_i kept inside
the track minus half the car width and a safety margin; the cost is the curvature-squared integral of the
line (see min_curvature).

Ref.: Heilmeier et al., "Minimum curvature trajectory planning and control for an autonomous race car",
Vehicle System Dynamics 58(10), 2020 (TUM - the same group as the track database).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .track import Track


@dataclass
class RaceLine:
    track: Track
    s_ref: np.ndarray        # centre-line station of each point [m]
    offset: np.ndarray       # lateral offset from the centre line, + left [m]
    line: Track              # the racing line as its own arc-length spline (widths = room left/right)

    @property
    def length(self):
        return self.line.length


def _circulant(n, coeffs, offsets):
    """Sparse cyclic difference operator: row i = sum c_k e_{(i + o_k) mod n}."""
    rows, cols, vals = [], [], []
    for c, o in zip(coeffs, offsets):
        rows.append(np.arange(n))
        cols.append((np.arange(n) + o) % n)
        vals.append(np.full(n, float(c)))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def _bounds(track, s, car_width, margin):
    wr, wl = track.widths(s)
    lo = -(wr - car_width / 2 - margin)
    hi = wl - car_width / 2 - margin
    bad = lo > hi                                          # narrower than the car: stay on the centre line
    lo[bad] = hi[bad] = 0.0
    return lo, hi, wr, wl


def _residuals(c, nrm, a, L, dsbar):
    """Residuals rho (curvature-squared integral + curvature-rate term) and their sparse Jacobian in a.

    p_i = c_i + a_i n_i; edges e_i = p_{i+1} - p_i; turning angle dpsi_i = theta(e_i) - theta(e_{i-1});
    ds_i = (|e_{i-1}| + |e_i|) / 2.  Integral of kappa^2 ds  ~  sum dpsi_i^2 / ds_i  ->  rho1_i = dpsi_i / sqrt(ds_i).
    Curvature rate: rho2_i = L (dpsi_{i+1} - dpsi_i) / dsbar^1.5."""
    n = len(a)
    p = c + a[:, None] * nrm
    e = np.roll(p, -1, axis=0) - p                         # e_i = p_{i+1} - p_i
    ln = np.hypot(e[:, 0], e[:, 1])
    th = np.arctan2(e[:, 1], e[:, 0])
    dpsi = np.angle(np.exp(1j * (th - np.roll(th, 1))))    # wrapped theta_i - theta_{i-1}
    ds = 0.5 * (np.roll(ln, 1) + ln)
    g = np.column_stack([-e[:, 1], e[:, 0]]) / (ln * ln)[:, None]   # d theta / d e
    u = e / ln[:, None]
    gm, um = np.roll(g, 1, axis=0), np.roll(u, 1, axis=0)  # for e_{i-1}
    nn = nrm
    nm, npl = np.roll(nn, 1, axis=0), np.roll(nn, -1, axis=0)
    dot = lambda x, y: np.sum(x * y, 1)                     # noqa: E731
    # d dpsi_i / d a_{i-1}, a_i, a_{i+1}
    P_m = dot(gm, nm)
    P_0 = -dot(g, nn) - dot(gm, nn)
    P_p = dot(g, npl)
    # d ds_i / d a_{i-1}, a_i, a_{i+1}
    S_m = -0.5 * dot(um, nm)
    S_0 = 0.5 * (dot(um, nn) - dot(u, nn))
    S_p = 0.5 * dot(u, npl)
    r1 = dpsi / np.sqrt(ds)
    k1, k2 = 1 / np.sqrt(ds), -0.5 * dpsi * ds ** -1.5
    rows = np.tile(np.arange(n), 3)
    cols = np.concatenate([(np.arange(n) - 1) % n, np.arange(n), (np.arange(n) + 1) % n])
    J1 = sp.csr_matrix((np.concatenate([k1 * P_m + k2 * S_m, k1 * P_0 + k2 * S_0, k1 * P_p + k2 * S_p]), (rows, cols)), shape=(n, n))
    Jpsi = sp.csr_matrix((np.concatenate([P_m, P_0, P_p]), (rows, cols)), shape=(n, n))
    w = L / dsbar ** 1.5
    shift = _circulant(n, (1,), (1,))
    r2 = w * (np.roll(dpsi, -1) - dpsi)
    J2 = w * (shift @ Jpsi - Jpsi)
    return np.concatenate([r1, r2]), sp.vstack([J1, J2]).tocsr()


def min_curvature(track: Track, ds=3.0, car_width=2.0, margin=0.5, iterations=2, smooth_length=6.0,
                  max_gn=40) -> RaceLine:
    """Minimise  integral kappa^2 ds + L^2 integral (dkappa/ds)^2 ds  over lateral offsets inside the track.

    Gauss-Newton: each step linearises the residuals and solves a box-constrained QP (interior point, banded).
    The cost is the true curvature integral, built from turning angles and segment lengths; a plain
    second-difference cost would favour short, tight lines, since moving points sideways keeps their angular
    spacing. smooth_length L [m] stands for the finite steering rate of a real car and keeps the line from
    copying the ~0.1 m jitter of the satellite-derived track edges into curvature spikes at the apexes."""
    s = track.resample(ds)
    n = len(s)
    a = np.zeros(n)
    for _ in range(iterations):
        c, nrm = track.position(s), track.normal(s)
        lo, hi, wr, wl = _bounds(track, s, car_width, margin)
        a = np.clip(a, lo, hi)
        dsbar = track.length / n
        r, J = _residuals(c, nrm, a, smooth_length, dsbar)
        cost = float(r @ r)
        mu = 1e-4 * float(np.mean((J.T @ J).diagonal()))
        for _ in range(max_gn):
            H = (J.T @ J + mu * sp.identity(n)).tocsc()
            d = _box_qp(H, J.T @ r, lo - a, hi - a)
            r_new, J_new = _residuals(c, nrm, a + d, smooth_length, dsbar)
            c_new = float(r_new @ r_new)
            if c_new < cost:
                a, r, J = a + d, r_new, J_new
                done = cost - c_new < 1e-9 * cost
                cost = c_new
                mu = max(mu / 3, 1e-12)
                if done:
                    break
            else:
                mu *= 10
        # re-space: stations on the centre line whose line points are ~ds apart
        p = c + a[:, None] * nrm
        seg = np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T)
        sl = np.concatenate([[0], np.cumsum(seg)])
        target = np.linspace(0, sl[-1], n, endpoint=False)
        a = np.interp(target, sl, np.append(a, a[0]))
        s = np.interp(target, sl, np.append(s, track.length))
    c, nrm = track.position(s), track.normal(s)
    lo, hi, wr, wl = _bounds(track, s, car_width, margin)
    a = np.clip(a, lo, hi)
    p = c + a[:, None] * nrm
    line = Track.from_points(track.name + " racing line", p, wr + a, wl - a)
    return RaceLine(track, s, a, line)


def _box_qp(H, f, lo, hi, x0=None, tol=1e-10, max_iter=80):
    """min 1/2 x'Hx + f'x  s.t. lo <= x <= hi, by a primal-dual interior-point method. Each Newton step is
    one sparse solve with H + diag (banded here, so O(n)); ~20-40 steps reach the optimum."""
    n = len(f)
    lo = lo.copy()
    hi = hi.copy()
    tight = hi - lo < 1e-6                                 # fixed points: give them a hair of room
    lo[tight] -= 5e-7
    hi[tight] += 5e-7
    x = 0.5 * (lo + hi) if x0 is None else np.clip(x0, lo + 1e-3 * (hi - lo), hi - 1e-3 * (hi - lo))
    z1 = np.ones(n)
    z2 = np.ones(n)
    I = sp.identity(n, format="csc")
    for _ in range(max_iter):
        s1, s2 = x - lo, hi - x
        rd = H @ x + f - z1 + z2
        gap = float(z1 @ s1 + z2 @ s2)
        if np.linalg.norm(rd) < tol * (1 + np.linalg.norm(f)) and gap < tol * n:
            break
        mu = 0.1 * gap / (2 * n)
        M = (H + sp.diags(z1 / s1 + z2 / s2)).tocsc()
        rhs = -rd + (mu / s1 - z1) - (mu / s2 - z2)
        dx = splu(M).solve(rhs)
        dz1 = (mu - z1 * s1 - z1 * dx) / s1
        dz2 = (mu - z2 * s2 + z2 * dx) / s2
        # fraction-to-boundary step
        alpha = 1.0
        for v, dv in ((s1, dx), (s2, -dx), (z1, dz1), (z2, dz2)):
            neg = dv < 0
            if np.any(neg):
                alpha = min(alpha, 0.99 * float(np.min(-v[neg] / dv[neg])))
        x += alpha * dx
        z1 += alpha * dz1
        z2 += alpha * dz2
    del I
    return np.clip(x, lo, hi)
