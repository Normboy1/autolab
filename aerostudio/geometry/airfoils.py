"""Airfoil geometry: NACA 4-digit (classic and the NASA TMR sharp-TE 0012), Karman-Trefftz with its exact
potential-flow solution, and coordinate files.

Coordinates are returned as an (N, 2) array ordered from the trailing edge, along the lower surface to
the leading edge and back along the upper surface to the trailing edge (the panel-method convention),
chord 1 from x = 0 to x = 1 unless stated.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def cosine_spacing(n):
    """n+1 points on [0, 1], clustered at both ends."""
    return 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n + 1)))


def naca4(code="0012", n=200, sharp=True, tmr=False):
    """NACA 4-digit section with n panels.

    sharp=True closes the trailing edge with the modified last coefficient (-0.1036).
    tmr=True uses the NASA Turbulence Modeling Resource definition of the 0012: the exact formula
    extended to x = 1.008930411365 and scaled back to unit chord (max t/c 11.894 %).
    """
    m, p, t = int(code[0]) / 100, int(code[1]) / 10, int(code[2:]) / 100
    half = n // 2
    x = cosine_spacing(half)
    if tmr:
        if code != "0012":
            raise ValueError("the TMR definition is for the 0012 only")
        yt = 0.594689181 * (0.298222773 * np.sqrt(x) - 0.127125232 * x - 0.357907906 * x ** 2
                            + 0.291984971 * x ** 3 - 0.105174606 * x ** 4)
        yt[-1] = 0.0
    else:
        a4 = -0.1036 if sharp else -0.1015
        yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 + a4 * x ** 4)
    if m == 0:
        yc = np.zeros_like(x)
        th = np.zeros_like(x)
    else:
        yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x ** 2))
        dyc = np.where(x < p, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
        th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    lower = np.column_stack([xl, yl])[::-1]          # TE -> LE
    upper = np.column_stack([xu, yu])[1:]            # LE -> TE (skip duplicate LE)
    return np.vstack([lower, upper])


def load_dat(path):
    """Selig or Lednicer .dat file -> TE-lower-LE-upper-TE ordering."""
    rows = []
    for line in Path(path).read_text().splitlines():
        parts = line.replace(",", " ").split()
        try:
            rows.append([float(parts[0]), float(parts[1])])
        except (ValueError, IndexError):
            continue
    xy = np.array(rows)
    if xy[0, 0] > 0.5:                               # Selig: TE upper -> LE -> TE lower
        return xy[::-1]
    raise ValueError("Lednicer format: split surfaces first")


class KarmanTrefftz:
    """Karman-Trefftz airfoil and its exact incompressible potential-flow solution (verification case).

    Circle of radius R about centre mu passing through the singular point zeta = b = 1; mapped with
    z = n b [(zeta+b)^n + (zeta-b)^n] / [(zeta+b)^n - (zeta-b)^n], n = 2 - tau/pi (tau = TE angle).
    The Kutta condition fixes the circulation; lift follows from Kutta-Joukowski.
    """

    def __init__(self, mu=(-0.08, 0.06), te_angle_deg=10.0):
        self.mu = complex(*mu)
        self.b = 1.0
        self.R = abs(self.b - self.mu)
        self.n = 2.0 - math.radians(te_angle_deg) / math.pi
        self.beta = -math.atan2((self.b - self.mu).imag, (self.b - self.mu).real)
        th = np.linspace(0, 2 * math.pi, 4001)[:-1]
        z = self.map(self.mu + self.R * np.exp(1j * th))
        self.x_te = float(z.real.max())
        self.x_le = float(z.real.min())
        self.chord = self.x_te - self.x_le

    def map(self, zeta):
        n, b = self.n, self.b
        a, c = (zeta + b) ** n, (zeta - b) ** n
        return n * b * (a + c) / (a - c)

    def dmap(self, zeta):
        n, b = self.n, self.b
        a, c = (zeta + b) ** n, (zeta - b) ** n
        return 4 * n * n * b * b * (zeta - b) ** (n - 1) * (zeta + b) ** (n - 1) / (a - c) ** 2

    def surface(self, n_panels=200):
        """Points TE -> lower -> LE -> upper -> TE, normalised to chord 1 with the LE at x = 0.

        Circle angle is spaced so points cluster at both ends like cosine spacing.
        """
        th0 = -self.beta                                      # angle of the TE point on the circle
        # Spacing is chosen by arc length on the airfoil (cosine-clustered at the TE and LE): equal steps
        # in circle angle would crowd panels to ~1e-8 c at the TE, where the map folds the circle.
        thf = th0 - 2 * math.pi * np.linspace(0.0, 1.0, 40001)   # clockwise: TE -> lower -> LE -> upper
        zf = self.map(self.mu + self.R * np.exp(1j * thf))
        zf[0] = zf[-1] = self.x_te + 0j
        sf = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(zf)))])
        i_le = int(np.argmin(zf.real))
        half = n_panels // 2
        s_lo = sf[i_le] * cosine_spacing(half)
        s_up = sf[i_le] + (sf[-1] - sf[i_le]) * cosine_spacing(n_panels - half)[1:]
        th = np.interp(np.concatenate([s_lo, s_up]), sf, thf)
        z = self.map(self.mu + self.R * np.exp(1j * th))
        z[0] = z[-1] = self.x_te + 0j
        xy = np.column_stack([(z.real - self.x_le) / self.chord, z.imag / self.chord])
        return xy, th

    def cl(self, alpha_deg):
        a = math.radians(alpha_deg)
        return 8 * math.pi * self.R * math.sin(a + self.beta) / self.chord

    def cp_at(self, theta, alpha_deg):
        """Exact Cp at circle angles theta (surface points), freestream V = 1."""
        a = math.radians(alpha_deg)
        zeta = self.mu + self.R * np.exp(1j * np.asarray(theta))
        gam = 4 * math.pi * self.R * math.sin(a + self.beta)
        w = np.exp(-1j * a) - self.R ** 2 * np.exp(1j * a) / (zeta - self.mu) ** 2 + 1j * gam / (2 * math.pi * (zeta - self.mu))
        dz = self.dmap(zeta)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.abs(w / dz)
        return 1.0 - v ** 2
