"""2D incompressible potential flow: linear-strength vortex panel method with the Kutta condition.

Physics: inviscid, irrotational, incompressible flow around a closed airfoil, V_inf = 1.
Unknowns are the vortex strengths gamma at the N+1 panel nodes (linear along each panel); N equations
of zero normal velocity at the panel midpoints plus the Kutta condition gamma_0 + gamma_N = 0 at a
sharp trailing edge. Influence coefficients are exact (closed-form integrals of the linear sheet in
complex form), not quadrature.

Complex velocity of a vortex sheet on the local real axis 0..L with strength g(xi) (counter-clockwise
positive):  u - i v = -i/(2 pi) * integral g(xi) / (z - xi) dxi.
With g linear between ga and gb:
    J0 = ln(z / (z - L)),  J1 = -L + z J0
    u - i v = -i/(2 pi) [ ga (J0 - J1/L) + gb J1/L ]

Validity: attached flow, low Mach. No viscosity, so no drag and no stall: lift slope is a few
percent above experiment for thick sections. Verified against the exact Karman-Trefftz solution
(V-PAN-1..3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class PanelResult:
    alpha_deg: float
    cl: float              # from surface pressure
    cl_kj: float           # from circulation (Kutta-Joukowski); should match cl
    cm_c4: float           # about the quarter chord, nose-up positive
    cd_p: float            # pressure drag: ~0 in 2D potential flow (a discretisation check)
    x: np.ndarray          # control points
    y: np.ndarray
    cp: np.ndarray         # at the control points
    vt: np.ndarray         # surface tangential speed
    gamma: np.ndarray      # node strengths
    s: np.ndarray          # arc length of the control points from the TE (lower side first)


class PanelSolver:
    def __init__(self, xy):
        xy = np.asarray(xy, float)
        if np.linalg.norm(xy[0] - xy[-1]) > 1e-9:
            raise ValueError("airfoil must be closed (sharp trailing edge, first point == last point)")
        self.xy = xy
        z = xy[:, 0] + 1j * xy[:, 1]
        self.z1, self.z2 = z[:-1], z[1:]
        d = self.z2 - self.z1
        self.L = np.abs(d)
        self.e = d / self.L                                   # unit tangent (direction of travel)
        self.n = 1j * self.e                                  # outward normal for clockwise ordering
        self.zc = 0.5 * (self.z1 + self.z2)
        self.N = len(self.L)
        self._factor()

    def _influence(self, zp):
        """Velocity (complex u + i v) at points zp per unit ga and gb of every panel: two (P, N) arrays."""
        zl = (zp[:, None] - self.z1[None, :]) * np.conj(self.e)[None, :]
        zl = zl + 1e-12j * self.L[None, :]                    # evaluate on the fluid side of the sheet
        L = self.L[None, :]
        J0 = np.log(zl / (zl - L))
        J1 = -L + zl * J0
        wa = -1j / (2 * math.pi) * (J0 - J1 / L)              # conj velocity, local frame
        wb = -1j / (2 * math.pi) * (J1 / L)
        rot = self.e[None, :]
        return np.conj(wa) * rot, np.conj(wb) * rot           # u + i v, global frame

    def _factor(self):
        N = self.N
        va, vb = self._influence(self.zc)
        A = np.zeros((N + 1, N + 1))
        nrm = self.n[:, None]
        an = (va * np.conj(nrm)).real                          # normal component: Re(v * conj(n))
        bn = (vb * np.conj(nrm)).real
        A[:N, :N] += an
        A[:N, 1:] += bn
        A[N, 0] = A[N, N] = 1.0                                # Kutta
        self.A = A
        self.va, self.vb = va, vb
        self.lu = np.linalg.inv(A) if N < 2000 else None

    def solve(self, alpha_deg) -> PanelResult:
        N = self.N
        a = math.radians(alpha_deg)
        vinf = complex(math.cos(a), math.sin(a))
        rhs = np.zeros(N + 1)
        rhs[:N] = -(vinf * np.conj(self.n)).real
        g = self.lu @ rhs if self.lu is not None else np.linalg.solve(self.A, rhs)
        vel = vinf + self.va @ g[:N] + self.vb @ g[1:]
        vt = (vel * np.conj(self.e)).real
        cp = 1.0 - vt ** 2
        # forces from pressure: F = - sum cp * n * L (per unit q, chord 1)
        f = -np.sum(cp * self.n * self.L)
        cl = (f * np.conj(1j * vinf)).real
        cd = (f * np.conj(vinf)).real
        r = self.zc - 0.25
        cm = -np.sum(cp * self.L * (r.real * self.n.imag - r.imag * self.n.real))
        gam = -np.sum(0.5 * (g[:-1] + g[1:]) * self.L)        # clockwise circulation -> positive lift
        s = np.concatenate([[0], np.cumsum(self.L)])
        return PanelResult(alpha_deg, float(cl), float(2 * gam), float(cm), float(cd), self.zc.real.copy(),
                           self.zc.imag.copy(), cp, vt, g, 0.5 * (s[:-1] + s[1:]))
