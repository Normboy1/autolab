"""Quasi-steady-state lap-time simulation (the standard forward/backward-pass method).

1. Corner limit: at every station the highest steady speed the curvature allows.
2. Forward pass: from each point accelerate as hard as the engine, traction and friction ellipse allow.
3. Backward pass: going backwards, the speed from which the car can still brake down to what follows.
4. The speed profile is the minimum of the three; lap time = sum ds / v.

The lap is run twice around so the start speed matches the end speed (a flying lap).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .vehicle import Car


@dataclass
class LapResult:
    s: np.ndarray          # station [m]
    v: np.ndarray          # speed [m/s]
    ax: np.ndarray         # longitudinal acceleration [m/s^2]
    ay: np.ndarray         # lateral acceleration [m/s^2]
    t: np.ndarray          # elapsed time at each station [s]
    lap_time: float
    limit: np.ndarray      # 0 corner, 1 accelerating, 2 braking

    @property
    def v_kph(self):
        return self.v * 3.6


def simulate(car: Car, s, kappa) -> LapResult:
    s = np.asarray(s, float)
    kappa = np.asarray(kappa, float)
    n = len(s)
    ds = np.diff(np.append(s, s[-1] + (s[1] - s[0])))
    v_c = car.corner_speed(kappa)

    # forward pass (two laps so the flying-lap start speed is consistent)
    vf = np.empty(n)
    v = float(v_c.min())
    for _ in range(2):
        for i in range(n):
            v = min(v, v_c[i])
            vf[i] = v
            a = car.accel_limit(v, v * v * kappa[i])
            v = np.sqrt(max(v * v + 2.0 * a * ds[i], 0.0))
    # backward pass
    vb = np.empty(n)
    v = float(v_c.min())
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            v = min(v, v_c[i])
            vb[i] = v
            j = i - 1
            d = car.decel_limit(v, v * v * kappa[j])
            v = np.sqrt(v * v + 2.0 * d * ds[j])
    vv = np.minimum(vf, vb)
    limit = np.where(vv >= v_c - 1e-9, 0, np.where(vf <= vb, 1, 2))
    v_next = np.roll(vv, -1)
    ax = (v_next ** 2 - vv ** 2) / (2 * ds)
    ay = vv ** 2 * kappa
    dt = 2 * ds / (vv + v_next)
    t = np.concatenate([[0], np.cumsum(dt)[:-1]])
    return LapResult(s, vv, ax, ay, t, float(np.sum(dt)), limit)
