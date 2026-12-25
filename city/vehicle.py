"""Ego vehicle: the CommonRoad single-track model with published BMW 320i parameters.

Parameters: CommonRoad vehicle models, parameter set "vehicle 2" (BMW 320i), Althoff & Wuersching,
"CommonRoad: Vehicle Models", 2020, TU Munich, BSD-3-Clause. Tyre: CommonRoad's Pacejka set
(p_dy1 friction, p_ky1 cornering stiffness), used here as in their single-track (ST) model:
lateral force = mu * C_S * F_z * slip angle, with the load transfer from longitudinal acceleration.

State (CommonRoad order, reference point = centre of mass):
    x, y [m], delta (front steer) [rad], v [m/s], psi (yaw) [rad], psi_dot [rad/s], beta (slip) [rad]
Inputs: steering velocity [rad/s], longitudinal acceleration [m/s^2], both clipped to the car's limits.
`derivatives` is exactly CommonRoad's ST model (kinematic below 0.1 m/s). The dynamic model is stiff
at low speed (slip eigenvalues ~ -C*g/v, about -110 /s at 2 m/s), too stiff for fixed-step real-time
integration near standstill, so the simulator integrates `blended`: the kinematic model below
V_KIN_LO, the dynamic model above V_KIN_HI, a linear blend in between (slip and yaw rate relaxed to
their kinematic values in the kinematic range).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.81
V_KIN_LO, V_KIN_HI = 1.5, 3.0


@dataclass(frozen=True)
class CarParams:
    length: float = 4.508
    width: float = 1.61
    height: float = 1.42
    m: float = 1093.2952334674046
    I_z: float = 1791.5995300122856
    a: float = 1.1561957064            # CoG -> front axle
    b: float = 1.4227170936            # CoG -> rear axle
    h_s: float = 0.61373004            # sprung-mass CoG height (used by the ST model)
    mu: float = 1.0489                 # p_dy1
    C_S: float = 21.92 / 1.0489        # -p_ky1 / p_dy1  [1/rad]
    C_Sr: float | None = None          # rear normalised cornering stiffness (None = C_S, as CommonRoad)
    steer_max: float = 1.066
    steer_rate_max: float = 0.4
    a_max: float = 11.5
    v_switch: float = 7.319
    v_max: float = 50.8
    v_min: float = -13.9
    steer_tau: float = 0.08            # steering actuator time constant (command -> angle)

    @property
    def wheelbase(self):
        return self.a + self.b


BMW_320I = CarParams()


def constrain(p: CarParams, delta, v, steer_rate, accel):
    """CommonRoad's steering and acceleration constraints."""
    if (delta <= -p.steer_max and steer_rate <= 0) or (delta >= p.steer_max and steer_rate >= 0):
        steer_rate = 0.0
    steer_rate = min(max(steer_rate, -p.steer_rate_max), p.steer_rate_max)
    pos = p.a_max * p.v_switch / v if v > p.v_switch else p.a_max
    if (v <= p.v_min and accel <= 0) or (v >= p.v_max and accel >= 0):
        accel = 0.0
    accel = min(max(accel, -p.a_max), pos)
    return steer_rate, accel


def derivatives(p: CarParams, x, u):
    """Right-hand side f(x, u) of the single-track model (CommonRoad ST, kinematic below 0.1 m/s)."""
    px, py, d, v, psi, r, beta = x
    sr, ax = constrain(p, d, v, u[0], u[1])
    lf, lr, h, L = p.a, p.b, p.h_s, p.wheelbase
    if abs(v) < 0.1:
        bk = math.atan(math.tan(d) * lr / L)
        f = [v * math.cos(bk + psi), v * math.sin(bk + psi), sr, ax, v * math.cos(bk) * math.tan(d) / L]
        dbeta = (lr * sr) / (L * math.cos(d) ** 2 * (1 + (math.tan(d) ** 2 * lr / L) ** 2))
        ddpsi = 1 / L * (ax * math.cos(beta) * math.tan(d) - v * math.sin(beta) * dbeta * math.tan(d)
                         + v * math.cos(beta) * sr / math.cos(d) ** 2)
        return np.array(f + [ddpsi, dbeta])
    mu, Cf, m, I = p.mu, p.C_S, p.m, p.I_z
    Cr = p.C_S if p.C_Sr is None else p.C_Sr
    Fzf = G * lr - ax * h                 # front / rear normal load per unit mass * wheelbase
    Fzr = G * lf + ax * h
    ddpsi = (-mu * m / (v * I * L) * (lf**2 * Cf * Fzf + lr**2 * Cr * Fzr) * r
             + mu * m / (I * L) * (lr * Cr * Fzr - lf * Cf * Fzf) * beta
             + mu * m / (I * L) * lf * Cf * Fzf * d)
    dbeta = ((mu / (v**2 * L) * (Cr * Fzr * lr - Cf * Fzf * lf) - 1) * r
             - mu / (v * L) * (Cr * Fzr + Cf * Fzf) * beta
             + mu / (v * L) * Cf * Fzf * d)
    return np.array([v * math.cos(psi + beta), v * math.sin(psi + beta), sr, ax, r, ddpsi, dbeta])


def kinematic(p: CarParams, x, u, tau=0.1):
    """Kinematic single-track model in the 7-state layout; slip and yaw rate relax to kinematic values."""
    px, py, d, v, psi, r, beta = x
    sr, ax = constrain(p, d, v, u[0], u[1])
    L = p.wheelbase
    bk = math.atan(math.tan(d) * p.b / L)
    rk = v * math.cos(bk) * math.tan(d) / L
    return np.array([v * math.cos(psi + beta), v * math.sin(psi + beta), sr, ax, r,
                     (rk - r) / tau, (bk - beta) / tau])


def blended(p: CarParams, x, u):
    v = x[3]
    if v <= V_KIN_LO:
        return kinematic(p, x, u)
    if v >= V_KIN_HI:
        return derivatives(p, x, u)
    w = (v - V_KIN_LO) / (V_KIN_HI - V_KIN_LO)
    return w * derivatives(p, x, u) + (1 - w) * kinematic(p, x, u)


def rk4(p: CarParams, x, u, dt, f=blended):
    k1 = f(p, x, u)
    k2 = f(p, x + dt / 2 * k1, u)
    k3 = f(p, x + dt / 2 * k2, u)
    k4 = f(p, x + dt * k3, u)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


class Vehicle:
    """The ego car: single-track dynamics plus a first-order steering actuator."""

    def __init__(self, x, y, heading, v=0.0, params: CarParams = BMW_320I):
        self.p = params
        self.x = np.array([x, y, 0.0, v, heading, 0.0, 0.0])

    @property
    def pos(self):
        return self.x[:2].copy()

    @property
    def heading(self):
        return float(self.x[4])

    @property
    def speed(self):
        return float(self.x[3])

    @property
    def steer(self):
        return float(self.x[2])

    def rear_axle(self):
        return self.x[:2] - self.p.b * np.array([math.cos(self.x[4]), math.sin(self.x[4])])

    def step(self, steer_cmd, accel_cmd, dt=0.02, substeps=2):
        """Advance dt seconds. steer_cmd is the desired front-wheel angle [rad], accel_cmd [m/s^2]."""
        h = dt / substeps
        for _ in range(substeps):
            rate = (steer_cmd - self.x[2]) / self.p.steer_tau
            # no reversing: a stopped car with a braking command stays stopped
            a = accel_cmd if (self.x[3] > 0.0 or accel_cmd > 0.0) else 0.0
            self.x = rk4(self.p, self.x, (rate, a), h)
            if self.x[3] < 0.0:
                self.x[3] = 0.0
                if abs(self.x[5]) < 0.5:
                    self.x[5] = self.x[6] = 0.0
        return self.x

    def lateral_accel(self):
        v, r, beta = self.x[3], self.x[5], self.x[6]
        return float(v * r)                          # steady-state approximation

    def corners(self):
        """Footprint polygon (4, 2)."""
        c, s = math.cos(self.x[4]), math.sin(self.x[4])
        hl, hw = self.p.length / 2, self.p.width / 2
        loc = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
        return self.x[:2] + loc @ np.array([[c, s], [-s, c]])
