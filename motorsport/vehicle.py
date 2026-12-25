"""Vehicle model for lap-time simulation: point mass with aero, load-sensitive tyres and power/traction limits.

Forces on a car of mass m at speed v, on a path of curvature kappa:
  downforce  L = 1/2 rho ClA v^2 (split front/rear by aero_balance), drag D = 1/2 rho CdA v^2
  tyre normal load Fz = m g + L, grip mu(Fz) = mu0 * (Fz / (m g))^(-load_sens)  (grip per unit load falls
  as load rises - the tyre load sensitivity every race engineer works around)
  lateral limit Fy_max = mu Fz, combined with longitudinal force through a friction ellipse
  drive: rear-wheel traction mu Fz_rear and engine power P / v; braking on all four tyres

This is the quasi-steady-state (QSS) level used for first-order lap-time and set-up studies. It has no
transient yaw dynamics, gears or tyre temperatures: those belong to the dynamic model (vehicle_dynamics.py).
Parameters for a "generic 2022-regulation F1 car" are calibrated against telemetry (see validation) - not
taken from any team.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

G = 9.81
RHO = 1.20


@dataclass
class Car:
    mass: float = 798.0 + 10.0         # minimum mass 2022 incl. driver + qualifying fuel [kg]
    power: float = 700e3               # peak power at the wheels [W] (ICE + MGU-K, after driveline losses)
    cda: float = 1.2                   # drag area [m^2]
    cla: float = 4.0                   # downforce area [m^2]
    mu0: float = 1.8                   # tyre friction coefficient at static load
    load_sens: float = 0.10            # exponent of grip loss with load
    weight_rear: float = 0.55          # static rear weight fraction
    aero_balance_rear: float = 0.58    # share of downforce on the rear axle
    brake_mu_scale: float = 1.0        # braking limited by tyres (the brakes themselves can lock them)
    crr: float = 0.012                 # rolling resistance coefficient
    v_max: float = 100.0               # hard cap [m/s] (gearing)
    rho: float = RHO                   # air density [kg/m^3]; set per circuit from altitude (ISA)

    def as_dict(self):
        return asdict(self)

    # ------------------------------------------------------------------------------------- forces
    def downforce(self, v):
        return 0.5 * self.rho * self.cla * v * v

    def drag(self, v):
        return 0.5 * self.rho * self.cda * v * v

    def fz(self, v):
        return self.mass * G + self.downforce(v)

    def mu(self, fz):
        return self.mu0 * np.power(fz / (self.mass * G), -self.load_sens)

    def fy_max(self, v):
        fz = self.fz(v)
        return self.mu(fz) * fz

    def sustainable(self, v, kappa):
        """Can the car hold speed v on curvature kappa in steady state? Lateral force m v^2 |kappa| and the
        drive force that balances drag + rolling resistance must fit together inside the friction ellipse
        of the driven (rear) tyres, and the engine must supply that drive force."""
        fz = self.fz(v)
        mu = self.mu(fz)
        fy = self.mass * v * v * np.abs(kappa)
        lat = fy / (mu * fz)
        e = np.sqrt(np.clip(1.0 - lat * lat, 0.0, 1.0))
        resist = self.drag(v) + self.crr * fz
        fz_rear = self.weight_rear * self.mass * G + self.aero_balance_rear * self.downforce(v)
        return (lat <= 1.0) & (mu * fz_rear * e >= resist) & (self.power / np.maximum(v, 1.0) >= resist)

    def corner_speed(self, kappa):
        """Highest steady speed on curvature kappa (bisection, vectorised). Capped at v_max and at the
        straight-line top speed."""
        k = np.abs(np.asarray(kappa, float))
        lo = np.zeros_like(k)
        hi = np.full_like(k, self.v_max)
        ok_hi = self.sustainable(hi, k)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            good = self.sustainable(mid, k)
            lo = np.where(good, mid, lo)
            hi = np.where(good, hi, mid)
        return np.where(ok_hi, self.v_max, lo)

    def accel_limit(self, v, ay):
        """Longitudinal acceleration available at speed v with lateral acceleration ay [m/s^2]."""
        fz = self.fz(v)
        mu = self.mu(fz)
        fy = self.mass * np.abs(ay)
        e = np.sqrt(np.clip(1.0 - (fy / (mu * fz)) ** 2, 0.0, 1.0))
        fz_rear = self.weight_rear * self.mass * G + self.aero_balance_rear * self.downforce(v)
        traction = mu * fz_rear * e
        engine = self.power / np.maximum(v, 1.0)
        fx = np.minimum(traction, engine)
        return (fx - self.drag(v) - self.crr * fz) / self.mass

    def decel_limit(self, v, ay):
        """Braking deceleration (positive) available at speed v with lateral acceleration ay."""
        fz = self.fz(v)
        mu = self.mu(fz) * self.brake_mu_scale
        fy = self.mass * np.abs(ay)
        e = np.sqrt(np.clip(1.0 - (fy / (mu * fz)) ** 2, 0.0, 1.0))
        return (mu * fz * e + self.drag(v) + self.crr * fz) / self.mass
