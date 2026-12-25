"""A car that can slide: single-track (bicycle) model with saturating tyres, load transfer and actuator lag.

Same forces and parameters as the lap-time model (vehicle.py), but nothing here follows a line by itself: steer too much
and the front washes out, use too much power and the rear steps out. State: position, heading, forward and
sideways speed, yaw rate, steering angle, and the drive or brake force being delivered.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .vehicle import G, Car

WHEELBASE, CG_HEIGHT, YAW_INERTIA = 3.6, 0.30, 1100.0       # [m], [m], [kg m^2]: typical values, not a team's
LENGTH, WIDTH = 5.5, 2.0
C, PEAK_SLIP = 1.5, 0.10                                    # tyre curve shape; slip angle of most grip [rad]
B = math.tan(math.pi / (2 * C)) / PEAK_SLIP
MAX_STEER, STEER_RATE, STEER_LAG, PEDAL_LAG = 0.35, 1.2, 0.04, 0.05   # rad, rad/s, s, s

# fitted to one real lap (Spain 2022 qualifying) by motorsport.validation
CAR_2022 = dict(power=526937.0, cda=1.08196, cla=7.0019, mu0=2.11675, load_sens=0.4)


def axle_loads(c, v, ax):
    """Vertical load on the front and rear axle, and the friction coefficient. Braking (ax < 0) loads the front."""
    w, down = c.mass * G, 0.5 * c.rho * c.cla * v * v
    shift = c.mass * ax * CG_HEIGHT / WHEELBASE
    front = max(w * (1 - c.weight_rear) + down * (1 - c.aero_balance_rear) - shift, 100.0)
    rear = max(w * c.weight_rear + down * c.aero_balance_rear + shift, 100.0)
    return front, rear, c.mu0 * ((w + down) / w) ** -c.load_sens


class AxleCar(Car):
    """The lap-time model with each axle's grip counted separately. Turning needs a fixed share of side force from each
    axle, so the weaker one sets the limit: usually the front, but the rear under braking, when weight moves forward."""

    def spare(self, v, ay, ax):
        """Grip left for driving or braking on each axle, or None if one is already sliding."""
        front, rear, mu = axle_loads(self, v, ax)
        side = self.mass * abs(ay)
        f, r = (mu * front) ** 2 - (side * (1 - self.weight_rear)) ** 2, (mu * rear) ** 2 - (side * self.weight_rear) ** 2
        return None if f < 0 or r < 0 else (math.sqrt(f), math.sqrt(r))

    def resist(self, v):
        return self.drag(v) + self.crr * self.fz(v)

    def corner_speed(self, kappa):
        out = []
        for k in np.abs(np.asarray(kappa, float)):
            lo, hi = 0.0, self.v_max
            for _ in range(26):
                v = 0.5 * (lo + hi)
                g, need = self.spare(v, v * v * k, 0.0), self.resist(v)
                if g and g[1] >= need and self.power / max(v, 1.0) >= need:
                    lo = v
                else:
                    hi = v
            out.append(lo)
        return np.array(out)

    def accel_limit(self, v, ay):
        a = 0.0
        for _ in range(4):
            g = self.spare(v, ay, a)
            a = (min(g[1] if g else 0.0, self.power / max(v, 1.0)) - self.resist(v)) / self.mass
        return a

    def decel_limit(self, v, ay):
        lo, hi = 0.0, 80.0                                  # the hardest braking that leaves both axles gripping
        for _ in range(14):
            d = 0.5 * (lo + hi)
            g = self.spare(v, ay, -d)
            if g and (g[0] + g[1] + self.resist(v)) / self.mass >= d:
                lo = d
            else:
                hi = d
        return lo


@dataclass
class State:
    x: float = 0.0
    y: float = 0.0
    psi: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    r: float = 0.0
    steer: float = 0.0
    fx: float = 0.0
    ax: float = 0.0
    ay: float = 0.0


@dataclass
class RaceCar:
    car: Car
    st: State = field(default_factory=State)
    surface: float = 1.0                                    # grip of the road: 1 dry, about 0.65 wet. Drivers are not told
    tow: float = 0.0                                        # share of drag removed by the car in front

    def __post_init__(self):
        c = self.car
        self.a, self.b = WHEELBASE * c.weight_rear, WHEELBASE * (1 - c.weight_rear)   # centre of mass to axles

    def loads(self, v, ax):
        return axle_loads(self.car, v, ax)

    def step(self, steer_cmd, fx_cmd, dt, front=0.5):
        """front: share of braking done by the front wheels."""
        s, c = self.st, self.car
        want = max(-MAX_STEER, min(MAX_STEER, steer_cmd))
        rate = max(-STEER_RATE, min(STEER_RATE, (want - s.steer) / STEER_LAG))
        s.steer += rate * dt
        s.fx += (min(fx_cmd, c.power / max(s.vx, 1.0)) - s.fx) * min(1.0, dt / PEDAL_LAG)
        fzf, fzr, mu = self.loads(s.vx, s.ax)
        mu *= self.surface
        share = 1.0 if s.fx > 0 else 1 - front              # drive goes to the rear wheels, braking to all four
        fxr = max(-mu * fzr, min(mu * fzr, s.fx * share))
        fxf = max(-mu * fzf, min(0.0, s.fx * (1 - share)))
        v = max(s.vx, 4.0)
        af = s.steer - math.atan2(s.vy + self.a * s.r, v)
        ar = -math.atan2(s.vy - self.b * s.r, v)
        fyf = mu * fzf * math.sqrt(max(0.0, 1 - (fxf / (mu * fzf)) ** 2)) * math.sin(C * math.atan(B * af))
        fyr = mu * fzr * math.sqrt(max(0.0, 1 - (fxr / (mu * fzr)) ** 2)) * math.sin(C * math.atan(B * ar))
        cs, sn = math.cos(s.steer), math.sin(s.steer)
        drag = 0.5 * c.rho * c.cda * (1 - self.tow) * s.vx * s.vx + (c.crr * (fzf + fzr) if s.vx > 0.1 else 0.0)
        ax = (fxr + fxf * cs - fyf * sn - drag) / c.mass
        ay = (fyr + fyf * cs + fxf * sn) / c.mass
        dvx, dvy = ax + s.vy * s.r, ay - s.vx * s.r
        s.vx = max(0.0, s.vx + dvx * dt)
        if s.vx < 6.0:                                      # nearly stopped: roll without slipping
            s.r = s.vx * math.tan(s.steer) / WHEELBASE
            s.vy = s.r * self.b
        else:
            s.vy += dvy * dt
            s.r += (self.a * (fyf * cs + fxf * sn) - self.b * fyr) / YAW_INERTIA * dt
        s.ax += (ax - s.ax) * min(1.0, dt / 0.03)           # load transfer takes a moment
        s.ay = ay
        s.psi += s.r * dt
        cp, sp = math.cos(s.psi), math.sin(s.psi)
        s.x += (s.vx * cp - s.vy * sp) * dt
        s.y += (s.vx * sp + s.vy * cp) * dt
