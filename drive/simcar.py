"""A simulated Lexus with the retrofit's slow actuators, its sensors, and a safety driver.

Delays follow the OptimalDrive paper (HardwareX 2026): steering ~150 ms, pedals ~250 ms. Mass, axle positions,
idle creep and rolling resistance come from city.lexus. At 5 mph a kinematic bicycle model is enough.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from city.lexus import LEXUS_ES350, Retrofit

from .autonomy import L, Sensors
from .controller import AUTO, Controller

DT = 0.01
G = 9.81


class Lag:
    """Pure delay followed by a rate limit."""

    def __init__(self, delay, rate, x=0.0):
        self.q, self.rate, self.x = deque([x] * max(1, round(delay / DT))), rate, x

    def step(self, u):
        self.q.append(u)
        d = self.q.popleft() - self.x
        self.x += max(-self.rate * DT, min(self.rate * DT, d))
        return self.x


class SimCar:
    """Physics + safety controller + sensors. Set the fault_* and driver inputs from a scenario."""

    def __init__(self, x, y, heading, seed=0, obstacles=()):
        self.p, self.r = LEXUS_ES350, Retrofit()
        self.t, self.x, self.y, self.h, self.v, self.steer = 0.0, x, y, heading, 0.0, 0.0
        self.ctl, self.out = Controller(), None
        self.a_steer, self.a_thr, self.a_brk = Lag(0.15, 0.8), Lag(0.25, 2.0), Lag(0.25, 2.0)
        self.rng = np.random.default_rng(seed)
        self.obstacles = list(obstacles)            # (x, y, radius) or a function of time returning that or None
        self.estop = self.enable = self.foot = False
        self.torque = 0.0
        self.hands, self.gas = None, 0.0            # the driver's own steering angle and throttle
        self.fault_speed = self.fault_gps = self.fault_lidar = self.fault_steer_jam = False
        self.gps_std = 0.02
        self.pose = deque()
        self.scan = (0.0, 20000, np.zeros((0, 2)))
        self.pose_out = (0.0, x, y, heading)

    def send(self, frame):
        return self.ctl.receive(frame, self._ms())

    def _ms(self):
        return int(round(self.t * 1000))

    def tick(self):
        """Advance 10 ms: controller, actuators, car, sensors."""
        o = self.ctl.step(now_ms=self._ms(), speed=self.v, steer=self.steer, driver_torque=self.torque,
                          speed_ok=not self.fault_speed, steer_ok=1, estop=self.estop, enable=self.enable,
                          driver_brake=self.foot)
        self.out = o
        if not self.fault_steer_jam:
            if o.steer_on:
                self.steer = self.a_steer.step(o.steer)
            else:                                   # motor released: the driver steers, the motor just follows
                if self.hands is not None:
                    self.steer += max(-0.8 * DT, min(0.8 * DT, self.hands - self.steer))
                self.a_steer = Lag(0.15, 0.8, self.steer)
        thr, brk = self.a_thr.step(o.throttle * o.pedals_on), self.a_brk.step(o.brake * o.pedals_on)
        if self.foot:
            thr, brk = 0.0, max(brk, 0.4)
        elif not o.pedals_on:
            thr = max(thr, self.gas)
        m = self.p.m
        push = (thr * self.r.drive_force_max + self.r.creep_force * max(0.0, 1 - self.v / 2.5)) / m
        drag = self.r.crr * G + 8.0 * brk
        if self.v > 0 or push > drag:
            self.v = max(0.0, self.v + (push - drag) * DT)
        self.x += self.v * math.cos(self.h) * DT
        self.y += self.v * math.sin(self.h) * DT
        self.h += self.v * math.tan(self.steer) / L * DT
        self.t += DT
        n = self._ms() // 10
        if n % 5 == 0:                              # 20 Hz GPS/INS, delivered 50 ms late
            if not self.fault_gps:
                s = self.gps_std
                self.pose.append((self.t, self.x + self.rng.normal(0, s), self.y + self.rng.normal(0, s),
                                  self.h + self.rng.normal(0, 0.005)))
            if self.pose and self.t - self.pose[0][0] > 0.045:
                self.pose_out = self.pose.popleft()
        if n % 10 == 0 and not self.fault_lidar:    # 10 Hz lidar
            self.scan = (self.t, 20000, self._lidar())

    def circles(self):
        got = [o(self.t) if callable(o) else o for o in self.obstacles]
        return [g for g in got if g]

    def _lidar(self, reach=20.0):
        """First hits on round obstacles, 0.5 degree rays from the roof, in the rear-axle frame."""
        a = np.arange(-math.pi, math.pi, math.radians(0.5))
        best = np.full(len(a), np.inf)
        lx = 1.3
        for ox, oy, r in self.circles():
            dx, dy = ox - self.x, oy - self.y
            c, s = math.cos(self.h), math.sin(self.h)
            fx, fy = c * dx + s * dy - lx, -s * dx + c * dy
            along = fx * np.cos(a) + fy * np.sin(a)
            miss = r * r - (fx * fx + fy * fy - along ** 2)
            d = np.where((miss > 0) & (along > 0), along - np.sqrt(np.maximum(miss, 0)), np.inf)
            best = np.minimum(best, d)
        ok = best < reach
        d = best[ok] + self.rng.normal(0, 0.02, ok.sum())
        return np.c_[lx + d * np.cos(a[ok]), d * np.sin(a[ok])]

    def sensors(self) -> Sensors:
        pt, x, y, h = self.pose_out
        st, n, pts = self.scan
        return Sensors(self.t, x, y, h, self.v, pt, self.gps_std, st, n, pts)

    def gap(self):
        """True distance between the car's body and the nearest obstacle [m]."""
        from .autonomy import FRONT, HALF_W, REAR
        best = math.inf
        for ox, oy, r in self.circles():
            c, s = math.cos(self.h), math.sin(self.h)
            fx, fy = c * (ox - self.x) + s * (oy - self.y), -s * (ox - self.x) + c * (oy - self.y)
            ex, ey = max(-REAR - fx, 0, fx - FRONT), max(abs(fy) - HALF_W, 0)
            best = min(best, math.hypot(ex, ey) - r)
        return best


def run(car: SimCar, auto, seconds, on_tick=None, start=True):
    """Close the loop: autonomy at 20 Hz, controller at 100 Hz. on_tick(car, auto) may inject faults;
    it may set car.mute to silence the driving computer."""
    car.mute = False
    log = []
    for n in range(int(round(seconds / DT))):
        if start:                                   # the start procedure: foot on brake, press enable, lift
            car.foot, car.enable = car.t < 1.5, 1.0 <= car.t < 1.2
        if on_tick:
            on_tick(car, auto)
        if n % 5 == 0 and not car.mute:
            car.send(auto.step(car.sensors()))
        car.tick()
        log.append((car.t, car.x, car.y, car.h, car.v, car.steer, car.out.mode, car.out.fault, car.out.throttle,
                    car.out.brake, car.gap()))
        if auto.done and car.v == 0 and car.out.mode == AUTO and car.t > 5:
            break
    return np.array(log)
