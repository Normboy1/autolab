"""A 1996-2000 Honda Civic (EK, EX sedan, automatic) converted to drive-by-wire: the simulation twin
of the car we intend to build.

Stock car (sources in docs/civic.md; E = estimate, not a published figure):
  wheelbase 2.616 m (103 in); curb weight 1,140-1,180 kg (2,511-2,600 lb, sources differ);
  D16Y8 1.6 L SOHC VTEC, 127 hp (94.7 kW); 4-speed automatic; front-wheel drive;
  rack-and-pinion steering ~18:1 overall, 33 ft (10.1 m) turning circle kerb to kerb.
  E: test mass 1,300 kg (car + safety driver + sensors/compute); 61/39 front/rear weight;
  E: yaw inertia from m*a*b; length 4.45 m, width 1.70 m, height 1.38 m; CdA 0.62 m^2.
  E: tyres 185/65R14: CommonRoad-style load-normalised cornering stiffness, front 12 /rad and
     rear 21.4 /rad, giving an understeer gradient of ~2 deg/g (typical of a small FWD sedan); mu 1.0.

Retrofit actuators (models of the parts in the build plan, parameters are design targets):
  steering   EPS column from a donor car on the stock rack: command latency, first-order lag,
             hand-wheel rate limit 400 deg/s (0.39 rad/s at the road wheel), half rate when parked;
  throttle   servo on the throttle cable, return spring kept: latency, servo lag, engine torque lag;
  brake      Bosch iBooster in place of the vacuum booster: latency 60 ms, lag 0.1 s
             (Bosch quotes full pressure in ~120 ms), up to 8.5 m/s^2;
  powertrain wheel power 75 kW (E: ~80 % of 127 hp), first-gear tractive limit 4.5 kN (E),
             idle creep 300 N (automatic), aero drag, rolling resistance 0.012.

The microcontroller (DBW firmware model, 100 Hz) sits between the autonomy computer and the actuators:
  - clamps steering angle and rate, acceleration and jerk (except emergency braking), speed (15 m/s);
  - turns the acceleration request into throttle or brake: inverse powertrain feed-forward plus PI on
    measured acceleration (wheel speed / IMU);
  - watchdog: no command for 100 ms -> fault: throttle closed, brake 3 m/s^2 to a stop, steering held;
  - e-stop: throttle closed, brake 6 m/s^2, latched.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from .vehicle import CarParams, Vehicle, rk4

G = 9.81
RHO = 1.20

_L = 2.616
_M = 1300.0
_A = _L * 0.39          # CoG -> front axle (61 % of weight on the front)
_B = _L * 0.61

CIVIC_EK = CarParams(
    length=4.45, width=1.70, height=1.38, m=_M, I_z=_M * _A * _B, a=_A, b=_B, h_s=0.52,
    mu=1.0, C_S=12.0, C_Sr=21.4,
    steer_max=0.56,                 # road wheel; ~10.1 m kerb-to-kerb turning circle
    steer_rate_max=math.radians(400.0) / 18.0,
    a_max=9.0, v_switch=1e9, v_max=50.0, v_min=0.0,
    steer_tau=0.06,
)


@dataclass
class Retrofit:
    cmd_latency: float = 0.05        # autonomy computer -> microcontroller (CAN, scheduling)
    steer_latency: float = 0.03
    throttle_latency: float = 0.03
    throttle_tau: float = 0.12       # servo
    engine_tau: float = 0.25         # torque build-up
    brake_latency: float = 0.06
    brake_tau: float = 0.10
    brake_max: float = 8.5
    wheel_power: float = 75e3
    drive_force_max: float = 4500.0
    creep_force: float = 300.0
    cda: float = 0.62
    crr: float = 0.012
    # firmware limits
    v_cap: float = 15.0
    accel_max: float = 2.5
    decel_max: float = 8.0
    jerk_max: float = 4.0            # m/s^3, comfort (lifted for braking harder than 4 m/s^2)
    watchdog: float = 0.10
    fault_decel: float = 3.0
    estop_decel: float = 6.0
    steer_scale: float = 1.0         # fault injection: actuator degradation
    brake_scale: float = 1.0


class Delay:
    """Pure transport delay on a sampled signal."""

    def __init__(self, delay, dt, init=0.0):
        self.q = deque([init] * max(0, int(round(delay / dt))))

    def __call__(self, x):
        if not self.q:
            return x
        self.q.append(x)
        return self.q.popleft()


class CivicDBW(Vehicle):
    """The converted Civic: same interface as Vehicle (step(steer_cmd, accel_cmd, dt)).
    Pass steer_cmd=None to simulate a silent autonomy computer (tests the watchdog)."""

    FW_DT = 0.01

    def __init__(self, x, y, heading, v=0.0, params: CarParams = CIVIC_EK, retrofit: Retrofit | None = None):
        self.r = retrofit or Retrofit()
        p = replace(params, steer_rate_max=params.steer_rate_max * self.r.steer_scale)
        super().__init__(x, y, heading, v, p)
        dt = self.FW_DT
        r = self.r
        self.bus_steer = Delay(r.cmd_latency, dt)
        self.bus_acc = Delay(r.cmd_latency, dt)
        self.bus_alive = Delay(r.cmd_latency, dt, init=1.0)
        self.d_steer = Delay(r.steer_latency, dt)
        self.d_thr = Delay(r.throttle_latency, dt)
        self.d_brk = Delay(r.brake_latency, dt)
        self.steer_target = 0.0
        self.a_req = 0.0              # jerk-limited request
        self.throttle = 0.0           # servo position 0..1
        self.drive = 0.0              # engine force fraction (lags the servo)
        self.brake = 0.0              # achieved brake decel [m/s^2]
        self.i_term = 0.0
        self.since_cmd = 0.0
        self.fault = None             # None, "watchdog" or "estop"
        self.a_meas = 0.0
        self.log = {}

    # ------------------------------------------------------------------ physics
    def resist(self, v):
        r = self.r
        return 0.5 * RHO * r.cda * v * v / self.p.m + (r.crr * G if v > 0.05 else 0.0)

    def drive_force_max(self, v):
        return min(self.r.drive_force_max, self.r.wheel_power / max(v, 0.5))

    def estop(self):
        self.fault = "estop"

    # ------------------------------------------------------------------ firmware + actuators
    def _firmware(self, steer_cmd, accel_cmd, alive, dt):
        r, v = self.r, self.speed
        self.since_cmd = 0.0 if alive else self.since_cmd + dt
        if self.fault is None and self.since_cmd > r.watchdog:
            self.fault = "watchdog"
        if self.fault is None:
            self.steer_target = float(np.clip(steer_cmd, -self.p.steer_max, self.p.steer_max))
            a = float(np.clip(accel_cmd, -r.decel_max, r.accel_max))
            if v > r.v_cap:
                a = min(a, -0.5)
            jm = 40.0 if a <= -5.0 else 5.0 if a <= -3.0 else r.jerk_max       # emergency, firm, comfort
            if -3.0 < a < self.a_req and -1.0 < self.a_req < 0.3:
                jm = 2.5                                        # changing from throttle to brake: they overlap
            if a > self.a_req:
                jm = 12.0 if self.a_req < -3.0 else r.jerk_max
            self.a_req += float(np.clip(a - self.a_req, -jm * dt, jm * dt))
        else:
            # hold steering, brake to a stop
            d = r.fault_decel if self.fault == "watchdog" else r.estop_decel
            self.a_req = -d
        # longitudinal: feed-forward + PI on measured acceleration
        res = self.resist(v)
        err = self.a_req - self.a_meas
        self.i_term = float(np.clip(self.i_term + 0.8 * err * dt, -1.0, 1.0))
        need = self.a_req + res + 0.3 * err + self.i_term
        creep = r.creep_force / self.p.m
        if self.a_req > -0.05 and self.fault is None:
            thr = (need * self.p.m - r.creep_force) / max(self.drive_force_max(v), 1.0)
            brk = 0.0
        else:
            thr = 0.0
            brk = max(0.0, -need + creep)
        if self.a_req <= -0.05 and v < 0.012:
            brk = max(brk, 2.0)                      # hold the car once it has stopped, not before: no jolt
        return float(np.clip(thr, 0, 1)), float(np.clip(brk, 0, r.brake_max))

    def step(self, steer_cmd, accel_cmd, dt=0.05, substeps=None):
        r, fw = self.r, self.FW_DT
        alive = steer_cmd is not None
        n = max(1, int(round(dt / fw)))
        for _ in range(n):
            s_in = self.bus_steer(steer_cmd if alive else 0.0)
            a_in = self.bus_acc(accel_cmd if alive else 0.0)
            ok = self.bus_alive(1.0 if alive else 0.0) > 0.5
            thr_cmd, brk_cmd = self._firmware(s_in, a_in, ok, fw)
            # actuators
            st = self.d_steer(self.steer_target)
            self.throttle += (self.d_thr(thr_cmd) - self.throttle) * fw / r.throttle_tau
            self.drive += (self.throttle - self.drive) * fw / r.engine_tau
            self.brake += (self.d_brk(brk_cmd) * r.brake_scale - self.brake) * fw / r.brake_tau
            v = self.speed
            f_drive = r.creep_force + self.drive * max(self.drive_force_max(v) - r.creep_force, 0.0)
            a = f_drive / self.p.m - self.resist(v) - (self.brake if v > 0.01 else 0.0)
            if v <= 0.01 and a < 0:
                a = 0.0
            a = float(np.clip(a, -self.p.mu * G, self.p.mu * G))
            rate = (st - self.x[2]) / self.p.steer_tau
            if v < 1.0:
                rate = float(np.clip(rate, -self.p.steer_rate_max / 2, self.p.steer_rate_max / 2))
            v0 = self.x[3]
            self.x = rk4(self.p, self.x, (rate, a), fw)
            if self.x[3] < 0.0 or (v <= 0.01 and self.a_req <= -0.05):     # held by the brake: really stand still
                self.x[3] = 0.0
                self.x[5] = self.x[6] = 0.0
            self.a_meas = (self.x[3] - v0) / fw
        self.log = dict(throttle=self.throttle, brake=self.brake, a_req=self.a_req, fault=self.fault)
        return self.x
