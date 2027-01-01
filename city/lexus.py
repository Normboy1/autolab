"""A 2008 Lexus ES 350 converted to drive-by-wire: the simulation twin of the car we intend to build.

Stock car. Measured = NHTSA crash test report TR-P27001-01-NC (a 2007 ES 350, the same generation: weighed on four
scales and measured before the test). Published = manufacturer figures as listed by Edmunds, KBB and Cars.com.
E = estimate, not a published figure.
  measured   wheelbase 2.780 m; 1,642 kg with full fluids, 994 kg on the front axle and 648 kg on the rear;
             front bumper 0.974 m ahead of the front axle; tyres P215/55R17;
  published  length 4.854 m, width 1.821 m without mirrors, height 1.450 m; 3.5 L V6, 272 hp (203 kW), 6-speed
             automatic, front-wheel drive; steering 16.0:1, 3.2 turns lock to lock; turning circle 36.7 ft
             (11.19 m) kerb to kerb; 0-60 mph in 6.8 s (Lexus); drag coefficient 0.28 (one source says 0.30).
  computed   loaded mass and balance: the weighed car + 80 kg safety driver + 60 kg of equipment in the boot;
             largest road-wheel angle from the turning circle (0.60 rad; 3.2 turns at 16:1 gives 0.63).
  E          yaw inertia from m*a*b; centre of mass 0.55 m high; CdA 0.63 m^2; tyre friction 0.9 (all-season);
             CommonRoad-style load-normalised cornering stiffness, front 12 /rad and rear 21.4 /rad, giving an
             understeer gradient of ~2.3 deg/g.

Retrofit actuators (models of the parts in the build plan, parameters are design targets):
  steering   motor on the stock column: command latency, first-order lag, hand-wheel rate limit 400 deg/s
             (0.44 rad/s at the road wheel), half rate when parked;
  throttle   the stock throttle is electronic (there is no cable to pull): we stand in for the accelerator
             pedal's position signal. Latency, throttle-plate lag, engine torque lag;
  brake      electric booster (Bosch iBooster class) in place of the vacuum booster: latency 60 ms, lag 0.1 s
             (Bosch quotes full pressure in ~120 ms), up to 8.5 m/s^2. Not drawing on engine vacuum matters in
             this car: with the throttle stuck open, NHTSA needed over 150 lb on the stock pedal instead of 30,
             and over 1,000 ft to stop instead of under 200 (Federal Register, 2 November 2009, 56686);
  powertrain launch force 7.5 kN (E), then constant wheel power fitted to Lexus's own 0-60 mph time,
             idle creep 400 N (E), aero drag, rolling resistance 0.012.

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

_L = 2.780
TRACK = 1.574                   # mean of front 62.2 in and rear 61.7 in
_LOADS = ((994.0, 0.0), (648.0, _L), (80.0, 1.40), (60.0, 3.00))      # (kg, m behind the front axle)
_M = sum(m for m, _ in _LOADS)
_A = sum(m * x for m, x in _LOADS) / _M         # CoG -> front axle
_B = _L - _A
TURN_R = 36.7 * 0.3048 / 2                      # outer front wheel

LEXUS_ES350 = CarParams(
    length=4.854, width=1.821, height=1.450, m=_M, I_z=_M * _A * _B, a=_A, b=_B, h_s=0.55,
    mu=0.9, C_S=12.0, C_Sr=21.4,
    steer_max=round(math.atan(_L / (math.sqrt(TURN_R**2 - _L**2) - TRACK / 2)), 2),
    steer_rate_max=math.radians(400.0) / 16.0,
    a_max=9.0, v_switch=1e9, v_max=50.0, v_min=0.0,
    steer_tau=0.06,
)
FRONT = _L + 0.974              # rear axle to the front bumper
REAR = LEXUS_ES350.length - FRONT


@dataclass
class Retrofit:
    cmd_latency: float = 0.05        # autonomy computer -> microcontroller (CAN, scheduling)
    steer_latency: float = 0.03
    throttle_latency: float = 0.03
    throttle_tau: float = 0.12       # throttle plate
    engine_tau: float = 0.25         # torque build-up
    brake_latency: float = 0.06
    brake_tau: float = 0.10
    brake_max: float = 8.5
    wheel_power: float = 145e3
    drive_force_max: float = 7500.0
    creep_force: float = 400.0
    cda: float = 0.63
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
    throttle_stuck: float = 0.0      # the engine gets at least this much throttle whatever we ask for


class Delay:
    """Pure transport delay on a sampled signal."""

    def __init__(self, delay, dt, init=0.0):
        self.q = deque([init] * max(0, int(round(delay / dt))))

    def __call__(self, x):
        if not self.q:
            return x
        self.q.append(x)
        return self.q.popleft()


class LexusDBW(Vehicle):
    """The converted Lexus: same interface as Vehicle (step(steer_cmd, accel_cmd, dt)).
    Pass steer_cmd=None to simulate a silent autonomy computer (tests the watchdog)."""

    FW_DT = 0.01

    def __init__(self, x, y, heading, v=0.0, params: CarParams = LEXUS_ES350, retrofit: Retrofit | None = None):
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
        self.throttle = 0.0           # throttle plate 0..1
        self.drive = 0.0              # engine force fraction (lags the throttle)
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
            self.throttle += (max(self.d_thr(thr_cmd), r.throttle_stuck) - self.throttle) * fw / r.throttle_tau
            self.drive += (self.throttle - self.drive) * fw / r.engine_tau
            self.brake += (self.d_brk(brk_cmd) * r.brake_scale - self.brake) * fw / r.brake_tau
            v = self.speed
            f_drive = r.creep_force + self.drive * max(self.drive_force_max(v) - r.creep_force, 0.0)
            a = f_drive / self.p.m - self.resist(v) - self.brake
            held = v <= 0.01 and a <= 0.0                 # brakes stop a car, they do not push it backwards
            if held:
                a = 0.0
            a = float(np.clip(a, -self.p.mu * G, self.p.mu * G))
            rate = (st - self.x[2]) / self.p.steer_tau
            if v < 1.0:
                rate = float(np.clip(rate, -self.p.steer_rate_max / 2, self.p.steer_rate_max / 2))
            v0 = self.x[3]
            self.x = rk4(self.p, self.x, (rate, a), fw)
            if self.x[3] < 0.0 or held:                   # really stand still
                self.x[3] = 0.0
                self.x[5] = self.x[6] = 0.0
            self.a_meas = (self.x[3] - v0) / fw
        self.log = dict(throttle=self.throttle, brake=self.brake, a_req=self.a_req, fault=self.fault)
        return self.x
