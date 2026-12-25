"""What a car knows, worked out from its own sensors. The driver never sees the simulator's true state.

Where am I, how fast, sliding how much:  gyro and accelerometers, corrected by a two-antenna RTK GNSS receiver (position,
velocity and heading, 20 times a second), the usual set on full-size autonomous race cars.
Who is around me:                        lidar and radar. A car hidden behind another is not seen; it is remembered briefly.
How much grip is there:                  learned from how hard the tyres push for the slip they are given. A rain sensor, as on
road cars, says that it is raining but not how slippery it is: until the tyres show otherwise, the car expects to lose grip.

Not modelled: sensor delay, GNSS outages, false detections, and telling cars from other objects.
"""
from __future__ import annotations

import math

from .dynamics import B, C, State

GNSS_POS, GNSS_VEL, GNSS_HEAD = 0.03, 0.05, 0.003           # noise of one fix [m], [m/s], [rad]
GYRO, GYRO_BIAS, ACCEL = 0.003, 0.002, 0.15                 # [rad/s], [rad/s], [m/s^2]
DOUBT, WET_CARE = 0.6, 0.05                                 # how much grip to hold back, see GripMeter.safe
RAIN_FADE, RAIN_FLOOR = 0.02, 0.6                           # grip it expects to lose in rain [per second], and the least it expects
SEE_AHEAD, SEE_BEHIND, RANGE_NOISE, SPEED_NOISE, MEMORY = 120.0, 45.0, 0.12, 0.3, 0.6    # [m], [m], [m], [m/s], [s]


class Navigator:
    """Position, heading, speed and sideways speed, from noisy sensors."""

    def __init__(self, rnd):
        self.g, self.st, self.k = rnd.gauss, State(), 0
        self.bias, self.bias_est = rnd.gauss(0, GYRO_BIAS), 0.0

    def start(self, st):
        self.st = State(**vars(st))

    def update(self, true, dt):
        e, g = self.st, self.g
        e.steer, e.fx = true.steer, true.fx                 # the car measures its own steering angle and torque
        e.r = true.r + self.bias + g(0, GYRO) - self.bias_est
        e.ax, e.ay = true.ax + g(0, ACCEL), true.ay + g(0, ACCEL)
        cp, sp = math.cos(e.psi), math.sin(e.psi)
        e.x += (e.vx * cp - e.vy * sp) * dt
        e.y += (e.vx * sp + e.vy * cp) * dt
        e.psi += e.r * dt
        e.vx = max(0.0, e.vx + (e.ax + e.vy * e.r) * dt)
        e.vy += (e.ay - e.vx * e.r) * dt
        self.k += 1
        if self.k % 5:
            return
        e.x += 0.35 * (true.x + g(0, GNSS_POS) - e.x)
        e.y += 0.35 * (true.y + g(0, GNSS_POS) - e.y)
        off = math.remainder(true.psi + g(0, GNSS_HEAD) - e.psi, 2 * math.pi)
        e.psi += 0.25 * off
        self.bias_est -= 0.01 * off
        # the receiver measures velocity over the ground; turn it into forward and sideways speed
        e.vx += 0.4 * (true.vx + g(0, GNSS_VEL) - e.vx)
        e.vy += 0.4 * (true.vy + g(0, GNSS_VEL) + e.vx * g(0, GNSS_HEAD) - e.vy)


class GripMeter:
    """Learns the road's grip, as a share of dry grip, by comparing the force felt with what the tyre model predicts."""

    def __init__(self):
        self.value, self.doubt, self.short = 1.0, 0.0, 0.0

    @property
    def safe(self):
        """Grip to plan with: less than the best guess while measurements disagree with it, and on a slippery road."""
        return self.value - DOUBT * self.doubt - WET_CARE * min(1.0, max(0.0, (0.97 - self.value) / 0.1))

    def update(self, st, rc, front_brake, dt, raining=False):
        if raining and self.value > RAIN_FLOOR:
            self.value -= RAIN_FADE * dt
        if st.vx < 12:
            return
        car, g = rc.car, self.value
        fzf, fzr, mu = rc.loads(st.vx, st.ax)
        af = st.steer - math.atan2(st.vy + rc.a * st.r, st.vx)
        ar = -math.atan2(st.vy - rc.b * st.r, st.vx)
        fxf, fxr = (0.0, st.fx) if st.fx > 0 else (st.fx * front_brake, st.fx * (1 - front_brake))
        left = lambda fx, fz: math.sqrt(max(0.05, 1 - min(1.0, abs(fx) / (mu * g * fz)) ** 2))     # noqa: E731
        per_grip = mu * (fzf * left(fxf, fzf) * math.sin(C * math.atan(B * af)) + fzr * left(fxr, fzr) * math.sin(C * math.atan(B * ar)))
        use = abs(per_grip) / (mu * (fzf + fzr))
        effort = abs(st.fx) / (mu * g * (fzf + fzr if st.fx < 0 else fzr))
        if use > 0.35 and effort < 0.45:                    # cornering hard enough to tell, without much braking or power
            seen = max(0.3, min(1.1, car.mass * st.ay / per_grip))
            self.doubt += (abs(seen - g) - self.doubt) * dt / 0.8
            g += (seen - g) * use * dt / (0.35 if seen < g else 1.2)      # quick to believe bad news, slow to believe good
        elif st.fx < -0.3 * mu * g * (fzf + fzr):           # braking in a straight line: do the tyres deliver what was asked?
            got = -(car.mass * st.ax + car.drag(st.vx) + car.crr * (fzf + fzr))
            self.short = self.short + dt if got < 0.88 * -st.fx else 0.0
            if self.short > 0.12:                           # not just the brakes building up
                g += (max(0.3, got / (mu * (fzf + fzr))) - g) * min(1.0, dt / 0.12)
        else:
            self.short = 0.0
        self.value = min(g, 1.0)


class Lookout:
    """Tracks nearby cars from lidar and radar. Returns {car: [metres ahead, offset from the line, speed]}."""

    def __init__(self, rnd):
        self.g, self.tracks, self.age = rnd.gauss, {}, {}

    def update(self, v, seen, dt):
        """seen: {car: (true metres ahead, true offset, true speed, my true offset)}"""
        near = sorted(seen.items(), key=lambda kv: abs(kv[1][0]))
        visible = {}
        for i, (ds, n, vo, mine) in near:
            if not -SEE_BEHIND < ds < SEE_AHEAD:
                continue
            # hidden when a closer car in the same direction covers the straight line to it
            hidden = any(0 < ds2 / ds < 1 and abs(mine + (n - mine) * ds2 / ds - n2) < 0.8 for j, (ds2, n2, _, _) in near if j != i and abs(ds2) > 5.0 and abs(ds) > 5.0)
            if not hidden:
                visible[i] = (ds + self.g(0, RANGE_NOISE), n + self.g(0, RANGE_NOISE), vo + self.g(0, SPEED_NOISE))
        for i in list(self.tracks):
            t = self.tracks[i]
            t[0] += (t[2] - v) * dt
            self.age[i] += dt
            if self.age[i] > MEMORY:
                del self.tracks[i], self.age[i]
        for i, z in visible.items():
            t = self.tracks.setdefault(i, list(z))
            for k, w in enumerate((0.5, 0.45, 0.4)):
                t[k] += w * (z[k] - t[k])
            self.age[i] = 0.0
        return self.tracks
