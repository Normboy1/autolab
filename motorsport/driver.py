"""The autonomous driver: follows the racing line at the limit of grip, and races other cars.

Steering is feedforward (the slip angles the tyres need for the coming corner) plus feedback on position and heading, the
structure Kapania & Gerdes used on Stanford's autonomous Audi ("Design of a feedback-feedforward steering controller for
accurate path tracking and stability at the limits of handling", Vehicle System Dynamics 53(12), 2015). Speed comes from
the lap-time model with part of the grip held back (`push`). Against other cars it picks a gap to the left or right of its
line, or brakes and waits.

Everything it knows about itself, the road's grip and the other cars comes from sensing.py, never from the simulator.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from .dynamics import B, WHEELBASE, AxleCar, C, RaceCar
from .lapsim import simulate
from .raceline import min_curvature
from .sensing import GripMeter, Lookout, Navigator
from .track import Track
from .vehicle import Car

SIDE = 2.7                                                  # room between two cars' centre lines [m]
K_POS, K_COURSE, K_YAW, K_CATCH, CATCH = 0.6, 0.6, 0.1, 1.5, 0.085   # steering feedback gains; rear slip that needs catching [rad]
GRIPS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]                 # share of dry grip each speed plan is made for
LOOK = 2.6                                                  # how far ahead there must be room for two [s]
BESIDE = 7.0                                                # closer than this along the road counts as alongside [m]
EDGE = 1.6                                                  # closest the car's centre goes to the track edge [m]


class Circuit:
    """A track with its racing line, sampled about every metre for fast lookups."""

    def __init__(self, track: Track):
        self.track, self.name, self.plans = track, track.name, {}
        self.line = min_curvature(track, margin=0.6).line
        self.L = self.line.length
        self.s = self.line.resample(1.0)
        self.n = len(self.s)
        self.ds = self.L / self.n
        p, k = self.line.position(self.s), self.line.curvature(self.s)
        self.kappa_np = k
        self.x, self.y = p[:, 0].tolist(), p[:, 1].tolist()
        self.psi, self.k = np.unwrap(self.line.heading(self.s)).tolist(), k.tolist()
        wr, wl = self.line.widths(self.s)
        self.wr, self.wl = wr.tolist(), wl.tolist()
        self.turn = self.psi[0] + 2 * math.pi * round((self.psi[-1] - self.psi[0]) / (2 * math.pi))

    @classmethod
    def load(cls, name):
        return cls(Track.load(name))

    def at(self, arr, s):
        u = (s % self.L) / self.ds
        i = int(u)
        f = u - i
        return arr[i % self.n] * (1 - f) + arr[(i + 1) % self.n] * f

    def pose(self, s):
        u = (s % self.L) / self.ds
        i = int(u) % self.n
        j, f = (i + 1) % self.n, u - int(u)
        nxt = self.psi[j] if j else self.turn
        return (self.x[i] * (1 - f) + self.x[j] * f, self.y[i] * (1 - f) + self.y[j] * f, self.psi[i] * (1 - f) + nxt * f)

    def locate(self, x, y, s):
        """Distance along the line and offset from it (left positive), starting from a nearby guess."""
        for _ in range(3):
            px, py, h = self.pose(s)
            dx, dy = x - px, y - py
            n = -dx * math.sin(h) + dy * math.cos(h)
            s += (dx * math.cos(h) + dy * math.sin(h)) / max(0.3, 1 - n * self.at(self.k, s))
        return s, n

    def speeds(self, car: Car):
        """Speed plans for a range of grip, from standing water to a perfect road, one list per entry of GRIPS."""
        key = (car.mu0, car.rho)
        if key not in self.plans:
            self.plans[key] = [simulate(AxleCar(**{**car.as_dict(), "mu0": car.mu0 * g}), self.s, self.kappa_np).v.tolist() for g in GRIPS]
        return self.plans[key]


def slip_for(q):
    """Slip angle that gives a share q of the available side force."""
    return math.copysign(math.tan(math.asin(min(abs(q), 0.96)) / C) / B, q)


@dataclass
class Other:
    ds: float                                               # how far ahead [m]
    n: float
    v: float


class Driver:
    def __init__(self, circuit: Circuit, rc: RaceCar, push=0.95, seed=0, pace_car=None):
        self.c, self.rc, self.push = circuit, rc, push
        rnd = random.Random(seed)
        self.nav, self.grip, self.lookout = Navigator(rnd), GripMeter(), Lookout(rnd)
        self.plans = circuit.speeds(pace_car or rc.car)
        self.s = self.n = self.goal = self.lane = self.lane_v = 0.0
        self.passing = self.straight = self.drs = False
        self.front, self.limit, self.why = 0.5, 1e9, "Racing line"

    def place(self, s, n=0.0, v=0.0):
        x, y, h = self.c.pose(s)
        st = self.rc.st
        st.x, st.y, st.psi, st.vx = x - n * math.sin(h), y + n * math.cos(h), h, v
        self.s, self.n, self.goal, self.lane = s, n, n, n
        self.nav.start(st)

    def planned(self, s):
        """Planned speed at s [m/s], for the grip this car believes it has."""
        u = (min(max(self.push * self.grip.safe, GRIPS[0]), GRIPS[-1]) - GRIPS[0]) / (GRIPS[1] - GRIPS[0])
        i = min(int(u), len(GRIPS) - 2)
        return self.c.at(self.plans[i], s) * (1 - u + i) + self.c.at(self.plans[i + 1], s) * (u - i)

    def sense(self, dt, raining=False):
        """Read the sensors and work out where the car is on the circuit and how much grip there is."""
        self.nav.update(self.rc.st, dt)
        self.s, self.n = self.c.locate(self.nav.st.x, self.nav.st.y, self.s)
        self.grip.update(self.nav.st, self.rc, self.front, dt, raining)

    def room(self, v, ahead=1.1):
        """How far right and left of the line the car may go, for the next `ahead` seconds."""
        lo, hi = -99.0, 99.0
        for k in range(6):
            q = self.s + k * max(v, 8.0) * ahead / 5
            lo, hi = max(lo, EDGE - self.c.at(self.c.wr, q)), min(hi, self.c.at(self.c.wl, q) - EDGE)
        return min(lo, 0.0), max(hi, 0.0)

    def plan(self, others):
        """Choose the lane (offset from the racing line) and a speed limit, given the cars nearby.

        The rules are those of clean racing: alongside another car, leave it a car's width all the way to the edge of the
        road; start a pass only with a straight to finish it on; otherwise follow at a distance that grows with speed."""
        v, grip = self.nav.st.vx, min(1.0, self.grip.value)
        lo, hi = self.room(v)
        beside = [o for o in others if abs(o.ds) < BESIDE + 0.05 * v]
        ahead = [o for o in others if BESIDE + 0.05 * v <= o.ds < 12 + 1.1 * v]
        self.limit, self.why = 1e9, "Racing line"
        a, b = lo, hi
        if not lo - 0.4 < self.lane < hi + 0.4:             # the road is about to run out on this side
            self.limit = v * 0.94
        soon = self.room(v, LOOK)                            # is there still room for two at the next corner?
        for o in beside:
            if o.n > self.n:
                b = min(b, soon[1] - SIDE, max(o.n - SIDE, lo))
            else:
                a = max(a, soon[0] + SIDE, min(o.n + SIDE, hi))
        if a > b:                                           # no room for everyone: whoever is behind gives way
            behind = any(o.ds > 0 for o in beside)
            a = b = min(max(self.lane if behind else (a + b) / 2, lo), hi)
            self.limit = min([self.limit] + [max(o.v - 7, 10.0) for o in beside if o.ds > 0])
        straight = self.straight = all(abs(self.c.at(self.c.k, self.s + v * q)) < 0.0045 for q in (0.0, 0.4, 0.8, 1.2, 1.6))
        choices = {min(max(0.0, a), b), min(max(self.lane, a), b)}
        if straight or self.passing:
            choices.update(q for o in ahead for q in (o.n + SIDE, o.n - SIDE) if a <= q <= b)

        def cost(q):
            total = 0.5 * abs(q) + 0.35 * abs(q - self.lane)
            for o in ahead:
                if v > o.v - 1.5:
                    total += max(0.0, SIDE - 0.1 - abs(q - o.n)) * (1 + 40 / (o.ds + 4))
            return total
        self.goal = min(choices, key=cost)
        self.passing = abs(self.goal) > 0.8 and (straight or bool(beside)) and bool(ahead or beside)
        for o in others:
            clear = min(abs(self.n - o.n), abs(self.goal - o.n)) > SIDE - 0.6
            if clear and o.ds > 2.5:                        # beside its path now, but will the next corner fit both?
                clear = soon[1] > SIDE - 0.6 if self.n > o.n else soon[0] < 0.6 - SIDE
            if self.passing and straight and abs(self.goal - o.n) > SIDE - 0.6 and o.ds > 11:
                clear = True                                # pulling out: use the tow all the way
            if o.ds > 1.0 and not clear:
                gap = o.ds - (6.5 + (0.13 if straight else 0.2) * v / grip)
                cap = math.sqrt(max(0.0, o.v * o.v + 2 * 8.0 * grip * gap)) if gap > 0 else max(min(o.v, 8.0), o.v + 1.5 * gap)
                if cap < self.limit:
                    self.limit = cap
                    if cap < v + 3:
                        self.why = "Following"
        if self.why != "Following" and abs(self.goal) > 0.8:
            self.why = "Side by side" if beside else "Overtaking" if ahead else "Back to the line"

    def control(self, dt):
        """Steering angle and drive force for this moment."""
        c, st, car = self.c, self.nav.st, self.rc.car
        v = max(st.vx, 3.0)
        # slide the lane towards the goal at a speed the car can follow
        quick = 1.2 + 2.8 * max(0.0, 1 - abs(c.at(c.k, self.s)) * v * v / 25 / min(1.0, self.grip.value))   # gently in corners: the tyres are busy
        want = max(-quick, min(quick, 1.6 * (self.goal - self.lane)))
        self.lane_v += max(-9 * dt, min(9 * dt, want - self.lane_v))
        self.lane += self.lane_v * dt
        look = self.s + v * 0.09                            # the steering takes this long to act
        k = c.at(c.k, look)
        k = k / max(0.4, 1 - self.lane * k)
        # speed: the plan, slower where the lane is tighter than the racing line
        pace = math.sqrt(max(0.3, min(1.0, 1 - self.lane * c.at(c.k, self.s + v * 0.3)))) * (1 - 0.05 * min(1.0, abs(self.lane) / 1.5))
        v0, v1 = self.planned(self.s + v * 0.05), self.planned(self.s + v * 0.05 + 4.0)
        target = min(v0 * pace, self.limit)
        ahead = (v1 * v1 - v0 * v0) / 8.0 if target >= v0 * pace else 0.0
        fzf, fzr, mu = self.rc.loads(st.vx, st.ax)
        mu *= self.grip.value
        force = car.mass * (ahead + 5.0 * (target - st.vx)) + car.drag(v) + car.crr * (fzf + fzr)
        ay = v * v * k
        fyf, fyr = car.mass * ay * self.rc.b / WHEELBASE, car.mass * ay * self.rc.a / WHEELBASE
        # grip left on each axle once the corner has taken its share; brake where there is some to spare
        side = max(abs(ay), abs(st.r * v)) * car.mass / WHEELBASE
        spare_f = mu * fzf * math.sqrt(max(0.01, 1 - (side * self.rc.b / (mu * fzf)) ** 2))
        spare_r = mu * fzr * math.sqrt(max(0.0025, 1 - (side * self.rc.a / (mu * fzr)) ** 2))
        if abs(math.atan2(st.vy - self.rc.b * st.r, v)) > CATCH and v > 12:
            spare_r *= 0.3
        self.front = spare_f / (spare_f + spare_r)
        force = min(force, 0.96 * spare_r) if force > 0 else max(force, -0.96 * (spare_f + spare_r))
        # steering: what the corner needs, plus corrections for being off the lane or pointing the wrong way
        fxr = force if force > 0 else force * (1 - self.front)
        fxf = 0.0 if force > 0 else force - fxr
        a_f = slip_for(fyf / (mu * fzf * math.sqrt(max(0.05, 1 - min(0.97, abs(fxf) / (mu * fzf)) ** 2))))
        a_r = slip_for(fyr / (mu * fzr * math.sqrt(max(0.05, 1 - min(0.97, abs(fxr) / (mu * fzr)) ** 2))))
        _, _, h = c.pose(self.s)
        course = math.remainder(st.psi + math.atan2(st.vy, v) - h - math.atan2(self.lane_v, v), 2 * math.pi)
        err = self.n - self.lane
        steer = WHEELBASE * k + a_f - a_r - K_POS * err / (6.0 + 0.25 * v) - K_COURSE * course \
            - K_YAW * (st.r - v * c.at(c.k, self.s + v * 0.03))
        rear = -math.atan2(st.vy - self.rc.b * st.r, v)     # slip at the rear: past its peak, steer into the slide
        if v > 12 and abs(rear) > CATCH:
            steer -= K_CATCH * (rear - math.copysign(CATCH, rear))
        # never ask the front tyres for more slip than they can use
        slide = math.atan2(st.vy + self.rc.a * st.r, v)
        return max(slide - 0.105, min(slide + 0.105, steer)) if v > 12 else steer, force
