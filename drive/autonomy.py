"""The driving computer's software: repeat a route that was driven once by hand, and stop for obstacles.

Teach: record (x, y, heading) from RTK GPS while a person drives the route; Route.from_log cleans it.
Repeat: pure pursuit on the recorded line, speed from its curvature, stop before anything the lidar sees
in the car's swept corridor. Any doubt (old or poor GPS, blind lidar, off the line) clears the healthy flag,
which makes the safety controller brake to a stop.

Positions refer to the middle of the rear axle; metres, radians, heading anticlockwise from east.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from .controller import encode

L = 2.616                       # wheelbase
FRONT, REAR = 3.55, 0.90        # rear axle to the bumpers
HALF_W = 0.85
MARGIN_W = 0.45                 # kept clear each side
GAP = 1.5                       # stop this far from an obstacle
V_MAX = 2.0                     # m/s; the safety controller enforces 2.24
A_LAT, A_STOP = 0.8, 0.5
STEER_MAX = 0.50
DELAY = 0.30                    # s, pose age + link + steering motor


@dataclass
class Sensors:
    t: float
    x: float
    y: float
    heading: float
    speed: float
    pose_t: float                       # when the position was measured
    pose_std: float                     # the GPS receiver's own accuracy estimate [m]
    scan_t: float
    scan_n: int                         # raw returns, ground included
    points: np.ndarray = field(repr=False, default=None)    # (n, 2) above-ground returns, rear-axle frame, x forward


class Route:
    def __init__(self, pts):
        self.pts = np.asarray(pts, float)
        d = np.diff(self.pts, axis=0)
        self.s = np.r_[0.0, np.cumsum(np.hypot(*d.T))]
        h = np.unwrap(np.arctan2(*np.gradient(self.pts, axis=0).T[::-1]))
        self.heading = h
        self.curv = np.gradient(h, self.s)
        v = np.minimum(V_MAX, np.sqrt(A_LAT / np.maximum(np.abs(self.curv), 1e-3)))
        v[-1] = 0.0
        for i in range(len(v) - 2, -1, -1):                 # slow down in time for bends and the end
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * A_STOP * (self.s[i + 1] - self.s[i])))
        self.v = v

    @classmethod
    def from_log(cls, xy, step=0.25, smooth=1.5):
        """Drop standstill jitter, resample evenly and smooth; refuse routes the car cannot steer."""
        xy = np.asarray(xy, float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError("the recording must be finite (n, 2) positions")
        keep = [0]
        for i in range(1, len(xy)):
            jump = np.hypot(*(xy[i] - xy[keep[-1]]))
            if jump > 2.0:
                raise ValueError(f"position jumps {jump:.1f} m at sample {i}: GPS dropped out, record again")
            if jump > 0.2:
                keep.append(i)
        p = xy[keep]
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        if s[-1] < 8.0:
            raise ValueError("the route is shorter than 8 m")
        q = np.arange(0.0, s[-1], step)
        p = np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]
        k = int(3 * smooth / step)
        w = np.exp(-0.5 * (np.arange(-k, k + 1) * step / smooth) ** 2)
        w /= w.sum()
        ext = np.r_[2 * p[0] - p[k:0:-1], p, 2 * p[-1] - p[-2:-k - 2:-1]]
        r = cls(np.c_[np.convolve(ext[:, 0], w, "valid"), np.convolve(ext[:, 1], w, "valid")])
        tight = np.abs(r.curv).max()
        if tight > math.tan(STEER_MAX) / L * 0.95:
            raise ValueError(f"a bend of radius {1 / tight:.1f} m is too tight to repeat")
        return r

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.pts.round(3).tolist(), f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))


class Autonomy:
    def __init__(self, route: Route):
        self.r = route
        self.i = None                   # progress along the route: only moves forward, so crossings are safe
        self.counter = 0
        self.steer = 0.0
        self.reason = "starting"
        self.done = False
        self.stop_request = False       # the passenger pressed Stop on the screen
        self.free = math.inf            # clear distance ahead along the route [m]

    def _unhealthy(self, m: Sensors, p):
        if self.stop_request:
            return "stopped from the screen"
        if not np.isfinite([m.x, m.y, m.heading, m.speed, m.pose_std]).all():
            return "bad sensor data"
        if m.t - m.pose_t > 0.3:
            return "position lost"
        if m.pose_std > 0.20:
            return "position inaccurate"
        if m.t - m.scan_t > 0.3 or m.scan_n < 1000:
            return "lidar blind"
        r = self.r
        if self.i is None:
            i = int(np.argmin(np.hypot(*(r.pts[:40] - p).T)))
        else:
            hi = min(len(r.pts), self.i + 12)
            i = self.i + int(np.argmin(np.hypot(*(r.pts[self.i:hi] - p).T)))
        off = float(np.hypot(*(r.pts[i] - p)))
        turn = math.remainder(m.heading - r.heading[i], 2 * math.pi)
        if off > 1.0 or abs(turn) > 0.8:
            return f"{off:.1f} m off the route"
        self.i = i
        return None

    def _clearance(self, m: Sensors):
        """Free distance from the front bumper along the route [m]."""
        if m.points is None or not len(m.points):
            return math.inf
        c, s = math.cos(m.heading), math.sin(m.heading)
        P = m.points @ np.array([[c, s], [-s, c]]) + (m.x, m.y)
        r, n = self.r, int((FRONT + 15.0) / 0.25)
        Q, h = r.pts[self.i:self.i + n], r.heading[self.i:self.i + n]
        d = P[:, None] - Q[None]
        lon = d[..., 0] * np.cos(h) + d[..., 1] * np.sin(h)
        lat = np.abs(-d[..., 0] * np.sin(h) + d[..., 1] * np.cos(h))
        # The front corners swing outside the rear-axle line in a bend.
        swing = FRONT ** 2 / 2 * np.abs(r.curv[self.i:self.i + n])
        inside = (lat < HALF_W + MARGIN_W + swing) & (lon > -0.2) & (lon < FRONT)
        # Rear axle at route point k would put the body over the obstacle: the car may go no further than k.
        hit = inside.any(0)
        body = (m.points[:, 0] < FRONT) & (m.points[:, 0] > -REAR) & (np.abs(m.points[:, 1]) < HALF_W)
        if body.any():
            return 0.0
        return float(r.s[self.i + int(np.argmax(hit))] - r.s[self.i]) if hit.any() else math.inf

    def step(self, m: Sensors) -> bytes:
        self.counter = (self.counter + 1) & 0xFF
        p = np.array([m.x, m.y])
        bad = self._unhealthy(m, p)
        if bad:
            self.reason, self.free = bad, math.inf
            return encode(self.steer, 0.0, False, self.counter)
        r = self.r
        # Where the car will be once this command takes effect.
        yaw = m.speed * math.tan(self.steer) / L
        h = m.heading + yaw * DELAY
        q = p + m.speed * DELAY * np.array([math.cos(m.heading + yaw * DELAY / 2), math.sin(m.heading + yaw * DELAY / 2)])
        ahead = 2.2 + 0.8 * m.speed
        k = min(int(np.searchsorted(r.s, r.s[self.i] + m.speed * DELAY + ahead)), len(r.s) - 1)
        goal = r.pts[k]
        rest = ahead - (r.s[k] - r.s[self.i] - m.speed * DELAY)
        if k == len(r.s) - 1 and rest > 0:                  # extend the line straight past its end
            goal = goal + rest * np.array([math.cos(r.heading[-1]), math.sin(r.heading[-1])])
        dx, dy = goal - q
        alpha = math.remainder(math.atan2(dy, dx) - h, 2 * math.pi)
        self.steer = float(np.clip(math.atan2(2 * L * math.sin(alpha), math.hypot(dx, dy)), -STEER_MAX, STEER_MAX))

        j = min(int(np.searchsorted(r.s, r.s[self.i] + m.speed * 0.4)), len(r.s) - 1)
        v, self.reason = max(float(r.v[j]), 0.3), "following route"
        left = r.s[-1] - r.s[self.i]
        if left < 0.4 or self.done:
            v, self.reason, self.done = 0.0, "arrived", True
        self.free = self._clearance(m)
        free = self.free - GAP - m.speed * 0.4
        if free < 8.0:
            limit = math.sqrt(2 * A_STOP * free) if free > 0.15 else 0.0
            if limit < v:
                v, self.reason = limit, "stopping for obstacle" if m.speed > 0.1 else "waiting for obstacle"
        return encode(self.steer, v, True, self.counter)
