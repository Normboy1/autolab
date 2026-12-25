"""Drivers for the ego car.

ModularDriver ("Waymo style"): lidar perception -> tracking -> prediction -> planning -> control.
  Localisation is taken from the simulator (GNSS/INS + map matching is not modelled), and the
  traffic-light state comes from an ideal light classifier; everything about other road users comes
  from the lidar alone.
  Lateral control: pure pursuit on the rear axle with speed-scheduled look-ahead.
"""
from __future__ import annotations

import math

import numpy as np

from .lidar import Lidar
from .perception import LidarPerception
from .planner import RefPath, SpeedPlanner, route
from .world import signal_state


def pure_pursuit(vehicle, path, idx_hint=None):
    p = vehicle.rear_axle()
    v = max(vehicle.speed, 0.0)
    Ld = float(np.clip(3.0 + 0.45 * v, 4.0, 14.0))
    i, s, lat = path.project(p, idx_hint)
    tgt = path.at(s + Ld)
    d = tgt - p
    alpha = math.atan2(d[1], d[0]) - vehicle.heading
    L = vehicle.p.wheelbase
    delta = math.atan2(2 * L * math.sin(alpha), max(np.hypot(*d), 1.0))
    return float(np.clip(delta, -vehicle.p.steer_max, vehicle.p.steer_max)), i


class Localizer:
    """RTK-GNSS + IMU pose estimate: white noise plus a slowly wandering bias. With an RTK fix the
    bias stays at centimetres; in a float episode (urban canyon) it wanders to ~float_sigma metres."""

    def __init__(self, vehicle, rng, sigma=0.02, heading_sigma=math.radians(0.2), float_sigma=0.0, tau=8.0):
        self.v, self.rng = vehicle, rng
        self.sigma, self.hs, self.fs, self.tau = sigma, heading_sigma, float_sigma, tau
        self.bias = np.zeros(2)
        self.p = vehicle.p

    def update(self, dt):
        if self.fs > 0:
            self.bias += -self.bias * dt / self.tau + self.fs * math.sqrt(2 * dt / self.tau) * self.rng.normal(size=2)
        self._pos = self.v.pos + self.bias + self.rng.normal(0, self.sigma, 2)
        self._h = self.v.heading + self.rng.normal(0, self.hs)

    @property
    def pos(self):
        return self._pos

    @property
    def heading(self):
        return self._h

    @property
    def speed(self):
        return self.v.speed

    @property
    def x(self):
        return np.r_[self._pos, self.v.x[2:4], self._h, self.v.x[5:]]

    def rear_axle(self):
        return self._pos - self.p.b * np.array([math.cos(self._h), math.sin(self._h)])


class ModularDriver:
    name = "lidar-modular"

    def __init__(self, world, goal_lane, lidar_period=0.1, plan_period=0.1, localizer=None):
        self.loc = localizer
        self.world = world
        self.map = world.map
        self.lidar = Lidar(self.map)
        self.perception = LidarPerception(self.map)
        start = world.ego_lane
        self.goal, self.reroutes, self._t_gap = goal_lane, 0, None
        lanes = route(self.map, start, goal_lane)
        if lanes is None:
            raise ValueError("no route")
        self.path = RefPath(self.map, lanes, s_start=start[1])
        self.speed = SpeedPlanner(self.path, car=world.ego.p)
        self.tracks, self.dets, self.scan = [], [], None
        self.lidar_period, self.plan_period = lidar_period, plan_period
        self._t_lidar = self._t_plan = -1e9
        self.accel, self.reason = 0.0, ""
        self.idx = None
        self.s = 0.0

    def light(self, lane_id):
        return signal_state(self.map, lane_id, self.world.t)

    def act(self, dt):
        w = self.world
        if self.loc is not None:
            self.loc.update(dt)
            ego = self.loc
        else:
            ego = w.ego
        t = w.t
        if t - self._t_lidar >= self.lidar_period - 1e-9:
            self._t_lidar = t
            self.scan = self.lidar.scan((ego.x[0], ego.x[1], ego.heading), w.actors())
            self.tracks, self.dets = self.perception(self.scan, t)
        steer, self.idx = pure_pursuit(ego, self.path, self.idx)
        _, self.s, _ = self.path.project(ego.pos, self.idx)
        if t - self._t_plan >= self.plan_period - 1e-9:
            self._t_plan = t
            self.accel, self.reason = self.speed.plan(self.s, ego.speed, t, self.tracks, self.light, self.perception.obstacles)
            self._steering_guard(ego, steer)
            if not self._change_later():
                self._give_up_change(ego, t)
        return steer, self.accel

    def _steering_guard(self, ego, steer):
        """Never drive faster than the steering can follow. While the wheels are still turning towards the angle
        asked for, the car drifts off its line by about gap/L * (v * gap/rate)^2 / 2: keep that under 0.25 m. And
        when the car is off its line anyway, stay slow until it is back on it."""
        p = self.world.ego.p
        gap = abs(steer - float(ego.x[2]))
        cap = p.steer_rate_max / max(gap, 1e-3) * math.sqrt(0.5 * p.wheelbase / max(gap, 1e-3))
        off = abs(self.path.project(ego.rear_axle(), self.idx)[2])
        if off > 0.5:
            cap = min(cap, 6.0 - 5.0 * (off - 0.5))
        cap = max(cap, 1.5)
        if ego.speed > cap - 1.0:
            a = max(-3.0, 1.5 * (cap - ego.speed))
            if a < self.accel:
                self.accel, self.reason = a, "steering catching up"
                self.speed.prev_acc = a

    def _change_later(self):
        """No gap yet, but still road left on this block: roll on in our lane and look for the next gap."""
        if not self.reason.startswith("gap wait") or not self.path.changes:
            return False
        lid, s = self.world.ego_lane
        ln = self.map.lanes[lid]
        lanes = self.path.lanes
        if ln.kind != "lane" or lid not in lanes or min(c[0] for c in self.path.changes if c[1] > self.s) - self.s > 8.0:
            return False
        lanes = lanes[lanes.index(lid):]
        n = 0
        while n + 1 < len(lanes) and self.map.lanes[lanes[n + 1]].edge == ln.edge and self.map.lanes[lanes[n + 1]].kind == "lane":
            n += 1
        start = s + 12.0
        if n == 0 or 0.92 * ln.length - start < 12.0 * n:
            return False
        self._follow(lanes, max(0.0, s - 6.0), start)
        return True

    def _follow(self, lanes, s_start, change_from=0.0):
        old = self.speed
        self.path = RefPath(self.map, lanes, s_start=s_start, change_from=change_from)
        self.speed = SpeedPlanner(self.path, car=self.world.ego.p)
        self.speed.prev_acc, self.speed.prev_t = old.prev_acc, old.prev_t
        self.idx = None

    def _give_up_change(self, ego, t):
        """Nobody lets us into the lane our route needs: after 6 s stay in this one and take another way."""
        if not (self.reason.startswith("gap") and ego.speed < 0.5):
            self._t_gap = None
            return
        self._t_gap = t if self._t_gap is None else self._t_gap
        if t - self._t_gap < 6.0:
            return
        c, h = self.map.lanes[self.world.ego_lane[0]].at(float(self.world.ego_lane[1]))
        d = np.asarray(ego.pos) - c
        if abs(-math.sin(h) * d[0] + math.cos(h) * d[1]) > 0.5:
            return                                     # already half across: finish the change, do not swing back
        self._t_gap = None
        lid, s = self.world.ego_lane
        ln = self.map.lanes[lid]
        best = None
        for nxt in ln.succ if ln.kind == "lane" else ():
            r = route(self.map, (nxt, 0.0), self.goal)
            if r is not None:
                cost = sum(self.map.lanes[i].length for i in r)
                if best is None or cost < best[0]:
                    best = (cost, [lid] + r)
        if best is None:
            return
        self._follow(best[1], max(0.0, s - 6.0))
        self.reroutes += 1

    @property
    def done(self):
        return self.path.length - self.s < 4.0 and self.world.ego.speed < 0.3
