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


class _Ghost:
    """Just enough of a car to rehearse a manoeuvre at walking pace (kinematic bicycle, rear axle as reference)."""

    def __init__(self, ego, p, speed=1.5):
        self.p, self.speed, self.heading, self.steer = p, speed, float(ego.heading), float(ego.x[2])
        self.rear = np.array(ego.rear_axle(), float)

    def rear_axle(self):
        return self.rear

    def step(self, steer, dt):
        r = self.p.steer_rate_max * dt
        self.steer += float(np.clip(steer - self.steer, -r, r))
        self.rear = self.rear + self.speed * dt * np.array([math.cos(self.heading), math.sin(self.heading)])
        self.heading += self.speed * math.tan(self.steer) / self.p.wheelbase * dt


def rehearse(ego, p, path, things, dist=14.0, margin=0.25):
    """Drive the path from exactly where and how the car stands now: does its body stay clear of the standing things?"""
    g, dt, idx = _Ghost(ego, p), 0.1, None
    pts = []
    for tr in things:
        X, Y = (a.ravel() for a in np.meshgrid(np.linspace(-0.5, 0.5, 9) * tr.length, np.linspace(-0.5, 0.5, 5) * tr.width))
        c, s = math.cos(tr.heading), math.sin(tr.heading)
        pts.append(np.asarray(tr.pos) + np.c_[c * X - s * Y, s * X + c * Y])
    pts = np.vstack(pts)
    for _ in range(int(dist / (g.speed * dt))):
        d, c, s = pts - g.rear, math.cos(g.heading), math.sin(g.heading)
        lon, lat = d @ [c, s] - p.b, d @ [-s, c]                  # from the car's reference point
        if ((np.abs(lon) < p.length / 2 + margin) & (np.abs(lat) < p.width / 2 + margin)).any():
            return False
        steer, idx = pure_pursuit(g, path, idx)
        g.step(steer, dt)
    return True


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
        self._t_stuck = 0.0
        self._blocker, self._around = None, None       # (position, seconds it stood still for no reason), lane we leave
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
            w.blinker = next((c[2] for c in self.path.changes if c[0] - 25.0 < self.s < c[1]), None)
            if self._around is not None and w.ego_lane[0] != self._around:
                self._around, self.speed.patient = None, False
            if self._around is not None or not self._change_later():
                self._give_up_change(ego, t)
            self._go_around(ego)
            self._slip_past(ego)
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

    def _slip_past(self, ego):
        """Nose to nose with a standing vehicle that is only partly in our way, each waiting for the other: look for
        a line up to 1.2 m to the side (2 m inside a junction) that clears everything standing there, and creep along it."""
        def in_way(planner, tr):
            r = planner._object(tr, self.s, 0.0)
            return r is not None and r[0] == "stop"
        still = [tr for tr in self.tracks if tr.cls != "ped" and tr.hits >= 10 and np.hypot(*tr.vel) < 0.4
                 and np.hypot(*(np.asarray(tr.pos) - ego.pos)) < 14.0]
        blocking = [tr for tr in still if in_way(self.speed, tr)] if ego.speed < 0.2 else []
        self._t_stuck = self._t_stuck + self.plan_period if blocking else 0.0
        if self._t_stuck < 5.0:
            return
        self._t_stuck = 0.0                                 # (if there is no way now, look again in 5 s)
        P = self.path
        far = max(float(P.s[P.tree.query(np.asarray(tr.pos))[1]]) + tr.length / 2 for tr in blocking) + 1.0
        inside = any(a - 3.0 < self.s < b for a, b, _ in P.junctions)
        for off, ramp in ((o, r) for o in (0.0, 0.4, -0.4, 0.8, -0.8, 1.2, -1.2) + ((1.6, -1.6, 2.0, -2.0) if inside else ())
                          for r in (5.0, 3.0)):
            q = P.shifted(self.s + 0.5, far, off, ramp)
            t_end = self.world.t + 25.0
            new = SpeedPlanner(q, car=self.world.ego.p)
            if not rehearse(ego, self.world.ego.p, q, still):
                continue
            new.cleared = [(np.array(tr.pos), t_end) for tr in still]
            for a in ("stopped_at", "holds", "passed", "prev_acc", "prev_t", "stand_off", "patient"):
                setattr(new, a, getattr(self.speed, a))
            new.holds = {}
            self.path, self.speed = q, new
            return

    def _go_around(self, ego):
        """A vehicle that stands in our lane without a reason (no red light, nobody crossing) has probably broken
        down: once it has not moved for a while, leave the lane for the next one and find a new way from there."""
        w, rm = self.world, self.map
        lid, s = w.ego_lane
        ln, s = rm.lanes[lid], float(s)
        if self._around is not None or ln.kind != "lane" or ego.speed > 0.3:
            return
        hl = self.speed.half_len
        still = []                                          # (lane, s along it, track) of everything standing
        for tr in self.tracks:
            if tr.cls != "ped" and np.hypot(*tr.vel) < 0.5:
                for i in (lid, ln.left, ln.right):
                    if i >= 0:
                        d = np.hypot(*(rm.lanes[i].pts - np.asarray(tr.pos)).T)
                        if d.min() < 1.6:
                            still.append((i, float(rm.lanes[i].s[int(d.argmin())]), tr))
        ahead = [x for x in still if x[0] == lid and 0.0 < x[1] - x[2].length / 2 - s - hl < 14.0]
        if not ahead:
            self._blocker = None
            return
        _, sb, tr = min(ahead, key=lambda x: x[1])
        pos = np.asarray(tr.pos)
        if self._blocker is None or np.hypot(*(self._blocker[0] - pos)) > 1.5:
            self._blocker = [pos, 0.0]
        # it may be the end of a queue at the light, which takes a while to get going once it is green; but so far
        # from the line that is unlikely (and if the next lane is standing too, we do not move over anyway)
        to_line = max(0.0, ln.length - sb) if ln.control in ("signal", "stop") else 1e9
        if to_line > 60.0 or (ln.control == "signal" and self.light(lid) == "G"):
            self._blocker[1] += self.plan_period
        if self._blocker[1] < (8.0 if to_line > 60.0 else 6.0 + 0.25 * to_line):
            return
        if sb - tr.length / 2 - s - hl < 4.5 or s + 14.0 > 0.95 * ln.length:
            return                                          # too close to steer out, or no road left to do it on
        for c in rm.crosswalks:                             # it may be letting someone cross whom we cannot see
            if self._blocker[1] > 25.0 and not any(q.cls == "ped" and np.hypot(*(np.asarray(q.pos) - c.xy)) < c.half_width + 5.0
                                                   for q in self.tracks):
                continue                                    # nobody takes that long
            if lid in c.lanes and -3.0 < float(ln.s[int(np.hypot(*(ln.pts - c.xy).T).argmin())]) - sb < 12.0:
                return
        best, back, out = None, sb + tr.length / 2 + 8.0, (s + 0.5, 12.0)
        for nb in (ln.left, ln.right):
            if nb < 0 or any(i == nb and -3.0 < x - s < 24.0 for i, x, _ in still):
                continue
            ours = self.path.lanes[self.path.lanes.index(lid) + 1:] if lid in self.path.lanes else []
            if ours and rm.lanes[ours[0]].kind == "connector" and back + 20.0 < ln.length - ln.stop_back - 5.0:
                best = (0.0, [lid, nb, lid] + ours, [out, (back, 20.0)])            # past it and back in again
                break
            for nxt in rm.lanes[nb].succ:
                r = route(rm, (nxt, 0.0), self.goal)
                if r is not None:
                    cost = sum(rm.lanes[i].length for i in r)
                    if best is None or cost < best[0]:
                        best = (cost, [lid, nb] + r, [out])
        if best is None:
            return
        self._follow(best[1], max(0.0, s - 6.0), spans=best[2])
        self._around, self._blocker, self.speed.patient = lid, None, True
        self.reroutes += len(best[2]) == 1

    def _follow(self, lanes, s_start, change_from=0.0, spans=None):
        old = self.speed
        self.path = RefPath(self.map, lanes, s_start=s_start, change_from=change_from, spans=spans)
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
        self._around = None
        self.reroutes += 1

    @property
    def done(self):
        return self.path.length - self.s < 4.0 and self.world.ego.speed < 0.3
