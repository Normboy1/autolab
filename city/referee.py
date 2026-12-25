"""Rules and scoring for the ego car, in the style of the CARLA Leaderboard driving score.

Driving score = route completion x product of infraction penalties:
  collision with a pedestrian 0.50, with a vehicle 0.60, red light 0.70, stop sign 0.80
(CARLA Leaderboard 1.0 coefficients). Also recorded: speeding time, off-lane time, peak lateral
acceleration and jerk, minimum time-to-collision and distance to pedestrians.
"""
from __future__ import annotations

import math

import numpy as np

from .world import signal_state

PENALTY = {"collision_ped": 0.50, "collision_car": 0.60, "collision_static": 0.65, "red_light": 0.70,
           "stop_sign": 0.80, "off_road": 0.80}
_STATIC = {}


def _rect(pos, h, L, W):
    c, s = math.cos(h), math.sin(h)
    loc = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
    return pos + loc @ np.array([[c, s], [-s, c]])


def _overlap(A, B):
    """Separating-axis test for two convex quads."""
    for P in (A, B):
        for i in range(4):
            e = P[(i + 1) % 4] - P[i]
            n = np.array([-e[1], e[0]])
            a, b = A @ n, B @ n
            if a.max() < b.min() or b.max() < a.min():
                return False
    return True


class Referee:
    def __init__(self, world, path):
        self.w, self.path = world, path
        self.events = []
        self.colliding = set()
        self.prev_lane = world.ego_lane[0]
        self.min_speed_on_lane = {}
        self.t_speeding = self.t_offlane = self.t_total = 0.0
        self.max_lat = self.max_jerk = 0.0
        self.jerks = []
        self.max_lat_dev = 0.0
        self.min_ped_dist = 1e9
        self._a_prev = None
        self._v_prev = None
        self.s_max = 0.0
        self.s_first = 0.0             # where on the current path we joined it
        self.done_before = 0.0          # share of the trip done when the driver last chose another way
        self.idx = None
        from .camera import GroundMap, G_ROAD, G_WHITE, G_YELLOW
        from .perception import StaticMap
        key = id(world.map)
        if key not in _STATIC:
            _STATIC[key] = (StaticMap(world.map, res=0.25, dilate=0.25), GroundMap(world.map))
        self.bmap, self.gmap = _STATIC[key]
        self.road_cls = np.array([G_ROAD, G_WHITE, G_YELLOW])
        self.in_building = self.off_road = False

    def reroute(self, path):
        self.done_before += (1.0 - self.done_before) * self._share()
        self.path, self.idx = path, None
        self.s_first = self.s_max = path.project(self.w.ego.pos)[1]      # nothing is credited for replanning itself

    def _share(self):
        return min(1.0, max(0.0, (self.s_max - self.s_first) / max(self.path.length - 4.0 - self.s_first, 1.0)))

    def step(self, dt):
        w, ego = self.w, self.w.ego
        self.t_total += dt
        # collisions
        A = ego.corners()
        for a in w.actors():
            if np.hypot(*(a["pos"] - ego.pos)) > 8:
                continue
            if a["kind"] == "ped":
                self.min_ped_dist = min(self.min_ped_dist, float(self._dist_rect(a["pos"], A)))
            B = _rect(a["pos"], a["heading"], a["size"][0], a["size"][1])
            hit = _overlap(A, B)
            key = (a["kind"], a["id"])
            if hit and key not in self.colliding:
                self.colliding.add(key)
                self._event("collision_" + a["kind"], id=a["id"], speed=round(ego.speed, 2))
            elif not hit:
                self.colliding.discard(key)
        # buildings and leaving the road (all four corners off the carriageway)
        hitb = bool(self.bmap.contains(A).any())
        if hitb and not self.in_building:
            self._event("collision_static", speed=round(ego.speed, 2))
        self.in_building = hitb
        off = not np.isin(self.gmap.lookup(np.vstack([A, ego.pos[None]])), self.road_cls).any()
        if off and not self.off_road:
            self._event("off_road", speed=round(ego.speed, 2))
        self.off_road = off
        # lane transitions: red lights and stop signs
        lid, s = w.ego_lane
        ln = w.map.lanes[lid]
        if ln.kind == "lane":
            self.min_speed_on_lane[lid] = min(self.min_speed_on_lane.get(lid, 1e9),
                                              ego.speed if ln.length - s < 8 + ln.stop_back else 1e9)
        if lid != self.prev_lane:
            pl = w.map.lanes[self.prev_lane]
            if pl.kind == "lane" and ln.kind == "connector" and lid in pl.succ:
                if pl.control == "signal" and signal_state(w.map, pl.id, w.t) == "R":
                    self._event("red_light", lane=pl.id)
                if pl.control == "stop" and self.min_speed_on_lane.get(pl.id, 1e9) > 0.5:
                    self._event("stop_sign", lane=pl.id, min_speed=round(self.min_speed_on_lane.get(pl.id), 2))
            self.prev_lane = lid
        # route progress, speeding, lane keeping
        i, sp, lat = self.path.project(ego.pos, self.idx)
        self.idx = i
        self.s_max = max(self.s_max, sp)
        if ego.speed > 1.1 * self.path.limit[i] + 0.5:
            self.t_speeding += dt
        if abs(lat) > 1.5:
            self.t_offlane += dt
        self.max_lat_dev = max(self.max_lat_dev, abs(lat))
        a_lat = abs(ego.speed * ego.x[5])
        self.max_lat = max(self.max_lat, a_lat)
        if self._v_prev is not None:
            a = (ego.speed - self._v_prev) / dt
            if self._a_prev is not None:
                self.max_jerk = max(self.max_jerk, abs(a - self._a_prev) / dt)
                self.jerks.append(abs(a - self._a_prev) / dt)
            self._a_prev = a
        self._v_prev = ego.speed

    @staticmethod
    def _dist_rect(p, R):
        c = R.mean(0)
        e1, e2 = R[1] - R[0], R[3] - R[0]
        L, W = np.hypot(*e1), np.hypot(*e2)
        u, v = e1 / L, e2 / W
        d = p - c
        dx = max(abs(d @ u) - L / 2, 0)
        dy = max(abs(d @ v) - W / 2, 0)
        return math.hypot(dx, dy)

    def _event(self, kind, **kw):
        self.events.append(dict(kind=kind, t=round(self.w.t, 2), **kw))

    def result(self):
        completion = self.done_before + (1.0 - self.done_before) * self._share()
        pen = 1.0
        for e in self.events:
            pen *= PENALTY.get(e["kind"], 1.0)
        return dict(completion=round(completion, 4), penalty=round(pen, 4),
                    driving_score=round(completion * pen, 4),
                    infractions=self.events, time=round(self.t_total, 1),
                    route_m=round(self.path.length, 1),
                    speeding_s=round(self.t_speeding, 1), offlane_s=round(self.t_offlane, 1),
                    max_lat_accel=round(float(self.max_lat), 2), max_jerk=round(self.max_jerk, 1),
                    jerk_p99=round(float(np.percentile(self.jerks, 99)), 2) if self.jerks else None,
                    max_lane_dev=round(self.max_lat_dev, 2),
                    min_ped_dist=round(self.min_ped_dist, 2) if self.min_ped_dist < 1e8 else None)
