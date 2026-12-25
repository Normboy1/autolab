"""The simulated city: traffic signals, background traffic, pedestrians, the ego car, and the rules.

Background cars are scripted (they see ground truth): they follow lanes on random routes with the
Intelligent Driver Model (Treiber et al. 2000), stop for red and yellow lights, stop at stop signs, wait
for crossing traffic inside junctions (connector conflict sets), and yield to pedestrians.
Pedestrians cross at the OSM crosswalks; they wait at the kerb while a car is close and moving, except
"jaywalkers" (scenario option), who step out regardless.

The ego car is a CommonRoad single-track BMW 320i driven by whatever driver is plugged in. The world
checks it against the rules: collisions, red lights, stop signs, speeding, leaving the road.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .roadmap import RoadMap
from .vehicle import Vehicle

GREEN, YELLOW, ALL_RED = 24.0, 3.5, 2.0
CYCLE = 2 * (GREEN + YELLOW + ALL_RED)
CAR_L, CAR_W, CAR_H = 4.6, 1.85, 1.5
PED_R, PED_H = 0.3, 1.75


def signal_state(rmap: RoadMap, lane_id: int, t: float) -> str:
    """'G', 'Y' or 'R' for the signal at the end of a lane ('G' if the lane has no signal)."""
    ln = rmap.lanes[lane_id]
    if ln.control != "signal":
        return "G"
    tc = (t + rmap.junctions[ln.node].offset) % CYCLE
    start = 0.0 if ln.phase == 0 else CYCLE / 2
    u = (tc - start) % CYCLE
    return "G" if u < GREEN else ("Y" if u < GREEN + YELLOW else "R")


def path_ahead(rmap, lanes, s0, dist):
    """Polyline of a lane sequence from s0 on the first lane, ~dist metres long, every ~1 m.
    Returns points (n,2), cumulative s (n,), and [(s_at_start_of_lane, lane_id), ...]."""
    pts, ss, marks = [], [], []
    acc = 0.0
    for k, lid in enumerate(lanes):
        ln = rmap.lanes[lid]
        a = s0 if k == 0 else 0.0
        n = max(2, int((ln.length - a) / 1.0) + 2)
        sl = np.linspace(a, ln.length, n)
        p, _ = ln.at(sl)
        marks.append((acc, lid))
        pts.append(p)
        ss.append(acc + sl - a)
        acc += ln.length - a
        if acc >= dist:
            break
    return np.vstack(pts), np.concatenate(ss), marks


@dataclass
class Npc:
    id: int
    lane: int
    s: float
    v: float
    v0_scale: float
    plan: list = field(default_factory=list)       # upcoming lanes after the current one
    stopped_for: int = -1                          # lane whose stop line we have stopped at
    stop_clock: float = 0.0
    color: int = 0

    def pose(self, rmap):
        p, h = rmap.lanes[self.lane].at(self.s)
        return p, float(h)


@dataclass
class Pedestrian:
    id: int
    cw: int                     # crosswalk index
    u: float                    # position across the road [m], from -(hw+2) to +(hw+2)
    direction: int
    speed: float
    jaywalker: bool = False
    waiting: float = 0.0
    pos: np.ndarray = None

    def update_pos(self, rmap):
        c = rmap.crosswalks[self.cw]
        n = np.array([-math.sin(c.heading), math.cos(c.heading)])
        self.pos = c.xy + n * self.u


class World:
    def __init__(self, rmap: RoadMap, n_cars=40, ped_rate=1 / 45.0, max_peds=40, jaywalk_prob=0.0,
                 seed=0):
        self.map = rmap
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.npcs: list[Npc] = []
        self.peds: list[Pedestrian] = []
        self.ped_rate, self.max_peds, self.jaywalk_prob = ped_rate, max_peds, jaywalk_prob
        self._next_id = 1
        self.ego: Vehicle | None = None
        self.ego_lane = (-1, 0.0)
        self.occupancy: dict[int, set] = {}
        self._by_lane = {}
        self.events: list[dict] = []
        self.lanes_ok = [ln.id for ln in rmap.lanes if ln.kind == "lane" and ln.length > 15 and ln.succ]
        for _ in range(n_cars):
            self._spawn_npc()

    # ------------------------------------------------------------------ spawning
    def _spawn_npc(self, avoid=None):
        for _ in range(50):
            lid = int(self.rng.choice(self.lanes_ok))
            ln = self.map.lanes[lid]
            s = float(self.rng.uniform(2.0, ln.length - 2.0))
            p, _ = ln.at(s)
            if self._clear(p, 10.0) and (avoid is None or np.hypot(*(p - avoid)) > 40):
                n = Npc(self._next_id, lid, s, float(ln.speed_limit * 0.6), float(self.rng.uniform(0.85, 1.05)),
                        color=int(self.rng.integers(0, 8)))
                self._next_id += 1
                self._extend_plan(n)
                self.npcs.append(n)
                return n
        return None

    def _clear(self, p, r):
        for n in self.npcs:
            if np.hypot(*(n.pose(self.map)[0] - p)) < r:
                return False
        if self.ego is not None and np.hypot(*(self.ego.pos - p)) < r:
            return False
        return True

    def _extend_plan(self, n: Npc):
        last = n.plan[-1] if n.plan else n.lane
        while len(n.plan) < 4:
            succ = self.map.lanes[last].succ
            if not succ:
                break
            last = int(self.rng.choice(succ))
            n.plan.append(last)

    def spawn_ego(self, lane_id, s=5.0, v=0.0, **kw):
        p, h = self.map.lanes[lane_id].at(s)
        self.npcs = [n for n in self.npcs if np.hypot(*(n.pose(self.map)[0] - p)) > 15]
        self.peds = [q for q in self.peds if np.hypot(*(q.pos - p)) > 10]
        cls = kw.pop("vehicle_cls", Vehicle)
        self.ego = cls(p[0], p[1], float(h), v, **kw)
        self.ego_lane = (lane_id, s)
        return self.ego

    # ------------------------------------------------------------------ ground truth for sensors
    def actors(self):
        """Ground-truth list of dicts: kind, id, pos, heading, vel, size (l, w, h)."""
        out = []
        for n in self.npcs:
            p, h = n.pose(self.map)
            out.append(dict(kind="car", id=n.id, pos=p, heading=h, vel=n.v * np.array([math.cos(h), math.sin(h)]),
                            size=(CAR_L, CAR_W, CAR_H), color=n.color))
        for q in self.peds:
            c = self.map.crosswalks[q.cw]
            hn = c.heading + (math.pi / 2 if q.direction > 0 else -math.pi / 2)
            moving = q.waiting <= 0 and abs(q.u) < c.half_width + 2.0
            v = q.speed if moving else 0.0
            out.append(dict(kind="ped", id=q.id, pos=q.pos.copy(), heading=hn,
                            vel=v * np.array([math.cos(hn), math.sin(hn)]), size=(0.5, 0.5, PED_H)))
        return out

    # ------------------------------------------------------------------ stepping
    def step(self, dt, steer_cmd=0.0, accel_cmd=0.0):
        self.t += dt
        if self.ego is not None:
            self.ego.step(steer_cmd, accel_cmd, dt, substeps=max(1, int(round(dt / 0.01))))
            lid, s = self.ego_lane
            # keep the ego's lane estimate continuous: try the current lane and its successors first
            self.ego_lane = self._track_lane(self.ego.pos, self.ego.heading, lid)
        self._occupancy()
        self._step_peds(dt)
        self._step_npcs(dt)

    def _track_lane(self, p, h, lid):
        cand = [lid] + (self.map.lanes[lid].succ if lid >= 0 else [])
        cand += [x for c in list(cand) for x in self.map.lanes[c].succ] if lid >= 0 else []
        best = None
        for c in cand:
            ln = self.map.lanes[c]
            d = np.hypot(*(ln.pts - p).T)
            i = int(np.argmin(d))
            if d[i] < 2.5:
                score = d[i] + (0 if c == lid else 0.3)
                if best is None or score < best[0]:
                    best = (score, c, float(ln.s[i]))
        if best is None:
            c, s = self.map.nearest_lane(p, h, kind=None)
            return c, s
        return best[1], best[2]

    def _occupancy(self):
        by = {}
        for n in self.npcs:
            by.setdefault(n.lane, []).append((n.id, n.s, n.v))
        if self.ego is not None and self.ego_lane[0] >= 0:
            by.setdefault(self.ego_lane[0], []).append((0, self.ego_lane[1], self.ego.speed))
        self._by_lane = by
        occ = {}
        for n in self.npcs:
            if self.map.lanes[n.lane].kind == "connector":
                occ.setdefault(n.lane, set()).add(n.id)
        if self.ego is not None:
            lid = self.ego_lane[0]
            if lid >= 0 and self.map.lanes[lid].kind == "connector":
                occ.setdefault(lid, set()).add(0)
        self.occupancy = occ

    def _conflict_busy(self, conn, me):
        """A connector may not be entered while it or a conflicting one is occupied; left turns and
        stop/yield approaches also give way to vehicles arriving on conflicting approaches."""
        rm = self.map
        for c in [conn] + rm.lanes[conn].conflicts:
            ids = self.occupancy.get(c, set())
            if ids - {me}:
                return True
        cn = rm.lanes[conn]
        mine = rm.lanes[cn.pred[0]] if cn.pred else None
        # merges (two connectors into the same lane): first come, first served
        if mine is not None:
            d_me = next((mine.length - s_ for (sid, s_, v_) in self._by_lane.get(mine.id, ()) if sid == me), None)
            for cc in cn.conflicts:
                if rm.lanes[cc].succ != cn.succ:
                    continue
                for pl in rm.lanes[cc].pred:
                    if pl == mine.id:
                        continue
                    for (sid, s_, v_) in self._by_lane.get(pl, ()):
                        d_o = rm.lanes[pl].length - s_
                        if sid != me and d_me is not None and d_o < d_me + 3.0 and d_o < 25.0:
                            return True
        if mine is None or not (cn.turn == "L" or mine.control in ("stop", "yield")):
            return False
        for cc in cn.conflicts:
            for pl in rm.lanes[cc].pred:
                other = rm.lanes[pl]
                if other.control == "signal" and signal_state(rm, pl, self.t) == "R":
                    continue
                if mine.control == "none" and other.control in ("stop", "yield"):
                    continue
                if cn.turn == "L" and mine.control == "signal" and rm.lanes[cc].turn == "L":
                    continue                       # opposing left turns pass each other
                for (sid, s_, v_) in self._by_lane.get(pl, ()):
                    if sid == me:
                        continue
                    d = other.length - s_
                    if (v_ > 1.0 and d / v_ < 4.5) or (d < 6.0 and v_ > 0.3):
                        return True
        return False

    def _step_peds(self, dt):
        if len(self.peds) < self.max_peds and self.map.crosswalks:
            n_new = self.rng.poisson(self.ped_rate * dt * len(self.map.crosswalks))
            for _ in range(n_new):
                cw = int(self.rng.integers(len(self.map.crosswalks)))
                c = self.map.crosswalks[cw]
                d = int(self.rng.choice([-1, 1]))
                q = Pedestrian(self._next_id, cw, -d * (c.half_width + 2.0), d, float(self.rng.uniform(1.1, 1.6)),
                               jaywalker=bool(self.rng.random() < self.jaywalk_prob))
                self._next_id += 1
                q.update_pos(self.map)
                self.peds.append(q)
        cars = [n.pose(self.map)[0] for n in self.npcs] + ([self.ego.pos] if self.ego is not None else [])
        speeds = [n.v for n in self.npcs] + ([self.ego.speed] if self.ego is not None else [])
        poses = [n.pose(self.map) for n in self.npcs] + ([(self.ego.pos, self.ego.heading)] if self.ego is not None else [])
        keep = []
        for q in self.peds:
            c = self.map.crosswalks[q.cw]
            on_kerb = abs(q.u) >= c.half_width
            if on_kerb and q.direction * q.u < 0 and not q.jaywalker:
                # wait at the kerb while a moving car is close
                danger = any(np.hypot(*(p - c.xy)) < 6 + 2.5 * v and v > 1.0 for p, v in zip(cars, speeds))
                if danger:
                    q.waiting = 0.5
            if q.waiting <= 0 and on_kerb and q.direction * q.u < 0:   # do not step into a car on the crossing
                nx = q.pos + q.direction * 0.8 * np.array([-math.sin(c.heading), math.cos(c.heading)])
                for (cp, ch) in poses:
                    if np.hypot(*(cp - nx)) < 4.0:
                        d = nx - cp
                        lx = abs(d[0] * math.cos(ch) + d[1] * math.sin(ch))
                        ly = abs(-d[0] * math.sin(ch) + d[1] * math.cos(ch))
                        if lx < CAR_L / 2 + 0.4 and ly < CAR_W / 2 + 0.4:
                            q.waiting = 0.3
                            break
            if q.waiting > 0:
                q.waiting -= dt
            else:
                q.u += q.direction * q.speed * dt
            q.update_pos(self.map)
            if q.direction * q.u < c.half_width + 2.0 + 1e-9:
                keep.append(q)
        self.peds = keep

    def _step_npcs(self, dt):
        rm = self.map
        others = [(n.id, n.pose(rm)[0]) for n in self.npcs]
        if self.ego is not None:
            others.append((0, self.ego.pos))
        ids = np.array([o[0] for o in others])
        P = np.array([o[1] for o in others]) if others else np.zeros((0, 2))
        Q = np.array([q.pos for q in self.peds]) if self.peds else np.zeros((0, 2))
        removed = []
        for n in self.npcs:
            ln = rm.lanes[n.lane]
            v0 = ln.speed_limit * n.v0_scale
            pts, ss, marks = path_ahead(rm, [n.lane] + n.plan, n.s, 60.0)
            gap, vlead = 1e9, 0.0
            # vehicles and pedestrians in the corridor ahead
            if len(P):
                d = np.hypot(P[:, None, 0] - pts[None, :, 0], P[:, None, 1] - pts[None, :, 1])
                k = np.argmin(d, axis=1)
                dmin = d[np.arange(len(P)), k]
                hit = (dmin < 2.4) & (ids != n.id) & (ss[k] > 0.5)
                for i in np.nonzero(hit)[0]:
                    g = ss[k[i]] - CAR_L
                    if g < gap:
                        gap = g
                        vlead = self.ego.speed if ids[i] == 0 else next((o.v for o in self.npcs if o.id == ids[i]), 0)
            if len(Q):
                d = np.hypot(Q[:, None, 0] - pts[None, :, 0], Q[:, None, 1] - pts[None, :, 1])
                k = np.argmin(d, axis=1)
                hit = d[np.arange(len(Q)), k] < 2.4
                for i in np.nonzero(hit)[0]:
                    gap, vlead = min(gap, ss[k[i]] - CAR_L / 2 - 1.5), 0.0
            # stop lines: the end of the current lane (and the next lane, if it is short)
            for s_start, lid in marks:
                L = rm.lanes[lid]
                if L.kind != "lane" or not L.succ:
                    continue
                s_line = s_start + (L.length - L.stop_back - (n.s if lid == n.lane else 0.0))
                if s_line > 50:
                    break
                dist = s_line - CAR_L / 2
                nxt = n.plan[0] if lid == n.lane and n.plan else None
                must_stop = False
                if L.control == "signal":
                    st = signal_state(rm, lid, self.t)
                    must_stop = st == "R" or (st == "Y" and dist > n.v**2 / (2 * 3.5))
                elif L.control in ("stop", "yield") and lid == n.lane:
                    if n.stopped_for != lid:
                        must_stop = True
                        if dist < 3.0 and n.v < 0.3:
                            n.stop_clock += dt
                            if n.stop_clock > (1.0 if L.control == "stop" else 0.2):
                                n.stopped_for = lid
                                n.stop_clock = 0.0
                if lid == n.lane and nxt is not None and not must_stop and dist < 8.0:
                    if self._conflict_busy(nxt, n.id):
                        must_stop = True
                    elif dist < 5.0:                       # committed: reserve the connector
                        self.occupancy.setdefault(nxt, set()).add(n.id)
                if must_stop:
                    gap, vlead = min(gap, dist), 0.0
                    break
            # IDM
            s0, T, a, b = 2.0, 1.3, 1.6, 2.2
            s_star = s0 + max(0.0, n.v * T + n.v * (n.v - vlead) / (2 * math.sqrt(a * b)))
            acc = a * (1 - (n.v / max(v0, 0.1)) ** 4 - (s_star / max(gap, 0.1)) ** 2)
            acc = max(acc, -8.0)
            n.v = max(0.0, n.v + acc * dt)
            n.s += n.v * dt
            while n.s > rm.lanes[n.lane].length:
                n.s -= rm.lanes[n.lane].length
                if not n.plan:
                    removed.append(n)
                    break
                if rm.lanes[n.lane].control in ("stop", "yield"):
                    n.stopped_for = -1
                n.lane = n.plan.pop(0)
                self._extend_plan(n)
                if rm.lanes[n.lane].kind == "connector":
                    self.occupancy.setdefault(n.lane, set()).add(n.id)
        for n in removed:
            self.npcs.remove(n)
            self._spawn_npc(avoid=self.ego.pos if self.ego is not None else None)
