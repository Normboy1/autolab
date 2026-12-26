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
from dataclasses import dataclass, field, replace

import numpy as np

from .roadmap import RoadMap
from .vehicle import Vehicle

GREEN, YELLOW, ALL_RED = 24.0, 3.5, 2.0
CYCLE = 2 * (GREEN + YELLOW + ALL_RED)
CAR_L, CAR_W, CAR_H = 4.6, 1.85, 1.5
PED_R, PED_H = 0.3, 1.75
# mixed traffic: (share, (length, width, height))
VEHICLES = [(0.55, (CAR_L, CAR_W, CAR_H)), (0.28, (5.1, 2.0, 1.85)), (0.08, (6.8, 2.2, 2.6)), (0.05, (12.0, 2.55, 3.1)),
            (0.04, (2.2, 0.8, 1.6))]        # cars, SUVs and pickups, box trucks, buses, motorcycles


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
    size: tuple = (CAR_L, CAR_W, CAR_H)
    T: float = 1.3                                 # headway this driver keeps [s]
    a: float = 1.6
    lat: float = 0.0                               # sideways offset during a lane change (+ left)
    vlat: float = 0.0
    prev: int = -1                                 # the lane it came from
    _key: tuple = None                             # pose cache
    _pose: tuple = None
    by: int | None = None                          # the car it is waiting for
    stuck: float = 0.0                             # how long it has stood behind another lane's standing car [s]
    squeeze: float = 0.0                           # until when it squeezes past those

    let_in: float = 0.0                            # how long it has held back for our blinking car [s]

    def pose(self, rmap):
        key = (self.lane, self.s, self.lat, self.vlat, self.v if self.lat else 0.0)
        if self._key != key:
            self._key, self._pose = key, self._find(rmap)
        return self._pose

    def _on_path(self, rmap, ds):
        s, L = self.s + ds, rmap.lanes[self.lane].length
        if s < 0 and self.prev >= 0:
            return rmap.lanes[self.prev].at(max(0.0, rmap.lanes[self.prev].length + s))[0]
        if s > L and self.plan:
            return rmap.lanes[self.plan[0]].at(s - L)[0]
        return rmap.lanes[self.lane].at(s)[0]

    def _find(self, rmap):
        p, h = rmap.lanes[self.lane].at(self.s)
        h = float(h)
        if self.size[0] > 6.0:                         # long vehicles: both axles stay on the lane, the tail cuts in
            f, r = self._on_path(rmap, 0.3 * self.size[0]), self._on_path(rmap, -0.3 * self.size[0])
            if np.hypot(*(f - r)) > 0.3 * self.size[0]:
                p, h = (f + r) / 2, math.atan2(f[1] - r[1], f[0] - r[0])
        if self.lat:
            p = p + self.lat * np.array([-math.sin(h), math.cos(h)])
            h += math.atan2(self.vlat, max(self.v, 1.0))
        return p, h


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
    side: float = 0.0           # steps this far along the road to get round a car on the crossing
    held: bool = False          # on the kerb, kept there by a car standing on the crossing

    def update_pos(self, rmap):
        c = rmap.crosswalks[self.cw]
        n = np.array([-math.sin(c.heading), math.cos(c.heading)])
        self.pos = c.xy + n * self.u + np.array([n[1], -n[0]]) * self.side


class World:
    def __init__(self, rmap: RoadMap, n_cars=40, ped_rate=1 / 45.0, max_peds=40, jaywalk_prob=0.0,
                 seed=0, bubble=None, focus=None, lane_changes=False, mixed=False):
        self.map = rmap
        self.n_cars, self.bubble, self.focus = n_cars, bubble, focus
        self.lane_changes, self.mixed = lane_changes, mixed
        self._fine = [ln.at(np.linspace(0, ln.length, max(2, int(ln.length) + 2)))[0] for ln in rmap.lanes]
        self._fine_s = [np.linspace(0, ln.length, max(2, int(ln.length) + 2)) for ln in rmap.lanes]
        # the signal lanes whose traffic a crosswalk interrupts: people wait for that traffic's red light
        pts = np.vstack([ln.pts for ln in rmap.lanes])
        def kerb_free(c):                              # where the kerb falls on another street nobody can wait there
            n = np.array([-math.sin(c.heading), math.cos(c.heading)]) * (c.half_width + 2.0)
            return all(np.hypot(*(pts - (c.xy + e * n)).T).min() > 1.8 for e in (1, -1))
        self._cw_ok = [i for i, c in enumerate(rmap.crosswalks) if kerb_free(c)]
        self._cw_signal = [[i for i in c.lanes if rmap.lanes[i].control == "signal"
                            and np.hypot(*(rmap.lanes[i].pts[-1] - c.xy)) < 25.0] for c in rmap.crosswalks]
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.npcs: list[Npc] = []
        self.peds: list[Pedestrian] = []
        self.ped_rate, self.max_peds, self.jaywalk_prob = ped_rate, max_peds, jaywalk_prob
        self._next_id = 1
        self.ego: Vehicle | None = None
        self.ego_lane = (-1, 0.0)
        self.occupancy: dict[int, set] = {}
        self.blinker = None                        # the neighbouring lane our car signals it wants to move into
        self._by_lane = {}
        self._next_lane = {}            # where each background car goes next
        self.events: list[dict] = []
        self.lanes_ok = [ln.id for ln in rmap.lanes if ln.kind == "lane" and ln.length > 15 and ln.succ]
        for _ in range(n_cars):
            self._spawn_npc()

    # ------------------------------------------------------------------ spawning
    def _spawn_npc(self, avoid=None):
        for _ in range(80):
            lid = int(self.rng.choice(self.lanes_ok))
            ln = self.map.lanes[lid]
            s = float(self.rng.uniform(2.0, max(3.0, ln.length - ln.stop_back - (8.0 if self.mixed else 3.0))))
            p, _ = ln.at(s)
            if self.bubble and self.focus is not None:
                far = np.hypot(*(p - self.focus))
                if far > self.bubble or (self.ego is not None and far < 120.0):
                    continue                          # appear out of sight, never next to us
            if self._clear(p, 14.0 if self.mixed else 10.0) and (avoid is None or np.hypot(*(p - avoid)) > 40):
                n = Npc(self._next_id, lid, s, float(ln.speed_limit * 0.6), float(self.rng.uniform(0.85, 1.05)),
                        color=int(self.rng.integers(0, 8)))
                self._next_id += 1
                if self.mixed:                        # other sizes, other tempers
                    n.size = VEHICLES[self.rng.choice(len(VEHICLES), p=[v[0] for v in VEHICLES])][1]
                    n.T, n.a = float(self.rng.uniform(0.8, 1.7)), float(self.rng.uniform(1.2, 2.2))
                    n.v0_scale = float(self.rng.uniform(0.85, 1.2))
                    if n.size[0] > 6:
                        n.v0_scale, n.a = 0.85, 1.0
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
            if n.size[0] > 10:                        # buses keep straight on
                succ = [c for c in succ if self.map.lanes[c].turn == "S"] or succ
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
                            size=n.size, color=n.color))
        for q in self.peds:
            c = self.map.crosswalks[q.cw]
            hn = c.heading + (math.pi / 2 if q.direction > 0 else -math.pi / 2)
            moving = q.waiting <= 0 and abs(q.u) < c.half_width + 2.0
            v = q.speed if moving else 0.0
            out.append(dict(kind="ped", id=q.id, pos=q.pos.copy(), heading=hn,
                            vel=v * np.array([math.cos(hn), math.sin(hn)]), size=(0.5, 0.5, PED_H)))
        return out

    # ------------------------------------------------------------------ stepping
    def _sizes(self):
        return [n.size[:2] for n in self.npcs] + ([(self.ego.p.length, self.ego.p.width)] if self.ego is not None else [])

    def step(self, dt, steer_cmd=0.0, accel_cmd=0.0):
        self.t += dt
        if self.ego is not None:
            self.ego.step(steer_cmd, accel_cmd, dt, substeps=max(1, int(round(dt / 0.01))))
            lid, s = self.ego_lane
            # keep the ego's lane estimate continuous: try the current lane and its successors first
            self.ego_lane = self._track_lane(self.ego.pos, self.ego.heading, lid)
        if self.bubble:
            if self.ego is not None:
                self.focus = self.ego.pos.copy()
            self.npcs = [n for n in self.npcs if np.hypot(*(n.pose(self.map)[0] - self.focus)) < self.bubble + 20]
            if len(self.npcs) < self.n_cars:
                self._spawn_npc()
            self.peds = [q for q in self.peds if np.hypot(*(q.pos - self.focus)) < self.bubble]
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
        self._next_lane = {n.id: n.plan[0] for n in self.npcs if n.plan}
        occ = {}
        for n in self.npcs:
            if self.map.lanes[n.lane].kind == "connector":
                occ.setdefault(n.lane, set()).add(n.id)
            if n.plan and self.map.lanes[n.lane].length - n.s < n.size[0] / 2:   # its nose is in the junction
                occ.setdefault(n.plan[0], set()).add(n.id)
        if self.ego is not None:
            lid = self.ego_lane[0]
            if lid >= 0 and self.map.lanes[lid].kind == "connector":
                occ.setdefault(lid, set()).add(0)
        self.occupancy = occ

    def _conflict_busy(self, conn, me):
        """A connector may not be entered while it or a conflicting one is occupied; left turns and
        stop/yield approaches also give way to vehicles arriving on conflicting approaches."""
        rm = self.map
        cn = rm.lanes[conn]
        for c in cn.conflicts:                 # (cars ahead on our own connector are simply followed)
            if self.occupancy.get(c, set()) - {me}:
                return True
        if rm.junctions[cn.node].control == "signal" and cn.succ:      # do not block the box
            out = [(s_, v_) for (sid, s_, v_) in self._by_lane.get(cn.succ[0], ()) if sid != me]
            if out and min(out)[0] < 9.0 and min(out)[1] < 1.0:
                return True
            if any(v_ < 0.5 for (sid, s_, v_) in self._by_lane.get(conn, ()) if sid != me):
                return True
        mine = rm.lanes[cn.pred[0]] if cn.pred else None
        # merges (two connectors into the same lane): first come, first served
        if mine is not None:
            d_me = next((mine.length - s_ for (sid, s_, v_) in self._by_lane.get(mine.id, ()) if sid == me), None)
            for cc in cn.conflicts:
                if rm.lanes[cc].succ != cn.succ:
                    continue
                for pl in rm.lanes[cc].pred:
                    if pl == mine.id or signal_state(rm, pl, self.t) == "R":
                        continue                   # held by its own red light: not competing for the lane
                    for (sid, s_, v_) in self._by_lane.get(pl, ()):
                        d_o = rm.lanes[pl].length - s_
                        if sid == me or d_me is None or d_o >= 25.0 or self._next_lane.get(sid, cc) != cc:
                            continue
                        # nearest first; a tie goes to the lower id, so two cars never wait for each other
                        if (round(d_o), sid) < (round(d_me), me):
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
        near = self._cw_ok
        if self.bubble and self.focus is not None:
            near = [i for i in near if np.hypot(*(self.map.crosswalks[i].xy - self.focus)) < self.bubble - 20]
        if len(self.peds) < self.max_peds and len(near):
            n_new = self.rng.poisson(self.ped_rate * dt * len(near))
            for _ in range(n_new):
                cw = int(near[int(self.rng.integers(len(near)))])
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
        sizes = self._sizes()
        keep = []
        for q in self.peds:
            c = self.map.crosswalks[q.cw]
            on_kerb = abs(q.u) >= c.half_width
            if on_kerb and q.direction * q.u < 0 and not q.jaywalker:
                # wait at the kerb while a moving car is close
                danger = any(np.hypot(*(p - c.xy)) < 6 + 2.5 * v and v > 1.0 for p, v in zip(cars, speeds))
                if danger:
                    q.waiting = 0.5
                # at a signal, wait until the traffic we cross has a red light (with time left to get over)
                if any(signal_state(self.map, i, self.t) != "R" or signal_state(self.map, i, self.t + 8.0) != "R"
                       for i in self._cw_signal[q.cw]):
                    q.waiting = 0.5
            if q.waiting <= 0:
                q.held = False
            along = np.array([math.cos(c.heading), math.sin(c.heading)])
            sidestep = 0.0
            if q.waiting <= 0 and q.direction * q.u < c.half_width:      # never walk into a car that is in the way
                nx = q.pos + q.direction * 0.8 * np.array([-math.sin(c.heading), math.cos(c.heading)])
                for (cp, ch), (cl, cwid) in zip(poses, sizes):
                    d = nx - cp
                    if np.hypot(*d) < cl / 2 + 2.0:
                        lx = d[0] * math.cos(ch) + d[1] * math.sin(ch)
                        ly = -d[0] * math.sin(ch) + d[1] * math.cos(ch)
                        if abs(lx) < cl / 2 + 0.4 and abs(ly) < cwid / 2 + 0.4:
                            if on_kerb:
                                q.waiting, q.held = 0.3, True
                            else:                      # already on the road: go round its nearer end
                                fwd = np.array([math.cos(ch), math.sin(ch)])
                                sidestep = 1.0 if lx * float(fwd @ along) >= 0 else -1.0
                            break
            if q.waiting > 0:
                q.waiting -= dt
            elif sidestep:
                q.side += sidestep * q.speed * dt
            else:
                q.u += q.direction * q.speed * dt
            q.update_pos(self.map)
            if q.direction * q.u < c.half_width + 2.0 + 1e-9:
                keep.append(q)
        self.peds = keep

    def _ahead(self, n, dist):
        """Points along the car's route ahead (every ~1 m, starting at its centre), their distance, lane marks."""
        pts, ss, marks, acc = [], [], [], 0.0
        for k, lid in enumerate([n.lane] + n.plan):
            P, sl, L = self._fine[lid], self._fine_s[lid], self.map.lanes[lid].length
            marks.append((acc, lid))
            if k == 0:
                i = int(np.searchsorted(sl, n.s, side="right"))
                pts += [self.map.lanes[lid].at(n.s)[0][None], P[i:]]
                ss += [np.zeros(1), sl[i:] - n.s]
                acc = L - n.s
            else:
                pts.append(P)
                ss.append(acc + sl)
                acc += L
            if acc >= dist:
                break
        pts, ss = np.vstack(pts), np.concatenate(ss)
        if n.lat and len(pts) > 2:                     # still moving over: the path starts beside the lane centre
            g = np.gradient(pts, axis=0)
            g /= np.maximum(np.hypot(*g.T), 1e-6)[:, None]
            w = np.clip(1.0 - ss / max(4.0, abs(n.lat) * max(n.v, 1.0)), 0.0, 1.0)
            pts = pts + (n.lat * w)[:, None] * np.c_[-g[:, 1], g[:, 0]]
        return pts, ss, marks

    def _abreast(self, n, o, pn, po):
        """Are two cars from different lanes level with each other (neither clearly ahead)?"""
        if o.lane == n.lane:
            return False
        (p, h), (q, hq) = pn, po
        d = q - p
        ahead = d[0] * math.cos(h) + d[1] * math.sin(h)
        behind = -d[0] * math.cos(hq) - d[1] * math.sin(hq)
        L = (n.size[0] + o.size[0]) / 2
        return abs(ahead) < L and behind > -L

    def _maybe_change_lane(self, n, k, C, V, S, gap, vlead, dt):
        """Move to a neighbouring lane that is faster, or now and then for no visible reason, if there is just room."""
        ln = self.map.lanes[n.lane]
        if ln.kind != "lane" or n.lat or n.v < 3.0 or n.size[0] > 10 or ln.length - n.s < 30.0 or n.s < 6.0:
            return
        blocked = gap < 25.0 and vlead < 0.7 * ln.speed_limit
        if self.rng.random() > dt * (0.5 if blocked else 0.02):
            return
        for nb in (ln.left, ln.right):
            if nb < 0:
                continue
            tl = self.map.lanes[nb]
            s_new = n.s * tl.length / max(ln.length, 1e-6)
            p, h = tl.at(s_new)
            f, left = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
            d = C - p
            lon, lat = d @ f, d @ left
            beside = (np.abs(lat) < 2.0) & (np.arange(len(C)) != k)
            room = np.abs(lon) - (S[:, 0] + n.size[0]) / 2
            need = np.where(lon > 0, 2.5 + 0.4 * n.v + 1.5 * np.maximum(0, n.v - V),
                            2.5 + 0.3 * V + 1.5 * np.maximum(0, V - n.v))
            if (beside & (room < need)).any():
                continue
            c = ln.at(n.s)[0]
            n.prev = -1
            n.lane, n.s, n.lat = nb, s_new, float((c - p) @ left)
            n.plan, n.stopped_for, n.stop_clock = [], -1, 0.0
            self._extend_plan(n)
            return

    def _body_gap(self, n, reach):
        """Distance this car can go before its body (not just its centre line) would touch our standing car."""
        e = self.ego
        if np.hypot(*(n.pose(self.map)[0] - e.pos)) > reach + n.size[0] / 2 + 4.0:
            return None
        L, W = e.p.length / 2 + 0.15, e.p.width / 2 + 0.15
        c, s = math.cos(e.heading), math.sin(e.heading)
        X, Y = (g.ravel() for g in np.meshgrid(np.linspace(-0.5, 0.5, 9) * n.size[0], np.linspace(-0.5, 0.5, 3) * n.size[1]))
        for k, ds in enumerate(np.arange(0.0, reach + 0.5, 0.5)):
            q = replace(n, s=n.s + ds, plan=list(n.plan), _key=None)
            while q.s > self.map.lanes[q.lane].length and q.plan:
                q.s, q.prev, q.lane = q.s - self.map.lanes[q.lane].length, q.lane, q.plan.pop(0)
            p, h = q.pose(self.map)
            d = p + np.c_[math.cos(h) * X - math.sin(h) * Y, math.sin(h) * X + math.cos(h) * Y] - e.pos
            if ((np.abs(d @ [c, s]) < L) & (np.abs(d @ [-s, c]) < W)).any():
                return None if k == 0 else max(ds - 0.5, 0.05)      # (touching already: let it get away)
        return None

    def _step_npcs(self, dt):
        rm = self.map
        index = {n.id: k for k, n in enumerate(self.npcs)}
        poses = [n.pose(rm) for n in self.npcs] + ([(self.ego.pos, self.ego.heading)] if self.ego is not None else [])
        ids = np.array([n.id for n in self.npcs] + ([0] if self.ego is not None else []), int)
        P = np.array([p for p, _ in poses]).reshape(-1, 2)
        V = np.array([n.v for n in self.npcs] + ([self.ego.speed] if self.ego is not None else []))
        S = np.array(self._sizes()).reshape(-1, 2)
        # the corners of every car: one that has half turned off still blocks the lane with its tail
        H = np.array([h for _, h in poses])
        F, N = np.c_[np.cos(H), np.sin(H)], np.c_[-np.sin(H), np.cos(H)]
        E = np.stack([P + a * F * S[:, :1] / 2 + b * N * S[:, 1:] / 2 for a in (1, 0, -1) for b in (1, -1)], axis=1)
        # a car does not wait for someone on the kerb who is waiting for that car to clear the crossing
        Q = np.array([q.pos for q in self.peds if not q.held] or np.zeros((0, 2)))
        removed = []
        for me, n in enumerate(self.npcs):
            ln = rm.lanes[n.lane]
            v0 = ln.speed_limit * n.v0_scale
            pts, ss, marks = self._ahead(n, 60.0)
            for s_turn, lid in marks:                      # slow down for the turns ahead
                vt = rm.lanes[lid].turn_speed
                if vt < v0:
                    v0 = min(v0, math.sqrt(vt * vt + 2 * 1.8 * max(s_turn - n.size[0] / 2, 0.0)))
            gap, vlead, hl = 1e9, 0.0, n.size[0] / 2
            blocker = self.npcs[k0] if n.by is not None and (k0 := index.get(n.by)) is not None else None
            ring = blocker is not None and n.v < 0.1 and blocker.v < 0.1 and blocker.lane != n.lane and blocker.lane not in n.plan[:2]
            n.stuck = n.stuck + dt if ring else 0.0
            if n.stuck > 12.0 + n.id % 7:                  # a ring of cars each waiting for the next: somebody squeezes past
                n.stuck, n.squeeze = 0.0, self.t + 6.0
            n.by = None
            # vehicles in the corridor ahead: their centre (keep a lane's width), else any corner in our way
            near = np.nonzero(np.hypot(*(P - pts[0]).T) < 68.0)[0]
            D2 = (P[near, 0:1] - pts[None, :, 0])**2 + (P[near, 1:2] - pts[None, :, 1])**2
            K = np.argmin(D2, axis=1)
            Dm = np.sqrt(D2[np.arange(len(near)), K])
            for j in np.nonzero(Dm < np.maximum(2.4, S[near, 0] / 2 + n.size[1] / 2 + 0.2))[0]:
                i, k, dk = int(near[j]), int(K[j]), Dm[j]
                if i == me:
                    continue
                g = 1e9
                if dk < min(2.4, 0.5 + (n.size[1] + S[i, 1]) / 2 + 0.05) and ss[k] > 0.5:
                    g = ss[k] - hl - S[i, 0] / 2
                elif dk < S[i, 0] / 2 + n.size[1] / 2 + 0.2:
                    c = E[i]
                    d = np.hypot(c[:, None, 0] - pts[None, :, 0], c[:, None, 1] - pts[None, :, 1])
                    k2 = np.argmin(d, axis=1)
                    on = (d[np.arange(len(c)), k2] < n.size[1] / 2 + 0.2) & (ss[k2] > hl - 0.3)
                    if on.any():
                        g = float(ss[k2][on].min()) - hl
                if g < gap:
                    o = self.npcs[i] if i < len(self.npcs) else None
                    if self.t < n.squeeze and o is not None and o.v < 0.1 and o.lane != n.lane and o.lane not in n.plan[:2]:
                        continue
                    if g < 0 and o is not None and n.id < o.id and self._abreast(n, o, poses[me], poses[i]):
                        continue                       # squeezing into one lane side by side: the lower id goes
                    if o is not None and o.by == n.id and n.v < 0.1 and o.v < 0.1 and n.id < o.id:
                        continue                       # each waiting for the other: the lower id goes
                    along = float(F[i] @ F[me])
                    gap, vlead = g, V[i] * max(0.0, along) if g != 1e9 else 0.0
                    n.by = int(ids[i])
            if self.ego is not None and self.ego.speed < 1.0:      # nobody drives into a car that is standing there
                g = self._body_gap(n, 1.0 + n.v * n.v / 8.0 + 0.6 * n.v)
                if g is not None and g < gap:
                    gap, vlead, n.by = g, 0.0, 0
            if self.blinker == n.lane and self.ego is not None and n.id % 3 == 0 and n.v < 4.0 and n.let_in < 45.0:
                g = float((self.ego.pos - poses[me][0]) @ F[me]) - hl - self.ego.p.length / 2
                if 0.0 < g < min(gap, 15.0) and n.v * n.v / (2 * 2.5) < g:     # one driver in three lets us in
                    gap, vlead, n.let_in = g, self.ego.speed, n.let_in + dt
            if self.lane_changes:
                self._maybe_change_lane(n, me, P, V, S, gap, vlead, dt)
                if n.lat and n.lane != ln.id:
                    ln = rm.lanes[n.lane]
                    pts, ss, marks = self._ahead(n, 60.0)
            if len(Q):
                d = np.hypot(Q[:, None, 0] - pts[None, :, 0], Q[:, None, 1] - pts[None, :, 1])
                k = np.argmin(d, axis=1)
                hit = d[np.arange(len(Q)), k] < 2.4
                for i in np.nonzero(hit)[0]:
                    gap, vlead = min(gap, ss[k[i]] - hl - 1.5), 0.0
            # stop lines: the end of the current lane (and the next lane, if it is short)
            for s_start, lid in marks:
                L = rm.lanes[lid]
                if L.kind != "lane" or not L.succ:
                    continue
                s_line = s_start + (L.length - L.stop_back - (n.s if lid == n.lane else 0.0))
                if s_line > 50:
                    break
                dist = s_line - hl
                nxt = n.plan[0] if lid == n.lane and n.plan else None
                must_stop = False
                if L.control == "signal":
                    st = signal_state(rm, lid, self.t)
                    must_stop = (st == "R" and L.length - (n.s if lid == n.lane else 0.0) > hl) or (st == "Y" and dist > n.v**2 / (2 * 3.5))
                elif L.control in ("stop", "yield") and lid == n.lane:
                    if n.stopped_for != lid:
                        must_stop = True
                        if dist < 3.0 and n.v < 0.3:
                            n.stop_clock += dt
                            if n.stop_clock > (1.0 if L.control == "stop" else 0.2):
                                n.stopped_for = lid
                                n.stop_clock = 0.0
                if lid == n.lane and nxt is not None and not must_stop and dist < 8.0 and ln.length - n.s > hl:
                    if self._conflict_busy(nxt, n.id):
                        must_stop = True
                    elif dist < 5.0:                       # committed: reserve the connector
                        self.occupancy.setdefault(nxt, set()).add(n.id)
                if must_stop:
                    gap, vlead = min(gap, dist), 0.0
                    break
            # IDM
            s0, T, a, b = 2.0, n.T, n.a, 2.2
            s_star = s0 + max(0.0, n.v * T + n.v * (n.v - vlead) / (2 * math.sqrt(a * b)))
            acc = a * (1 - (n.v / max(v0, 0.1)) ** 4 - (s_star / max(gap, 0.1)) ** 2)
            acc = max(acc, -8.0)
            n.v = max(0.0, n.v + acc * dt)
            n.s += n.v * dt
            if n.lat:
                n.vlat = -math.copysign(min(1.3, 0.25 * n.v), n.lat)
                n.lat = 0.0 if abs(n.lat) < abs(n.vlat) * dt + 1e-6 else n.lat + n.vlat * dt
            while n.s > rm.lanes[n.lane].length:
                n.s -= rm.lanes[n.lane].length
                if not n.plan:
                    removed.append(n)
                    break
                if rm.lanes[n.lane].control in ("stop", "yield"):
                    n.stopped_for = -1
                n.prev, n.lane = n.lane, n.plan.pop(0)
                self._extend_plan(n)
                if rm.lanes[n.lane].kind == "connector":
                    self.occupancy.setdefault(n.lane, set()).add(n.id)
        for n in removed:
            self.npcs.remove(n)
            if not self.bubble:
                self._spawn_npc(avoid=self.ego.pos if self.ego is not None else None)
