"""Route and motion planning for the lidar ("modular") driver.

Route: Dijkstra over the lane graph (lane successors plus lane changes to a neighbouring lane on the
same road, with a cost penalty), giving a lane sequence.
Path: the lanes stitched into one polyline every 0.5 m, lane changes blended with a smoothstep;
per point: lane, speed limit, curvature. Stop lines (end of a lane with a signal, stop sign or yield)
and junction (connector) spans are marked along it.

Speed: the minimum of several Intelligent-Driver-Model accelerations, one per constraint:
  - free road: speed limit and a lateral-acceleration limit on curvature, looked ahead with comfortable
    braking;
  - leaders: tracked objects in the corridor moving along the path;
  - stop targets: red/yellow lights, stop signs (full stop, then go when the junction is clear),
    and conflicts predicted with crossing objects and pedestrians (constant-velocity prediction,
    5 s ahead, against the time the ego would reach the conflict point).
"""
from __future__ import annotations

import heapq
import copy
import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .world import signal_state

A_LAT = 2.0            # comfortable lateral acceleration [m/s^2]
B_COMF = 2.0           # comfortable deceleration
A_MAX = 1.8
B_MAX = 8.0
HALF_W = 0.95          # half the ego width
CHANGE_COST = 25.0
KERB_SPEED = 7.0       # past people standing at the edge of our lane [m/s]
CHANGE_ROOM = 25.0     # length of road wanted per lane change [m]
SMOOTH = 2.0           # reference-path smoothing [m]
STAND_OFF = 6.0        # extra room left behind a car that may have broken down [m]
NOSE = 3.4             # from the rear axle to the front bumper [m]
HOLD = 1.0             # a yield decision is kept this long [s]
JERK_UP = 3.0          # max rate of increase of the acceleration request [m/s^3]


def route(rmap, start, goal):
    """Lane sequence from (lane, s) start to goal lane id (Dijkstra; lane changes allowed)."""
    s_lane, s0 = start
    dist = {s_lane: 0.0}
    prev = {}
    pq = [(0.0, s_lane)]

    def changes(u):                                    # lane changes already made on this block
        n = 0
        while u in prev and rmap.lanes[prev[u]].kind == "lane" and rmap.lanes[u].kind == "lane":
            u, n = prev[u], n + 1
        return n
    while pq:
        d, u = heapq.heappop(pq)
        if u == goal:
            break
        if d > dist.get(u, 1e18):
            continue
        ln = rmap.lanes[u]
        steps = [(v, rmap.lanes[v].length) for v in ln.succ]
        if ln.kind == "lane":
            for nb in (ln.left, ln.right):
                if nb >= 0:
                    if (changes(u) + 1) * CHANGE_ROOM < ln.length:
                        steps.append((nb, CHANGE_COST + 0.5 * rmap.lanes[nb].length))
        for v, c in steps:
            nd = d + c
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    if goal not in dist:
        return None
    seq = [goal]
    while seq[-1] != s_lane:
        seq.append(prev[seq[-1]])
    return seq[::-1]


@dataclass
class StopLine:
    s: float
    lane: int
    control: str
    conn_end: float          # path s where the following connector ends
    entry: float = 0.0       # path s where the junction (connector) starts


class RefPath:
    def __init__(self, rmap, lanes, s_start=0.0, step=0.5, change_from=0.0, spans=None):
        """change_from: on the first block, do not start changing lanes before this arc length; spans: or
        make them exactly here, a (start, length) for each."""
        self.map, self.lanes = rmap, lanes
        # group consecutive lanes on the same directed edge (lane changes)
        groups = []
        for lid in lanes:
            ln = rmap.lanes[lid]
            if groups and ln.kind == "lane" and rmap.lanes[groups[-1][-1]].kind == "lane" \
                    and rmap.lanes[groups[-1][-1]].edge == ln.edge:
                groups[-1].append(lid)
            else:
                groups.append([lid])
        pts, lane_of, acc_s = [], [], 0.0
        marks = []                          # (s_start, s_end, group)
        self.changes = []                   # lane changes: (s_lo, s_hi, target lane)
        s_off = 0.0
        for gi, g in enumerate(groups):
            base = rmap.lanes[g[0]]
            a = s_start if gi == 0 else 0.0
            n = max(2, int((base.length - a) / step) + 1)
            u = np.linspace(a, base.length, n)
            frac = (u - 0.0) / max(base.length, 1e-6)
            if len(g) == 1:
                p, _ = base.at(u)
                who = np.full(n, g[0])
            else:
                # sequential smoothstep blends between neighbouring lanes, each in its own sub-span
                p, _ = base.at(u)
                who = np.full(n, g[0])
                k = len(g) - 1
                f0, f1 = 0.1, 0.7
                if gi == 0 and change_from / max(base.length, 1e-6) > f0:
                    f0 = min(change_from / base.length, 0.8)
                    f1 = min(0.92, f0 + 0.6)
                for i in range(k):
                    tgt = rmap.lanes[g[i + 1]]
                    q, _ = tgt.at(u * tgt.length / max(base.length, 1e-6))
                    lo = f0 + (f1 - f0) * i / k
                    hi = f0 + (f1 - f0) * (i + 1) / k
                    if gi == 0 and spans is not None:
                        lo, hi = spans[i][0] / base.length, sum(spans[i]) / base.length
                    self.changes.append((s_off + lo * base.length - a, s_off + hi * base.length - a, g[i + 1]))
                    w = np.clip((frac - lo) / max(hi - lo, 1e-6), 0, 1)
                    w = w * w * (3 - 2 * w)
                    p = p * (1 - w[:, None]) + q * w[:, None]
                    who = np.where(w > 0.5, g[i + 1], who)
            if pts:
                p, who = p[1:], who[1:]
            pts.append(p)
            lane_of.append(who)
            marks.append(g)
            s_off += base.length - a
        P = np.vstack(pts)
        keep = np.r_[True, np.hypot(*np.diff(P, axis=0).T) > 1e-3]
        P = P[keep]
        # smooth away the sideways jogs where lane layouts meet (Gaussian, sigma = SMOOTH m of arc)
        sig = SMOOTH / step
        if len(P) > 6 * sig:
            from scipy.ndimage import gaussian_filter1d
            Q = np.vstack([gaussian_filter1d(P[:, 0], sig, mode="nearest"),
                           gaussian_filter1d(P[:, 1], sig, mode="nearest")]).T
            P = Q
        self.pts = P
        self.lane = np.concatenate(lane_of)[keep]
        d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(self.pts, axis=0).T))]
        self.s, self.length = d, float(d[-1])
        t = np.gradient(self.pts, axis=0)
        self.heading = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
        ds = np.maximum(np.gradient(self.s), 1e-6)
        k = np.gradient(self.heading) / ds
        self.kappa = np.convolve(k, np.ones(9) / 9, mode="same")
        self.limit = np.array([rmap.lanes[i].speed_limit for i in self.lane])
        self.tree = cKDTree(self.pts)
        # stop lines and junction spans
        self.stops, self.junctions = [], []
        is_conn = np.array([rmap.lanes[i].kind == "connector" for i in self.lane])
        edges = np.flatnonzero(np.diff(is_conn.astype(int)) != 0) + 1
        bounds = np.r_[0, edges, len(self.lane)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if is_conn[a]:
                self.junctions.append((self.s[a], self.s[b - 1], int(self.lane[a])))
                if a > 0:
                    prev = rmap.lanes[int(self.lane[a - 1])]
                    if prev.control != "none":
                        self.stops.append(StopLine(self.s[a] - prev.stop_back, prev.id, prev.control,
                                                   self.s[b - 1], self.s[a]))
        self.v_curve = np.minimum(self.limit, np.sqrt(A_LAT / np.maximum(np.abs(self.kappa), 1e-4)))
        # crosswalks on the path (s positions)
        self.crosswalk_s = []
        for c in rmap.crosswalks:
            d, i = self.tree.query(c.xy)
            if d < 3.0:
                self.crosswalk_s.append(float(self.s[i]))
        self.crosswalk_s = np.array(sorted(self.crosswalk_s))

    def limit_steer_rate(self, wheelbase, rate_max, margin=0.6):
        """Cap speed where following the path needs the steering faster than the actuator can turn:
        delta_dot ~ L * v * dkappa/ds  ->  v <= margin * rate_max / (L * |dkappa/ds|)."""
        dk = np.abs(np.gradient(self.kappa) / np.maximum(np.gradient(self.s), 1e-6))
        dk = np.convolve(dk, np.ones(9) / 9, mode="same")
        v_rate = margin * rate_max / (wheelbase * np.maximum(dk, 1e-6))
        self.v_curve = np.minimum(self.v_curve, np.maximum(v_rate, 1.5))

    def shifted(self, s0, s1, off, ramp=5.0):
        """The same path, moved sideways by off (+ left) between s0 + ramp and s1, and back again after that."""
        def step(x):
            x = np.clip(x, 0.0, 1.0)
            return x * x * (3 - 2 * x)
        q = copy.copy(self)
        w = off * step((self.s - s0) / ramp) * (1 - step((self.s - s1) / 8.0))
        q.pts = self.pts + w[:, None] * np.c_[-np.sin(self.heading), np.cos(self.heading)]
        t = np.gradient(q.pts, axis=0)
        q.heading = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
        q.kappa = np.convolve(np.gradient(q.heading) / np.maximum(np.gradient(self.s), 1e-6), np.ones(9) / 9, mode="same")
        q.v_curve = np.minimum(self.v_curve, np.sqrt(A_LAT / np.maximum(np.abs(q.kappa), 1e-4)))
        q.v_curve = np.where((self.s > s0 - 1) & (self.s < s1 + 8), np.minimum(q.v_curve, 2.0), q.v_curve)
        q.tree = cKDTree(q.pts)
        return q

    def project(self, p, hint=None):
        """(index, s, lateral offset (+ left)) of the nearest path point."""
        if hint is None:
            _, i = self.tree.query(p)
        else:
            lo, hi = max(0, hint - 40), min(len(self.pts), hint + 120)
            i = lo + int(np.argmin(np.hypot(*(self.pts[lo:hi] - p).T)))
        h = self.heading[i]
        d = p - self.pts[i]
        lat = -math.sin(h) * d[0] + math.cos(h) * d[1]
        return int(i), float(self.s[i]), float(lat)

    def at(self, s):
        s = np.clip(s, 0, self.length)
        x = np.interp(s, self.s, self.pts[:, 0])
        y = np.interp(s, self.s, self.pts[:, 1])
        return np.array([x, y])


def idm(v, v0, gap=1e9, vlead=0.0, T=1.4, s0=2.0, a=A_MAX, b=B_COMF):
    s_star = s0 + max(0.0, v * T + v * (v - vlead) / (2 * math.sqrt(a * b)))
    return a * (1 - (v / max(v0, 0.1)) ** 4 - (s_star / max(gap, 0.05)) ** 2)


def needed(v, gap, reaction=0.25):
    """The braking a stop within gap metres really takes, with some to spare. IDM alone brakes for any surprise as
    if it were an emergency; this says how much of that is called for."""
    return 1.3 * v * v / (2 * max(gap - reaction * v - 0.2, 0.05)) + 0.3


def easy_stop(v, b=3.0):
    """The room it takes to stop from v without braking harder than b (the inverse of needed)."""
    return 0.25 * v + 0.2 + 1.3 * v * v / (2 * (b - 0.3)) if v > 0.5 else -0.3


def follow(v, v0, gap, vlead):
    """IDM behind something moving, without slamming the brakes merely because the gap is short: what it takes to be
    down to its speed in time, and 2.5 m/s^2 on top to open the gap."""
    dv = max(v - vlead, 0.0)
    return max(idm(v, max(v0, 0.1), gap=max(gap, 0.05), vlead=vlead), -needed(dv, gap - 0.5) - 2.2)


class SpeedPlanner:
    def __init__(self, path: RefPath, car_len=4.5, car=None):
        self.path = path
        if car is not None:
            car_len = car.length
            path.limit_steer_rate(car.wheelbase, car.steer_rate_max)
        self.half_len = car_len / 2
        self.stopped_at = {}          # stop-line s -> time ego came to rest there
        self.fresh = {}               # vehicles we only just started to give way to: id -> plans in a row
        self.holds = {}               # yield decisions kept for HOLD seconds: key -> (s_stop, t_until)
        self.prev_acc, self.prev_t = 0.0, None
        self.passed = set()
        self.stand_off = None         # where the thing stands that we keep a big distance from
        self.patient = False          # going round a stopped car from standstill: wait for a bigger gap
        self.debug = {}
        self.cleared = []             # (position, until when): standing vehicles we have checked we can slip past
        # the rear axle follows the path, so in a turn the front corner swings out: how far, along the path
        # (+ to the left, that is in a right turn)
        n = max(1, int(round(NOSE / max(float(np.median(np.diff(path.s))), 1e-3))))
        k = np.convolve(np.r_[np.zeros(n - 1), getattr(path, "kappa", np.zeros(len(path.s)))], np.ones(n) / n, mode="valid")
        self.swing = -np.clip(NOSE**2 / 2 * k, -1.0, 1.0)

    def plan(self, s_ego, v, t, tracks, light_state, points=None):
        """Acceleration command. tracks: objects with pos, vel, length, width, cls.
        light_state(lane_id) -> 'G' | 'Y' | 'R' (from the traffic-light classifier)."""
        P = self.path
        dbg = {"reason": "cruise"}
        # free road: look ahead over the curvature/limit profile
        ahead = (P.s >= s_ego) & (P.s < s_ego + 80)
        vr = P.v_curve[ahead]
        dist = np.maximum(P.s[ahead] - s_ego - self.half_len, 0)
        v0 = float(np.min(np.sqrt(vr**2 + 2 * B_COMF * dist))) if vr.size else 0.0
        rem = P.length - s_ego
        v0 = min(v0, math.sqrt(2 * B_COMF * max(rem - 3.0, 0.0)))     # stop at the end of the route
        acc = idm(v, max(v0, 0.0))
        if v0 < 4.0 and v > v0 - 0.5:                                 # creeping round a tight turn: hold the speed
            acc = max(acc, 1.5 * (v0 - v)) if v > v0 else min(max(acc, 0.0), 1.5 * (v0 - v))
        acc = max(acc, -3.0)                    # v0 already allows for the distance: no need to slam the brakes
        cands = [(acc, "cruise")]
        gaps = []                               # room left to the places we have to stop at

        def keep_clear(s_front):
            """Move a standstill position so the car's body does not cover a crosswalk."""
            L = 2 * self.half_len
            for sc in P.crosswalk_s:
                if sc - 2.0 < s_front + 0.5 and s_front - L - 0.5 < sc + 2.0:
                    if sc - 2.5 > s_ego + self.half_len + easy_stop(v):     # only if we can still stop before it
                        return sc - 2.5
            return s_front

        def stop_at(s_stop, why, hard=False, spare=0.0, most_at_first=B_MAX):
            """spare: how much of the margin in s_stop may be used up rather than slam the brakes."""
            s_stop = keep_clear(s_stop)
            g = s_stop - s_ego - self.half_len
            a = idm(v, max(v0, 1.0), gap=max(g, 0.05), vlead=0.0, s0=0.5 if hard else 1.0, T=0.6)
            most = needed(v, g + spare)
            if v < 2.5 and self.prev_acc > -4.5:        # at walking pace a gentler stop is only 0.3 m longer
                most = min(most, v * v / (2 * (v * v / (2 * B_MAX) + 0.3)) + 0.3)
            cands.append((max(a, -min(most, most_at_first)), why))
            gaps.append(g + spare)

        # traffic control
        for st in P.stops:
            nose_in = s_ego > st.entry + 0.25               # entered with the car's centre (s comes in 0.5 m steps)
            if st.s + 0.5 < s_ego - self.half_len and (nose_in or st.control != "signal"):
                continue                    # over the line but not yet in the junction: the light still counts
            if st.s - s_ego > 70:
                break
            g = st.s - s_ego - self.half_len
            if st.control == "signal":
                ls = light_state(st.lane)
                room = g if g > -0.5 else st.entry - s_ego              # nose over the line: room up to the junction
                if ls == "R" or (ls == "Y" and v * v / (2 * max(room, 0.1)) < 4.5):
                    if g > -0.5:
                        stop_at(st.s, f"light {ls}")
                    elif v < 3.0:                           # nose over the line: stay there, do not go through
                        stop_at(max(st.entry, s_ego + self.half_len), f"light {ls} (past line)", hard=True)
            else:
                key = round(st.s, 1)
                if key not in self.passed:
                    if v < 0.3 and -1.0 < g < 4.0:
                        self.stopped_at.setdefault(key, t)
                    waited = key in self.stopped_at and t - self.stopped_at[key] > (1.0 if st.control == "stop" else 0.0)
                    if st.control == "yield" and g < 4.0 and v < 3.0:
                        waited = True
                    clear = self._junction_clear(st, tracks, s_ego, v)
                    if waited and clear:
                        self.passed.add(key)
                    else:
                        if st.control == "yield" and g > 4.0:
                            # approach slowly, ready to stop
                            v_app = min(3.0 + 0.3 * g, math.sqrt(2 * 1.2 * (g - 0.5)))
                            cands.append((max(idm(v, v_app), -3.0), "yield approach"))
                        else:
                            stop_at(st.s, f"{st.control} sign")
        # lane changes: wait for a gap in the target lane
        for (lo, hi, tgt) in P.changes:
            if not (lo - 25.0 < s_ego < hi):
                continue
            tl = P.map.lanes[tgt]
            ego_xy = P.at(s_ego)
            tang = np.array([math.cos(P.heading[min(np.searchsorted(P.s, s_ego), len(P.s) - 1)]),
                             math.sin(P.heading[min(np.searchsorted(P.s, s_ego), len(P.s) - 1)])])
            for tr in tracks:
                if tr.cls == "ped":
                    continue
                pos = np.asarray(tr.pos)
                if np.min(np.hypot(*(tl.pts - pos).T)) > 1.8:
                    continue
                rel = float((pos - ego_xy) @ tang)
                closing = float(np.asarray(tr.vel) @ tang) - v
                still = float(np.hypot(*tr.vel)) < 0.5
                clear = self.half_len + tr.length / 2 + (0.5 if still else 1.5)    # slot in ahead of who lets us
                behind_ok = rel < -clear - max(0.0, closing) * (5.5 if self.patient and s_ego < lo else 2.5)
                if s_ego > lo + 1.0 and still and rel < -2.0:
                    continue                                        # it stands and lets us in
                if s_ego > lo + 0.6 * (hi - lo) and rel < -clear:
                    continue                                        # we are across: the one behind follows us
                if -30.0 < rel < max(8.0, clear) and not behind_ok:
                    if s_ego < lo:
                        stop_at(lo, f"gap wait {tr.id}")
                    else:
                        cands.append((idm(v, max(v0, 0.1), gap=max(rel - 4.5, 0.05), vlead=max(0.0, v + closing)),
                                      f"gap {tr.id}"))
        # merges: a vehicle already turning into our exit lane is followed as if it were ahead of us, spaced by
        # how far each of us still has to go to the point where the lanes join
        for (a, b, conn) in P.junctions:
            if a - s_ego > 40 or b < s_ego:
                continue
            cn = P.map.lanes[conn]
            joining = [c for c in cn.conflicts if P.map.lanes[c].succ == cn.succ]
            for tr in tracks if joining else ():
                spd = float(np.hypot(*tr.vel))
                if tr.cls == "ped" or spd < 0.5:            # a stopped one is an obstacle only if it is in our way
                    continue
                pos = np.asarray(tr.pos)
                for c in joining:
                    ln = P.map.lanes[c]
                    d = np.hypot(*(ln.pts - pos).T)
                    k = int(np.argmin(d))
                    if d[k] > 1.5 or math.cos(float(ln.at(ln.s[k])[1]) - tr.heading) < 0.7:
                        continue
                    gap = (b - s_ego) - (ln.length - float(ln.s[k]))
                    if gap > 0:
                        cands.append((follow(v, v0, gap - self.half_len - tr.length / 2, spd), f"merge {tr.id}"))
                    break
        # objects
        n_conf = 0
        fresh, self.fresh = self.fresh, {}
        i_ego = min(int(np.searchsorted(P.s, s_ego)), len(P.s) - 1)
        fwd = np.array([math.cos(P.heading[i_ego]), math.sin(P.heading[i_ego])])
        for tr in tracks:
            res = self._object(tr, s_ego, v, light_state)
            if res is None:
                continue
            kind, s_obj, vlead = res
            if kind == "narrow":
                g = max(s_obj - s_ego - self.half_len - tr.length / 2, 0.0)
                cands.append((idm(v, math.sqrt(3.0**2 + 2 * B_COMF * g)), f"squeeze past {tr.id}"))
                continue
            if kind == "lead":
                if vlead < 2.0:                     # queueing: where would we come to rest?
                    rest = s_obj - tr.length / 2 - 2.0
                    if keep_clear(rest) < rest:
                        stop_at(rest, f"keep clear {tr.id}")
                g = s_obj - s_ego - self.half_len - tr.length / 2
                cands.append((follow(v, v0, g, vlead), f"follow {tr.id}"))
                gaps.append(g - 1.0)
            else:
                n_conf += 1
                # do not stop inside a junction for a conflict further in: stop at its entry instead
                s_stop = s_obj
                for (a, b, _) in P.junctions:
                    if a <= s_obj <= b and s_ego + self.half_len < a:
                        line = next((x.s for x in P.stops if x.entry == a), a)       # behind the line if we still can
                        s_stop = min(s_stop, line if line > s_ego + self.half_len + easy_stop(v) else a)
                if tr.cls == "ped" and len(P.crosswalk_s):
                    near = P.crosswalk_s[np.abs(P.crosswalk_s - (s_obj + tr.length / 2 + 2.5)) < 4.0]
                    if len(near) and near[0] - 2.5 > s_ego + self.half_len - 0.5:
                        s_stop = min(s_stop, float(near[0]) - 2.5)      # stop before the whole crosswalk
                known = self.stand_off is not None and np.hypot(*(np.asarray(tr.pos) - self.stand_off)) < 1.5
                if s_stop == s_obj and tr.cls != "ped" and float(np.hypot(*tr.vel)) < 0.5 \
                        and (known or self._may_be_stalled(s_obj, light_state)) \
                        and s_obj - STAND_OFF > s_ego + self.half_len + v * v / (2 * 2.8) - (1.0 if known else 0.0):
                    self.stand_off = np.array(tr.pos)
                    s_stop = s_obj - STAND_OFF              # leave room to steer out round it
                self.holds[tr.id] = (s_stop, t + HOLD, tr.cls)
                moving = tr.cls != "ped" and float(np.hypot(*tr.vel)) > 0.5         # its lane must stay free
                self.fresh[tr.id] = fresh.get(tr.id, 0) + 1
                r = np.asarray(tr.pos) - P.at(s_ego)
                # a prediction about a vehicle beside or behind us, or still far off, or coming towards us in its own
                # lane, that lasts one look is noise; and hard braking does not help against one all behind us
                lon, lat = float(r @ fwd), abs(float(fwd[0] * r[1] - fwd[1] * r[0]))
                towards = float(np.asarray(tr.vel) @ fwd) < -0.8 * float(np.hypot(*tr.vel)) and lon > 12.0 and lat > 2.4
                doubt = moving and (lon < -self.half_len - 2.0
                                    or self.fresh[tr.id] < 3 and (lon < 0.0 or float(np.hypot(*r)) > 25.0 or towards))
                stop_at(s_stop, f"yield {tr.cls} {tr.id}", hard=True, spare=0.2 if moving else 1.0,
                        most_at_first=2.5 if doubt else B_MAX)
                self.holds[tr.id] += (0.2 if moving else 1.0, 2.5 if doubt else B_MAX)
        for key, (s_stop, until, cls, spare, most) in list(self.holds.items()):
            if t > until or s_stop < s_ego + self.half_len - 0.5:
                del self.holds[key]
            elif not any(w.endswith(f" {key}") and w.startswith("yield") for _, w in cands):
                stop_at(s_stop, f"hold {cls} {key}", hard=True, spare=spare, most_at_first=most)
        # someone standing at the kerb beside our lane may step out: be slow enough to stop for them
        for tr in tracks:
            if tr.cls == "ped" and np.hypot(*tr.vel) < 0.6:
                d, k = P.tree.query(np.asarray(tr.pos))
                g = float(P.s[k]) - s_ego - self.half_len
                if d < 3.0 and -1.0 < g < 45.0:
                    cands.append((idm(v, math.sqrt(KERB_SPEED**2 + 2 * B_COMF * max(g - 6.0, 0.0))), f"kerb caution {tr.id}"))
        # last line of defence, independent of clustering and tracking: solid returns in our own lane that no
        # tracked object accounts for are treated as a wall
        if points is not None and len(points):
            q = points[np.hypot(*(points - P.at(s_ego)).T) < 35.0]
            for tr in tracks:
                if len(q):
                    q = q[np.hypot(*(q - np.asarray(tr.pos)).T) > max(tr.length, 1.0) / 2 + 1.0]
            if len(q):
                d, k = P.tree.query(q)
                s_q = np.sort(P.s[k][(d < HALF_W) & (P.s[k] > s_ego + self.half_len - 0.2)])
                if len(s_q) >= 4 and s_q[3] - s_q[0] < 1.0:
                    stop_at(float(s_q[0]) - 1.5, "obstacle ahead", hard=True)
        acc, why = min(cands, key=lambda c: c[0])
        # ease off the brake over the last metre, as a chauffeur does, if there is room for it
        if 0.02 < v < 1.5 and acc < 0:
            soft = 0.2 + 1.1 * v
            if acc < -soft and all(g > v * v / (2 * soft) + 0.2 * v + 0.1 for g in gaps):
                acc = -soft
        # decelerate at once, but release and accelerate at a bounded rate (no brake/throttle flicker)
        dtp = 0.1 if self.prev_t is None else max(1e-3, t - self.prev_t)
        if v < 0.3:
            self.prev_acc = max(self.prev_acc, -0.5)        # at rest, letting go of the brake is not felt
        if acc > self.prev_acc:
            acc = min(acc, self.prev_acc + (JERK_UP if self.prev_acc > -3.0 else 4 * JERK_UP) * dtp)      # false alarm: let go
        self.prev_acc, self.prev_t = float(np.clip(acc, -B_MAX, A_MAX)), t
        dbg.update(reason=why, v0=v0)
        self.debug = dbg
        return float(np.clip(acc, -B_MAX, A_MAX)), why

    def _may_be_stalled(self, s_obj, light_state):
        """Something is standing in our lane, and it is not waiting for a light or a sign; and there is a lane to
        go round it in."""
        P = self.path
        ln = P.map.lanes[int(P.lane[min(int(np.searchsorted(P.s, s_obj)), len(P.lane) - 1)])]
        if ln.kind != "lane" or (ln.left < 0 and ln.right < 0):
            return False
        st = next((x for x in P.stops if x.s > s_obj), None)
        return st is None or st.s - s_obj > 60.0 or (st.control == "signal" and light_state(st.lane) == "G")

    def _arrival(self, d, v, vmax):
        """Time for the ego to cover d metres from speed v accelerating at A_MAX up to vmax."""
        if d <= 0:
            return 0.0
        vmax = max(vmax, 2.0)
        t1 = max(0.0, (vmax - v) / A_MAX)
        d1 = v * t1 + 0.5 * A_MAX * t1 * t1
        if d1 >= d:
            return (-v + math.sqrt(v * v + 2 * A_MAX * d)) / A_MAX
        return t1 + (d - d1) / vmax

    def _futures(self, tr, ts, light_state):
        """Where a vehicle will be: along its lane (every way the lane goes on), if it is keeping to one. It is
        expected to stop for its own red light or stop sign as long as it still comfortably can. A vehicle that
        is drifting out of its lane (cutting in, swerving) is extrapolated straight on instead."""
        pos, vel = np.asarray(tr.pos), np.asarray(tr.vel)
        spd = float(np.hypot(*vel))
        if tr.cls == "ped" and spd > 3.5:                       # nobody walks that fast: a box edge jumping about
            vel = vel * 3.5 / spd
        straight = [pos[None, :] + ts[:, None] * vel[None, :]]
        if tr.cls == "ped" or spd < 1.0 or light_state is None:
            return straight
        rm = self.path.map
        lid, s0 = rm.nearest_lane(pos, math.atan2(vel[1], vel[0]), kind=None, radius=3.0)
        if lid < 0:
            return straight
        ln = rm.lanes[lid]
        p, h = ln.at(float(s0))
        left = np.array([-math.sin(h), math.cos(h)])
        off, vlat = float((pos - p) @ left), float(vel @ left)
        moving_over = abs(vlat) > max(0.7, 0.13 * spd) or (abs(off) > 0.8 and off * vlat > 0.25)
        if abs(off) > 1.5 or moving_over:
            return straight
        out, todo = [], [([lid], ln.length - float(s0))]
        reach = spd * ts[-1]
        while todo and len(out) < 6:
            seq, L = todo.pop()
            last = rm.lanes[seq[-1]]
            room = L - last.stop_back - tr.length / 2
            held = last.kind == "lane" and ((last.control == "signal" and light_state(last.id) == "R") or last.control == "stop")
            if held and room > 0 and spd * spd / (2 * room) < 3.0:
                pass                                                     # stops there
            elif L < reach and last.succ:
                todo += [(seq + [c], L + rm.lanes[c].length) for c in last.succ]
                continue
            else:
                room = L
            d = np.minimum(float(s0) + spd * ts, float(s0) + max(room, 0.0))
            pts, acc = np.empty((len(ts), 2)), 0.0
            for k, i in enumerate(seq):
                m = (d >= acc) if k else np.ones(len(ts), bool)
                if m.any():
                    q, hq = rm.lanes[i].at(d[m] - acc)
                    pts[m] = q + off * np.c_[-np.sin(hq), np.cos(hq)]
                acc += rm.lanes[i].length
            out.append(pts)
        return out or straight

    def _object(self, tr, s_ego, v, light_state=None):
        """("lead" | "stop" | "narrow", path s, speed along the path) if this object matters to us, else None."""
        P = self.path
        pos = np.asarray(tr.pos)
        if np.hypot(*(pos - P.at(s_ego))) > 70:
            return None
        ts = np.arange(0.0, 5.01, 0.25)
        spd = float(np.hypot(*tr.vel))
        found = [self._conflict(tr, f, ts, s_ego, v) for f in
                 (self._futures(tr, ts, light_state) if spd > 0.4 else [pos[None, :]])]
        found = [f for f in found if f is not None]
        return min(found, key=lambda f: f[1]) if found else None

    def _standing(self, tr, s_ego):
        """A vehicle that stands: does any point of its outline reach into the strip our car sweeps?"""
        P = self.path
        if any(np.hypot(*(np.asarray(tr.pos) - p)) < 0.6 and (self.prev_t or 0.0) < until for p, until in self.cleared):
            return ("narrow", s_ego + self.half_len + tr.length / 2, 0.0)       # rehearsed: we get past it
        c, s = math.cos(tr.heading), math.sin(tr.heading)
        x = np.linspace(-0.5, 0.5, 7) * tr.length
        y = np.linspace(-0.5, 0.5, 3) * tr.width
        X, Y = (g.ravel() for g in np.meshgrid(x, y))
        q = np.asarray(tr.pos) + np.c_[c * X - s * Y, s * X + c * Y]
        _, idx = P.tree.query(q)
        h, d = P.heading[idx], q - P.pts[idx]
        side = -np.sin(h) * d[:, 0] + np.cos(h) * d[:, 1]
        lon = np.cos(h) * d[:, 0] + np.sin(h) * d[:, 1]
        ends = (idx == 0) | (idx == len(P.s) - 1)
        at = P.s[idx] + np.where(ends, lon, 0.0)
        lat = np.abs(side) - np.where(side * self.swing[idx] > 0, np.abs(self.swing[idx]), 0.0)
        ahead = (at > s_ego - 1.0) & (at < s_ego + 70)
        near = ahead & (lat < HALF_W + 0.35)
        if not near.any() or at[len(at) // 2] < s_ego:            # (the middle one is its centre: it is beside or behind us)
            return None
        hit = near & (lat < HALF_W + 0.1)
        if hit.any():
            return ("stop", float(at[hit].min()) - 1.5, 0.0)
        return ("narrow", float(at[near].min()) + tr.length / 2, 0.0)

    def _conflict(self, tr, fut, ts, s_ego, v):
        P = self.path
        vel = np.asarray(tr.vel)
        spd = float(np.hypot(*vel))
        d, idx = P.tree.query(fut)
        h = P.heading[idx]
        if tr.cls != "ped" and spd <= 1.0:
            return self._standing(tr, s_ego)
        half = tr.width / 2
        w = HALF_W + half + (0.6 if tr.cls == "ped" else 0.35)
        dx, dy = fut[:, 0] - P.pts[idx, 0], fut[:, 1] - P.pts[idx, 1]
        side = -np.sin(h) * dx + np.cos(h) * dy
        lat = np.abs(side)
        if tr.cls != "ped":                                       # less room on the side our nose swings out to
            lat = lat - np.where(side * self.swing[idx] > 0, np.minimum(np.abs(self.swing[idx]), lat), 0.0)
        # along-path position, extended past the ends of the path (an object behind the path start
        # projects onto its first point but is behind us)
        lon = np.cos(h) * dx + np.sin(h) * dy
        ends = (idx == 0) | (idx == len(P.s) - 1)
        s_hit = P.s[idx] + np.where(ends, lon, 0.0)
        ahead = s_hit > s_ego - 1.0
        inside = (lat < w) & ahead & (s_hit < s_ego + 70)
        if not inside.any():
            return None
        # followers: in our corridor now and behind us -> not our concern (they must keep their distance)
        if lat[0] < w + 0.5 and s_hit[0] < s_ego:
            return None
        # same direction and in the corridor now: a leader
        tang = np.array([math.cos(h[0]), math.sin(h[0])])
        along = float(vel @ tang)
        if inside[0] and spd > 1.0 and along > 0.7 * spd:
            return ("lead", float(s_hit[0]), along)
        if inside[0] and spd <= 1.0:
            return ("stop", float(s_hit[0]) - tr.length / 2 - 1.5, 0.0)
        # crossing or oncoming: compare times. A track needs a few looks before its speed means anything
        hits = getattr(tr, "hits", 99)
        if hits < 4 and not inside[0]:
            return None
        if tr.cls == "ped" and spd > 5.0 and hits < 10 and not inside[0]:
            return None                         # nobody walks that fast: two people taken for one, for a moment
        if (tr.cls == "ped" or hits < 10) and not inside[0]:
            i = min(int(np.searchsorted(P.s, s_ego)), len(P.s) - 1)
            r = np.asarray(tr.pos) - P.at(s_ego)
            if math.cos(P.heading[i]) * r[0] + math.sin(P.heading[i]) * r[1] < -self.half_len - 2.0:
                return None                     # behind us already: braking for a glimpse back there helps nobody
        vmax = float(np.max(P.v_curve[(P.s >= s_ego) & (P.s < s_ego + 30)], initial=5.0))
        for k in np.flatnonzero(inside):
            t_obj = ts[k] if len(fut) > 1 else 0.0
            t_ego = self._arrival(s_hit[k] - s_ego - self.half_len, v, vmax)
            window = 3.0 if tr.cls == "ped" else 2.0
            if t_obj - 1.0 <= t_ego + window and t_ego <= t_obj + window + (2.0 if tr.cls == "ped" else 0.5):
                return ("stop", float(s_hit[k]) - tr.length / 2 - 2.5, 0.0)
        return None

    def _junction_clear(self, st, tracks, s_ego, v):
        """Nothing tracked inside or approaching the junction after a stop line, and no predicted conflict."""
        P = self.path
        c = P.at((st.s + st.conn_end) / 2)
        for tr in tracks:
            pos, vel = np.asarray(tr.pos), np.asarray(tr.vel)
            d = np.hypot(*(pos - c))
            spd = np.hypot(*vel)
            if d < 9.0 and (spd > 0.5 or tr.cls == "ped"):
                return False
            if spd > 1.0 and d < 40:
                closing = -float((pos - c) @ vel) / max(d, 1e-6)
                if closing > 0.5 and d / closing < 4.0:
                    return False
        return True
