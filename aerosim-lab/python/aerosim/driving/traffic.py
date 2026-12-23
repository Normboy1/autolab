"""Everything else on the street: signal lights, other cars and pedestrians.

Cars follow the lane graph with the Intelligent Driver Model (IDM): they keep a time gap to
whatever is ahead on their own path (a car, the ego car, a pedestrian), stop for red and for
yellow when they can, yield to oncoming traffic before turning left, and pick a random way at
each intersection. Pedestrians walk the sidewalks around blocks and cross at crosswalks with
the walk signal. A scenario can add a pedestrian who steps into the road (see DrivingEnv).

All of it is drawn as dynamic scene objects, so the camera sees it, the lidar hits it, the
segmentation labels it and the ego car can collide with it.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .city import HEADINGS, LEFT_OF, OPPOSITE, Path

CAR_COLORS = [(0.55, 0.05, 0.04), (0.05, 0.08, 0.30), (0.55, 0.55, 0.57), (0.08, 0.08, 0.09), (0.75, 0.75, 0.73),
              (0.06, 0.20, 0.10), (0.60, 0.42, 0.06), (0.30, 0.30, 0.33)]
LAMP = {"red": ((1.0, 0.06, 0.03), 2.5), "yellow": ((1.0, 0.55, 0.02), 2.5), "green": ((0.05, 1.0, 0.35), 2.5)}


@dataclass
class Agent:
    kind: str                  # car / pedestrian / ego
    n: float
    e: float
    yaw: float
    v: float
    length: float
    width: float
    handles: list = field(default_factory=list)
    route: list = field(default_factory=list)      # cars: queue of ("lane"|"conn", id)
    k: int = 0                 # index into route
    s: float = 0.0             # arc length on route[k]
    v0: float = 11.0
    state: str = "walk"        # pedestrians: walk / wait / cross
    path: object = None        # pedestrians: current Path
    meta: dict = field(default_factory=dict)


def car_parts(length, width):
    """Body and cabin boxes: (size, offset along x, height of the bottom)."""
    return [((length, width, 0.85), 0.0, 0.25), ((length * 0.52, width * 0.9, 0.55), -0.15 * length, 1.1)]


class Traffic:
    def __init__(self, sim, city, rng, n_cars=12, n_peds=16, ego=None):
        self.sim, self.city, self.rng = sim, city, rng
        self.cars, self.peds = [], []
        self.ego = ego
        self.signal_objs = []
        self._make_signals()
        for _ in range(n_cars):
            self.spawn_car()
        for _ in range(n_peds):
            self.spawn_pedestrian()
        self.class_of = {}                  # scene object id -> class name, for labels
        self.refresh_ids()

    # ------------------------------------------------------------------ signals
    def _make_signals(self):
        for sh in self.city.signal_heads:
            head = self.sim.add_object("signal_head", [sh["head"][0], sh["head"][1], -4.75], [0.35, 0.35, 1.0], sh["yaw"],
                                       [0.03, 0.03, 0.03], 0.0, False, "signal", "signals")
            lamp = self.sim.add_object("signal_lamp", [sh["lamp"][0], sh["lamp"][1], -4.75], [0.12, 0.3, 0.3], sh["yaw"],
                                       [0.2, 0.2, 0.2], 0.0, False, "signal_lamp", "signals")
            self.signal_objs.append((sh, head, lamp, None))

    def update_signals(self, t):
        out = []
        for k, (sh, head, lamp, shown) in enumerate(self.signal_objs):
            st = self.city.signal_state(sh["node"], sh["heading"], t)
            if st != shown:
                col, em = LAMP[st]
                self.sim.set_object_color(lamp, [c * 0.35 for c in col], em)
                self.signal_objs[k] = (sh, head, lamp, st)
            out.append(st)
        return out

    # ------------------------------------------------------------------ spawning
    def _free(self, p, dist):
        for a in self.cars + self.peds:
            if math.hypot(a.n - p[0], a.e - p[1]) < dist:
                return False
        if self.ego is not None and math.hypot(self.ego.n - p[0], self.ego.e - p[1]) < dist + 8:
            return False
        return True

    def spawn_car(self, lane=None, s=None, v=None):
        rng, city = self.rng, self.city
        for _ in range(60):
            L = city.lanes[int(rng.integers(len(city.lanes)))] if lane is None else city.lanes[lane]
            ss = float(rng.uniform(2, max(3, L.path.length - 6))) if s is None else s
            p, yaw = L.path.at(ss)
            if self._free(p, 12.0) or lane is not None:
                break
        else:
            return None
        length, width = float(rng.uniform(4.2, 5.1)), float(rng.uniform(1.75, 1.95))
        col = CAR_COLORS[int(rng.integers(len(CAR_COLORS)))]
        handles = []
        for size, dx, z0 in car_parts(length, width):
            handles.append(self.sim.add_object("car", [p[0], p[1], -(z0 + size[2] / 2)], list(size), yaw, list(col),
                                               0.0, True, "vehicle", "traffic"))
        a = Agent("car", p[0], p[1], yaw, float(L.speed_limit * 0.7 if v is None else v), length, width, handles,
                  route=[("lane", L.id)], s=ss, v0=float(L.speed_limit * rng.uniform(0.85, 1.08)))
        self._extend(a)
        self.cars.append(a)
        self._pose_car(a)
        return a

    def _extend(self, a, ahead=3):
        """Keep a few route elements queued (random turns at intersections)."""
        while len(a.route) - a.k < ahead + 1:
            kind, i = a.route[-1]
            if kind == "lane":
                outs = self.city.lanes[i].out
                if not outs:
                    break
                c = self.city.connectors[int(self.rng.choice(outs))]
                a.route.append(("conn", c.id))
            else:
                a.route.append(("lane", self.city.connectors[i].to_lane))

    def _block_loop(self, b, inset=1.8):
        n0, n1, e0, e1 = self.city.blocks[b]
        return [(n0 + inset, e0 + inset), (n0 + inset, e1 - inset), (n1 - inset, e1 - inset), (n1 - inset, e0 + inset)]

    def spawn_pedestrian(self, block=None):
        rng = self.rng
        nb = len(self.city.blocks)
        b = int(rng.integers(nb)) if block is None else block
        loop = self._block_loop(b)
        k = int(rng.integers(4))
        p0, p1 = np.array(loop[k]), np.array(loop[(k + 1) % 4])
        f = float(rng.uniform(0.1, 0.9))
        p = p0 + (p1 - p0) * f
        col = [float(x) for x in rng.uniform(0.05, 0.7, 3)]
        h = float(rng.uniform(1.55, 1.9))
        handle = self.sim.add_object("pedestrian", [p[0], p[1], -h / 2], [0.45, 0.5, h], 0.0, col, 0.0, True, "pedestrian",
                                     "people")
        a = Agent("pedestrian", float(p[0]), float(p[1]), 0.0, float(rng.uniform(1.1, 1.6)), 0.45, 0.5, [handle])
        a.meta = {"block": b, "corner": (k + 1) % 4, "height": h}
        a.path = Path([p, p1])
        a.s = 0.0
        a.v0 = a.v
        self.peds.append(a)
        return a

    def add_pedestrian_at(self, p, height=1.75, color=(0.7, 0.2, 0.1)):
        handle = self.sim.add_object("pedestrian", [p[0], p[1], -height / 2], [0.45, 0.5, height], 0.0, list(color), 0.0,
                                     True, "pedestrian", "people")
        a = Agent("pedestrian", float(p[0]), float(p[1]), 0.0, 0.0, 0.45, 0.5, [handle], state="scripted")
        a.meta = {"height": height}
        self.peds.append(a)
        return a

    def refresh_ids(self):
        self.class_of = {}
        for a in self.cars:
            for h in a.handles:
                self.class_of[self.sim.dynamic_object_id(h)] = "car"
        for a in self.peds:
            for h in a.handles:
                self.class_of[self.sim.dynamic_object_id(h)] = "pedestrian"
        for sh, head, lamp, _ in self.signal_objs:
            self.class_of[self.sim.dynamic_object_id(head)] = "signal"
            self.class_of[self.sim.dynamic_object_id(lamp)] = "signal_lamp"

    # ------------------------------------------------------------------ movement
    def _element_path(self, el):
        return self.city.element_path(el)

    def _lookahead(self, a, dist=45.0, step=2.0):
        """Points along the car's own path ahead, with their arc distance."""
        pts, d = [], []
        k, s = a.k, a.s
        travelled = 0.0
        while travelled < dist and k < len(a.route):
            P = self._element_path(a.route[k])
            while s < P.length and travelled < dist:
                p, _ = P.at(s)
                pts.append(p)
                d.append(travelled)
                s += step
                travelled += step
            s -= P.length
            k += 1
        return np.array(pts) if pts else np.zeros((0, 2)), np.array(d)

    def _gap_ahead(self, a, others):
        pts, dist = self._lookahead(a)
        best = (1e9, 0.0)
        if not len(pts):
            return best
        for o in others:
            if o is a:
                continue
            if abs(o.n - a.n) > 60 or abs(o.e - a.e) > 60:
                continue
            dd = np.hypot(pts[:, 0] - o.n, pts[:, 1] - o.e)
            rad = (a.width + o.width) / 2 + 0.25
            hit = np.nonzero(dd < rad)[0]
            if hit.size:
                k = hit[0]
                if dist[k] < 0.5 and o.kind != "pedestrian":
                    continue                               # beside us at the start: not ahead
                gap = dist[k] - a.length / 2 - o.length / 2
                if gap < best[0]:
                    # closing speed uses the other's speed along our direction
                    ov = o.v * math.cos(o.yaw - a.yaw) if o.kind != "pedestrian" else 0.0
                    best = (gap, max(0.0, ov))
        return best

    def _signal_stop(self, a, t):
        kind, i = a.route[a.k]
        if kind != "lane":
            return None
        L = self.city.lanes[i]
        I = self.city.nodes[L.end_node]
        d = L.path.length - a.s - a.length / 2
        if d < -1.0:
            return None
        nxt = a.route[a.k + 1] if a.k + 1 < len(a.route) else None
        if I.signal:
            st = self.city.signal_state(L.end_node, L.heading, t)
            if st == "red":
                return d
            if st == "yellow" and d > a.v * a.v / (2 * 3.5) + 1.0:
                return d
        # unprotected left: yield to oncoming traffic about to enter the box
        if nxt and nxt[0] == "conn" and self.city.connectors[nxt[1]].turn == "left" and d < 12.0:
            opp = OPPOSITE[L.heading]
            for o in self.cars + ([self.ego_agent] if self.ego_agent is not None else []):
                if o is a:
                    continue
                h = HEADINGS[opp]
                rel = np.array([o.n, o.e]) - I.center
                along = -(rel @ h)                        # metres before the box centre, for oncoming traffic
                if 0 < along < 45 and abs(math.atan2(math.sin(o.yaw - math.atan2(h[1], h[0])), math.cos(o.yaw - math.atan2(h[1], h[0])))) < 0.6 \
                        and abs(rel @ np.array([-h[1], h[0]])) < 9 and o.v > 0.5:
                    return d
        return None

    ego_agent = None

    def update(self, dt, t):
        e = self.ego
        self.ego_agent = None if e is None else Agent("ego", e.n, e.e, e.yaw, e.speed, e.spec.length, e.spec.width)
        everyone = self.cars + self.peds + ([self.ego_agent] if self.ego_agent else [])
        handles, poses, yaws = [], [], []
        for a in self.cars:
            gap, v_lead = self._gap_ahead(a, everyone)
            stop = self._signal_stop(a, t)
            if stop is not None and stop < gap:
                gap, v_lead = stop + a.length / 2 * 0, 0.0
            # IDM
            amax, b, T, s0 = 1.6, 2.5, 1.3, 2.0
            dv = a.v - v_lead
            s_star = s0 + a.v * T + a.v * dv / (2 * math.sqrt(amax * b))
            acc = amax * (1 - (a.v / max(a.v0, 0.1)) ** 4 - (s_star / max(gap, 0.1)) ** 2)
            if a.v0 == 0.0:  # scripted lead braking continues to a full stop
                acc = -7.5
            if gap < 0.3:
                acc = -8.0
            acc = float(np.clip(acc, -8.0, amax))
            a.v = max(0.0, a.v + acc * dt)
            a.s += a.v * dt
            while True:
                P = self._element_path(a.route[a.k])
                if a.s <= P.length or a.k + 1 >= len(a.route):
                    break
                a.s -= P.length
                a.k += 1
            if a.k > 2:                                    # drop what is behind
                a.route = a.route[a.k - 1:]
                a.k = 1
            self._extend(a)
            self._pose_car(a, handles, poses, yaws)
        for a in self.peds:
            self._walk(a, dt, t)
            handles.append(a.handles[0])
            poses.append([a.n, a.e, -a.meta["height"] / 2])
            yaws.append(a.yaw)
        if handles:
            self.sim.set_object_poses(np.array(handles, np.int32), np.array(poses, float), np.array(yaws, float))
        return self.update_signals(t)

    def _pose_car(self, a, handles=None, poses=None, yaws=None):
        P = self._element_path(a.route[a.k])
        p, yaw = P.at(a.s)
        a.n, a.e, a.yaw = float(p[0]), float(p[1]), float(yaw)
        direct = handles is None
        handles = [] if direct else handles
        poses = [] if direct else poses
        yaws = [] if direct else yaws
        for h, (size, dx, z0) in zip(a.handles, car_parts(a.length, a.width)):
            handles.append(h)
            poses.append([a.n + math.cos(yaw) * dx, a.e + math.sin(yaw) * dx, -(z0 + size[2] / 2)])
            yaws.append(yaw)
        if direct:
            self.sim.set_object_poses(np.array(handles, np.int32), np.array(poses, float), np.array(yaws, float))

    def _walk(self, a, dt, t):
        if a.state == "scripted":
            a.n += a.v * math.cos(a.yaw) * dt
            a.e += a.v * math.sin(a.yaw) * dt
            return
        if a.state == "wait":
            node, heading = a.meta["wait_for"]
            if self.city.plan.walk(heading, t + self.city.nodes[node].offset) or not self.city.nodes[node].signal:
                a.state = "cross"
            else:
                return
        a.s += a.v0 * dt
        if a.s >= a.path.length:
            if a.state == "cross":
                a.meta["block"] = a.meta["to_block"]
                a.meta["corner"] = a.meta["to_corner"]
                a.state = "walk"
            self._next_leg(a, t)
            a.s = 0.0
        p, yaw = a.path.at(a.s)
        a.n, a.e, a.yaw = float(p[0]), float(p[1]), float(yaw)
        a.v = a.v0 if a.state != "wait" else 0.0

    def _next_leg(self, a, t):
        """At a block corner: keep walking around the block, or cross to the next block."""
        city = self.city
        b, c = a.meta["block"], a.meta["corner"]
        loop = self._block_loop(b)
        ni, nj = len(city.ew_coord) - 1, len(city.ns_coord) - 1
        bi, bj = divmod(b, nj)
        # corner order: 0 SW, 1 SE, 2 NE, 3 NW of the block
        here = np.array(loop[c])
        options = []
        if self.rng.random() < 0.45:
            if c in (2, 3) and bi + 1 < ni:                       # cross north
                to = (bi + 1) * nj + bj
                options.append((to, 1 if c == 2 else 0, (bi + 1, bj + (1 if c == 2 else 0)), "N"))
            if c in (0, 1) and bi - 1 >= 0:                        # cross south
                to = (bi - 1) * nj + bj
                options.append((to, 2 if c == 1 else 3, (bi, bj + (1 if c == 1 else 0)), "N"))
            if c in (1, 2) and bj + 1 < nj:                        # cross east
                to = bi * nj + bj + 1
                options.append((to, 0 if c == 1 else 3, (bi + (1 if c == 2 else 0), bj + 1), "E"))
            if c in (0, 3) and bj - 1 >= 0:                        # cross west
                to = bi * nj + bj - 1
                options.append((to, 1 if c == 0 else 2, (bi + (1 if c == 3 else 0), bj), "E"))
        if options:
            to, to_c, node, heading = options[int(self.rng.integers(len(options)))]
            there = np.array(self._block_loop(to)[to_c])
            a.path = Path([here, there])
            a.meta.update(to_block=to, to_corner=to_c, wait_for=(node, heading))
            a.state = "wait"
            return
        nxt = (c + 1) % 4
        a.path = Path([here, np.array(loop[nxt])])
        a.meta["corner"] = nxt

    # ------------------------------------------------------------------ labels for training
    def objects(self):
        """Ground-truth list of other road users (for priv_* observations and scoring)."""
        out = []
        for a in self.cars + self.peds:
            out.append({"kind": a.kind, "position": [a.n, a.e], "yaw": a.yaw, "speed": a.v, "length": a.length,
                        "width": a.width})
        return out
