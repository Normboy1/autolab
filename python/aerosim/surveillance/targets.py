"""People and vehicles that move about the open world, for surveillance missions.

Cars drive the arena's roads (right-hand lane, U-turn at the ends); people walk between random
points inside zones and pause now and then. Everything sits on the terrain. Each target knows its
scene object ids, so camera segmentation gives exact labels.
"""
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

CAR_COLORS = [(0.75, 0.1, 0.1), (0.1, 0.2, 0.6), (0.9, 0.9, 0.9), (0.1, 0.1, 0.1), (0.5, 0.5, 0.55),
              (0.85, 0.65, 0.1), (0.15, 0.4, 0.2), (0.3, 0.3, 0.75)]
PERSON_COLORS = [(0.7, 0.2, 0.1), (0.15, 0.25, 0.55), (0.2, 0.45, 0.2), (0.85, 0.75, 0.2), (0.3, 0.3, 0.3),
                 (0.9, 0.9, 0.85), (0.55, 0.1, 0.45)]
CLASSES = ("person", "vehicle")

# zones in the airfield sector (n, e centre; half sizes; people count)
ZONES = {
    "apron": ((-540.0, -835.0), (45.0, 30.0), 6),
    "hangars": ((-700.0, -840.0), (40.0, 25.0), 3),
    "farm_track": ((-420.0, -640.0), (60.0, 40.0), 4),
    "field_camp": ((-250.0, -980.0), (35.0, 35.0), 5),
}


@dataclass
class Target:
    kind: str                 # "person" | "vehicle"
    n: float
    e: float
    yaw: float
    v: float
    handles: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def pos(self):
        return np.array([self.n, self.e])


class Polyline:
    def __init__(self, pts):
        self.p = np.asarray(pts, float)
        seg = np.diff(self.p, axis=0)
        self.L = np.linalg.norm(seg, axis=1)
        self.cum = np.r_[0.0, np.cumsum(self.L)]
        self.length = float(self.cum[-1])

    def at(self, s):
        s = float(np.clip(s, 0.0, self.length - 1e-6))
        i = int(np.searchsorted(self.cum, s, side="right") - 1)
        i = min(i, len(self.L) - 1)
        f = (s - self.cum[i]) / self.L[i]
        d = (self.p[i + 1] - self.p[i]) / self.L[i]
        return self.p[i] + f * (self.p[i + 1] - self.p[i]), math.atan2(d[1], d[0])


def arena_roads(arena="open_world.json", names=None):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    d = json.load(open(os.path.join(root, "data", "arenas", arena)))
    roads = {r["name"]: r for r in d["terrain"]["roads"]}
    return {k: roads[k] for k in (names or roads)}


class TargetWorld:
    """Spawn and move targets. `update(dt)` once per control step (cheap: one batched pose call)."""

    def __init__(self, sim, seed=0, roads=("airfield_road", "mountain_road"), cars_per_road=3, zones=ZONES,
                 car_speed=(7.0, 13.0), people_scale=1.0):
        self.sim = sim
        self.rng = np.random.default_rng(seed)
        self.targets = []
        self.roads = {}
        for name, r in arena_roads(names=list(roads)).items():
            self.roads[name] = (Polyline(r["points"]), float(r["width"]))
        for name, (pl, w) in self.roads.items():
            for _ in range(cars_per_road):
                self._spawn_car(name, pl, w, car_speed)
        for zname, (c, half, count) in zones.items():
            for _ in range(int(round(count * people_scale))):
                self._spawn_person(zname, np.array(c), np.array(half))
        self.class_of = {}
        for k, t in enumerate(self.targets):
            t.ids = [int(sim.dynamic_object_id(h)) for h in t.handles]
            for i in t.ids:
                self.class_of[i] = (t.kind, k)
        self._place_all()

    # ------------------------------------------------------------------ spawning
    def ground(self, n, e):
        return float(self.sim.terrain_height(float(n), float(e)))

    def _spawn_car(self, road, pl, width, speed):
        rng = self.rng
        L, W = float(rng.uniform(4.2, 5.0)), float(rng.uniform(1.75, 1.95))
        col = list(CAR_COLORS[int(rng.integers(len(CAR_COLORS)))])
        parts = [((L, W, 0.85), 0.0, 0.25), ((L * 0.52, W * 0.9, 0.55), -0.15 * L, 1.1)]
        handles = [self.sim.add_object("car", [0.0, 0.0, -50.0], list(size), 0.0, col, 0.0, False, "vehicle", "traffic")
                   for size, _, _ in parts]
        t = Target("vehicle", 0.0, 0.0, 0.0, float(rng.uniform(*speed)), handles)
        t.meta = {"road": road, "s": float(rng.uniform(0, pl.length)), "dir": int(rng.choice([-1, 1])),
                  "parts": parts, "lane": width / 4, "length": L}
        self.targets.append(t)

    def _spawn_person(self, zone, c, half):
        rng = self.rng
        h = float(rng.uniform(1.6, 1.9))
        col = list(PERSON_COLORS[int(rng.integers(len(PERSON_COLORS)))])
        handle = self.sim.add_object("pedestrian", [0.0, 0.0, -50.0], [0.45, 0.5, h], 0.0, col, 0.0, False,
                                     "pedestrian", "people")
        p = c + rng.uniform(-1, 1, 2) * half
        t = Target("person", float(p[0]), float(p[1]), float(rng.uniform(-math.pi, math.pi)), 0.0, [handle])
        t.meta = {"zone": zone, "c": c, "half": half, "goal": None, "wait": float(rng.uniform(0, 6)), "h": h,
                  "speed": float(rng.uniform(1.1, 1.6))}
        self.targets.append(t)

    # ------------------------------------------------------------------ motion
    def update(self, dt):
        for t in self.targets:
            if t.kind == "vehicle":
                pl, _ = self.roads[t.meta["road"]]
                s = t.meta["s"] + t.meta["dir"] * t.v * dt
                if s <= 0.0 or s >= pl.length:                  # U-turn at the end of the road
                    t.meta["dir"] *= -1
                    s = float(np.clip(s, 0.0, pl.length))
                t.meta["s"] = s
                p, yaw = pl.at(s)
                if t.meta["dir"] < 0:
                    yaw += math.pi
                lane = t.meta["lane"]                            # keep right
                t.n = float(p[0] - math.sin(yaw) * lane)
                t.e = float(p[1] + math.cos(yaw) * lane)
                t.yaw = float(yaw)
            else:
                m = t.meta
                if m["wait"] > 0:
                    m["wait"] -= dt
                    t.v = 0.0
                    continue
                if m["goal"] is None:
                    m["goal"] = m["c"] + self.rng.uniform(-1, 1, 2) * m["half"]
                d = m["goal"] - t.pos
                dist = float(np.linalg.norm(d))
                if dist < 0.5:
                    m["goal"] = None
                    m["wait"] = float(self.rng.exponential(4.0)) if self.rng.random() < 0.6 else 0.0
                    t.v = 0.0
                    continue
                t.yaw = math.atan2(d[1], d[0])
                t.v = m["speed"]
                step = min(dist, t.v * dt)
                t.n += float(d[0] / dist * step)
                t.e += float(d[1] / dist * step)
        self._place_all()

    def _place_all(self):
        H, P, Y = [], [], []
        for t in self.targets:
            g = self.ground(t.n, t.e)
            if t.kind == "vehicle":
                for h, (size, dx, z0) in zip(t.handles, t.meta["parts"]):
                    H.append(h)
                    P.append([t.n + math.cos(t.yaw) * dx, t.e + math.sin(t.yaw) * dx, -(g + z0 + size[2] / 2)])
                    Y.append(t.yaw)
            else:
                H.append(t.handles[0])
                P.append([t.n, t.e, -(g + t.meta["h"] / 2)])
                Y.append(t.yaw)
        self.sim.set_object_poses(np.array(H, np.int32), np.array(P, float), np.array(Y, float))

    # ------------------------------------------------------------------ truth
    def truth(self):
        """(n, e, ground height, vn, ve, kind) per target."""
        out = []
        for t in self.targets:
            out.append((t.n, t.e, self.ground(t.n, t.e), t.v * math.cos(t.yaw), t.v * math.sin(t.yaw), t.kind))
        return out

    def centroid3(self, k):
        t = self.targets[k]
        g = self.ground(t.n, t.e)
        hz = 0.9 if t.kind == "vehicle" else t.meta["h"] / 2
        return np.array([t.n, t.e, -(g + hz)])
