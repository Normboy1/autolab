"""Routes and episodes: drive the ego from A to B through traffic and score it.

    .venv/bin/python -m city.scenarios --routes 10 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .osm import TRAFFIC
from .planner import RefPath, route
from .referee import Referee
from .roadmap import RoadMap
from .world import World

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "city")


def random_route(rmap, rng, min_len=500.0, max_len=1500.0):
    lanes = [ln for ln in rmap.lanes if ln.kind == "lane" and ln.length > 30 and ln.succ and ln.pred]
    for _ in range(500):
        a, b = rng.choice(len(lanes), 2, replace=False)
        a, b = lanes[a], lanes[b]
        seq = route(rmap, (a.id, 5.0), b.id)
        if seq is None:
            continue
        L = sum(rmap.lanes[i].length for i in seq)
        if min_len <= L <= max_len:
            return a.id, b.id
    raise RuntimeError("no route found")


def episode(rmap, make_driver, start, goal, seed=0, n_cars=None, jaywalk=None, time_limit=None, dt=0.05,
            warmup=20.0, record=None, on_step=None, ego_kw=None, world_cls=None, cut_at=None):
    tr = dict(TRAFFIC.get(getattr(rmap, "area", ""), dict(n_cars=40)))       # the city's usual traffic
    jw = tr.pop("jaywalk", 0.0)
    if n_cars is not None:
        tr["n_cars"] = n_cars
    world = (world_cls or World)(rmap, jaywalk_prob=jw if jaywalk is None else jaywalk, seed=seed,
                                 focus=rmap.lanes[start].at(5.0)[0], **tr)
    for _ in range(int(warmup / dt)):
        world.step(dt)
    world.spawn_ego(start, 5.0, 0.0, **(ego_kw or {}))
    driver = make_driver(world, goal)
    path = getattr(driver, "path", None) or RefPath(rmap, route(rmap, world.ego_lane, goal), 5.0)
    ref = Referee(world, path)
    limit = time_limit or (60.0 + path.length / (2.0 if world.bubble else 3.0))    # dense city: slower trips
    t0 = time.time()
    while world.t - warmup < limit:
        steer, acc = driver.act(dt)
        if cut_at is not None and world.t - warmup >= cut_at:
            steer = acc = None                       # autonomy computer goes silent
        world.step(dt, steer, acc)
        if getattr(driver, "path", path) is not path:              # it took another way
            path = driver.path
            ref.reroute(path)
        ref.step(dt)
        if record is not None:
            record(world, driver)
        if on_step is not None:
            on_step(world, driver, ref)
        if driver.done:
            break
    res = ref.result()
    res.update(driver=driver.name, seed=seed, start=int(start), goal=int(goal),
               wall=round(time.time() - t0, 1), realtime_factor=round((world.t - warmup) / max(time.time() - t0, 1e-6), 1))
    return res


def main():
    from .driver import ModularDriver
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cars", type=int, default=None)
    ap.add_argument("--jaywalk", type=float, default=None)
    a = ap.parse_args()
    rmap = RoadMap.load()
    rng = np.random.default_rng(a.seed)
    results = []
    for k in range(a.routes):
        s, g = random_route(rmap, rng)
        r = episode(rmap, ModularDriver, s, g, seed=a.seed * 1000 + k, n_cars=a.cars, jaywalk=a.jaywalk)
        results.append(r)
        print(k, {x: r[x] for x in ("driving_score", "completion", "time", "route_m", "realtime_factor")},
              [e["kind"] for e in r["infractions"]], flush=True)
    ds = np.mean([r["driving_score"] for r in results])
    print("mean driving score", round(ds, 3))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"modular_seed{a.seed}.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
