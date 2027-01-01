"""Simulation gates for the drive-by-wire Lexus: what the twin must pass before any hardware is bought.

    .venv/bin/python -m city.lexus_gates                 # all gates, ~10 parallel workers
    .venv/bin/python -m city.lexus_gates --quick         # fewer routes

G1 benchmark       20 downtown routes in traffic: mean driving score >= 0.95, no collisions
G2 latency margin  command latency 150 ms (3x nominal) on 8 routes: no collisions, score >= 0.90
G3 weak actuators  steering rate halved, brake latency doubled, 80 % brake force, 8 routes: no collisions,
                   never off the road, lane deviation < 1.5 m
G4 watchdog        autonomy computer dies at cruise: car stops within 30 m, lane deviation < 0.75 m
G5 e-stop          from 25 mph: stops within 15 m
G6 GPS degraded    RTK float in urban canyons (bias ~0.5 m), 8 routes: no collisions, score >= 0.90
G7 comfort         on the G1 drives: 99th-percentile jerk <= 6 m/s^3, peak lateral accel <= 3 m/s^2
G8 jaywalker       pedestrian steps out at 25 mph: no collision from 30 / 22 / 19 m; from 16 m (inside the
                   ~15.8 m physical stopping distance including reaction) impact speed <= 3 m/s
G9 stuck throttle  the throttle jams wide open at 25 mph, e-stop pressed 0.5 s later: stops within 30 m of the jam and
                   stays stopped (the electric booster does not lose its vacuum, as the stock brakes do)
"""
from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .lexus import LexusDBW, Retrofit
from .driver import Localizer, ModularDriver
from .referee import Referee
from .roadmap import RoadMap
from .scenarios import episode, random_route
from .world import World

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "city", "lexus_gates.json")
_MAP = None


def _map():
    global _MAP
    if _MAP is None:
        _MAP = RoadMap.load()
    return _MAP


def _routes(n, seed=0):
    rng = np.random.default_rng(seed)
    return [random_route(_map(), rng) for _ in range(n)]


def _drive(args):
    """One route episode with the Lexus. args: (k, start, goal, retrofit kwargs, float_sigma)."""
    k, start, goal, rk, fsig = args
    rm = _map()

    def make(world, g):
        loc = Localizer(world.ego, np.random.default_rng(k + 99), float_sigma=fsig) if fsig is not None else None
        return ModularDriver(world, g, localizer=loc)

    res = episode(rm, make, start, goal, seed=k, ego_kw=dict(vehicle_cls=LexusDBW, retrofit=Retrofit(**rk)))
    res["route"] = k
    return res


def _summ(results):
    coll = sum(1 for r in results for e in r["infractions"] if e["kind"].startswith("collision"))
    # off-road and building contact count against every gate that requires "no collisions"
    coll += sum(1 for r in results for e in r["infractions"] if e["kind"] == "off_road")
    return dict(mean_score=round(float(np.mean([r["driving_score"] for r in results])), 3),
                collisions=coll,
                infractions=sorted(e["kind"] for r in results for e in r["infractions"]),
                completion=round(float(np.mean([r["completion"] for r in results])), 3),
                km=round(sum(r["route_m"] * r["completion"] for r in results) / 1000, 2),
                max_lane_dev=max(r["max_lane_dev"] for r in results),
                jerk_p99=round(float(np.max([r["jerk_p99"] for r in results])), 2),
                max_lat_accel=max(r["max_lat_accel"] for r in results))


def _route_gate(pool, routes, rk=None, fsig=None):
    jobs = [(k, s, g, rk or {}, fsig) for k, (s, g) in enumerate(routes)]
    return list(pool.map(_drive, jobs))


def gate_watchdog(_=None):
    """Drive a route; at 40 s the autonomy computer goes silent. Measure stop distance, lane deviation."""
    rm = _map()
    s, g = _routes(3)[2]
    w = World(rm, n_cars=0, seed=5)
    w.spawn_ego(s, 5.0, vehicle_cls=LexusDBW)
    drv = ModularDriver(w, g)
    ref = Referee(w, drv.path)
    dt = 0.05
    out = None
    while w.t < 120:
        st, ac = drv.act(dt)
        cut = w.t > 40 and w.ego.speed > 8.0 or (out is not None)
        if cut and out is None:
            out = dict(speed_at_cut=round(w.ego.speed, 2), x0=w.ego.pos.copy())
        w.step(dt, None if cut else st, None if cut else ac)
        ref.step(dt)
        if out is not None and w.ego.speed < 0.01:
            break
    d = float(np.hypot(*(w.ego.pos - out["x0"])))
    return dict(speed_at_cut=out["speed_at_cut"], stop_distance=round(d, 1), fault=w.ego.fault,
                max_lane_dev=round(ref.max_lat_dev, 2))


def gate_estop(_=None):
    c = LexusDBW(0, 0, 0, 25 * 0.44704)
    c.estop()
    while c.speed > 0.01:
        c.step(0.0, 1.0, 0.05)
    return dict(speed=11.18, stop_distance=round(float(c.x[0]), 1))


def gate_stuck_throttle(_=None):
    c = LexusDBW(0, 0, 0, 25 * 0.44704)
    c.r.throttle_stuck = 1.0
    for k in range(400):
        if k == 10:
            c.estop()
        c.step(0.0, 0.0, 0.05)
        if k > 10 and c.speed < 0.01:
            break
    d = float(c.x[0])
    for _ in range(200):
        c.step(0.0, 0.0, 0.05)
    return dict(stop_distance=round(d, 1), speed_after=round(c.speed, 2), crept=round(float(c.x[0]) - d, 2))


class _JaywalkWorld(World):
    """Empty street; one pedestrian who walks out from the kerb when the ego is `trigger` metres away."""

    def __init__(self, rmap, trigger, **kw):
        kw["n_cars"] = 0
        kw.pop("jaywalk_prob", None)
        super().__init__(rmap, max_peds=0, **kw)
        self.trigger, self.walker, self.walk_v = trigger, None, 1.6

    def place(self, lane_id, s_ped):
        ln = self.map.lanes[lane_id]
        p, h = ln.at(s_ped)
        n = np.array([-math.sin(float(h)), math.cos(float(h))])
        self.walker = dict(pos=p - n * 4.0, start=p - n * 4.0, dir=n, go=False, s=s_ped, lane=lane_id)

    def actors(self):
        out = super().actors()
        if self.walker is not None:
            hn = math.atan2(self.walker["dir"][1], self.walker["dir"][0])
            v = self.walk_v if self.walker["go"] else 0.0
            out.append(dict(kind="ped", id=999, pos=self.walker["pos"].copy(), heading=hn,
                            vel=v * self.walker["dir"], size=(0.5, 0.5, 1.75)))
        return out

    def step(self, dt, steer_cmd=0.0, accel_cmd=0.0):
        super().step(dt, steer_cmd, accel_cmd)
        wk = self.walker
        if wk is not None and self.ego is not None:
            if not wk["go"] and np.hypot(*(self.ego.pos - wk["pos"])) < self.trigger:
                wk["go"] = True
            if wk["go"]:
                wk["pos"] = wk["pos"] + wk["dir"] * self.walk_v * dt


def gate_jaywalker(trigger):
    rm = _map()
    lane = max((ln for ln in rm.lanes if ln.kind == "lane" and ln.control == "none" and ln.right < 0),
               key=lambda ln: ln.length)
    w = _JaywalkWorld(rm, trigger, seed=1)
    w.spawn_ego(lane.id, 5.0, v=25 * 0.44704, vehicle_cls=LexusDBW)
    w.place(lane.id, min(lane.length - 5.0, 5.0 + 60.0))
    goal = lane.succ[0] if lane.succ else lane.id
    drv = ModularDriver(w, rm.lanes[goal].succ[0] if rm.lanes[goal].succ else goal)
    ref = Referee(w, drv.path)
    dt = 0.05
    while w.t < 25:
        st, ac = drv.act(dt)
        w.step(dt, st, ac)
        ref.step(dt)
        wk = w.walker
        crossed = (wk["pos"] - wk["start"]) @ wk["dir"] > 8.0
        passed = (w.ego.pos - wk["start"]) @ np.array([math.cos(w.ego.heading), math.sin(w.ego.heading)]) > 15.0
        if crossed or passed:
            break
    hits = [e for e in ref.events if e["kind"].startswith("collision")]
    return dict(trigger_m=trigger, collision=bool(hits), impact_speed=hits[0]["speed"] if hits else 0.0,
                min_ped_dist=ref.result()["min_ped_dist"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    n1, n2 = (8, 4) if a.quick else (20, 8)
    routes = _routes(n1)
    rep = {}
    with ProcessPoolExecutor(a.workers) as pool:
        futs = {
            "watchdog": pool.submit(gate_watchdog),
            "estop": pool.submit(gate_estop),
            "stuck": pool.submit(gate_stuck_throttle),
            "jaywalk": [pool.submit(gate_jaywalker, d) for d in (30.0, 22.0, 19.0, 16.0)],
        }
        g1 = _route_gate(pool, routes)
        g2 = _route_gate(pool, routes[:n2], rk=dict(cmd_latency=0.15))
        g3 = _route_gate(pool, routes[:n2], rk=dict(steer_scale=0.5, brake_latency=0.12, brake_scale=0.8))
        g6 = _route_gate(pool, routes[:n2], fsig=0.5)
        wd, es, sk = (futs[k].result() for k in ("watchdog", "estop", "stuck"))
        jw = [f.result() for f in futs["jaywalk"]]
    s1, s2, s3, s6 = _summ(g1), _summ(g2), _summ(g3), _summ(g6)
    gates = [
        ("G1 benchmark", s1["mean_score"] >= 0.95 and s1["collisions"] == 0, s1),
        ("G2 latency 150 ms", s2["mean_score"] >= 0.90 and s2["collisions"] == 0, s2),
        ("G3 weak actuators", s3["collisions"] == 0 and "off_road" not in s3["infractions"]
         and s3["max_lane_dev"] < 1.5, s3),
        ("G4 watchdog", wd["stop_distance"] <= 30 and wd["max_lane_dev"] < 0.75, wd),
        ("G5 e-stop", es["stop_distance"] <= 15, es),
        ("G6 GPS degraded", s6["mean_score"] >= 0.90 and s6["collisions"] == 0, s6),
        ("G7 comfort", s1["jerk_p99"] <= 6.0 and s1["max_lat_accel"] <= 3.0,
         dict(jerk_p99=s1["jerk_p99"], max_lat_accel=s1["max_lat_accel"])),
        ("G8 jaywalker", not any(j["collision"] for j in jw if j["trigger_m"] >= 19)
         and all(j["impact_speed"] <= 3.0 for j in jw), jw),
        ("G9 stuck throttle", sk["stop_distance"] <= 30 and sk["speed_after"] < 0.01 and sk["crept"] < 0.1, sk),
    ]
    for name, ok, info in gates:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {info}", flush=True)
    rep = dict(gates=[dict(name=n, passed=bool(ok), info=i) for n, ok, i in gates],
               g1=g1, g2=g2, g3=g3, g6=g6)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(rep, f, indent=1, default=float)
    print("all gates passed" if all(ok for _, ok, _ in gates) else "NOT READY FOR HARDWARE")


if __name__ == "__main__":
    main()
