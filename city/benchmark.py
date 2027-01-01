"""The benchmark: random trips through city traffic, scored like the CARLA leaderboard.

    CITY_AREA=losangeles .venv/bin/python -m city.benchmark --first 800 --n 36      # ~16 min on 10 cores

Trip k always has the same start, goal and traffic seed. The driver was developed on trips 0-17, 300-317, 511, 700-710,
720-737 and 740-775; the exams in the README are trips it had not seen at the time. Next unseen: 936 and up.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .lexus import LexusDBW
from .lexus_gates import _map
from .driver import ModularDriver
from .osm import DEFAULT
from .scenarios import episode, random_route

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def trip(rmap, k):
    return random_route(rmap, np.random.default_rng(10000 + k))


def _drive(k):
    rm = _map()
    start, goal = trip(rm, k)
    waiting = Counter()

    def rec(w, d):
        if w.ego.speed < 0.2:
            waiting[d.reason.rstrip("0123456789 ")] += 0.05
    r = episode(rm, ModularDriver, start, goal, seed=k, ego_kw=dict(vehicle_cls=LexusDBW), record=rec)
    return dict(r, trip=k, waiting={a: round(b) for a, b in waiting.most_common(3)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=18)
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    R = []
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(_drive, k) for k in range(a.first, a.first + a.n)]):
            r = f.result()
            R.append(r)
            print(f"trip {r['trip']}: score {r['driving_score']:.2f}, {100 * r['completion']:.0f} % of {r['route_m']:.0f} m "
                  f"in {r['time']:.0f} s", [(e["kind"], e.get("speed")) for e in r["infractions"]],
                  r["waiting"] if r["completion"] < 0.99 else "", flush=True)
    R.sort(key=lambda r: r["trip"])
    print(f"{DEFAULT}: mean score {np.mean([r['driving_score'] for r in R]):.3f}, finished "
          f"{sum(r['completion'] > 0.99 for r in R)}/{len(R)}, without incident {sum(not r['infractions'] for r in R)}/{len(R)}, "
          f"{sum(r['route_m'] * r['completion'] for r in R) / 1000:.1f} km")
    out = os.path.join(ROOT, "runs", "city", f"benchmark_{DEFAULT}_{a.first}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(R, f, indent=1, default=float)


if __name__ == "__main__":
    main()
