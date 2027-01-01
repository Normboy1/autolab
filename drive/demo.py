"""Watch the system repeat a taught route in an empty lot, with a person walking out in front of it.

    .venv/bin/python -m drive.demo                  # then open http://127.0.0.1:8096/
"""
from __future__ import annotations

import argparse
import json
import math
import os
from http.server import ThreadingHTTPServer

import numpy as np

from city.lexus import LEXUS_ES350
from city import lexus_mesh
from city.viewer import handler

from .autonomy import Autonomy, Route
from .controller import FAULTS, MODES, READY
from .simcar import SimCar, run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "drive", "lot.json")


def lot_drive(seed=1, noise=0.02):
    """Positions logged while a person drives the lot by hand: straights (0, metres) and quarter turns (+-1, radius)."""
    rng, P, h = np.random.default_rng(seed), [np.zeros(2)], 0.0
    for kind, val in [(0, 20), (1, 7), (0, 8), (1, 7), (0, 14), (-1, 7), (0, 4), (-1, 7), (0, 10)]:
        for _ in range(int((val if kind == 0 else math.pi / 2 * val) / 0.1)):
            h += kind * 0.1 / val
            P.append(P[-1] + 0.1 * np.array([math.cos(h), math.sin(h)]))
    return np.array(P) + rng.normal(0, noise, (len(P), 2))


def walker(t0, x, y0, y1, wait=5.0, speed=1.3):
    """A person who walks from y0 to y1 at x, stands there for a while, then walks back."""
    leg = max(abs(y1 - y0) / speed, 1e-6)

    def at(t):
        u = t - t0
        f = min(1.0, max(0.0, u / leg)) if u < leg + wait else max(0.0, 1 - (u - leg - wait) / leg)
        return x, y0 + f * (y1 - y0), 0.3
    return at


def record():
    route = Route.from_log(lot_drive())
    car = SimCar(0, 0, 0, seed=3, obstacles=[walker(6.0, 17.0, 5.0, 0.0), walker(0.0, 8.0, 27.0, 27.0)])
    auto, frames = Autonomy(route), []

    def rec(c, a):
        if round(c.t * 100) % 10 or c.out is None:
            return
        b = LEXUS_ES350.b
        o = c.out
        why = "safety driver starting the system" if o.mode == READY else a.reason
        if o.fault:
            why = f"{MODES[o.mode]}: {FAULTS[o.fault]}"
        frames.append(dict(e=[round(float(v), 3) for v in (c.x + b * math.cos(c.h), c.y + b * math.sin(c.h), c.h,
                                                           c.v, c.steer)], why=why, s="",
                           a=[[i, 1, round(p[0], 2), round(p[1], 2), 0.0, 0] for i, p in enumerate(c.circles())]))
    log = run(car, auto, 150, rec)
    off = max(np.min(np.hypot(*(route.pts - q).T)) for q in log[::20, 1:3])
    lanes = [[[-15.0, y], [48.0, y]] for y in np.arange(-10, 42, 4.0)]
    title = (f"Empty-lot test: {'finished' if auto.done else 'did not finish'}, {off * 100:.0f} cm max from taught line, "
             f"{log[:, 10].min():.1f} m closest to a person")
    return dict(dt=0.1, title=title, frames=frames, path=route.pts.round(2).tolist(), lights=[], lanes=lanes,
                crosswalks=[], buildings=[dict(p=[[-15, 44], [48, 44], [48, 56], [-15, 56]], h=6.0)],
                route=0, result=dict(driving_score=0.0, completion=0.0, infractions=[]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--no-serve", action="store_true")
    a = ap.parse_args()
    d = record()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(d, f)
    print(d["title"], flush=True)
    if not a.no_serve:
        lexus_mesh.ensure()
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(OUT))
        print(f"http://127.0.0.1:{a.port}/", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
