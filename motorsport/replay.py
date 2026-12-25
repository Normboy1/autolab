"""Build the web page that needs no installation: recorded races, played back by the same viewer.

    python -m motorsport.replay --out runs/site       # then: python -m http.server -d runs/site
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor

from .app import TITLES, VENDOR, WEB, describe
from .driver import Circuit
from .race import DT, Race

SHOWS = [("SaoPaulo", 3, 101, 70.0), ("Silverstone", 3, 7, None), ("Suzuka", 3, 11, 95.0), ("Monza", 3, 1, None)]   # circuit, laps, seed, rain at
KEYS = ["i", "x", "y", "h", "v", "st", "fx", "ax", "ay", "s", "n", "lane", "goal", "lap", "gap", "best", "done", "why", "drs", "grip", "slip", "sees"]
HZ = 10


def record(job):
    (name, laps, seed, rain), out = job
    c = Circuit.load(name)
    r = Race(c, 8, laps, seed, rain_at=rain)
    frames, after = [], 0.0
    while after < 4.0 and r.t < 200 * laps:
        if r.k % round(1 / HZ / DT) == 0:
            f = r.snapshot()
            cars = [[int(v) if isinstance(v, bool) else v for v in (q[k] for k in KEYS)] for q in f.pop("cars")]
            frames.append([f["t"], f["wet"], int(f["raining"]), f["surface"], f["passes"], f["contacts"], int(f["over"]), cars])
        r.step()
        after += DT * r.done
    with open(os.path.join(out, name + ".json"), "w") as f:
        json.dump(dict(track=describe(c, r.entries[-1].d), keys=KEYS, laps=laps, hold=r.hold, frames=frames), f, separators=(",", ":"))
    return dict(name=name, title=TITLES.get(name, name) + (", rain" if rain else ""), passes=r.passes, contacts=r.contacts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    out = ap.parse_args().out
    data = os.path.join(out, "data")
    os.makedirs(data, exist_ok=True)
    shutil.copytree(WEB, out, dirs_exist_ok=True)
    for part in ("LICENSE", "build", "jsm/controls", "jsm/utils"):
        src, dst = os.path.join(VENDOR, part), os.path.join(out, "three", part)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(src, dst)
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        shows = list(pool.map(record, [(s, data) for s in SHOWS]))
    with open(os.path.join(data, "index.json"), "w") as f:
        json.dump(shows, f)
    print(*shows, sep="\n")


if __name__ == "__main__":
    main()
