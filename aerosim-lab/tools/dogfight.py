"""Run an AI dogfight (game) headless and print the scoreboard.

    PYTHONPATH=python .venv/bin/python tools/dogfight.py --seed 1 --per-team 3 --time 300
    -> runs/dogfight/seed1/{battle.jsonl, summary.json}
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
from aerosim.combat.battle import Battle  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--per-team", type=int, default=3)
    ap.add_argument("--time", type=float, default=300.0, help="time limit, s")
    ap.add_argument("--wind", type=float, default=3.0, help="wind at 20 ft, m/s (from the west)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    t0 = time.time()

    def progress(b):
        if not a.quiet:
            alive = " ".join(f"{c.name}{'' if c.alive else '(x)'}" for c in b.crafts)
            print(f"  t={b.t:6.1f}s  {alive}", flush=True)

    b = Battle(seed=a.seed, per_team=a.per_team, wind=(a.wind, 270.0, 0.6)).run(a.time, progress=progress)
    out = b.save(a.out or os.path.join("runs", "dogfight", f"seed{a.seed}"))
    s = b.summary()
    print(f"\nWinner: {s['winner'] or 'draw'} after {s['duration_s']} s  ({time.time() - t0:.0f} s wall)")
    for e in s["kills"]:
        print(f"  {e['t']:6.1f}s  {e['target']} ({e['team']}) down: {e['cause']}" + (f", by {e['by']}" if e["by"] else ""))
    print(f"\n{'pilot':8s} {'team':5s} {'skill':>5s} {'kills':>5s} {'asst':>4s} {'shots':>5s} {'hits':>4s} {'acc':>5s}  status")
    for r in s["pilots"]:
        print(f"{r['name']:8s} {r['team']:5s} {r['skill']:5.2f} {r['kills']:5d} {r['assists']:4d} {r['shots']:5d} "
              f"{r['hits']:4d} {r['accuracy']:5.1%}  {'flying' if r['survived'] else 'down at %ss' % r['died_t']}")
    print(f"\nsaved {out}")
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
