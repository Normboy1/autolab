#!/usr/bin/env python3
"""Fly every vehicle in a running world as a rotating formation, from outside the simulator.

    flightsim world worlds/demo.toml          # terminal 1
    python examples/world_client/swarm.py     # terminal 2 (watch at http://127.0.0.1:8080)

Shows the pattern an autonomy stack uses against flightsim: discover vehicles, wait for them
to be ready, command them, and close the loop on streamed state. Standard library only.
"""

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from flightsim.world.client import WorldApiError, WorldClient  # noqa: E402


def wait_for(client, pred, timeout=30.0, what="condition"):
    t0 = time.time()
    for state in client.stream(rate=10):
        if pred(state):
            return state
        if time.time() - t0 > timeout:
            raise TimeoutError(f"timed out waiting for {what}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--token", default=os.environ.get("FLIGHTSIM_TOKEN"))
    ap.add_argument("--center", type=float, nargs=2, default=[15.0, 5.0], metavar=("N", "E"))
    ap.add_argument("--radius", type=float, default=12.0)
    ap.add_argument("--alt", type=float, default=12.0)
    ap.add_argument("--laps", type=float, default=2.0)
    args = ap.parse_args()

    w = WorldClient(args.url, token=args.token)
    names = [v["name"] for v in w.state()["vehicles"]]
    if not names:
        sys.exit("no vehicles in the world")
    print("fleet:", ", ".join(names))

    # arm: the FSW rejects arming until its estimator has GNSS, so retry until everyone is armed
    deadline = time.time() + 30
    while True:
        st = {v["name"]: v for v in w.state()["vehicles"]}
        pending = [n for n in names if not st[n]["armed"]]
        if not pending:
            break
        if time.time() > deadline:
            sys.exit(f"could not arm: {pending}")
        for n in pending:
            w.command(n, "arm")
        time.sleep(0.5)
    for i, n in enumerate(names):
        w.command(n, "takeoff", alt=args.alt + 2.0 * i)       # stagger altitudes
    wait_for(w, lambda s: all(v["mode"] == "HOLD" for v in s["vehicles"]), what="takeoff")
    print("airborne; flying formation")

    k = len(names)
    cn, ce = args.center
    steps = int(36 * args.laps)
    for step in range(steps + 1):
        phase = 2 * math.pi * step / 36
        for i, n in enumerate(names):
            a = phase + 2 * math.pi * i / k
            try:
                w.goto(n, round(cn + args.radius * math.cos(a), 2), round(ce + args.radius * math.sin(a), 2),
                       args.alt + 2.0 * i, speed=6)
            except WorldApiError as e:
                print(f"{n}: {e}")
        time.sleep(0.7)

    print("returning to launch")
    w.command("*", "rtl")


if __name__ == "__main__":
    main()
