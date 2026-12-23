#!/usr/bin/env python3
"""Evaluate your own policy (SB3 zip, ONNX, PyTorch; any observation/action layout) in the simulator.

    PYTHONPATH=python .venv/bin/python tools/eval_policy.py runs/my_ppo --track vq2 --episodes 10
    ... tools/eval_policy.py my_policy.onnx            (+ my_policy.json beside it describing obs/action)
    ... tools/eval_policy.py --check my_policy.yaml    (load and describe only)

Episode 0 is clean (nominal drone, no estimator noise); the others randomise the drone and add
the estimator-like noise on position and velocity that the MAVLink deployment sees. Then fly
it over the real link with tools/race_mavlink.py and record it with tools/race_video.py.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy_sim import TRACKS, fly_episode, summary  # noqa: E402

from aerosim.aigp.policies import load_policy  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("policy", help="directory, model file (.zip .onnx .pt2 .pt) or config (.json .yaml)")
    ap.add_argument("--track", default="vq2", choices=TRACKS)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--check", action="store_true", help="only load the policy and print its layout")
    ap.add_argument("--json", help="write per-episode results here")
    a = ap.parse_args()
    pol = load_policy(a.policy)
    print(pol.describe(), flush=True)
    if a.check:
        return
    rows = []
    for ep in range(a.episodes):
        _, info = fly_episode(pol, a.track, seed=ep, randomize=ep > 0, noise=ep > 0)
        s = summary(info)
        rows.append(s)
        print(json.dumps({"episode": ep, **s}), flush=True)
    fin = [r["race_time"] for r in rows if r["finished"]]
    print(f"finished {len(fin)}/{len(rows)}" + (f", mean race time {np.mean(fin):.2f} s, best {min(fin):.2f} s" if fin else ""))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
