"""Collect real sensor and camera frames from matched braking experiments."""
import base64
import csv
from dataclasses import asdict
import json

import cv2
import numpy as np

from aerosim.driving.benchmark import CASES, POLICIES, run_case


def recording(case, seed, wet, policy):
    frames = []

    def record(env, actor, points, decision):
        # A display camera only. No camera data enters the planner.
        rgb = env.render(800, 450, view="high" if case == "braking" else "chase")
        ok, jpeg = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise OSError("Camera capture failed")
        visible = points[(points[:, 0] > 0) & (points[:, 0] < 40) & (abs(points[:, 1]) < 19)]
        frames.append(dict(time=round(env.t, 3), speed=round(env.car.speed, 3),
                           xy=np.rint(visible*100).astype(int).tolist(), decision=asdict(decision),
                           image=base64.b64encode(jpeg).decode("ascii")))

    result = run_case(case, seed, wet, policy, capture=record)
    return {"result": result, "frames": frames}


def inspect_failure(rows):
    """Replay the first incomplete predictive case in matched conditions, when present."""
    failure = next((r for r in rows if r["policy"] == "predictive" and not r["success"]), None)
    if failure is None:
        return None
    replay = {p: recording(failure["case"], failure["seed"], failure["wet"], p) for p in POLICIES}
    for trial in replay.values():
        if trial["result"] not in rows:
            raise RuntimeError("Recording changed the benchmark outcome")
    return replay


def collect(directory, seeds, example):
    directory.mkdir(exist_ok=True, parents=True)
    rows = []
    for case in CASES:
        for seed in seeds:
            for wet in (False, True):
                for policy in POLICIES:
                    rows.append(run_case(case, seed, wet, policy))
        print(f"{case}: {len(rows)} evaluations complete", flush=True)
    with (directory / "trials.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    clips = {}
    for case in CASES:
        clips[case] = {}
        for policy in POLICIES:
            trial = recording(case, example, True, policy)
            print(case, policy, trial["result"], flush=True)
            clips[case][policy] = trial
    (directory / "city.json").write_text(json.dumps(dict(trials=rows, clips=clips, failure=inspect_failure(rows)), separators=(",", ":"), allow_nan=False))
