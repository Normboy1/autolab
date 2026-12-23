#!/usr/bin/env python3
"""Fly the AIGP reference stack N times and score every run, not just whether it finished.

    PYTHONPATH=python python3 tools/aigp_score.py --camera oracle --seeds 0 10 --out runs/
    PYTHONPATH=python python3 tools/aigp_score.py --camera render --real-camera --delay --seeds 0 5

Writes one summary JSON per run (gate margins, sequence, estimator error, freezes, latency,
strikes) and aggregate.json (finish rate, times, margins, strikes per run). Courses are
aerosim.aigp.courses.random_course(10000 + seed) in the VQ hall. To score your own flyer, use
aerosim.scoring.RunRecorder (any loop) or ScoredEnv (Gymnasium); see docs/scoring.md.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import aerosim                                    # noqa: E402
from aerosim import scoring                       # noqa: E402
from aerosim.aigp import courses, links, racer, vision   # noqa: E402

PILLARS = [(-8, -6), (20, 6), (-30, 9), (-30, 17)]


def one_run(seed, camera="oracle", real_camera=False, delay=False, max_time=200.0, limits=None):
    tr = courses.random_course(10000 + seed, avoid=PILLARS)
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/racing_aigp_vq.json")
    sim.load_track_json(json.dumps(tr))
    rc = racer.Racer(tr, detector=vision.GateDetector() if camera == "render" else None)
    rec = scoring.RunRecorder(sim, limits=limits, meta={"seed": seed, "course": tr.get("name", ""), "camera": camera,
                                                        "real_camera": real_camera, "delay": delay})
    rec.record()
    links.SimLink(sim, camera=camera, seed=seed, recorder=rec,
                  camera_effects=True if real_camera else None,
                  frame_delay=True if delay else None).run(rc, max_time=max_time)
    return rec.summary()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", choices=("render", "oracle"), default="oracle")
    ap.add_argument("--real-camera", action="store_true", help="add the real-camera model (blur, shutter, noise...)")
    ap.add_argument("--delay", action="store_true", help="deliver frames late, with jitter and drops")
    ap.add_argument("--seeds", nargs=2, type=int, default=(0, 10))
    ap.add_argument("--max-time", type=float, default=200.0)
    ap.add_argument("--out", help="folder for run_<seed>.json and aggregate.json")
    a = ap.parse_args()
    if a.out:
        os.makedirs(a.out, exist_ok=True)

    def show(s):
        r = s["result"]
        print(json.dumps({"seed": s["meta"]["seed"], "finished": r["finished"], "time": r["race_time_s"],
                          "gates": r["gates_passed"], "min_margin_m": s["gates"]["min_margin_m"],
                          "strikes": s["strike_counts"]}), flush=True)
        if a.out:
            json.dump(s, open(os.path.join(a.out, f"run_{s['meta']['seed']}.json"), "w"), indent=1)

    _, agg = scoring.run_trials(lambda sd: one_run(sd, a.camera, a.real_camera, a.delay, a.max_time),
                                range(*a.seeds), on_result=show)
    print(json.dumps(agg, indent=1))
    if a.out:
        json.dump(agg, open(os.path.join(a.out, "aggregate.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
