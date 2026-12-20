"""Fly the AIGP racing stack on random courses it has never seen and count finishes.

    PYTHONPATH=python python tools/aigp_eval.py --camera render --seeds 0 30 --out eval.json

--camera render  real onboard camera -> gate detector -> estimator (what a team gets)
--camera oracle  ideal gate sightings with noise and dropouts (tests the pilot alone)
Courses come from aerosim.aigp.courses.random_course(10000 + seed) in the VQ hall,
kept off its pillars. A run stops at the finish, a crash, or 200 s of sim time.
"""
import argparse
import json

import aerosim
from aerosim.aigp import courses, links, racer, vision

PILLARS = [(-8, -6), (20, 6), (-30, 9), (-30, 17)]


def run(seed, camera):
    tr = courses.random_course(10000 + seed, avoid=PILLARS)
    s = aerosim.Simulation()
    s.load_scenario("scenarios/racing_aigp_vq.json")
    s.load_track_json(json.dumps(tr))
    rc = racer.Racer(tr, detector=vision.GateDetector() if camera == "render" else None)
    r = links.SimLink(s, camera=camera, seed=seed).run(rc, max_time=200)
    total = len(tr["gates"]) * tr["laps"] if tr["loop"] else len(tr["gates"]) - 1
    return {"seed": seed, "loop": tr["loop"], "gates_in_course": len(tr["gates"]), "finished": bool(r["finished"]),
            "end": r["dnf_reason"] or ("finished" if r["finished"] else "timeout"), "gates": r["gates_passed"],
            "of": total, "time": round(r["race_time"], 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", choices=("render", "oracle"), default="render")
    ap.add_argument("--seeds", nargs=2, type=int, default=(0, 30))
    ap.add_argument("--out")
    a = ap.parse_args()
    res = []
    for sd in range(*a.seeds):
        res.append(run(sd, a.camera))
        print(json.dumps(res[-1]), flush=True)
    ok = sum(r["finished"] for r in res)
    print(f"finished {ok} / {len(res)}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
