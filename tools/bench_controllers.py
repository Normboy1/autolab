#!/usr/bin/env python3
"""Benchmark classical racing controllers against the learned policies on the same episodes.

    PYTHONPATH=python .venv/bin/python tools/bench_controllers.py            # everything found
    PYTHONPATH=python .venv/bin/python tools/bench_controllers.py --episodes 20 --track vq2 \
        --entry mpc:engine --entry runs/tune/race_mpc_on_engine/best.json:engine --entry policy:runs/race_bc/best

Entries:
    <race>:<inner>     race = pid | lqr | mpc | a tune_controllers best.json (race level)
                       inner = engine | pid | lqr | mpc | a tune_controllers best.json (inner level)
    policy:<spec>      anything aerosim.aigp.policies.load_policy loads (SB3 dir/zip, ONNX, .pt2, ...)
    reference          the engine's GatePilot (reference autopilot)
Without --entry: the defaults and every tuned controller in runs/tune, the reference autopilot,
and runs/race_bc/best, runs/race_ppo*/best.

Episodes: seed 0 is the nominal drone, seeds 1.. are randomised (mass, motor efficiency, start
pose): the same drones for every entry. Everyone gets the true state (no estimator noise).
Writes <out>/bench.json, bench.md and bench.png.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, HERE)
os.environ.setdefault("AEROSIM_DATA", os.path.join(ROOT, "data"))


def _spec(s):
    if s.endswith(".json"):
        d = json.load(open(s))
        return d["controller"], d["params"]
    return s, {}


def label(entry):
    if entry == "reference":
        return "reference autopilot"
    if entry.startswith("policy:"):
        return "policy " + os.path.relpath(entry[7:], ROOT) if os.path.isabs(entry[7:]) else "policy " + entry[7:]
    race, inner = entry.rsplit(":", 1)

    def nm(x):
        if x.endswith(".json"):
            return os.path.basename(os.path.dirname(x)) + " (tuned)"
        return x + " (default)" if x != "engine" else "engine"
    return f"{nm(race)} / {nm(inner)}"


def run(job):
    entry, track, seed, vehicle = job
    rand = seed > 0
    t0 = time.time()
    try:
        if entry == "reference":
            from aerosim import GatePilot
            from aerosim.control.runner import make_env
            env = make_env(track, seed, rand, vehicle)
            env.reset(seed=seed)
            sim, pilot = env.sim, GatePilot()
            while sim.time < 120:
                pilot.update(sim, 0)
                sim.step(1)
                rs, st = sim.race_stats(0), sim.state(0)
                if rs["finished"] or rs["dnf"] or st["crashed"]:
                    break
            r = {"finished": bool(rs["finished"]), "gates": int(rs["gates_passed"]), "race_time": float(rs["race_time"]),
                 "dnf": rs["dnf_reason"] if rs["dnf"] else ("crashed" if st["crashed"] else "")}
        elif entry.startswith("policy:"):
            from aerosim.aigp.policies import load_policy
            from policy_sim import fly_episode, summary
            pol = load_policy(entry[7:])
            _, info = fly_episode(pol, track, seed, randomize=rand, noise=False, vehicle=vehicle)
            r = summary(info)
        else:
            from aerosim.control.runner import run_race
            race, inner = entry.rsplit(":", 1)
            (rn, rp), (inn, ip) = _spec(race), _spec(inner)
            r = run_race(rn, inn, track, seed=seed, randomize=rand, race_params=rp, inner_params=ip, vehicle=vehicle)
    except Exception as e:
        r = {"finished": False, "gates": 0, "race_time": 0.0, "dnf": "error: " + repr(e)[:120]}
    r["seed"], r["wall_s"] = seed, round(time.time() - t0, 2)
    return entry, r


def default_entries():
    tune = os.path.join(ROOT, "runs", "tune")
    out = ["reference"] + [f"{c}:engine" for c in ("pid", "lqr", "mpc")]
    for c in ("pid", "lqr", "mpc"):
        for d in sorted(glob.glob(os.path.join(tune, f"race_{c}_on_*"))):
            b = os.path.join(d, "best.json")
            if not os.path.exists(b):
                continue
            j = json.load(open(b))
            inner = j.get("inner") or "engine"
            if inner != "engine" and j.get("inner_params"):
                ib = os.path.join(tune, f"inner_{inner}", "best.json")
                inner = ib if os.path.exists(ib) else inner
            out.append(f"{b}:{inner}")
    for p in ["race_bc/best"] + [os.path.relpath(x, os.path.join(ROOT, "runs")) for x in sorted(glob.glob(os.path.join(ROOT, "runs", "race_ppo*", "best")))]:
        if os.path.isdir(os.path.join(ROOT, "runs", p)):
            out.append("policy:" + os.path.join(ROOT, "runs", p))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--entry", action="append", help="see the module docstring; repeatable")
    ap.add_argument("--track", default="vq2")
    ap.add_argument("--vehicle", help="your drone for every entry (tools/my_drone.py); policies trained on another drone will not transfer")
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "bench"))
    a = ap.parse_args()
    entries = a.entry or default_entries()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(e, a.track, s, a.vehicle) for e in entries for s in range(a.episodes)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(run, jobs)
    by = {e: [r for ee, r in res if ee == e] for e in entries}
    rows = []
    for e, rs in by.items():
        fin = [r for r in rs if r["finished"]]
        times = [r["race_time"] for r in fin]
        rows.append({"entry": e, "label": label(e), "finished": len(fin), "episodes": len(rs),
                     "mean_time": round(float(np.mean(times)), 2) if times else None,
                     "best_time": round(float(np.min(times)), 2) if times else None,
                     "nominal_time": next((round(r["race_time"], 2) for r in rs if r["seed"] == 0 and r["finished"]), None),
                     "mean_gates": round(float(np.mean([r["gates"] for r in rs])), 1),
                     "track_rms_m": round(float(np.mean([r["track_rms_m"] for r in rs])), 3) if "track_rms_m" in rs[0] else None,
                     "fails": sorted({r.get("dnf", "") for r in rs if not r["finished"]} - {""}), "runs": rs})
    rows.sort(key=lambda r: (-r["finished"], r["mean_time"] or 1e9))
    json.dump({"track": a.track, "episodes": a.episodes, "rows": rows}, open(os.path.join(a.out, "bench.json"), "w"), indent=1)
    md = ["| entry | finished | mean time (s) | best (s) | nominal (s) | line RMS (m) | failures |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['label']} | {r['finished']}/{r['episodes']} | {r['mean_time'] or '-'} | {r['best_time'] or '-'} | "
                  f"{r['nominal_time'] or '-'} | {r['track_rms_m'] if r['track_rms_m'] is not None else '-'} | {', '.join(r['fails'])} |")
    open(os.path.join(a.out, "bench.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    plot(rows, os.path.join(a.out, "bench.png"), a.track)


def plot(rows, path, track):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(rows) + 1.6))
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        ts = [x["race_time"] for x in r["runs"] if x["finished"]]
        color = "#2a6fdb" if ":" in r["entry"] and not r["entry"].startswith("policy:") else ("#d9822b" if r["entry"].startswith("policy:") else "#666")
        if ts:
            ax.barh(yi, np.mean(ts), color=color, alpha=0.85)
            ax.plot(ts, [yi] * len(ts), "k|", ms=10)
        ax.text(1, yi, f"{r['finished']}/{r['episodes']}", va="center", color="white" if ts else "black", fontsize=9)
    ax.set_yticks(y, [r["label"] for r in rows], fontsize=9)
    ax.set_xlabel("race time (s), finished episodes; ticks = individual runs")
    ax.set_title(f"{track}: classical controllers (blue) vs learned policies (orange) vs reference autopilot (grey)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
