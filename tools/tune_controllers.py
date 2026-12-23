#!/usr/bin/env python3
"""Auto-tune the PID / LQR / MPC controllers with CMA-ES ("training" for classical control).

    # inner loops (attitude -> motors), scored on the attitude step bench
    PYTHONPATH=python .venv/bin/python tools/tune_controllers.py inner pid
    # racing controllers (line -> attitude), scored on races; on the engine's inner loop or yours
    # (--max-tilt 40 for a controller to distil with bc_race.py --teacher)
    # open-world missions with YOUR drone (tools/my_drone.py), e.g. to teach train_open_world.py dagger
    PYTHONPATH=python .venv/bin/python tools/tune_controllers.py mission mpc --vehicle hex_survey
    PYTHONPATH=python .venv/bin/python tools/tune_controllers.py race mpc --inner engine
    PYTHONPATH=python .venv/bin/python tools/tune_controllers.py race pid --inner runs/tune/inner_lqr/best.json

Search: CMA-ES (pycma) in a normalised box, log-scaled where a parameter spans decades, the
racing line's speed profile included. Each candidate is flown on a fixed set of episodes,
the nominal drone plus randomised ones (mass, motor efficiency, start pose), in parallel.

Race cost per episode: race time + 3 x RMS distance from the line if it finished, otherwise
60 + 3 per missed gate. Inner cost: aerosim.control.bench.score (tracking, settling, drift,
saturation; 1000 for a crash). Writes runs/tune/<name>/best.json (params + scores),
history.jsonl and, for races, the per-episode results of the best.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
os.environ.setdefault("AEROSIM_DATA", os.path.join(ROOT, "data"))

LINE = {"v_max": (6, 16), "a_lat": (5, 22), "a_acc": (4, 14), "a_brake": (4, 18), "approach": (1.0, 3.5),
        "exit": (1.0, 3.5), "max_tilt_deg": (35, 65), "drag_ff": (0.0, 1.5), "lead": (0.0, 0.15), "yaw_ahead": (1, 5)}
MLINE = {"v_max": (4, 25), "a_lat": (1.5, 10), "a_acc": (1, 8), "a_brake": (1, 8), "approach": (2, 20),
         "exit": (2, 20), "drag_ff": (0.0, 1.5), "lead": (0.0, 0.3), "yaw_ahead": (2, 20)}
SPACES = {
    ("inner", "pid"): {"att_kp_rp": (2, 25, "log"), "att_kp_y": (1, 10, "log"), "rate_kp_rp": (5, 80, "log"),
                       "rate_kp_y": (2, 30, "log"), "rate_ki_rp": (0, 40), "rate_ki_y": (0, 10),
                       "rate_kd_rp": (0, 1.0), "d_lpf_hz": (20, 150)},
    ("inner", "lqr"): {"q_att_rp": (10, 1e4, "log"), "q_rate_rp": (0.1, 100, "log"), "r_rp": (1e-6, 1e-2, "log"),
                       "q_att_y": (1, 1e3, "log"), "q_rate_y": (0.01, 30, "log"), "r_y": (1e-5, 1e-1, "log")},
    ("inner", "mpc"): {"q_att_rp": (50, 5000, "log"), "q_att_y": (5, 500, "log"), "q_rate_rp": (0.1, 50, "log"),
                       "q_rate_y": (0.05, 20, "log"), "w_thrust": (0.01, 10, "log"), "r_u": (1e-4, 1e-1, "log"),
                       "terminal": (1, 20)},
    ("race", "pid"): {**LINE, "kp_xy": (0.5, 12, "log"), "kd_xy": (0.5, 10, "log"), "ki_xy": (0, 2),
                      "kp_z": (1, 20, "log"), "kd_z": (0.5, 12, "log"), "ki_z": (0, 4)},
    ("race", "lqr"): {**LINE, "q_p_xy": (1, 300, "log"), "q_v_xy": (0.1, 50, "log"), "q_i_xy": (1e-3, 30, "log"),
                      "q_p_z": (1, 500, "log"), "q_v_z": (0.1, 50, "log"), "q_i_z": (1e-3, 50, "log")},
    ("race", "mpc"): {**LINE, "q_p": (1, 200, "log"), "q_pz": (1, 400, "log"), "q_v": (0.1, 30, "log"),
                      "r_a": (1e-3, 1, "log"), "r_da": (1e-3, 5, "log"), "terminal": (1, 10), "dt_mpc": (0.03, 0.08)},
}


for _c in ("pid", "lqr", "mpc"):          # missions: the racing gains + a mission-scale line
    SPACES[("mission", _c)] = {**MLINE, **{k: v for k, v in SPACES[("race", _c)].items() if k not in LINE}}


def decode(z, space):
    out = {}
    for zi, (k, spec) in zip(np.clip(z, 0, 1), space.items()):
        lo, hi = spec[0], spec[1]
        out[k] = float(math.exp(math.log(lo) + zi * (math.log(hi) - math.log(lo)))) if len(spec) > 2 else float(lo + zi * (hi - lo))
    return out


def encode(params, space):
    z = []
    for k, spec in space.items():
        lo, hi = spec[0], spec[1]
        v = float(np.clip(params[k], lo, hi))
        z.append((math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) if len(spec) > 2 else (v - lo) / (hi - lo))
    return np.array(z)


def load_params(arg):
    """A name ('engine', 'pid', ...) or a tuned best.json -> (name, params)."""
    if arg and arg.endswith(".json"):
        d = json.load(open(arg))
        return d["controller"], d["params"]
    return arg, {}


def mission_cost(r):
    if r["finished"]:
        return r["time"] + 2.0 * r["track_rms_m"]
    return 300.0 + 50.0 * (r["of"] - r["reached"]) + (50.0 if r["crashed"] else 0.0)


def race_cost(r):
    if r["finished"]:
        return r["race_time"] + 3.0 * r["track_rms_m"]
    return 60.0 + 3.0 * (r["of"] - r["gates"])


def _eval(job):
    level, name, params, ep, extra, vehicle = job
    try:
        from aerosim.control.model import QuadModel
        model = QuadModel.from_vehicle(vehicle) if vehicle else None
        if level == "inner":
            from aerosim.control.bench import score, step_test
            from aerosim.control.inner import make_inner
            r = step_test(make_inner(name, model, **params), seed=ep["seed"], randomize=ep["randomize"], model=model,
                          vehicle=vehicle)
            return score(r), r
        inner_name, inner_params = extra
        if level == "mission":
            from aerosim.openworld import run_mission
            r = run_mission(name, inner_name, vehicle=vehicle or "x500", seed=ep["seed"], randomize=ep["randomize"],
                            race_params=params, inner_params=inner_params, model=model)
            return mission_cost(r), r
        from aerosim.control.runner import run_race
        r = run_race(name, inner_name, ep["track"], seed=ep["seed"], randomize=ep["randomize"], race_params=params,
                     inner_params=inner_params, model=model, vehicle=vehicle)
        return race_cost(r), r
    except Exception as e:                         # an unstable / infeasible candidate
        return 1000.0, {"error": repr(e)[:200]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("level", choices=["inner", "race", "mission"])
    ap.add_argument("controller", choices=["pid", "lqr", "mpc"])
    ap.add_argument("--inner", default="engine", help="race only: engine, pid, lqr, mpc or a tuned inner best.json")
    ap.add_argument("--track", default="vq2")
    ap.add_argument("--vehicle", help="your drone: a name in data/vehicles or a vehicle file (tools/my_drone.py build)")
    ap.add_argument("--episodes", type=int, default=4, help="nominal + randomised episodes per candidate")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--popsize", type=int, default=18)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-tilt", type=float, help="race only: cap the tilt (deg), e.g. 40 for a DAgger teacher "
                    "(the policies' attitude action spans +-40 deg)")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    import cma

    space = dict(SPACES[(a.level, a.controller)])
    if a.max_tilt and a.level in ("race", "mission"):
        space["max_tilt_deg"] = (min(30.0, a.max_tilt - 1), a.max_tilt)
    if a.level == "inner":
        from aerosim.control.inner import INNER
        defaults = INNER[a.controller].defaults
        extra = None
        tag = f"inner_{a.controller}" + (f"_{_vname(a.vehicle)}" if a.vehicle else "")
    elif a.level == "mission":
        from aerosim.control.racing import RACE
        from aerosim.openworld import MissionController
        defaults = {**RACE[a.controller].defaults, **MissionController.LINE, "drag_ff": 1.0}
        extra = load_params(a.inner)
        tag = f"mission_{a.controller}_on_{extra[0]}_{_vname(a.vehicle or 'x500')}"
    else:
        from aerosim.control.racing import LINE_DEFAULTS, RACE
        defaults = {**LINE_DEFAULTS, **RACE[a.controller].defaults}
        extra = load_params(a.inner)
        tag = f"race_{a.controller}_on_{extra[0]}" + (f"_tilt{a.max_tilt:g}" if a.max_tilt else "") + \
            (f"_{_vname(a.vehicle)}" if a.vehicle else "")
        defaults["max_tilt_deg"] = min(defaults["max_tilt_deg"], a.max_tilt or 90)
    out = a.out or os.path.join(ROOT, "runs", "tune", tag)
    os.makedirs(out, exist_ok=True)
    if a.level == "mission":           # different missions (waypoints over the valley) each episode
        episodes = [{"track": None, "seed": 500 + i, "randomize": i > 0} for i in range(a.episodes)]
    else:
        episodes = [{"track": a.track, "seed": 0, "randomize": False}] + \
                   [{"track": a.track, "seed": 100 + i, "randomize": True} for i in range(a.episodes - 1)]
    fixed = {k: v for k, v in defaults.items() if k not in space}
    x0 = encode({k: defaults.get(k, (space[k][0] + space[k][1]) / 2) for k in space}, space)
    es = cma.CMAEvolutionStrategy(x0, a.sigma, {"bounds": [0, 1], "popsize": a.popsize, "seed": a.seed, "verbose": -9})
    hist = open(os.path.join(out, "history.jsonl"), "a")
    best = (float("inf"), None, None)
    t0 = time.time()

    def evaluate_many(params_list, pool):
        jobs = [(a.level, a.controller, {**fixed, **pp}, ep, extra, a.vehicle) for pp in params_list for ep in episodes]
        res = pool.map(_eval, jobs)
        out_ = []
        for i in range(len(params_list)):
            chunk = res[i * len(episodes):(i + 1) * len(episodes)]
            out_.append((float(np.mean([c for c, _ in chunk])), [r for _, r in chunk]))
        return out_

    with mp.get_context("spawn").Pool(a.workers) as pool:
        base_cost, base_res = evaluate_many([decode(x0, space)], pool)[0]
        print(json.dumps({"iter": "defaults", "cost": round(base_cost, 3), "summary": _summ(base_res, a.level)}), flush=True)
        best = (base_cost, decode(x0, space), base_res)
        for it in range(a.iters):
            Z = es.ask()
            P = [decode(z, space) for z in Z]
            R = evaluate_many(P, pool)
            costs = [c for c, _ in R]
            es.tell(Z, costs)
            i = int(np.argmin(costs))
            if costs[i] < best[0]:
                best = (costs[i], P[i], R[i][1])
                with open(os.path.join(out, "best.json"), "w") as f:
                    json.dump({"level": a.level, "controller": a.controller, "vehicle": a.vehicle, "inner": extra[0] if extra else None,
                               "inner_params": extra[1] if extra else None, "track": a.track, "cost": best[0],
                               "params": {**fixed, **best[1]}, "episodes": best[2]}, f, indent=1, default=float)
            row = {"iter": it, "best": round(best[0], 3), "gen_best": round(costs[i], 3), "gen_median": round(float(np.median(costs)), 3),
                   "summary": _summ(best[2], a.level), "minutes": round((time.time() - t0) / 60, 1)}
            hist.write(json.dumps(row) + "\n")
            hist.flush()
            print(json.dumps(row), flush=True)
    print(f"best cost {best[0]:.3f} -> {os.path.join(out, 'best.json')}")


def _vname(v):
    return os.path.splitext(os.path.basename(str(v)))[0]


def _summ(res, level):
    if level == "inner":
        return {k: round(float(np.mean([r.get(k, 0) for r in res])), 3) for k in ("rms_deg", "peak_after_0.25s_deg", "yaw_rms_deg", "time_over_5deg_s", "saturated")}
    fin = [r for r in res if r.get("finished")]
    if level == "mission":
        return {"finished": f"{len(fin)}/{len(res)}", "time": round(float(np.mean([r["time"] for r in fin])), 2) if fin else None,
                "track_rms_m": round(float(np.mean([r.get("track_rms_m", 0) for r in res])), 3)}
    return {"finished": f"{len(fin)}/{len(res)}", "race_time": round(float(np.mean([r["race_time"] for r in fin])), 2) if fin else None,
            "track_rms_m": round(float(np.mean([r.get("track_rms_m", 0) for r in res])), 3)}


if __name__ == "__main__":
    main()
