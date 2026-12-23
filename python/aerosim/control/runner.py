"""Fly a race with a racing controller on top of an inner controller (or the engine's).

    from aerosim.control import runner
    res = runner.run_race("mpc", "lqr", track="vq2", seed=0)        # names or controller objects

The racing controller runs at 100 Hz on the true state; the inner one at the physics rate
(500 Hz) driving the motors, or, for inner="engine", the engine's attitude controller gets
the attitude + thrust setpoints (as over MAVLink). Termination as in AigpRaceEnv: finished,
DNF, crash, timeout, plus a stall (no new gate for `stall_s`).
"""
import json
import os
import time

import numpy as np

from .inner import EngineInner, make_inner
from .model import QuadModel
from .racing import make_race

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TRACKS = {"vq2": ("tracks/aigp_vq2_style.json", "scenarios/racing_aigp_vq.json"),
          "pq": ("tracks/aigp_pq_hall.json", "scenarios/racing_aigp_pq.json"),
          "circuit": ("tracks/aigp_circuit.json", "scenarios/racing_aigp.json"),
          "oval": ("tracks/training_oval.json", "scenarios/racing_aigp.json")}


def load_track(name):
    return json.load(open(os.path.join(ROOT, "data", TRACKS[name][0])))


def make_env(track, seed=0, randomize=False, vehicle=None):
    os.environ.setdefault("AEROSIM_DATA", os.path.join(ROOT, "data"))
    from aerosim.aigp.env import AigpRaceEnv
    tr, sc = TRACKS[track]
    return AigpRaceEnv(track=os.path.join(ROOT, "data", tr), scenario=sc, image_mode="none", control="attitude",
                       privileged=("state",), randomize=randomize, seed=seed, vehicle=vehicle)


def run_race(race="pid", inner="engine", track="vq2", seed=0, randomize=False, race_params=None, inner_params=None,
             max_s=90.0, stall_s=8.0, on_step=None, model=None, vehicle=None):
    """vehicle: your drone (name / file / spec sheet / URDF, see aerosim.vehicles); the controllers'
    model is built from it unless `model` is given."""
    model = model or (QuadModel.from_vehicle(vehicle) if vehicle is not None else QuadModel.aigp())
    tr = load_track(track)
    rc = make_race(race, tr, model, **(race_params or {})) if isinstance(race, str) else race
    ic = make_inner(inner, model, **(inner_params or {})) if isinstance(inner, str) else inner
    engine = isinstance(ic, EngineInner)
    env = make_env(track, seed, randomize, vehicle)
    env.reset(seed=seed)
    sim = env.sim
    dt = sim.dt
    every = max(1, int(round(0.01 / dt)))
    st = sim.state(0)
    rc.reset(st)
    ic.reset()
    q_d, T = np.array([1.0, 0, 0, 0]), 0.0
    k, t0 = 0, sim.time
    gates, t_gate = 0, 0.0
    sat, wall0 = [], time.time()
    while True:
        if k % every == 0:
            q_d, T = rc.update(st["position"], st["velocity"], st["quaternion"], every * dt)
            if engine:
                sim.set_setpoint(0, attitude=q_d.tolist(), thrust=float(T))
        if not engine:
            u = ic.update(st, q_d, T, dt)
            sim.set_actuators(0, u.tolist())
            sat.append(float(np.mean((u < 0.01) | (u > 0.99))))
        sim.step(1)
        k += 1
        st = sim.state(0)
        rs = sim.race_stats(0)
        t = sim.time - t0
        if on_step is not None and k % every == 0:
            on_step(sim, st, rs, q_d, T)
        if rs["gates_passed"] > gates:
            gates, t_gate = rs["gates_passed"], t
        stalled = t - t_gate > stall_s
        if rs["finished"] or rs["dnf"] or st["crashed"] or t > max_s or stalled:
            break
    te = np.array(rc.track_err) if rc.track_err else np.zeros(1)
    return {"finished": bool(rs["finished"]), "gates": int(rs["gates_passed"]),
            "of": len(tr["gates"]) * int(tr.get("laps", 1)) - 1, "race_time": round(float(rs["race_time"]), 3),
            "crashed": bool(st["crashed"]), "dnf": rs["dnf_reason"] if rs["dnf"] else ("stalled" if stalled else ""),
            "max_speed": round(float(rs["max_speed"]), 2), "track_rms_m": round(float(np.sqrt(np.mean(te ** 2))), 3),
            "track_max_m": round(float(te.max()), 3), "saturated": round(float(np.mean(sat)), 4) if sat else 0.0,
            "line_time_s": round(rc.line.lap_time_estimate(), 2), "wall_s": round(time.time() - wall0, 2)}
