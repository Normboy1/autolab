"""Fly any loaded policy (aerosim.aigp.policies) in the simulator, without the MAVLink link.

The policy gets the true state (optionally with the estimator-like noise training used) and
commands the env in its own control mode (attitude or CTBR). Used by eval_policy.py and
race_video.py.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
os.environ.setdefault("AEROSIM_DATA", os.path.join(ROOT, "data"))

from aerosim.aigp.env import AigpRaceEnv  # noqa: E402
from aerosim.aigp.policies import context_from_env  # noqa: E402

TRACKS = {"vq2": ("tracks/aigp_vq2_style.json", "scenarios/racing_aigp_vq.json"),
          "pq": ("tracks/aigp_pq_hall.json", "scenarios/racing_aigp_pq.json"),
          "circuit": ("tracks/aigp_circuit.json", "scenarios/racing_aigp.json"),
          "oval": ("tracks/training_oval.json", "scenarios/racing_aigp.json")}


def make_race_env(track, control, seed=0, randomize=False, max_episode_s=90.0, vehicle=None):
    tr, sc = TRACKS[track]
    return AigpRaceEnv(track=os.path.join(ROOT, "data", tr), scenario=sc, image_mode="none", control=control,
                       privileged=("state",), randomize=randomize, max_episode_s=max_episode_s, seed=seed,
                       vehicle=vehicle)


def fly_episode(policy, track="vq2", seed=0, randomize=False, noise=False, on_step=None, stall_s=10.0, vehicle=None):
    """One episode; on_step(env, raw, action, info) is called after every step.
    noise: per-episode bias + jitter on position (0.12 / 0.04 m) and velocity (0.08 / 0.04 m/s).
    Returns the final info dict plus "stalled"."""
    env = make_race_env(track, policy.env_control, seed, randomize, vehicle=vehicle)
    raw, _ = env.reset(seed=seed)
    policy.reset()
    rng = np.random.default_rng(seed + 4242)
    pb = rng.normal(0, 0.12, 3) if noise else np.zeros(3)
    vb = rng.normal(0, 0.08, 3) if noise else np.zeros(3)
    laps = env.track.get("laps", 1)
    t_gate, gates_seen = 0.0, 0
    while True:
        p = raw["priv_state"][:3] + pb + (rng.normal(0, 0.04, 3) if noise else 0)
        v = raw["priv_state"][3:6] + vb + (rng.normal(0, 0.04, 3) if noise else 0)
        ctx = context_from_env(raw, policy.last_action, laps, p=p, v=v)
        a = policy.act(ctx)
        raw, r, term, trunc, info = env.step(policy.env_action(a, raw["attitude"], env.control))
        if on_step is not None:
            on_step(env, raw, a, info)
        g = info["race"]["gates_passed"]
        t = info["true_state"]["t"]
        if g > gates_seen:
            gates_seen, t_gate = g, t
        stalled = t - t_gate > stall_s
        if term or trunc or stalled:
            info["stalled"] = stalled and not term
            info["n_gates"] = len(env.track["gates"]) * laps
            return env, info


def summary(info):
    rs = info["race"]
    return {"finished": bool(rs["finished"]), "gates": int(rs["gates_passed"]), "of": int(info.get("n_gates", 0)),
            "race_time": round(float(rs["race_time"]), 3), "max_speed": round(float(rs["max_speed"]), 2),
            "dnf": rs["dnf_reason"] if rs["dnf"] else ("stalled" if info.get("stalled") else "")}
