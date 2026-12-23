"""DAgger: distil the privileged expert (`race_expert.py`, or a tuned PID/LQR/MPC racing controller
with --teacher) into the PPO network.

The student sees exactly what the deployed policy sees: the 25-vector of `build_obs`, with
estimator noise on position and velocity. The expert sees the true state. Each iteration flies
episodes in parallel, with the expert acting with probability beta (1, then halving) and the
student otherwise, labels every visited state with the expert's action, adds those to the
dataset, and refits the actor. The result is saved as model.zip + vecnormalize.pkl, so
`train_race.py train --resume <out>` fine-tunes it with PPO and `race_mavlink.py <out>` flies it.

    python tools/bc_race.py --out runs/race_bc
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from race_expert import expert_action  # noqa: E402
from train_race import make_env  # noqa: E402


def _student_act(w, mean, var, x):
    z = np.clip((x - mean) / np.sqrt(var + 1e-8), -10, 10)
    h = np.tanh(w[0] @ z + w[1])
    h = np.tanh(w[2] @ h + w[3])
    return np.clip(w[4] @ h + w[5], -1, 1).astype(np.float32)


def rollout(job):
    """One episode; returns (obs, expert labels, stats)."""
    track, seed, beta, w, mean, var, segments, speed, clean, teacher = job
    rng = np.random.default_rng(seed + 777)
    env = make_env(track, seed, randomize=not clean, noise=not clean, segment_prob=segments)()
    o, _ = env.reset(seed=seed)
    laps = env.env.track.get("laps", 1)
    if teacher:
        from aerosim.control.teacher import ControllerTeacher
        tc = ControllerTeacher(teacher, env.env.track)
        tc.reset(env.raw)
    X, Y = [], []
    while True:
        ae = tc.act(env.raw) if teacher else expert_action(env.raw, laps, speed)
        X.append(o)
        Y.append(ae)
        a = ae if (w is None or rng.random() < beta) else _student_act(w, mean, var, o)
        o, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    rs = info["race"]
    st = {"finished": bool(rs["finished"]), "gates": int(rs["gates_passed"]), "time": round(rs["race_time"], 2),
          "fail": rs["dnf_reason"] if rs["dnf"] else ("stalled" if info.get("stalled") else "")}
    return np.asarray(X, np.float32), np.asarray(Y, np.float32), st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="vq2")
    ap.add_argument("--out", default="runs/race_bc")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=36, help="per iteration")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--grad-steps", type=int, default=3000, help="per iteration")
    ap.add_argument("--speed", type=float, default=9.0, help="expert cruise speed, m/s")
    ap.add_argument("--segments", type=float, default=0.5)
    ap.add_argument("--eval-episodes", type=int, default=18)
    ap.add_argument("--teacher", default="", help="a racing controller instead of race_expert: pid, lqr, mpc "
                    "or a tools/tune_controllers.py best.json (flown on the engine's attitude loop)")
    args = ap.parse_args()

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    torch.set_num_threads(8)
    os.makedirs(args.out, exist_ok=True)
    venv = VecNormalize(DummyVecEnv([make_env(args.track, 0)]), norm_obs=True, norm_reward=True, gamma=0.997, clip_obs=10.0)
    model = PPO("MlpPolicy", venv, device="cpu", policy_kwargs=dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.Tanh, log_std_init=-1.6))
    pol = model.policy
    actor = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = torch.optim.Adam(actor, lr=1e-3)

    def weights():
        lin = [m for m in pol.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)] + [pol.action_net]
        out = []
        for m in lin:
            out += [m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()]
        return out

    X = Y = None
    mean = var = None
    w = None
    best = (-1, 0.0)
    log = open(os.path.join(args.out, "dagger.jsonl"), "a")
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        for it in range(args.iters):
            beta = 1.0 if it == 0 else 0.5 ** it
            jobs = [(args.track, 1000 * it + e, beta, w, mean, var, args.segments, args.speed, False, args.teacher)
                    for e in range(args.episodes)]
            res = pool.map(rollout, jobs)
            Xi = np.concatenate([r[0] for r in res])
            Yi = np.concatenate([r[1] for r in res])
            X = Xi if X is None else np.concatenate([X, Xi])
            Y = Yi if Y is None else np.concatenate([Y, Yi])
            if mean is None:                         # freeze the normaliser on the expert's data
                mean, var = X.mean(0).astype(np.float64), X.var(0).astype(np.float64) + 1e-6
            Z = torch.tensor(np.clip((X - mean) / np.sqrt(var + 1e-8), -10, 10), dtype=torch.float32)
            T = torch.tensor(np.clip(Y, -1, 1), dtype=torch.float32)
            # states near a gate decide pass or crash: weight them up (obs[9:12] = body-frame
            # vector to the next gate / 10)
            dg = np.linalg.norm(X[:, 9:12] * 10.0, axis=1)
            W = torch.tensor(1.0 + 3.0 * np.exp(-dg / 2.0), dtype=torch.float32)[:, None]
            for g in range(args.grad_steps):
                idx = torch.randint(0, len(Z), (4096,))
                lat = pol.mlp_extractor.forward_actor(Z[idx])
                loss = torch.mean(W[idx] * (torch.clamp(pol.action_net(lat), -1.5, 1.5) - T[idx]) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
            w = weights()

            # evaluate the student alone (beta 0): clean seed 0 plus randomized, noisy starts
            ev = pool.map(rollout, [(args.track, 50_000 + s, 0.0, w, mean, var, 0.0, args.speed, s == 0, args.teacher)
                                    for s in range(args.eval_episodes)])
            stats = [e[2] for e in ev]
            fin = [s["time"] for s in stats if s["finished"]]
            row = {"iter": it, "beta": beta, "samples": int(len(X)), "loss": round(float(loss), 5),
                   "student_finished": f"{len(fin)}/{len(stats)}", "student_gates": float(np.mean([s["gates"] for s in stats])),
                   "race_time": round(float(np.mean(fin)), 2) if fin else None,
                   "fails": [s["fail"] for s in stats if not s["finished"]],
                   "rollout_finished": f"{sum(r[2]['finished'] for r in res)}/{len(res)}",
                   "minutes": round((time.time() - t0) / 60, 1)}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()

            venv.obs_rms.mean, venv.obs_rms.var = mean.copy(), var.copy()
            model.save(os.path.join(args.out, "last", "model"))
            venv.save(os.path.join(args.out, "last", "vecnormalize.pkl"))
            score = (len(fin), -float(np.mean(fin)) if fin else 0.0)
            if score >= best:
                best = score
                model.save(os.path.join(args.out, "best", "model"))
                venv.save(os.path.join(args.out, "best", "vecnormalize.pkl"))


if __name__ == "__main__":
    main()
