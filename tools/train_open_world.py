#!/usr/bin/env python3
"""Train autonomy for YOUR drone in the open world: waypoint missions over the valley.

    # 1. teach a network from a controller (fast, reliable): DAgger
    python tools/train_open_world.py dagger --vehicle hex_survey --teacher mpc --out runs/ow_hex_dagger
    # 2. reinforcement learning (PPO), from scratch or starting from the DAgger network
    python tools/train_open_world.py ppo --vehicle hex_survey --init runs/ow_hex_dagger/best --out runs/ow_hex_ppo
    # 3. evaluate anything on the same missions: a trained policy or a controller
    python tools/train_open_world.py eval --vehicle hex_survey runs/ow_hex_ppo/best controller:mpc controller:pid
    # 4. watch it: chase-camera video with the map and the drone's state
    python tools/train_open_world.py video --vehicle hex_survey runs/ow_hex_dagger/best

--vehicle takes anything tools/my_drone.py builds (a name in data/vehicles, a vehicle file, a spec
sheet, a URDF). The network sees the mission vector of aerosim.openworld.MissionEnv (GPS fix,
noisy velocity, attitude, rates, height above ground, the next two waypoints) and outputs
attitude + thrust scaled to the drone (its tilt limit, its hover thrust), so the same recipe
works for a 1 kg 7-inch quad and a 9 kg octocopter. Controllers: pid / lqr / mpc or a tuned
best.json (tools/tune_controllers.py mission ... --vehicle ...).

A policy directory holds model.zip (SB3 PPO), obs_norm.npz (observation mean / var / clip) and
policy.json (vehicle, observation, action).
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

EVAL_SEEDS = list(range(900, 912))


def make_env(vehicle, seed, randomize=True, noise=True, max_s=120.0):
    def _f():
        from aerosim.openworld import MissionEnv
        return MissionEnv(vehicle, seed=seed, randomize=randomize, noise=noise, max_episode_s=max_s)
    return _f


# ----------------------------------------------------------------------------- policies
class NetPolicy:
    """A trained mission policy directory (model.zip + vecnormalize.pkl), deterministic."""

    def __init__(self, path):
        from stable_baselines3 import PPO
        self.path = path
        self.model = PPO.load(os.path.join(path, "model.zip"), device="cpu")
        self.mean, self.var, self.clip = load_norm(path)

    def reset(self, env):
        pass

    def act(self, env, obs):
        z = np.clip((obs - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip)
        a, _ = self.model.predict(z[None].astype(np.float32), deterministic=True)
        return a[0]

    def describe(self):
        return f"network {self.path}"


class CtrlPolicy:
    def __init__(self, spec):
        from aerosim.openworld import ControllerMissionTeacher
        self.spec = spec
        self.t = ControllerMissionTeacher(spec)

    def reset(self, env):
        self.t.reset(env)

    def act(self, env, obs):
        return self.t.act(env)

    def describe(self):
        return f"controller {self.spec} (true state, through the policy action space)"


def load(spec):
    return CtrlPolicy(spec[len("controller:"):]) if spec.startswith("controller:") else NetPolicy(spec)


def episode(policy, vehicle, seed, randomize=True, noise=True, on_step=None, max_s=120.0):
    env = make_env(vehicle, seed, randomize, noise, max_s)()
    obs, _ = env.reset(seed=seed)
    policy.reset(env)
    t0 = env.sim.time
    info = {}
    while True:
        a = policy.act(env, obs)
        obs, r, term, trunc, info = env.step(a)
        if on_step is not None:
            on_step(env, a, info)
        if term or trunc:
            break
    reached = info.get("reached", 0)
    n = len(env.env.wps)
    return {"seed": seed, "finished": reached >= n and not info.get("crashed"), "reached": int(reached), "of": n,
            "crashed": bool(info.get("crashed")), "time": round(env.sim.time - t0, 2)}


def _eval_job(job):
    spec, vehicle, seed = job
    return episode(load(spec), vehicle, seed)


def evaluate(spec, vehicle, seeds=EVAL_SEEDS, pool=None):
    jobs = [(spec, vehicle, s) for s in seeds]
    res = pool.map(_eval_job, jobs) if pool is not None else [_eval_job(j) for j in jobs]
    fin = [r["time"] for r in res if r["finished"]]
    return {"finished": f"{len(fin)}/{len(res)}", "n_finished": len(fin), "crashes": sum(r["crashed"] for r in res),
            "waypoints": round(float(np.mean([r["reached"] / r["of"] for r in res])), 3),
            "mean_time": round(float(np.mean(fin)), 2) if fin else None, "runs": res}


def _score(ev):
    return (ev["n_finished"], ev["waypoints"], -(ev["mean_time"] or 1e9))


def load_norm(path):
    d = np.load(os.path.join(path, "obs_norm.npz"))
    return d["mean"], d["var"], float(d["clip"])


def save_policy(model, mean, var, out, vehicle, how, extra=None):
    os.makedirs(out, exist_ok=True)
    model.save(os.path.join(out, "model.zip"))
    np.savez(os.path.join(out, "obs_norm.npz"), mean=np.asarray(mean, np.float64), var=np.asarray(var, np.float64),
             clip=10.0)
    from aerosim.openworld import OBS_DIM
    with open(os.path.join(out, "policy.json"), "w") as f:
        json.dump({"kind": "openworld_mission", "vehicle": vehicle, "trained_by": how, "obs": f"MissionEnv v1 ({OBS_DIM})",
                   "action": "roll, pitch (x vehicle max tilt), yaw step (x 30 deg), thrust (0 = vehicle hover)",
                   **(extra or {})}, f, indent=1)


def _new_model(vehicle, log_std=-1.0):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    venv = DummyVecEnv([make_env(vehicle, 0)])
    return PPO("MlpPolicy", venv, device="cpu", policy_kwargs=dict(
        net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.Tanh, log_std_init=log_std))


# ----------------------------------------------------------------------------- DAgger
def _rollout(job):
    vehicle, teacher, seed, beta, w, mean, var = job
    from aerosim.openworld import ControllerMissionTeacher
    rng = np.random.default_rng(seed + 31)
    env = make_env(vehicle, seed)()
    obs, _ = env.reset(seed=seed)
    tc = ControllerMissionTeacher(teacher)
    tc.reset(env)
    X, Y = [], []
    info = {}
    while True:
        ae = tc.act(env)
        X.append(obs)
        Y.append(ae)
        if w is None or rng.random() < beta:
            a = ae
        else:
            z = np.clip((obs - mean) / np.sqrt(var + 1e-8), -10, 10)
            h = np.tanh(w[0] @ z + w[1])
            h = np.tanh(w[2] @ h + w[3])
            a = np.clip(w[4] @ h + w[5], -1, 1)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    return np.asarray(X, np.float32), np.asarray(Y, np.float32), {"reached": info.get("reached", 0),
                                                                   "crashed": bool(info.get("crashed"))}


def cmd_dagger(a):
    import torch
    torch.set_num_threads(8)
    model = _new_model(a.vehicle, -1.6)
    pol = model.policy
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)

    def weights():
        lin = [m for m in pol.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)] + [pol.action_net]
        out = []
        for m in lin:
            out += [m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()]
        return out

    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "dagger.jsonl"), "a")
    X = Y = mean = var = w = None
    best = None
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        print("teacher:", json.dumps({k: v for k, v in evaluate("controller:" + a.teacher, a.vehicle, pool=pool).items()
                                      if k != "runs"}), flush=True)
        for it in range(a.iters):
            beta = 1.0 if it == 0 else 0.5 ** it
            res = pool.map(_rollout, [(a.vehicle, a.teacher, 1000 * it + e, beta, w, mean, var) for e in range(a.episodes)])
            Xi = np.concatenate([r[0] for r in res])
            Yi = np.concatenate([r[1] for r in res])
            X = Xi if X is None else np.concatenate([X, Xi])
            Y = Yi if Y is None else np.concatenate([Y, Yi])
            if mean is None:
                mean, var = X.mean(0).astype(np.float64), X.var(0).astype(np.float64) + 1e-6
            Z = torch.tensor(np.clip((X - mean) / np.sqrt(var + 1e-8), -10, 10), dtype=torch.float32)
            T = torch.tensor(np.clip(Y, -1, 1), dtype=torch.float32)
            # near a waypoint and near the ground matter most (obs[3] distance / 100, obs[18] agl / 50)
            W = torch.tensor(1.0 + 2.0 * np.exp(-X[:, 3] * 100 / 15.0) + 2.0 * np.exp(-X[:, 18] * 50 / 5.0),
                             dtype=torch.float32)[:, None]
            for g in range(a.grad_steps):
                idx = torch.randint(0, len(Z), (4096,))
                lat = pol.mlp_extractor.forward_actor(Z[idx])
                loss = torch.mean(W[idx] * (torch.clamp(pol.action_net(lat), -1.5, 1.5) - T[idx]) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
            w = weights()
            save_policy(model, mean, var, os.path.join(a.out, "last"), a.vehicle, f"dagger from {a.teacher}")
            ev = evaluate(os.path.join(a.out, "last"), a.vehicle, pool=pool)
            row = {"iter": it, "beta": beta, "samples": int(len(X)), "loss": round(float(loss), 5),
                   **{k: v for k, v in ev.items() if k != "runs"},
                   "rollouts_reached": round(float(np.mean([r[2]["reached"] for r in res])), 2),
                   "minutes": round((time.time() - t0) / 60, 1)}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if best is None or _score(ev) > best:
                best = _score(ev)
                save_policy(model, mean, var, os.path.join(a.out, "best"), a.vehicle, f"dagger from {a.teacher}",
                            {"eval": {k: v for k, v in ev.items() if k != "runs"}})
    print(f"best -> {os.path.join(a.out, 'best')}")


# ----------------------------------------------------------------------------- PPO
def cmd_ppo(a):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    torch.set_num_threads(4)
    venv = SubprocVecEnv([make_env(a.vehicle, 10_000 + i) for i in range(a.envs)], start_method="spawn")
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=0.995, clip_obs=10.0)
    if a.init:
        model = PPO.load(os.path.join(a.init, "model.zip"), env=venv, device="cpu",
                         custom_objects={"learning_rate": a.lr, "clip_range": 0.1})
        m0, v0, _ = load_norm(a.init)
        venv.obs_rms.mean, venv.obs_rms.var = m0.copy(), v0.copy()
        with torch.no_grad():
            model.policy.log_std.fill_(a.log_std)
    else:
        model = PPO("MlpPolicy", venv, device="cpu", learning_rate=a.lr, n_steps=2048, batch_size=4096, n_epochs=8,
                    gamma=0.995, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), activation_fn=torch.nn.Tanh,
                                       log_std_init=a.log_std))
    frozen = (venv.obs_rms.mean.copy(), venv.obs_rms.var.copy()) if (a.freeze_obs_norm and a.init) else None
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "progress.jsonl"), "a")
    t0 = time.time()
    state = {"best": None, "next": 0}
    pool = mp.get_context("spawn").Pool(min(a.envs, len(EVAL_SEEDS)))

    class Eval(BaseCallback):
        def _on_step(self):
            if frozen is not None:                 # keep the starting network's input scaling
                venv.obs_rms.mean, venv.obs_rms.var = frozen[0].copy(), frozen[1].copy()
            if self.num_timesteps < state["next"]:
                return True
            state["next"] = self.num_timesteps + a.eval_every
            save_policy(model, venv.obs_rms.mean, venv.obs_rms.var, os.path.join(a.out, "last"), a.vehicle, "ppo")
            ev = evaluate(os.path.join(a.out, "last"), a.vehicle, pool=pool)
            row = {"steps": int(self.num_timesteps), **{k: v for k, v in ev.items() if k != "runs"},
                   "minutes": round((time.time() - t0) / 60, 1)}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if state["best"] is None or _score(ev) > state["best"]:
                state["best"] = _score(ev)
                save_policy(model, venv.obs_rms.mean, venv.obs_rms.var, os.path.join(a.out, "best"), a.vehicle, "ppo",
                            {"eval": {k: v for k, v in ev.items() if k != "runs"}, "steps": int(self.num_timesteps)})
            return True

    try:
        model.learn(total_timesteps=a.steps, callback=Eval(), reset_num_timesteps=not a.init)
    finally:
        pool.close()
        venv.close()
    print(f"best -> {os.path.join(a.out, 'best')}")


# ----------------------------------------------------------------------------- eval / video
def cmd_eval(a):
    seeds = list(range(900, 900 + a.episodes))
    rows = []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for spec in a.policies:
            ev = evaluate(spec, a.vehicle, seeds, pool)
            rows.append((spec, ev))
            print(f"{spec:55s} finished {ev['finished']:>6s}  waypoints {ev['waypoints'] * 100:5.1f}%  "
                  f"crashes {ev['crashes']:2d}  mean time {ev['mean_time']}", flush=True)
    if a.json:
        json.dump({s: e for s, e in rows}, open(a.json, "w"), indent=1)


def cmd_video(a):
    import subprocess

    import cv2
    pol = load(a.policy)
    W, H = 1280, 720
    frames = []
    nxt = [0.0]
    track = []

    def on_step(env, act, info):
        sim = env.sim
        st = sim.state(0)
        track.append(np.array(st["position"]))
        if st["t"] < nxt[0] and not (info.get("crashed") or info.get("reached", 0) >= len(env.env.wps)):
            return
        nxt[0] = st["t"] + 1.0 / a.fps
        p = np.array(st["position"])
        v = np.array(st["velocity"])
        from aerosim.openworld import _yaw
        psi = math.atan2(v[1], v[0]) if np.linalg.norm(v[:2]) > 1.0 else _yaw(st["quaternion"])
        back = np.array([math.cos(psi), math.sin(psi), 0.0])
        cam_p = p - 9.0 * back + np.array([0, 0, -3.5])
        from aerosim.openworld import _euler_to_quat
        q = _euler_to_quat(0.0, math.radians(-14), psi)
        img = np.asarray(sim.render_view(cam_p.tolist(), q.tolist(), width=W, height=H, hfov_deg=75, max_depth=3000,
                                         cinematic=True)["rgb"], np.uint8)[:, :, ::-1].copy()
        # drone marker: project its position into the chase camera
        rel = p - cam_p
        c, s = math.cos(psi), math.sin(psi)
        xb = c * rel[0] + s * rel[1]
        yb = -s * rel[0] + c * rel[1]
        zb = rel[2]
        th = math.radians(-14)
        xc = math.cos(th) * xb - math.sin(th) * zb
        zc = math.sin(th) * xb + math.cos(th) * zb
        f = W / 2 / math.tan(math.radians(75) / 2)
        if xc > 0.5:
            u, vpx = int(W / 2 + f * yb / xc), int(H / 2 + f * zc / xc)
            cv2.circle(img, (u, vpx), 9, (40, 140, 255), 2, cv2.LINE_AA)
        # waypoints ahead
        for k, wpt in enumerate(env.env.wps):
            rel = wpt - cam_p
            xb, yb, zb = c * rel[0] + s * rel[1], -s * rel[0] + c * rel[1], rel[2]
            xc, zc = math.cos(th) * xb - math.sin(th) * zb, math.sin(th) * xb + math.cos(th) * zb
            if xc > 1 and k >= env.env.k:
                u, vpx = int(W / 2 + f * yb / xc), int(H / 2 + f * zc / xc)
                col = (60, 220, 90) if k == env.env.k else (200, 200, 200)
                cv2.drawMarker(img, (u, vpx), col, cv2.MARKER_DIAMOND, 22, 2, cv2.LINE_AA)
                cv2.putText(img, f"WP{k + 1} {np.linalg.norm(wpt - p):.0f} m", (u + 14, vpx), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, col, 1, cv2.LINE_AA)
        # HUD
        cv2.rectangle(img, (0, 0), (W, 44), (20, 20, 24), -1)
        hud = (f"{env.v.get('name')}   t {st['t'] - env.env.t0:5.1f} s   speed {np.linalg.norm(v):4.1f} m/s   "
               f"AGL {float(st['agl']):5.1f} m   WP {min(env.env.k + 1, len(env.env.wps))}/{len(env.env.wps)}   "
               f"battery {st['battery_soc'] * 100:4.1f}%   {pol.describe().split(' (')[0]}")
        cv2.putText(img, hud, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
        # mini map
        mm = 220
        x0, y0 = W - mm - 14, H - mm - 14
        cv2.rectangle(img, (x0, y0), (x0 + mm, y0 + mm), (25, 25, 28), -1)
        pts = np.array([env.start] + list(env.env.wps))
        lo, hi = pts[:, :2].min(0) - 30, pts[:, :2].max(0) + 30
        sc = mm / max(hi - lo)

        def m(pt):
            return int(x0 + (pt[1] - lo[1]) * sc), int(y0 + mm - (pt[0] - lo[0]) * sc)
        for k in range(len(pts) - 1):
            cv2.line(img, m(pts[k]), m(pts[k + 1]), (90, 90, 90), 1, cv2.LINE_AA)
        if len(track) > 1:
            cv2.polylines(img, [np.array([m(t) for t in track[::20]], np.int32)], False, (40, 140, 255), 2, cv2.LINE_AA)
        for k, wpt in enumerate(env.env.wps):
            cv2.circle(img, m(wpt), 4, (60, 220, 90) if k >= env.env.k else (120, 120, 120), -1)
        frames.append(img)

    res = episode(pol, a.vehicle, a.seed, randomize=False, noise=False, on_step=on_step)
    print(json.dumps(res))
    out = a.out or os.path.join(ROOT, "runs", "openworld_videos",
                                f"{os.path.splitext(os.path.basename(str(a.vehicle)))[0]}_"
                                f"{a.policy.replace('controller:', 'ctrl_').replace('/', '_')}.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".frames"
    os.makedirs(tmp, exist_ok=True)
    for i, fr in enumerate(frames):
        cv2.imwrite(os.path.join(tmp, f"{i:05d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(a.fps), "-i", os.path.join(tmp, "%05d.jpg"),
                    "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", out], check=True)
    for fn in os.listdir(tmp):
        os.remove(os.path.join(tmp, fn))
    os.rmdir(tmp)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n".join(__doc__.splitlines()[2:]))
    sub = ap.add_subparsers(dest="cmd", required=True)
    workers = max(1, (os.cpu_count() or 2) - 1)
    p = sub.add_parser("dagger", help="teach a network from a controller")
    p.add_argument("--vehicle", required=True)
    p.add_argument("--teacher", default="mpc", help="pid, lqr, mpc or a tuned best.json")
    p.add_argument("--out", required=True)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--episodes", type=int, default=27)
    p.add_argument("--grad-steps", type=int, default=3000)
    p.add_argument("--workers", type=int, default=workers)
    p.set_defaults(fn=cmd_dagger)
    p = sub.add_parser("ppo", help="reinforcement learning")
    p.add_argument("--vehicle", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init", help="start from a policy directory (e.g. the DAgger result)")
    p.add_argument("--steps", type=int, default=20_000_000)
    p.add_argument("--envs", type=int, default=workers)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--log-std", type=float, default=-1.0)
    p.add_argument("--freeze-obs-norm", action="store_true", help="keep the --init observation normaliser")
    p.add_argument("--eval-every", type=int, default=500_000)
    p.set_defaults(fn=cmd_ppo)
    p = sub.add_parser("eval", help="evaluate policies / controllers on the same missions")
    p.add_argument("--vehicle", required=True)
    p.add_argument("policies", nargs="+", help="policy directories or controller:pid|lqr|mpc|best.json")
    p.add_argument("--episodes", type=int, default=12)
    p.add_argument("--workers", type=int, default=workers)
    p.add_argument("--json")
    p.set_defaults(fn=cmd_eval)
    p = sub.add_parser("video", help="chase-camera video of one mission")
    p.add_argument("--vehicle", required=True)
    p.add_argument("policy")
    p.add_argument("--seed", type=int, default=900)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_video)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
