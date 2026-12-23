#!/usr/bin/env python3
"""Train a racing policy on an AIGP track with PPO (state-based teacher stage).

The policy flies the AIGP drone with CTBR commands (body rates + collective thrust, 100 Hz),
exactly what the competition accepts. It observes the drone's true state relative to the
next two gates (`priv_state`, training-only): this is the fast first stage. A camera-only
student can be distilled from it later (DAgger / behaviour cloning on rendered images).

    PYTHONPATH=python AEROSIM_DATA=data .venv/bin/python tools/train_race.py train --steps 20e6
    PYTHONPATH=python AEROSIM_DATA=data .venv/bin/python tools/train_race.py eval runs/race_ppo/best
    PYTHONPATH=python AEROSIM_DATA=data .venv/bin/python tools/train_race.py plot runs/race_ppo/best

Needs: pip install torch stable-baselines3 tensorboard   (matplotlib for plot)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
os.environ.setdefault("AEROSIM_DATA", os.path.join(ROOT, "data"))

import gymnasium as gym  # noqa: E402
from gymnasium import spaces  # noqa: E402

from aerosim.aigp.env import AigpRaceEnv  # noqa: E402
from aerosim.aigp.rl import N_OBS, action_to_env, attitude_action_to_env, build_obs, gate_after  # noqa: E402

TRACKS = {"vq2": ("tracks/aigp_vq2_style.json", "scenarios/racing_aigp_vq.json"),
          "pq": ("tracks/aigp_pq_hall.json", "scenarios/racing_aigp_pq.json"),
          "circuit": ("tracks/aigp_circuit.json", "scenarios/racing_aigp.json"),
          "oval": ("tracks/training_oval.json", "scenarios/racing_aigp.json")}


def race_reward(prev, now, info):
    """Env-side terms: a bonus per gate, a crash penalty, a small time cost.

    Progress is added by `RaceObs`, toward a point past the gate (see `lead`)."""
    r = 8.0 * max(0, now["gates"] - prev["gates"])
    if info["crashed"]:
        r -= CRASH_PENALTY
    return r - 0.002


CRASH_PENALTY = float(os.environ.get("RACE_CRASH_PENALTY", "20"))
SAFETY_COST = float(os.environ.get("RACE_SAFETY_COST", "1"))
V_MAX = float(os.environ.get("RACE_V_MAX", "12"))


class RaceObs(gym.Wrapper):
    """Dict observation -> the 25-vector of `aerosim.aigp.rl.build_obs`, plus training-only shaping.

    * smoothness and body-rate costs (keeps the policy flyable on a real link)
    * progress toward a point `lead` m past the next gate along its axis: rewarding the gate's
      centre made policies stop in the opening instead of flying through
    * centring: up to `center_bonus` extra per gate for passing near the middle of the opening
      (policies otherwise sagged at speed and clipped the bottom bar)
    * safety: off-centre near a gate's plane costs reward (see `_frame_risk`); policies racing
      at 16+ m/s clipped frames 0.5-0.6 m off-centre in the 1.5 m openings
    * speed: a soft cap, `speed_cost` per (m/s over `v_max`)^2 per step
    * stall: no new gate for `stall_s` ends the episode with the crash penalty, so hovering
      on the floor is never a safe strategy
    * gate alignment: within `align_range` m before a gate's plane, being off its axis costs
      reward (growing as the plane nears), so the policy lines up instead of clipping a post
    * segment starts (`segment_prob`): begin in the air 3-6 m in front of a random gate with the
      course from there on, so every gate gets practised, not just the first one
    * estimator noise: deployed over MAVLink, position/velocity come from a camera + IMU
      estimate, so training sees a per-episode bias plus jitter on them
    """

    N_OBS = N_OBS

    def __init__(self, env, rate_cost=2e-4, smooth_cost=0.02, stall_s=6.0, stall_penalty=5.0,
                 pos_bias=0.12, vel_bias=0.08, pos_jitter=0.04, vel_jitter=0.04, align_cost=0.0,
                 align_range=4.0, segment_prob=0.0, track_path=None, lead=1.5, center_bonus=4.0, rng=None,
                 safety_cost=SAFETY_COST, safety_range=2.0, safety_margin=0.25, v_max=V_MAX, speed_cost=0.02):
        super().__init__(env)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.N_OBS,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)   # roll, pitch, yaw, thrust (or CTBR)
        self.rate_cost, self.smooth_cost = rate_cost, smooth_cost
        self.stall_s, self.stall_penalty = stall_s, stall_penalty
        self.align_cost, self.align_range = align_cost, align_range
        self.segment_prob = segment_prob
        self.lead = lead
        self.center_bonus = center_bonus
        self.safety_cost, self.safety_range, self.safety_margin = safety_cost, safety_range, safety_margin
        self.v_max, self.speed_cost = v_max, speed_cost
        self.base_track = json.load(open(track_path)) if track_path else None
        self.noise = (pos_bias, vel_bias, pos_jitter, vel_jitter)
        self.rng = rng or np.random.default_rng()
        self.last_a = np.zeros(4, np.float32)

    def _vec(self, o):
        ps, gates = o["priv_state"], o["gates"]
        pb, vb, pj, vj = self.noise
        p = ps[:3] + self.p_bias + self.rng.normal(0, pj, 3) if pj else ps[:3] + self.p_bias
        v = ps[3:6] + self.v_bias + self.rng.normal(0, vj, 3) if vj else ps[3:6] + self.v_bias
        n = int(gates[:, 6].sum())
        k = int(np.argmax(o["next_gate"]))
        k2 = gate_after(k, n, self.env.track.get("laps", 1))
        return build_obs(o["attitude"], p, v, o["imu"][3:6], gates[:n, :3], gates[:n, 3:6], k, k2, self.last_a)

    def _target_dist(self, o):
        """Distance-to-go for the next gate: toward a point `lead` m past it while in front of its
        plane; once past the plane *outside* the opening (a miss), back to a point 1.5 m in front
        of it plus the way through. Crossing beside a gate therefore costs reward instead of
        paying it (policies learned to fly round a gate and hover at the point past it)."""
        gates = o["gates"]
        k = int(np.argmax(o["next_gate"]))
        c, ax = gates[k, :3], gates[k, 3:6]
        p = o["priv_state"][:3]
        d = p - c
        along = float(d @ ax)
        lateral = float(np.linalg.norm(d - along * ax))
        if along > 0.3 and lateral > 0.9:
            return k, float(np.linalg.norm(p - (c - 1.5 * ax))) + 1.5 + self.lead
        return k, float(np.linalg.norm(c + self.lead * ax - p))

    def _frame_risk(self, o):
        """Safety cost (after Song et al. 2021): near the next gate's plane, being off-centre in
        the opening costs reward, growing as the plane nears. Per-axis offset (square opening):
        horizontal in the gate plane and vertical, each beyond `safety_margin`."""
        if not self.safety_cost:
            return 0.0
        gates = o["gates"]
        k = int(np.argmax(o["next_gate"]))
        c, ax = gates[k, :3], gates[k, 3:6]
        d = o["priv_state"][:3] - c
        along = float(d @ ax)
        if not -self.safety_range < along < 0.5:
            return 0.0
        lat = d - along * ax
        h = np.array([-ax[1], ax[0], 0.0])
        h /= max(np.linalg.norm(h), 1e-6)
        off = max(abs(float(lat @ h)), abs(float(lat[2])))
        f = 1.0 - abs(along) / self.safety_range
        # capped at the opening's half-size: an uncapped cost made crashing at once cheaper than
        # climbing from the ground to the start gate (2 m below its centre)
        off = min(off, 0.75)
        return self.safety_cost * f * max(0.0, off - self.safety_margin) ** 2

    def _misalignment(self, o):
        """Penalty for being off the next gate's axis while approaching its plane (true state).

        Off by default: with it on, policies learned to hover just outside `align_range`."""
        if not self.align_cost:
            return 0.0
        gates = o["gates"]
        k = int(np.argmax(o["next_gate"]))
        c, ax = gates[k, :3], gates[k, 3:6]
        d = o["priv_state"][:3] - c
        along = float(d @ ax)                     # < 0 before the plane
        if not -self.align_range < along < 0.3:
            return 0.0
        lateral = float(np.linalg.norm(d - along * ax))
        closeness = 1.0 - min(1.0, abs(along) / self.align_range)
        return self.align_cost * closeness * min(lateral / 0.5, 4.0) ** 2

    def _segment(self):
        """The course from a random gate j onward, starting in the air in front of gate j."""
        tr = json.loads(json.dumps(self.base_track))
        gates = tr["gates"]
        j = int(self.rng.integers(1, len(gates) - 1))
        g = gates[j]
        yaw = math.radians(g.get("yaw_deg", 0.0))
        back = float(self.rng.uniform(3.0, 6.0))
        side = float(self.rng.uniform(-0.6, 0.6))
        x, y, z = g["position"]
        tr["start"] = {"position": [x - back * math.cos(yaw) - side * math.sin(yaw),
                                    y - back * math.sin(yaw) + side * math.cos(yaw),
                                    z + float(self.rng.uniform(-0.4, 0.4))],
                       "yaw_deg": g.get("yaw_deg", 0.0)}
        tr["gates"] = [dict(gates[j], name="start")] + gates[j + 1:]
        tr["name"] = f"{tr.get('name', 'track')}_from_{j}"
        return tr

    def reset(self, **kw):
        if self.base_track is not None:
            seg = self.segment_prob and self.rng.random() < self.segment_prob
            self.env.track_arg = self._segment() if seg else self.base_track
        o, info = self.env.reset(**kw)
        self.raw = o                              # the dict observation (expert / diagnostics)
        self.q_now = np.asarray(o["attitude"], float)
        self.last_a = np.zeros(4, np.float32)
        pb, vb, _, _ = self.noise
        self.p_bias = self.rng.normal(0, pb, 3) if pb else np.zeros(3)
        self.v_bias = self.rng.normal(0, vb, 3) if vb else np.zeros(3)
        self.gates_seen, self.t_gate = 0, 0.0
        self.t = 0.0
        self.k, self.dist = self._target_dist(o)
        return self._vec(o), info

    def step(self, a):
        a = np.clip(np.asarray(a, np.float32), -1, 1)
        if self.env.control == "attitude":
            o, r, term, trunc, info = self.env.step(attitude_action_to_env(a, self.q_now))
        else:
            o, r, term, trunc, info = self.env.step(action_to_env(a))
        self.raw = o
        self.q_now = np.asarray(o["attitude"], float)
        r -= self.smooth_cost * float(np.sum((a - self.last_a) ** 2))
        r -= self.rate_cost * float(np.sum(np.square(o["imu"][3:6])))
        self.last_a = a
        r -= self._misalignment(o)
        r -= self._frame_risk(o)
        if self.v_max:
            r -= self.speed_cost * max(0.0, float(np.linalg.norm(o["priv_state"][3:6])) - self.v_max) ** 2
        k, d = self._target_dist(o)
        if k == self.k:
            r += self.dist - d                    # metres gained toward the point past the gate
        elif self.center_bonus:                   # just passed gate self.k: reward a central pass
            gates = o["gates"]
            dp = o["priv_state"][:3] - gates[self.k, :3]
            ax = gates[self.k, 3:6]
            off = float(np.linalg.norm(dp - (dp @ ax) * ax))
            r += self.center_bonus * max(0.0, 1.0 - off / 0.6)
        self.k, self.dist = k, d
        self.t += self.env.control_dt
        g = info["race"]["gates_passed"]
        if g > self.gates_seen:
            self.gates_seen, self.t_gate = g, self.t
        elif not term and self.t - self.t_gate > self.stall_s:
            term = True
            info["stalled"] = True
            r -= self.stall_penalty
        return self._vec(o), r, term, trunc, info


CONTROL = os.environ.get("RACE_CONTROL", "attitude")


def make_env(track, seed, randomize=True, noise=True, segment_prob=0.0, control=None):
    def _f():
        tr, sc = TRACKS[track]
        env = AigpRaceEnv(track=os.path.join(ROOT, "data", tr), scenario=sc, image_mode="none",
                          control=control or CONTROL,
                          privileged=("state",), randomize=randomize, reward_fn=race_reward,
                          max_episode_s=60.0, seed=seed)
        kw = {} if noise else dict(pos_bias=0, vel_bias=0, pos_jitter=0, vel_jitter=0)
        return RaceObs(env, rng=np.random.default_rng(seed + 12345), segment_prob=segment_prob,
                       track_path=os.path.join(ROOT, "data", tr), **kw)
    return _f


def run_episode(model, vecnorm, track, seed=0, randomize=False, record=False):
    """Fly one deterministic episode; returns stats (and the trajectory if record)."""
    env = make_env(track, seed, randomize, noise=randomize)()
    o, _ = env.reset(seed=seed)
    traj, total = [], 0.0
    while True:
        obs = vecnorm.normalize_obs(o[None]) if vecnorm is not None else o[None]
        a, _ = model.predict(obs, deterministic=True)
        o, r, term, trunc, info = env.step(a[0])
        total += r
        if record:
            st = info["true_state"]
            traj.append([st["t"], *st["position"], float(np.linalg.norm(st["velocity"]))])
        if term or trunc:
            break
    rs = info["race"]
    n_gates = len(env.env.track["gates"]) * env.env.track.get("laps", 1)
    out = {"finished": rs["finished"], "gates": rs["gates_passed"], "of": n_gates, "crashed": info["crashed"],
           "dnf": rs["dnf_reason"] if rs["dnf"] else ("stalled" if info.get("stalled") else ""), "race_time": round(rs["race_time"], 3),
           "lap_times": [round(x, 3) for x in rs["lap_times"]], "max_speed": round(rs["max_speed"], 2),
           "avg_speed": round(rs["avg_speed"], 2), "return": round(total, 2)}
    if record:
        out["trajectory"] = traj
        out["gates_xyz"] = [g["center"] for g in env.env.sim.gates()]
    return out


# ----------------------------------------------------------------------------- train
def train(args):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

    torch.set_num_threads(2)
    out = args.out
    os.makedirs(out, exist_ok=True)
    venv = SubprocVecEnv([make_env(args.track, args.seed + i, segment_prob=args.segments) for i in range(args.envs)])
    venv = VecNormalize(VecMonitor(venv), norm_obs=True, norm_reward=True, gamma=args.gamma, clip_obs=10.0)
    if args.resume:
        stats = VecNormalize.load(os.path.join(args.resume, "vecnormalize.pkl"), venv.venv)
        venv.obs_rms = stats.obs_rms                      # keep the observation scaling the policy knows
    frozen_rms = None
    if args.resume and args.freeze_obs_norm:
        # a resumed actor only works on the inputs it was trained with: VecNormalize would keep
        # re-estimating the scaling (and a cloned policy's stats carry a tiny count, so the
        # first rollout of a noisy policy replaced them), so put it back after every step
        frozen_rms = (venv.obs_rms.mean.copy(), venv.obs_rms.var.copy(), venv.obs_rms.count)
    model = PPO("MlpPolicy", venv, n_steps=args.n_steps, batch_size=args.batch, n_epochs=10,
                learning_rate=args.lr, gamma=args.gamma, gae_lambda=0.95, clip_range=args.clip, ent_coef=0.0,
                max_grad_norm=0.5, policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]),
                                                      activation_fn=torch.nn.Tanh, log_std_init=-1.2),
                tensorboard_log=os.path.join(out, "tb"), seed=args.seed, device="cpu", verbose=0)
    if args.resume:
        model.set_parameters(os.path.join(args.resume, "model"), device="cpu")
        print(f"resumed weights from {args.resume}", flush=True)
    if args.log_std is not None:
        # exploration noise for fine-tuning a cloned policy: at the default (~0.3 per action) it
        # crashed most rollouts and PPO forgot how to fly within 2M steps; kept fixed
        import torch as _t
        with _t.no_grad():
            model.policy.log_std.fill_(args.log_std)
        model.policy.log_std.requires_grad_(False)
    actor = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
    if args.log_std is None:
        actor.append(model.policy.log_std)
    if args.critic_warmup > 0:
        # a cloned actor with an untrained critic: PPO's first advantages are noise and would
        # wreck the actor, so fit the value function first
        for prm in actor:
            prm.requires_grad_(False)
        print(f"actor frozen for the first {int(args.critic_warmup):,} steps (critic warm-up)", flush=True)

    class Eval(BaseCallback):
        def __init__(self):
            super().__init__()
            self.best = (-1, -1e9)
            self.next_eval = args.eval_every
            self.t0 = time.time()
            self.log = open(os.path.join(out, "progress.jsonl"), "a")

        def _on_step(self):
            if frozen_rms is not None:
                venv.obs_rms.mean[:], venv.obs_rms.var[:] = frozen_rms[0], frozen_rms[1]
                venv.obs_rms.count = frozen_rms[2]
            if args.critic_warmup > 0 and self.num_timesteps >= args.critic_warmup and not actor[0].requires_grad:
                for prm in actor:
                    prm.requires_grad_(True)
                print(f"actor unfrozen at {self.num_timesteps:,} steps", flush=True)
            if self.num_timesteps < self.next_eval:
                return True
            self.next_eval += args.eval_every
            res = [run_episode(self.model, venv, args.track, seed=s, randomize=s > 0) for s in range(3)]
            gates = float(np.mean([r["gates"] for r in res]))
            fin = [r["race_time"] for r in res if r["finished"]]
            score = (gates, -np.mean(fin) if len(fin) == len(res) else -1e9)
            row = {"steps": self.num_timesteps, "minutes": round((time.time() - self.t0) / 60, 1),
                   "sps": int(self.num_timesteps / (time.time() - self.t0)), "gates": gates,
                   "of": res[0]["of"], "finished": f"{len(fin)}/{len(res)}",
                   "race_time": round(float(np.mean(fin)), 2) if fin else None,
                   "max_speed": max(r["max_speed"] for r in res),
                   "fail": [r["dnf"] or ("crash" if r["crashed"] else "") for r in res if not r["finished"]]}
            self.log.write(json.dumps(row) + "\n")
            self.log.flush()
            print(json.dumps(row), flush=True)
            if score >= self.best:
                self.best = score
                self.model.save(os.path.join(out, "best", "model"))
                venv.save(os.path.join(out, "best", "vecnormalize.pkl"))
            self.model.save(os.path.join(out, "last", "model"))
            venv.save(os.path.join(out, "last", "vecnormalize.pkl"))
            return True

    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({k: v for k, v in vars(args).items() if k != "func"}, f, indent=1)
    print(f"training on {args.track} with {args.envs} envs for {int(args.steps):,} steps -> {out}", flush=True)
    model.learn(total_timesteps=int(args.steps), callback=Eval())
    model.save(os.path.join(out, "last", "model"))
    venv.save(os.path.join(out, "last", "vecnormalize.pkl"))


def load(path, track):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    model = PPO.load(os.path.join(path, "model"), device="cpu")
    vn = VecNormalize.load(os.path.join(path, "vecnormalize.pkl"), DummyVecEnv([make_env(track, 0)]))
    vn.training = False
    return model, vn


def evaluate(args):
    model, vn = load(args.path, args.track)
    rows = []
    for s in range(args.episodes):
        r = run_episode(model, vn, args.track, seed=s, randomize=s > 0)
        rows.append(r)
        print(json.dumps(r), flush=True)
    fin = [r for r in rows if r["finished"]]
    print(f"\nfinished {len(fin)}/{len(rows)}" + (f", mean race time {np.mean([r['race_time'] for r in fin]):.2f} s, "
          f"best {min(r['race_time'] for r in fin):.2f} s" if fin else ""))


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model, vn = load(args.path, args.track)
    r = run_episode(model, vn, args.track, seed=0, randomize=False, record=True)
    t = np.array(r.pop("trajectory"))
    g = np.array(r.pop("gates_xyz"))
    fig = plt.figure(figsize=(14, 6), facecolor="#0b0d10")
    ax = fig.add_subplot(1, 2, 1, projection="3d", facecolor="#0b0d10")
    sc = ax.scatter(t[:, 2], t[:, 1], -t[:, 3], c=t[:, 4], cmap="plasma", s=2)
    ax.scatter(g[:, 1], g[:, 0], -g[:, 2], c="#4fc3d9", marker="s", s=60, depthshade=False)
    for k, c in enumerate(g):
        ax.text(c[1], c[0], -c[2] + 0.6, str(k), color="w", fontsize=8)
    ax.set_xlabel("east m", color="#7d8794")
    ax.set_ylabel("north m", color="#7d8794")
    ax.set_zlabel("alt m", color="#7d8794")
    ax.tick_params(colors="#7d8794")
    fig.colorbar(sc, ax=ax, shrink=0.6, label="speed m/s")
    ax2 = fig.add_subplot(1, 2, 2, facecolor="#111418")
    ax2.plot(t[:, 0], t[:, 4], color="#f2b33d")
    ax2.set_xlabel("time s", color="#7d8794")
    ax2.set_ylabel("speed m/s", color="#7d8794")
    ax2.tick_params(colors="#7d8794")
    ax2.grid(alpha=0.15)
    title = (f"Learned racer on {args.track}: {'FINISHED in %.2f s' % r['race_time'] if r['finished'] else 'did not finish'}"
             f" · {r['gates']}/{r['of']} gates · top {r['max_speed']} m/s")
    fig.suptitle(title, color="w", fontsize=13)
    out = args.out or os.path.join(args.path, f"flight_{args.track}.png")
    fig.savefig(out, dpi=110, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print(json.dumps(r))
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--track", default="vq2", choices=TRACKS)
    t.add_argument("--steps", type=float, default=20e6)
    t.add_argument("--envs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    t.add_argument("--n-steps", type=int, default=1024)
    t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--gamma", type=float, default=0.997)
    t.add_argument("--eval-every", type=float, default=500_000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--segments", type=float, default=0.6, help="share of episodes that start mid-course")
    t.add_argument("--critic-warmup", type=float, default=0, help="steps with the actor frozen (after --resume)")
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--log-std", type=float, help="fix the policy's exploration log-std at this value")
    t.add_argument("--freeze-obs-norm", action=argparse.BooleanOptionalAction, default=True,
                   help="with --resume: keep the loaded observation scaling fixed")
    t.add_argument("--resume", help="start from a saved policy directory (model.zip + vecnormalize.pkl)")
    t.add_argument("--out", default=os.path.join(ROOT, "runs", "race_ppo"))
    t.set_defaults(func=train)
    for name, fn in (("eval", evaluate), ("plot", plot)):
        e = sub.add_parser(name)
        e.add_argument("path")
        e.add_argument("--track", default="vq2", choices=TRACKS)
        e.add_argument("--episodes", type=int, default=10)
        e.add_argument("--out")
        e.set_defaults(func=fn)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
