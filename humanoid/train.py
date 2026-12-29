"""Teach the T800 to walk by trial and error (PPO).

    .venv/bin/python -m humanoid.train --minutes 40

The network that acts is small: 56 numbers in, 15 joint targets out. A second network, the critic, guesses how well
things are going; it only exists during training, so it may see what a real robot cannot measure. Everything learned
is also learned mirrored, left for right: that doubles the experience and keeps the walk even.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch import nn

from .env import EXTRA, EXTRA_FLIP, EXTRA_SIGN, FLIP, FLIP_SIGN, N, OBS, OBS_FLIP, OBS_SIGN, Walk
from .robot import RUNS

HORIZON, EPOCHS, BATCHES = 24, 5, 4
GAMMA, LAMBDA, CLIP, ENTROPY, KL = 0.99, 0.95, 0.2, 0.003, 0.01


def mlp(i, o, last):
    net = nn.Sequential(nn.Linear(i, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, o))
    with torch.no_grad():
        net[-1].weight *= last
        net[-1].bias *= 0
    return net


class Brain(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor, self.critic = mlp(OBS, N, 0.01), mlp(OBS + EXTRA, 1, 1.0)
        self.log_std = nn.Parameter(torch.zeros(N))

    def spread(self):
        return self.log_std.clamp(-2.5, 0.3).exp()


def log_prob(a, mean, std):
    return (-0.5 * ((a - mean) / std)**2 - std.log()).sum(-1)


def save(brain, path):
    layers = [m for m in brain.actor if isinstance(m, nn.Linear)]
    w = {f"{k}{i}": getattr(m, n).detach().numpy() for i, m in enumerate(layers) for k, n in (("W", "weight"), ("b", "bias"))}
    np.savez_compressed(path + ".tmp.npz", **w)
    os.replace(path + ".tmp.npz", path + ".npz")
    torch.save(brain.state_dict(), path + ".pt")


SHOVE = 1.0                     # m/s, the strongest; the exam uses 0.6


def train(out, minutes, robots=2048, seed=0, resume=None):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    env, brain = Walk(robots, seed), Brain()
    if resume:
        brain.load_state_dict(torch.load(resume, weights_only=True))
    opt = torch.optim.Adam(brain.parameters(), 1e-3)
    rate, T = 1e-3, lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    of, os_, ef, es, af, as_ = (torch.as_tensor(x) for x in (OBS_FLIP, OBS_SIGN.astype(np.float32), EXTRA_FLIP, EXTRA_SIGN.astype(np.float32),
                                                             FLIP, FLIP_SIGN.astype(np.float32)))
    start, k, log = time.time(), 0, open(out + ".jsonl", "w")
    lengths, scores, score = [], [], np.zeros(robots)
    obs, extra = map(T, env.look())
    while time.time() - start < minutes * 60:
        t0, keep, parts = time.time(), [], {}
        env.push = SHOVE if resume else SHOVE * min(1, max(0, (t0 - start) / (minutes * 60) - 0.15) / 0.35)     # first walk, then be shoved
        for _ in range(HORIZON):
            with torch.no_grad():
                mean, std = brain.actor(obs), brain.spread()
                a = mean + std * torch.randn_like(mean)
                value = brain.critic(torch.cat([obs, extra], 1))[:, 0]
            r, fell, over = env.step(a.numpy())
            for n, v in env.parts.items():
                parts[n] = parts.get(n, 0) + float(np.mean(v)) / HORIZON
            score += r
            ended = fell | over
            if over.any():                              # time ran out, nothing went wrong: count what was still to come
                o, e = map(T, env.look())
                with torch.no_grad():
                    r = r + GAMMA * over * brain.critic(torch.cat([o, e], 1))[:, 0].numpy()
            lengths += env.t[ended].tolist()
            scores += score[ended].tolist()
            score[ended] = 0
            keep.append((obs, extra, a, log_prob(a, mean, std), mean, value, T(r), T(ended)))
            env.after(ended)
            obs, extra = map(T, env.look())
        O, E, A, P, M, V, R, D = (torch.stack(x) for x in zip(*keep))
        with torch.no_grad():
            nxt, g, G = brain.critic(torch.cat([obs, extra], 1))[:, 0], 0, torch.zeros_like(R)
            for t in reversed(range(HORIZON)):
                g = R[t] + GAMMA * nxt * (1 - D[t]) - V[t] + GAMMA * LAMBDA * (1 - D[t]) * g
                G[t], nxt = g, V[t]
        sim = time.time() - t0
        O, E, A, P, M, V, G = (x.flatten(0, 1) for x in (O, E, A, P, M, V, G))
        goal, G, S = G + V, (G - G.mean()) / (G.std() + 1e-8), brain.spread().detach()
        kls = []
        for _ in range(EPOCHS):
            for i in torch.randperm(len(O)).chunk(BATCHES):
                o, e, a = O[i], E[i], A[i]
                o2, e2, a2 = torch.cat([o, o[:, of] * os_]), torch.cat([e, e[:, ef] * es]), torch.cat([a, a[:, af] * as_])
                mean, std = brain.actor(o2), brain.spread()
                with torch.no_grad():                   # keep the change per round moderate by adapting the learning rate
                    m = mean[:len(i)]
                    kl = float((torch.log(std / S) + (S**2 + (M[i] - m)**2) / (2 * std**2) - 0.5).sum(1).mean())
                    kls.append(kl)
                    rate = max(1e-5, rate / 1.5) if kl > 2 * KL else min(2e-3, rate * 1.5) if kl < KL / 2 else rate
                    opt.param_groups[0]["lr"] = rate
                ratio = (log_prob(a2, mean, std) - P[i].repeat(2)).exp()
                adv, v = G[i].repeat(2), brain.critic(torch.cat([o2, e2], 1))[:, 0]
                loss = (-torch.min(ratio * adv, ratio.clamp(1 - CLIP, 1 + CLIP) * adv).mean() + ((v - goal[i].repeat(2))**2).mean()
                        - ENTROPY * std.log().sum())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
                opt.step()
        k += 1
        if k % 10 == 0:
            lengths, scores = lengths[-2000:], scores[-2000:]
            row = dict(round=k, minutes=round((time.time() - start) / 60, 2), steps=k * HORIZON * robots,
                       upright_s=round(float(np.mean(lengths or [0])) * 0.02, 2), score=round(float(np.mean(scores or [0])), 2),
                       std=round(float(S.mean()), 3), kl=round(float(np.mean(kls)), 4), rate=rate, sim_s=round(sim, 2),
                       round_s=round(time.time() - t0, 2), parts={n: round(v, 3) for n, v in parts.items()})
            log.write(json.dumps(row) + "\n")
            log.flush()
            print({a: b for a, b in row.items() if a != "parts"}, flush=True)
        if k % 50 == 0:
            save(brain, out)
    save(brain, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--out", default=os.path.join(RUNS, "walk"))
    ap.add_argument("--robots", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume")
    a = ap.parse_args()
    train(a.out, a.minutes, a.robots, a.seed, a.resume)
