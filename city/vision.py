"""Vision-only driver ("Tesla style"): one neural network from two forward cameras to steering and pedal.

Inputs: wide (100 deg, 160x80) and narrow (30 deg, 160x64) camera images, speed, steering angle, and a
navigation command from the route (follow lane / turn left / turn right / straight at the next
junction / change lane left / right), as in conditional imitation learning (Codevilla et al., 2018).
Outputs: front-wheel steering angle and longitudinal acceleration, one output head per command.
No lidar, no map geometry, no traffic-light state: lights, cars and pedestrians must be seen.

Training: imitation of the lidar driver (the "expert").
  round 0: the expert drives with steering noise injected (DART, Laskey et al. 2017); labels are the
           expert's clean commands, so the data includes recoveries from drift;
  rounds 1+: DAgger (Ross et al. 2011): the network drives, the expert labels every frame in shadow mode.

    .venv/bin/python -m city.vision collect --episodes 16        # round 0 data
    .venv/bin/python -m city.vision train
    .venv/bin/python -m city.vision dagger --rounds 3 --episodes 8
    .venv/bin/python -m city.vision eval --routes 20             # same routes as the expert benchmark
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np

from .camera import CameraRig
from .driver import ModularDriver
from .planner import RefPath
from .referee import Referee
from .roadmap import RoadMap
from .scenarios import random_route
from .world import World

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "runs", "city", "vision_data")
MODEL = os.path.join(ROOT, "runs", "city", "vision_policy.pt")
COMMANDS = ["follow", "left", "right", "straight", "change_left", "change_right"]
STEER_SCALE, ACCEL_SCALE = 0.5, 4.0
DT, ACT_PERIOD = 0.05, 0.1
TRAIN_SEED, TEST_SEED = 100, 0           # training routes never overlap the benchmark routes


def command(path: RefPath, s: float, horizon=35.0) -> int:
    """Navigation command at path position s."""
    for (lo, hi, tgt) in path.changes:
        if lo - horizon < s < hi:
            i = min(np.searchsorted(path.s, hi), len(path.s) - 1)
            j = min(np.searchsorted(path.s, max(lo, 0)), len(path.s) - 1)
            lat = path.map.lanes[tgt]
            # which side: target lane is the left neighbour of the lane we leave
            src = int(path.lane[max(j - 1, 0)])
            return 4 if path.map.lanes[src].left == tgt else 5
    for (a, b, conn) in path.junctions:
        if s - 2.0 < b and a - s < horizon:
            t = path.map.lanes[conn].turn
            return {"L": 1, "R": 2, "S": 3}[t]
    return 0


# ---------------------------------------------------------------------------------------- model
def make_model():
    import torch
    import torch.nn as nn

    def tower():
        return nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(24, 36, 5, stride=2, padding=2), nn.ELU(),
            nn.Conv2d(36, 48, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(48, 64, 3, stride=1, padding=1), nn.ELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ELU(),
            nn.AdaptiveAvgPool2d((2, 5)), nn.Flatten())

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.wide, self.narrow = tower(), tower()
            self.meas = nn.Sequential(nn.Linear(2, 64), nn.ELU())
            self.join = nn.Sequential(nn.Linear(640 * 2 + 64, 256), nn.ELU(), nn.Dropout(0.2))
            self.heads = nn.Linear(256, 2 * len(COMMANDS))

        def forward(self, wide, narrow, meas, cmd):
            z = torch.cat([self.wide(wide), self.narrow(narrow), self.meas(meas)], 1)
            out = self.heads(self.join(z)).view(-1, len(COMMANDS), 2)
            return out[torch.arange(len(cmd)), cmd]

    return Policy()


def _to_tensor(img, dev):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(img)).to(dev)
    return x.permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)


class VisionDriver:
    """The trained network driving the car (needs only cameras, speed, steering angle and the route)."""
    name = "vision-e2e"

    def __init__(self, world, goal_lane, model=None, device=None):
        import torch
        self.world, self.map = world, world.map
        from .planner import route
        lanes = route(self.map, world.ego_lane, goal_lane)
        self.path = RefPath(self.map, lanes, s_start=world.ego_lane[1])
        self.rig = CameraRig(self.map)
        self.dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        if model is None:
            model = make_model()
            model.load_state_dict(torch.load(MODEL, map_location="cpu"))
        self.model = model.to(self.dev).eval()
        self._t = -1e9
        self.out = (0.0, 0.0)
        self.idx, self.s = None, 0.0
        self.frames = None

    def observe(self):
        w, e = self.world, self.world.ego
        wide, narrow = self.rig.render((e.x[0], e.x[1], e.heading), w.actors(), w.t)
        self.idx, self.s, _ = self.path.project(e.pos, self.idx)
        cmd = command(self.path, self.s)
        meas = np.array([e.speed / 10.0, e.steer / STEER_SCALE], np.float32)
        return wide, narrow, meas, cmd

    def act(self, dt):
        import torch
        if self.world.t - self._t >= ACT_PERIOD - 1e-9:
            self._t = self.world.t
            wide, narrow, meas, cmd = self.observe()
            self.frames = (wide, narrow, meas, cmd)
            with torch.no_grad():
                y = self.model(_to_tensor(wide[None], self.dev), _to_tensor(narrow[None], self.dev),
                               torch.from_numpy(meas[None]).to(self.dev),
                               torch.tensor([cmd], device=self.dev)).cpu().numpy()[0]
            self.out = (float(y[0] * STEER_SCALE), float(y[1] * ACCEL_SCALE))
        else:
            self.idx, self.s, _ = self.path.project(self.world.ego.pos, self.idx)
        return self.out

    @property
    def done(self):
        return self.path.length - self.s < 6.0


# ---------------------------------------------------------------------------------------- data
def run_episode(rmap, start, goal, seed, mode="expert", model=None, noise=0.0, record=True, n_cars=40,
                warmup=20.0, max_offroute=4.0):
    """One episode. mode: 'expert' (expert drives, optional DART noise) or 'student' (network drives,
    expert labels in shadow). Returns (result dict, recorded arrays or None)."""
    world = World(rmap, n_cars=n_cars, seed=seed)
    for _ in range(int(warmup / DT)):
        world.step(DT)
    world.spawn_ego(start, 5.0, 0.0)
    expert = ModularDriver(world, goal)
    student = VisionDriver(world, goal, model=model) if mode == "student" else None
    rig = student.rig if student else CameraRig(rmap)
    ref = Referee(world, expert.path)
    rng = np.random.default_rng(seed + 7)
    ou = 0.0
    rec = {k: [] for k in ("wide", "narrow", "meas", "cmd", "y")}
    limit = 60.0 + expert.path.length / 3.0
    t_rec = -1e9
    reason = "time"
    while world.t - warmup < limit:
        es, ea = expert.act(DT)
        if mode == "student":
            ss, sa = student.act(DT)
            steer, acc = ss, sa
        else:
            ou += -ou * DT / 1.0 + noise * math.sqrt(2 * DT / 1.0) * rng.normal()
            steer, acc = es + ou, ea
        if record and world.t - t_rec >= 0.2 - 1e-9:          # 5 Hz samples
            t_rec = world.t
            if student is not None and student.frames is not None:
                wide, narrow, meas, cmd = student.frames
            else:
                e = world.ego
                wide, narrow = rig.render((e.x[0], e.x[1], e.heading), world.actors(), world.t)
                meas = np.array([e.speed / 10.0, e.steer / STEER_SCALE], np.float32)
                cmd = command(expert.path, expert.s)
            rec["wide"].append(wide)
            rec["narrow"].append(narrow)
            rec["meas"].append(meas)
            rec["cmd"].append(cmd)
            rec["y"].append([es / STEER_SCALE, ea / ACCEL_SCALE])
        world.step(DT, steer, acc)
        ref.step(DT)
        _, _, lat = expert.path.project(world.ego.pos, expert.idx)
        if abs(lat) > max_offroute:
            reason = "off route"
            break
        drv = student if student else expert
        if drv.done or (student is None and expert.done):
            reason = "arrived"
            break
    res = ref.result()
    res.update(end=reason, seed=seed, start=int(start), goal=int(goal), driver=mode)
    if not record or not rec["y"]:
        return res, None
    arr = dict(wide=np.array(rec["wide"], np.uint8), narrow=np.array(rec["narrow"], np.uint8),
               meas=np.array(rec["meas"], np.float32), cmd=np.array(rec["cmd"], np.int64),
               y=np.array(rec["y"], np.float32))
    return res, arr


def save(arr, tag):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, f"{tag}.npz")
    np.savez(path, **arr)
    return path


def load_all():
    files = sorted(glob.glob(os.path.join(DATA, "*.npz")))
    parts = [np.load(f) for f in files]
    if not parts:
        raise SystemExit("no data: run collect first")
    return {k: np.concatenate([p[k] for p in parts]) for k in ("wide", "narrow", "meas", "cmd", "y")}, files


def train(epochs=12, batch=128, lr=3e-4, init=None):
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    D, files = load_all()
    n = len(D["y"])
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    n_val = max(256, n // 10)
    val, tr = idx[:n_val], idx[n_val:]
    model = make_model()
    if init is not None:
        model.load_state_dict(init.state_dict())
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(tr) // batch + 1))
    # weight rare situations: braking hard and turning
    w = 1.0 + 2.0 * (np.abs(D["y"][:, 1]) > 0.3) + 1.0 * (D["cmd"] != 0)

    def batches(ids, shuffle):
        ids = rng.permutation(ids) if shuffle else ids
        for k in range(0, len(ids), batch):
            b = np.sort(ids[k:k + batch])
            yield (_to_tensor(D["wide"][b], dev), _to_tensor(D["narrow"][b], dev),
                   torch.from_numpy(D["meas"][b]).to(dev), torch.from_numpy(D["cmd"][b]).to(dev),
                   torch.from_numpy(D["y"][b]).to(dev), torch.from_numpy(w[b].astype(np.float32)).to(dev))

    hist = []
    for ep in range(epochs):
        model.train()
        tl, tn = 0.0, 0
        for wi, na, me, cm, y, ww in batches(tr, True):
            if np.random.random() < 0.5:                    # brightness / contrast jitter
                g = float(np.random.uniform(0.75, 1.25))
                wi, na = (wi * g).clamp(-1, 1), (na * g).clamp(-1, 1)
            out = model(wi, na, me, cm)
            loss = ((out - y).abs() * torch.tensor([1.0, 1.0], device=dev)).sum(1).mul(ww).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tl += float(loss) * len(y)
            tn += len(y)
        model.eval()
        vl = np.zeros(2)
        vn = 0
        with torch.no_grad():
            for wi, na, me, cm, y, ww in batches(val, False):
                vl += (model(wi, na, me, cm) - y).abs().sum(0).cpu().numpy()
                vn += len(y)
        vl /= vn
        hist.append(dict(epoch=ep, train=tl / tn, val_steer_deg=float(np.degrees(vl[0] * STEER_SCALE)),
                         val_accel=float(vl[1] * ACCEL_SCALE)))
        print(f"epoch {ep}: train {tl / tn:.4f}  val |steer| {np.degrees(vl[0] * STEER_SCALE):.2f} deg  "
              f"|accel| {vl[1] * ACCEL_SCALE:.3f} m/s^2", flush=True)
    model.cpu()
    torch.save(model.state_dict(), MODEL)
    return model, dict(samples=int(n), files=len(files), history=hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "train", "dagger", "eval"])
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--routes", type=int, default=20)
    ap.add_argument("--noise", type=float, default=0.06)
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    rmap = RoadMap.load()
    if a.cmd == "collect":
        rng = np.random.default_rng(TRAIN_SEED)
        for k in range(a.episodes):
            s, g = random_route(rmap, rng)
            res, arr = run_episode(rmap, s, g, seed=TRAIN_SEED * 1000 + k, mode="expert", noise=a.noise)
            p = save(arr, f"r0_ep{k:03d}")
            print(k, len(arr["y"]), "frames", res["end"], res["driving_score"], os.path.basename(p), flush=True)
    elif a.cmd == "train":
        _, info = train(epochs=a.epochs)
        print(json.dumps({k: v for k, v in info.items() if k != "history"}))
    elif a.cmd == "dagger":
        import torch
        rng = np.random.default_rng(TRAIN_SEED + 1)
        for r in range(1, a.rounds + 1):
            model = make_model()
            model.load_state_dict(torch.load(MODEL, map_location="cpu"))
            scores = []
            for k in range(a.episodes):
                s, g = random_route(rmap, rng)
                res, arr = run_episode(rmap, s, g, seed=(TRAIN_SEED + r) * 1000 + k, mode="student", model=model)
                if arr is not None:
                    save(arr, f"r{r}_ep{k:03d}")
                scores.append(res["driving_score"])
                print(f"round {r} ep {k}: {res['end']} score {res['driving_score']} "
                      f"completion {res['completion']} {[e['kind'] for e in res['infractions']]}", flush=True)
            print(f"round {r}: mean student score while collecting {np.mean(scores):.3f}", flush=True)
            train(epochs=a.epochs, init=model)
    elif a.cmd == "eval":
        import torch
        model = make_model()
        model.load_state_dict(torch.load(MODEL, map_location="cpu"))
        rng = np.random.default_rng(TEST_SEED)
        out = []
        for k in range(a.routes):
            s, g = random_route(rmap, rng)
            res, _ = run_episode(rmap, s, g, seed=TEST_SEED * 1000 + k, mode="student", model=model, record=False)
            out.append(res)
            print(k, res["end"], res["driving_score"], res["completion"], [e["kind"] for e in res["infractions"]],
                  flush=True)
        print("mean driving score", round(float(np.mean([r["driving_score"] for r in out])), 3))
        with open(os.path.join(ROOT, "runs", "city", "vision_eval.json"), "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
