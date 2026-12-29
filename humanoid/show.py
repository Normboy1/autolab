"""Examine a trained walker, and film it.

    .venv/bin/python -m humanoid.show exam             # 200 unseen trials in the maker's full model, pass or fail
    .venv/bin/python -m humanoid.show film             # runs/humanoid/walk.mp4

Both use the maker's complete model at its own 2 ms time step, in which limbs can hit each other. Training used a
simpler one, so this also checks that the skill does not depend on the shortcuts. The network runs on numpy alone.
"""
import argparse
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from .env import DT, N, Reflex, STRIDE, VX, VY, YAW, march, turn_back, variant
from .robot import JOINTS, MOVED, RUNS, SCALE, STAND, build, standing

HERE = os.path.dirname(os.path.abspath(__file__))
WALK = os.path.join(HERE, "data", "walk.npz")
MAX_FALLS, MAX_ERROR = 0.05, 0.15               # fixed before training
PHYSICS = 0.002


class Controller:
    """What would run on the robot: 56 measured numbers in, joint targets out."""

    def __init__(self, path=WALK):
        with np.load(path) as f:
            self.w = [(f[f"W{i}"], f[f"b{i}"]) for i in range(len(f.files) // 2)]
        self.reset()

    def reset(self, clock=0.0):
        self.act, self.clock, self.reflex = np.zeros(N), clock, Reflex(1)

    def __call__(self, gyro, down, angles, speeds, command):
        c, a = np.asarray(command, float), 2 * np.pi * self.clock
        moving = self.reflex.feel(gyro[None], c[None])[0]
        x = np.concatenate([gyro * 0.25, down, c * [2, 2, 0.5], (angles - STAND)[MOVED], speeds[MOVED] * 0.05, self.act,
                            [np.sin(a) * moving, np.cos(a) * moving]])
        for i, (W, b) in enumerate(self.w):
            x = W @ x + b
            if i < len(self.w) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        self.act = np.clip(x, -10, 10)
        target = STAND + march(np.array([self.clock]), [moving])[0]
        self.clock = (self.clock + DT / STRIDE) % 1
        target[MOVED] += self.act * SCALE[MOVED]
        return target


class Robot:
    """One T800 in the full model, with imperfect sensors and a control delay."""

    def __init__(self, model, controller, rng=None, delay=0.0):
        self.m, self.d, self.c, self.rng, self.late = model, mujoco.MjData(model), controller, rng, round(delay / PHYSICS)
        self.d.qpos[:] = standing(model)
        self.target = STAND.copy()
        self.d.ctrl[:] = STAND
        mujoco.mj_forward(model, self.d)

    def step(self, command):
        q, v = self.d.qpos, self.d.qvel
        z = (lambda s, n: self.rng.uniform(-s, s, n)) if self.rng is not None else (lambda s, n: 0)
        down = turn_back(q[None, 3:7], np.array([[0.0, 0, -1]]))[0]
        new = self.c(v[3:6] + z(0.2, 3), down + z(0.05, 3), q[7:] + z(0.01, JOINTS), v[6:] + z(1.0, JOINTS), command)
        for k in range(round(DT / PHYSICS)):
            if k == self.late:
                self.d.ctrl[:] = new
            mujoco.mj_step(self.m, self.d)

    @property
    def fallen(self):
        q = self.d.qpos
        return not np.isfinite(q).all() or q[2] < 0.7 or 1 - 2 * (q[4]**2 + q[5]**2) < 0.6

    def velocity(self):
        """Forward, sideways, turning, as the robot feels it."""
        d = self.d
        return np.r_[turn_back(d.qpos[None, 3:7], d.qvel[None, :3])[0, :2], d.qvel[5]]


def trial(job):
    """20 s, five commands, a shove of 0.6 m/s every 4 s, on a robot and a floor it has not met."""
    seed, path = job
    rng = np.random.default_rng(100_000 + seed)
    r = Robot(variant(rng, full=True, dt=PHYSICS), Controller(path), rng, delay=rng.uniform(0, 0.015))
    errors, power, hits = [], [], 0
    for k in range(int(20 / DT)):
        if k % 200 == 0:
            cmd, seen = np.array([rng.uniform(*VX), rng.uniform(*VY), rng.uniform(*YAW)]) * (rng.random() > 0.15), []
        if k % 200 == 100:
            a = rng.uniform(0, 2 * np.pi)
            r.d.qvel[:2] += 0.6 * np.array([np.cos(a), np.sin(a)])
        r.step(cmd)
        if r.fallen:
            return dict(seed=seed, fell=True, at=round(k * DT, 2), command=cmd.round(2).tolist())
        power.append(np.abs(r.d.actuator_force * r.d.qvel[6:]).sum())
        hits += any(r.m.geom_bodyid[c.geom1] and r.m.geom_bodyid[c.geom2] for c in r.d.contact)
        seen.append(r.velocity())
        if k % 200 == 99:                               # second half of the 2 s before the shove, over whole strides
            errors.append(np.abs(np.mean(seen[-40:], 0) - cmd))
    return dict(seed=seed, fell=False, error=np.mean(errors, 0).tolist(), power=float(np.mean(power)), touching=hits / (20 / DT))


def exam(path=WALK, count=200, first=0):
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        r = list(pool.map(trial, [(first + k, path) for k in range(count)], chunksize=4))
    up = [x for x in r if not x["fell"]]
    e = np.mean([x["error"] for x in up], 0) if up else np.full(3, np.inf)
    falls = 1 - len(up) / count
    return dict(trials=count, falls=count - len(up), forward_error=e[0], sideways_error=e[1], turn_error=e[2],
                power_w=float(np.mean([x["power"] for x in up])) if up else None,
                limbs_touching=float(np.mean([x["touching"] for x in up])) if up else None,
                passed=bool(falls <= MAX_FALLS and max(e[:2]) < MAX_ERROR), fallen=[x for x in r if x["fell"]])


PLAN = [  # seconds, forward, sideways, turning, caption
    (2.0, 0, 0, 0, "Standing"), (5.0, 0.6, 0, 0, "Walk forward, 0.6 m/s"), (4.0, 1.0, 0, 0, "Faster, 1.0 m/s"),
    (4.5, 0.5, 0, 0.6, "Turn left while walking"), (3.5, 0, 0.3, 0, "Step sideways"), (3.0, -0.4, 0, 0, "Walk backwards"),
    (5.0, 0.5, 0, 0, "Shoved while walking"), (3.0, 0, 0, 0, "Stop")]


def film(path=WALK, out=os.path.join(RUNS, "walk.mp4"), plan=PLAN, size=(1280, 720), shoves=((1.0, 0.0, 0.8), (3.0, 0.5, -0.8)), title="T800"):
    from PIL import Image, ImageDraw, ImageFont
    spec_model = build(full=True, dt=PHYSICS)
    m = spec_model
    m.vis.global_.offwidth, m.vis.global_.offheight = size
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = 0.35, 0.55
    r, view, opt, cam = Robot(m, Controller(path)), mujoco.Renderer(m, size[1], size[0]), mujoco.MjvOption(), mujoco.MjvCamera()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    opt.sitegroup[:] = 0
    cam.distance, cam.elevation, cam.lookat[:] = 3.6, -12, (0, 0, 0.85)
    face = "/System/Library/Fonts/HelveticaNeue.ttc"
    font = lambda s: ImageFont.truetype(face, s) if os.path.exists(face) else ImageFont.load_default(s)     # noqa: E731
    big, small = font(34), font(22)
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", "50",
                          "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
                         stdin=subprocess.PIPE)
    trail, angle, shove_until, lost = [], 130.0, -1, None
    t = 0.0
    for seconds, *cmd, words in plan:
        for k in range(round(seconds / DT)):
            if words.startswith("Shoved"):
                for at, x, y in shoves:
                    if k == round(at / DT):
                        r.d.qvel[:2] += turn_back(r.d.qpos[None, 3:7] * [1, -1, -1, -1], np.array([[x, y, 0.0]]))[0, :2]
                        shove_until = t + 0.6
            if lost is None:
                r.step(cmd)
                if r.fallen:
                    lost = t
            else:
                r.step(cmd)
            angle += 0.12
            cam.azimuth = angle
            cam.lookat[:2] += 0.08 * (r.d.qpos[:2] - cam.lookat[:2])
            view.update_scene(r.d, cam, opt)
            for g in range(-12, 13):                    # lines on the floor each metre, so that movement shows
                for along in (0, 1):
                    s = view.scene
                    if s.ngeom < s.maxgeom:
                        o = np.round(cam.lookat[:2])
                        a, b = np.array([o[0] - 12, o[1] + g, 0.002]), np.array([o[0] + 12, o[1] + g, 0.002])
                        if along:
                            a, b = np.array([o[0] + g, o[1] - 12, 0.002]), np.array([o[0] + g, o[1] + 12, 0.002])
                        mujoco.mjv_initGeom(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([0.4, 0.45, 0.52, 1], np.float32))
                        mujoco.mjv_connector(s.geoms[s.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE, 0.004, a, b)
                        s.ngeom += 1
            im = Image.fromarray(view.render())
            d = ImageDraw.Draw(im)
            trail.append(r.velocity())
            v = np.mean(trail[-40:], 0)
            d.text((36, 28), title, font=big, fill="#ffffff")
            d.text((36, 74), words, font=small, fill="#ffd8a0" if cmd != [0, 0, 0] else "#d5dbe3")
            d.text((36, size[1] - 78), f"asked   {cmd[0]:+.1f} m/s forward   {cmd[1]:+.1f} sideways   {cmd[2]:+.1f} rad/s turning", font=small, fill="#aeb8c4")
            d.text((36, size[1] - 48), f"doing   {v[0]:+.1f} m/s forward   {v[1]:+.1f} sideways   {v[2]:+.1f} rad/s turning", font=small, fill="#ffffff")
            if t < shove_until:
                d.text((36, 108), "SHOVE", font=big, fill="#ff7a5c")
            p.stdin.write(im.tobytes())
            t += DT
        if lost is not None and t > lost + 2:
            break
    p.stdin.close()
    p.wait()
    print("saved", out, "" if lost is None else f"(it fell at {lost:.1f} s)")
    return lost


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["exam", "film"])
    ap.add_argument("--walk", default=WALK)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(RUNS, "walk.mp4"))
    a = ap.parse_args()
    if a.what == "film":
        film(a.walk, a.out)
    else:
        r = exam(a.walk, a.trials, a.first)
        print(json.dumps(r, indent=1, default=float))
        raise SystemExit(not r["passed"])


if __name__ == "__main__":
    main()
