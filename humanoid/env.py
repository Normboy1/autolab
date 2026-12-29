"""Many T800s practising at once. Each is asked for a speed (forward, sideways, turning) and rewarded for doing it well.

The controller runs 50 times a second. It sees only what the real robot can measure: gyro, which way is down, joint
angles and speeds, its own last action, the command, and a clock for its stride. It does not see its speed or position.
Each copy has its own floor grip, load, motor strength and control delay, noisy sensors, and gets shoved.
"""
import mujoco
import numpy as np
from mujoco import rollout

from .robot import JOINTS, MIRROR, MOVED, SCALE, SIGN, STAND, build, standing

STEPS, DT = 4, 0.02                     # physics steps per decision; seconds per decision
STRIDE = 0.8                            # seconds for a left and a right step
LIFT = 0.10                             # how high a foot swings, m
KNOCK = 0.2                             # sway that counts as a knock, rad/s; calm standing stays under 0.13
BEND = 0.45                             # how far the marching motion bends a leg, rad at the hip
VX, VY, YAW = (-0.5, 1.0), (-0.3, 0.3), (-0.8, 0.8)
N = len(MOVED)
OBS, EXTRA = 9 + 3 * N + 2, 8           # what the controller sees; what only the critic sees, during training
FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS

_place = {j: k for k, j in enumerate(MOVED)}
FLIP = np.array([_place[MIRROR[j]] for j in MOVED])     # mirrored order and signs of the moved joints
FLIP_SIGN = SIGN[MOVED]
OBS_FLIP = np.r_[0:9, 9 + FLIP, 9 + N + FLIP, 9 + 2 * N + FLIP, 9 + 3 * N, 10 + 3 * N]
OBS_SIGN = np.r_[-1, 1, -1, 1, -1, 1, 1, -1, -1, FLIP_SIGN, FLIP_SIGN, FLIP_SIGN, -1, -1]     # half a stride later: both flip
EXTRA_FLIP = np.r_[0, 1, 2, 3, 5, 4, 7, 6]
EXTRA_SIGN = np.r_[1, -1, 1, 1, 1, 1, 1, 1]


def march(clock, moving):
    """Joint offsets that bend each leg in its turn: marching on the spot, with no balance at all (it falls over).
    The network adds to this. Without it, training only ever finds standing still."""
    phase = np.stack([clock, (clock + 0.5) % 1], 1)
    bend = BEND * np.sin(np.pi * np.clip((phase - 0.55) / 0.45, 0, 1))**2 * np.asarray(moving)[:, None]
    out = np.zeros((len(phase), JOINTS))
    for leg in (0, 1):
        out[:, 6 * leg], out[:, 6 * leg + 3], out[:, 6 * leg + 4] = -bend[:, leg], 2 * bend[:, leg], -bend[:, leg]
    return out


class Reflex:
    """When to step: if told to go somewhere, or if knocked off balance while standing, felt by the gyro alone.
    A knock gives two strides of stepping, then 0.4 s to settle before the next can count."""

    def __init__(self, count):
        self.sway, self.left, self.on = np.zeros((count, 2)), np.zeros(count, int), np.zeros(count, bool)

    def clear(self, i):
        self.sway[i], self.left[i], self.on[i] = 0, 0, False

    def feel(self, gyro, command):
        self.sway += 0.2 * (gyro[:, :2] - self.sway)
        self.left = np.maximum(self.left - 1, 0)
        self.left[(self.left == 0) & (np.hypot(*self.sway.T) > KNOCK)] = 100
        self.on = (np.abs(command).max(1) > 0.05) | (self.left > 20)
        return self.on


def turn_back(q, v):
    """World vectors v seen from bodies with orientation q."""
    w, u = q[:, :1], -q[:, 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def variant(rng, full=False, dt=0.005):
    return build(full, grip=rng.uniform(0.4, 1.2), load=rng.uniform(-3, 8), strength=rng.uniform(0.9, 1.1), dt=dt)


class Walk:
    def __init__(self, count, seed=0, threads=10, variants=48, push=0.6, push_every=3.0, noise=1.0):
        self.n, self.rng, self.push, self.push_every, self.noise = count, np.random.default_rng(seed), push, push_every, noise
        kinds = [variant(self.rng) for _ in range(variants)]
        self.which = np.arange(count) % variants
        self.models = [kinds[k] for k in self.which]
        self.home = standing(kinds[0])
        self.data = [mujoco.MjData(kinds[0]) for _ in range(threads)]
        self.pool = rollout.Rollout(nthread=threads)
        self.low, self.high = (kinds[0].jnt_range[1:, k][:, None].T for k in (0, 1))
        mid, half = (self.low + self.high) / 2, (self.high - self.low) / 2
        self.low, self.high = mid - 0.9 * half, mid + 0.9 * half
        self.state = np.zeros((count, mujoco.mj_stateSize(kinds[0], FULL)))
        self.act, self.target = np.zeros((count, N)), np.tile(STAND, (count, 1))
        self.command, self.clock = np.zeros((count, 3)), np.zeros(count)
        self.t = np.zeros(count, int)
        self.sensed, self.reflex = np.zeros((count, 14)), Reflex(count)
        self.delay = self.rng.integers(0, STEPS, count)
        self.reset(np.arange(count))
        self.t[:] = self.rng.integers(0, 1000, count)           # so that they do not all end together
        self.feel()

    qpos = property(lambda s: s.state[:, 1:8 + JOINTS])
    qvel = property(lambda s: s.state[:, 8 + JOINTS:14 + 2 * JOINTS])

    def ask(self, i):
        r, k = self.rng, len(i)
        c = np.stack([r.uniform(*VX, k), r.uniform(*VY, k), r.uniform(*YAW, k)], 1)
        c[r.random(k) < 0.15] = 0                               # some are asked to stand still
        self.command[i] = c

    def reset(self, i):
        r, k = self.rng, len(i)
        if not k:
            return
        self.state[i] = 0
        q = np.tile(self.home, (k, 1))
        a = r.uniform(-np.pi, np.pi, k)
        q[:, 3], q[:, 6] = np.cos(a / 2), np.sin(a / 2)
        q[:, 7:] += r.uniform(-0.05, 0.05, (k, JOINTS))
        q[:, 2] += 0.01
        self.qpos[i] = q
        self.qvel[i, :3] = r.uniform(-0.3, 0.3, (k, 3)) * [1, 1, 0]
        self.act[i], self.target[i], self.t[i], self.sensed[i] = 0, STAND, 0, 0
        self.clock[i] = r.random(k)
        self.reflex.clear(i)
        self.ask(i)

    def feel(self):
        self.reflex.feel(self.qvel[:, 3:6] + self.noise * self.rng.uniform(-0.2, 0.2, (self.n, 3)), self.command)

    def look(self):
        """(what the controller sees, what the critic sees on top)."""
        q, v, r = self.qpos, self.qvel, self.rng
        down = turn_back(q[:, 3:7], np.tile([0.0, 0, -1], (self.n, 1)))
        self.down, self.speed = down, turn_back(q[:, 3:7], v[:, :3])
        z = lambda s, size: self.noise * r.uniform(-s, s, (self.n, size))                       # noqa: E731
        moving = self.reflex.on[:, None]
        a = 2 * np.pi * self.clock[:, None]
        obs = np.concatenate([
            (v[:, 3:6] + z(0.2, 3)) * 0.25, down + z(0.05, 3), self.command * [2, 2, 0.5],
            q[:, 7:][:, MOVED] - STAND[MOVED] + z(0.01, N), (v[:, 6:][:, MOVED] + z(1.0, N)) * 0.05, self.act,
            np.sin(a) * moving, np.cos(a) * moving], 1)
        s = self.sensed
        extra = np.concatenate([self.speed * 2, q[:, 2:3] - 1, (s[:, [6, 13]] > 5) * 1.0, s[:, [2, 9]] * 5], 1)
        return obs.astype(np.float32), extra.astype(np.float32)

    def step(self, action):
        action = np.clip(action, -10, 10)
        before, old = self.act.copy(), self.target.copy()
        self.act = action.astype(float)
        self.target = STAND + march(self.clock, self.reflex.on)
        self.target[:, MOVED] += self.act * SCALE[MOVED]
        late = np.arange(STEPS)[None] < self.delay[:, None]                                     # the order arrives late
        control = np.where(late[..., None], old[:, None], self.target[:, None])
        was = self.qvel[:, 6:].copy()
        out, sensed = self.pool.rollout(self.models, self.data, self.state, control)
        self.state, self.sensed = out[:, -1].copy(), sensed[:, -1]
        self.t += 1
        self.clock = (self.clock + DT / STRIDE) % 1.0
        self.look()
        bad = ~np.isfinite(self.state).all(1)
        fell = bad | (self.qpos[:, 2] < 0.7) | (self.down[:, 2] > -0.6)
        reward = np.where(bad, 0, self.reward(before, was)) - 2.0 * fell
        over = self.t >= 1000
        return reward, fell, over & ~fell

    def after(self, ended):
        """Between steps: restart the ended ones, new wishes, shoves."""
        self.reset(np.flatnonzero(ended))
        r = self.rng
        self.ask(np.flatnonzero((self.t % 400 == 399)))
        i = np.flatnonzero(r.random(self.n) < DT / self.push_every)
        a, s = r.uniform(0, 2 * np.pi, len(i)), r.uniform(0, self.push, len(i))
        self.qvel[i, 0] += s * np.cos(a)
        self.qvel[i, 1] += s * np.sin(a)
        self.feel()

    def reward(self, before, was):
        q, v, s, c = self.qpos[:, 7:], self.qvel, self.sensed, self.command
        moving = self.reflex.on
        height, force = s[:, [2, 9]], s[:, [6, 13]]
        slide = s[:, [3, 4, 10, 11]].reshape(-1, 2, 2)
        down = force > 5
        phase = np.stack([self.clock, (self.clock + 0.5) % 1], 1)
        stand = (phase < 0.55) | ~moving[:, None]                       # which feet should be on the ground now
        swing = np.where(stand, 0, LIFT * np.sin(np.pi * np.clip((phase - 0.55) / 0.45, 0, 1))**2)
        gap = turn_back(self.state[:, 4:8], s[:, 0:3] - s[:, 7:10])[:, 1]
        hips = q[:, [1, 2, 7, 8]]
        r = {
            "speed": 2.0 * np.exp(-((c[:, :2] - self.speed[:, :2])**2).sum(1) / 0.12),
            "turn": 1.8 * np.exp(-(c[:, 2] - v[:, 5])**2 / 0.25),
            "alive": 0.2,
            "steps": np.where(down == stand, 0.3, -0.7).sum(1),           # standing still when asked to walk must not pay
            "lift": -8 * (np.abs(height - swing) * ~stand).sum(1),
            "slide": -0.2 * ((slide**2).sum(2) * down).sum(1),
            "upright": -3 * (self.down[:, :2]**2).sum(1),
            "height": -10 * (self.qpos[:, 2] - 0.99)**2,
            "bounce": -1.0 * v[:, 2]**2 - 0.05 * (v[:, 3:5]**2).sum(1),
            "hips": -(hips**2 * [1, 0.2, 1, 0.2]).sum(1),             # rolling out costs; twisting is how it turns
            "upper": -0.3 * ((q - STAND)[:, 12:]**2).sum(1),
            "apart": -20 * np.clip(0.16 - gap, 0, None),
            "smooth": -0.005 * ((self.act - before)**2).sum(1),
            "jerk": -1e-7 * (((v[:, 6:] - was) / DT)**2).sum(1),
            "limits": -5 * (np.clip(self.low - q, 0, None) + np.clip(q - self.high, 0, None)).sum(1),
        }
        self.parts = r
        return sum(r.values()) * DT
