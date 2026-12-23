"""Learned racing policy: the shared observation and a MAVLink-ready racer.

`build_obs` is the policy's input. Training (tools/train_race.py) fills it from simulator
truth; `PolicyRacer` fills it from what arrives over the AIGP MAVLink link (attitude,
IMU, camera frames) through the reference camera + IMU estimator. Keeping one function
guarantees the deployed policy sees the same features it was trained on.

    25 values, body frame FRD:
      velocity / 10, gravity direction, body rates / 10,
      next gate: offset / 10 and axis, the gate after: offset / 10 and axis,
      last action (CTBR, normalised)

Action, 4 values in [-1, 1], thrust 0 = hover (`policy_thrust`), in one of the two
SET_ATTITUDE_TARGET forms the AIGP protocol accepts:
  attitude (default): roll, pitch (40 deg), yaw offset from heading (30 deg), thrust -> `action_to_attitude`
  ctbr:               body rates (300 deg/s roll/pitch, 200 deg/s yaw), thrust     -> `action_to_ctbr`
"""
import math
import os

import numpy as np

from . import spec
from .estimator import GateMapEstimator
from .racer import race_sequence

MAX_RATE = math.radians(670.0)          # the drone's limits (what the env's [-1, 1] spans)
MAX_YAW_RATE = math.radians(400.0)
POLICY_RATE = math.radians(300.0)       # what the policy's [-1, 1] spans: agile, but exploration
POLICY_YAW_RATE = math.radians(200.0)   # noise no longer flips the drone in a fraction of a second
N_OBS = 25


def quat_to_R(q):
    """[w, x, y, z] body FRD -> NED."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def gate_after(k, n, laps):
    return min(k + 1, n - 1) if laps == 1 else (k + 1) % n


def build_obs(q, p, v, gyro, gate_centers, gate_axes, k, k2, last_a):
    """q: attitude [w,x,y,z]; p, v: NED position/velocity; gyro: body rates rad/s;
    gate_centers/axes: arrays (n, 3); k, k2: next gate and the one after."""
    Rt = quat_to_R(q).T
    feats = [Rt @ np.asarray(v) / 10.0, Rt @ np.array([0.0, 0.0, 1.0]), np.asarray(gyro) / 10.0]
    for j in (k, k2):
        feats += [Rt @ (gate_centers[j] - p) / 10.0, Rt @ gate_axes[j]]
    feats.append(np.asarray(last_a, dtype=float))
    return np.concatenate(feats).astype(np.float32)


HOVER_THRUST = 0.29      # AIGP drone hover thrust (docs/aigp.md)


def policy_thrust(u, hover=HOVER_THRUST):
    """Policy thrust action in [-1, 1] -> thrust 0..1, with 0 = hover (fast, symmetric exploration)."""
    u = float(np.clip(u, -1.0, 1.0))
    return hover + (1.0 - hover) * u if u >= 0 else hover * (1.0 + u)


def action_to_ctbr(a):
    """Policy action -> (body rates rad/s, thrust 0..1), as sent in SET_ATTITUDE_TARGET."""
    a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
    return [a[0] * POLICY_RATE, a[1] * POLICY_RATE, a[2] * POLICY_YAW_RATE], policy_thrust(a[3])


def action_to_env(a):
    """Policy action -> AigpRaceEnv's CTBR action (thrust (x + 1) / 2)."""
    a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0).copy()
    a[:2] *= POLICY_RATE / MAX_RATE
    a[2] *= POLICY_YAW_RATE / MAX_YAW_RATE
    a[3] = 2.0 * policy_thrust(a[3]) - 1.0
    return a.astype(np.float32)


MAX_TILT = math.radians(40.0)           # attitude mode: roll/pitch span of the policy's [-1, 1]
YAW_STEP = math.radians(30.0)           # attitude mode: yaw setpoint offset from the current heading


def euler_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def action_to_attitude(a, q_now):
    """Attitude-mode policy action -> (quaternion setpoint [w,x,y,z], thrust 0..1).

    a[0] roll, a[1] pitch (x MAX_TILT), a[2] yaw offset from the current heading (x YAW_STEP),
    a[3] thrust with 0 = hover. Sent as SET_ATTITUDE_TARGET with the attitude fields."""
    a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
    q = euler_to_quat(a[0] * MAX_TILT, a[1] * MAX_TILT, yaw_of(q_now) + a[2] * YAW_STEP)
    return q, policy_thrust(a[3])


def attitude_action_to_env(a, q_now):
    """Attitude-mode policy action -> AigpRaceEnv(control='attitude') action (quaternion, (x + 1) / 2 thrust)."""
    q, thrust = action_to_attitude(a, q_now)
    return np.concatenate([q, [2.0 * thrust - 1.0]]).astype(np.float32)


class Policy:
    """A trained Stable-Baselines3 PPO policy plus its observation normaliser."""

    def __init__(self, path):
        import pickle

        from stable_baselines3 import PPO
        self.model = PPO.load(os.path.join(path, "model"), device="cpu")
        with open(os.path.join(path, "vecnormalize.pkl"), "rb") as f:
            vn = pickle.load(f)
        self.mean, self.var = vn.obs_rms.mean, vn.obs_rms.var
        self.eps, self.clip = vn.epsilon, vn.clip_obs

    def __call__(self, obs):
        o = np.clip((obs - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        a, _ = self.model.predict(o.astype(np.float32), deterministic=True)
        return a


class PolicyRacer:
    """Flies a trained policy from wire data only: same four methods as `racer.Racer`,
    so `client.AigpClient` runs it against the lab server or the official sim.

    Position and velocity come from the gate-map estimator (IMU prediction, camera
    gate sightings as corrections); no simulator truth is used.
    """

    def __init__(self, track, policy, detector=None, start_position=None, pass_radius=2.5, control="attitude"):
        self.track = track
        self.policy = policy
        self.detector = detector
        self.gates = spec.load_gates(track)
        self.centers = np.array([g.center for g in self.gates], float)
        self.axes = np.array([g.normal for g in self.gates], float)
        p0 = np.array(start_position if start_position is not None else track["start"]["position"], float)
        self.est = GateMapEstimator(self.gates, p0)
        self.seq = race_sequence(track)
        self.i = 0
        self.laps = int(track.get("laps", 1))
        self.pass_radius = pass_radius
        self.control = control
        self.q = np.array([1.0, 0, 0, 0])
        self.R = np.eye(3)
        self.gyro = np.zeros(3)
        self.last_a = np.zeros(4)
        self.log = []

    # -- the racer interface ------------------------------------------------------------
    def on_attitude(self, t, q):
        self.q = np.asarray(q, float)
        self.R = quat_to_R(self.q)

    def on_imu(self, t, accel_body, gyro_body):
        self.gyro = np.asarray(gyro_body, float)
        self.est.predict(t, accel_body, self.R)

    def on_frame(self, t, rgb=None, detections=None, q_capture=None):
        if detections is None:
            detections = self.detector.detect(rgb) if self.detector is not None else []
        R = quat_to_R(q_capture) if q_capture is not None else self.R
        prefer = sorted({self.seq[min(j, len(self.seq) - 1)] for j in (self.i - 1, self.i, self.i + 1) if j >= 0})
        for d in detections[:3]:
            self.est.update_detection(d, R, t=t, prefer=prefer)
        return detections

    def command(self, t):
        p, v = self.est.p.copy(), self.est.v.copy()
        self._advance(p)
        k = self.seq[min(self.i, len(self.seq) - 1)]
        k2 = gate_after(k, len(self.gates), self.laps)
        self.log.append((t, *p, *v, k))
        if hasattr(self.policy, "act"):              # policies.LoadedPolicy: any format / layout
            from .policies import PolicyContext
            ctx = PolicyContext(self.q, p, v, self.gyro, self.centers, self.axes, k, k2, self.policy.last_action)
            a = self.policy.act(ctx)
            self.last_a = a
            return self.policy.command(a, self.q)
        a = self.policy(build_obs(self.q, p, v, self.gyro, self.centers, self.axes, k, k2, self.last_a))
        self.last_a = np.clip(a, -1, 1)
        if self.control == "attitude":
            q_sp, thrust = action_to_attitude(self.last_a, self.q)
            return "attitude", q_sp, thrust
        rates, thrust = action_to_ctbr(self.last_a)
        return "ctbr", rates, thrust

    @property
    def finished(self):
        return self.i >= len(self.seq)

    # -- gate progress from the estimate -----------------------------------------------
    def _advance(self, p):
        if self.finished:
            return
        k = self.seq[self.i]
        d = p - self.centers[k]
        along = float(d @ self.axes[k])
        lateral = float(np.linalg.norm(d - along * self.axes[k]))
        if 0.0 < along < 2.0 and lateral < self.pass_radius:
            self.i += 1
