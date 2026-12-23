"""A racing controller (PID / LQR / MPC on the engine's attitude loop) as a policy-space teacher.

The RL / DAgger policies act in the race env's 4-vector attitude action: roll and pitch as a
fraction of MAX_TILT (40 deg), a yaw step as a fraction of YAW_STEP (30 deg) from the current
heading, and thrust mapped so 0 is hover. `ControllerTeacher` flies a racing controller on the
privileged state and converts its (attitude quaternion, thrust) command into that action, so
`bc_race.py --teacher runs/tune/race_mpc_on_engine/best.json` distils it into a network.

    t = ControllerTeacher("runs/tune/race_mpc_on_engine/best.json", track)
    t.reset(env.raw); a = t.act(env.raw)
"""
import json
import math

import numpy as np

from aerosim.aigp.rl import HOVER_THRUST, MAX_TILT, YAW_STEP, yaw_of

from .model import QuadModel, quat_to_R
from .racing import make_race


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def thrust_to_action(t):
    t = float(np.clip(t, 0.0, 1.0))
    return (t - HOVER_THRUST) / (1 - HOVER_THRUST) if t >= HOVER_THRUST else t / HOVER_THRUST - 1.0


def command_to_action(q_d, thrust, q_now):
    """(attitude target, thrust 0..1) + current attitude -> the env's 4-vector attitude action."""
    zb = quat_to_R(np.asarray(q_d, float))[:, 2]
    psi = yaw_of(np.asarray(q_now, float))
    psi_d = yaw_of(np.asarray(q_d, float))
    a_yaw = float(np.clip(_wrap(psi_d - psi) / YAW_STEP, -1, 1))
    psi_s = psi + a_yaw * YAW_STEP
    c, s = math.cos(psi_s), math.sin(psi_s)
    zr = np.array([c * zb[0] + s * zb[1], -s * zb[0] + c * zb[1], zb[2]])
    roll = math.asin(float(np.clip(-zr[1], -1, 1)))
    pitch = math.atan2(zr[0], zr[2])
    return np.array([np.clip(roll / MAX_TILT, -1, 1), np.clip(pitch / MAX_TILT, -1, 1), a_yaw,
                     np.clip(thrust_to_action(thrust), -1, 1)], np.float32)


def load_spec(spec):
    """'pid' / 'lqr' / 'mpc' (defaults) or a tune_controllers best.json -> (name, params)."""
    if isinstance(spec, str) and spec.endswith(".json"):
        d = json.load(open(spec))
        return d["controller"], dict(d["params"])
    return spec, {}


class ControllerTeacher:
    def __init__(self, spec, track, model=None):
        name, params = load_spec(spec)
        params["max_tilt_deg"] = min(float(params.get("max_tilt_deg", 40.0)), math.degrees(MAX_TILT))
        self.rc = make_race(name, track, model or QuadModel.aigp(), **params)

    def reset(self, raw):
        ps = raw["priv_state"]
        self.rc.reset({"position": np.asarray(ps[:3], float)})

    def act(self, raw):
        ps = raw["priv_state"]
        q = np.asarray(raw["attitude"], float)
        q_d, T = self.rc.update(ps[:3], ps[3:6], q, 0.01)
        return command_to_action(q_d, T, q)


class ControllerPolicy:
    """A racing controller with the LoadedPolicy interface, so the policy tools fly it directly
    (race_video.py, race_mavlink.py, policy_sim.fly_episode): `controller:<spec>` on their
    command line. It acts on the context's position / velocity (over MAVLink, the estimate)
    and commands the attitude + thrust it wants, not capped to the policies' 40 deg."""

    env_control = "attitude"

    def __init__(self, spec, track, model=None):
        self.spec = spec
        self.name, params = load_spec(spec)
        self.rc = make_race(self.name, track, model or QuadModel.aigp(), **params)
        self.last_action = np.zeros(5)
        self.started = False

    def reset(self):
        self.started = False
        self.last_action = np.zeros(5)

    def act(self, ctx):
        if not self.started:
            self.rc.reset({"position": np.asarray(ctx.p, float)})
            self.started = True
        q_d, T = self.rc.update(ctx.p, ctx.v, ctx.q, 0.01)
        self.last_action = np.concatenate([q_d, [T]])
        return self.last_action

    def command(self, a, q_now=None):
        return "attitude", np.asarray(a[:4], float), float(a[4])

    def env_action(self, a, q_now=None, control="attitude"):
        if control != "attitude":
            raise ValueError("a racing controller drives the attitude interface")
        return np.concatenate([a[:4], [2.0 * float(a[4]) - 1.0]]).astype(np.float32)

    def describe(self):
        p = self.rc.p
        return (f"controller: {self.name} racing ({self.spec}) on the attitude interface; line v_max {p['v_max']:.1f} m/s, "
                f"a_lat {p['a_lat']:.1f} m/s^2, tilt <= {p['max_tilt_deg']:.0f} deg")


def load_any(spec, track, vehicle=None):
    """'controller:<pid|lqr|mpc|best.json>' -> ControllerPolicy; anything else -> load_policy."""
    if spec.startswith("controller:"):
        return ControllerPolicy(spec[len("controller:"):], track, QuadModel.from_vehicle(vehicle) if vehicle else None)
    from aerosim.aigp.policies import load_policy
    return load_policy(spec)
