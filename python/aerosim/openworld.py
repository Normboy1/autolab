"""Autonomy training with your own drone in the open world: waypoint missions over the valley.

    from aerosim.openworld import MissionEnv, run_mission
    env = MissionEnv(vehicle="hex_survey")             # gym env, vector observation, 4-vector action
    res = run_mission("mpc", "engine", vehicle="hex_survey", seed=3)   # a classical controller flies it

MissionEnv wraps OpenWorldNavEnv (terrain, town, forests, lakes, wind; a fresh mission of
waypoints at 15-60 m above the ground every episode) for policies:

  observation (23): goal and the goal after it relative to the drone (heading frame, /100 m),
      distance to the goal, velocity (heading frame, /10), gravity in the body frame, body
      rates (/5), sin / cos of the bearing to the goal, height above ground (/50), the last
      action (4). Position is the GPS fix (noisy), velocity has estimator noise.
  action (4, in [-1, 1]): roll and pitch (x max_tilt, from the vehicle), a heading step
      (x 30 deg from the current heading), collective thrust with 0 = this vehicle's hover.

The controllers fly the same missions: the waypoints become "gates" (oriented along the
path) and the PID / LQR / MPC racing controllers follow a smooth line through them, on the
engine's attitude loop or on their own inner loops (aerosim.control).
"""
import math

import numpy as np

YAW_STEP = math.radians(30.0)
OBS_DIM = 23

try:
    import gymnasium as _gym
    _EnvBase = _gym.Env
except ImportError:      # gymnasium is optional for the controllers
    _EnvBase = object


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _euler_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def vehicle_limits(v):
    """(hover thrust fraction, max tilt rad) of a vehicle dict."""
    n = len(v.get("rotors") or [0] * 4)
    hover = float(v["mass"]) * 9.81 / (n * float(v["prop"]["max_thrust"]))
    tilt = math.radians(float(v.get("gains", {}).get("max_tilt_deg", 35.0)))
    return hover, tilt


def mission_track(waypoints, start=None):
    """Waypoints (N x 3, NED) -> a track dict whose gates sit on the waypoints, facing along the path."""
    W = [np.asarray(w, float) for w in waypoints]
    prev = [np.asarray(start, float)] + W[:-1] if start is not None else [W[0] - (W[1] - W[0])] + W[:-1]
    gates = []
    for k, w in enumerate(W):
        a = w - prev[k]
        b = (W[k + 1] - w) if k + 1 < len(W) else a
        d = a / max(np.linalg.norm(a), 1e-6) + b / max(np.linalg.norm(b), 1e-6)
        d /= max(np.linalg.norm(d), 1e-6)
        yaw = math.degrees(math.atan2(d[1], d[0]))
        pitch = math.degrees(math.atan2(-d[2], math.hypot(d[0], d[1])))
        gates.append({"name": f"wp{k}", "position": w.tolist(), "yaw_deg": yaw, "pitch_deg": pitch, "width": 6.0})
    return {"name": "mission", "laps": 1, "loop": False, "gates": gates}


class MissionEnv(_EnvBase):
    """Gym env: your drone flies open-world waypoint missions from a vector observation."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, vehicle="x500", gps=True, n_waypoints=4, leg_m=(60.0, 200.0), agl_m=(15.0, 60.0),
                 radius_m=8.0, weather="breezy", max_episode_s=120.0, randomize=True, noise=True, seed=None,
                 action_cost=0.002, low_agl_cost=0.05):
        from aerosim.aigp.env import OpenWorldNavEnv
        from aerosim.vehicles import load_vehicle
        self.v = load_vehicle(vehicle)
        self.hover, self.max_tilt = vehicle_limits(self.v)
        self.env = OpenWorldNavEnv(vehicle=self.v, control="attitude", image_mode="none", gps=gps,
                                   privileged=("state",), n_waypoints=n_waypoints, leg_m=leg_m, agl_m=agl_m,
                                   radius_m=radius_m, weather=weather, max_episode_s=max_episode_s, seed=seed)
        self.sim = self.env.sim
        self.gps = gps
        self.randomize, self.noise = randomize, noise
        self.action_cost, self.low_agl_cost = action_cost, low_agl_cost
        self.rng = np.random.default_rng(seed)
        self.n_motors = len(self.v.get("rotors") or [0] * 4)
        try:
            import gymnasium as gym
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
            self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        except ImportError:
            pass

    # ------------------------------------------------------------------ action
    def thrust_from_action(self, u):
        u = float(np.clip(u, -1, 1))
        return self.hover + (1 - self.hover) * u if u >= 0 else self.hover * (1 + u)

    def action_from_thrust(self, t):
        t = float(np.clip(t, 0, 1))
        return (t - self.hover) / (1 - self.hover) if t >= self.hover else t / self.hover - 1.0

    def action_to_command(self, a, q_now):
        """4-vector -> (attitude quaternion, thrust 0..1), as sent over MAVLink SET_ATTITUDE_TARGET."""
        a = np.clip(np.asarray(a, float), -1, 1)
        q = _euler_to_quat(a[0] * self.max_tilt, a[1] * self.max_tilt, _yaw(q_now) + a[2] * YAW_STEP)
        return q, self.thrust_from_action(a[3])

    def command_to_action(self, q_d, thrust, q_now):
        zb = _quat_to_R(np.asarray(q_d, float))[:, 2]
        psi = _yaw(np.asarray(q_now, float))
        a_yaw = float(np.clip(_wrap(_yaw(np.asarray(q_d, float)) - psi) / YAW_STEP, -1, 1))
        ps = psi + a_yaw * YAW_STEP
        c, s = math.cos(ps), math.sin(ps)
        zr = np.array([c * zb[0] + s * zb[1], -s * zb[0] + c * zb[1], zb[2]])
        roll = math.asin(float(np.clip(-zr[1], -1, 1)))
        pitch = math.atan2(zr[0], zr[2])
        return np.array([np.clip(roll / self.max_tilt, -1, 1), np.clip(pitch / self.max_tilt, -1, 1), a_yaw,
                         np.clip(self.action_from_thrust(thrust), -1, 1)], np.float32)

    # ------------------------------------------------------------------ observation
    def estimate(self, raw):
        """(position, velocity) the drone believes: GPS fix and a noisy velocity estimate."""
        p = np.asarray(raw["gps_pos"] if self.gps else raw["priv_state"][:3], float)
        v = np.asarray(raw["priv_state"][3:6], float) + (self.vb + self.rng.normal(0, 0.05, 3) if self.noise else 0)
        return p, v

    def build_obs(self, raw):
        q = np.asarray(raw["attitude"], float)
        p, v = self.estimate(raw)
        psi = _yaw(q)
        c, s = math.cos(psi), math.sin(psi)
        Rh = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])        # world -> heading frame
        k = min(self.env.k, len(self.env.wps) - 1)
        g1 = self.env.wps[k]
        g2 = self.env.wps[min(k + 1, len(self.env.wps) - 1)]
        r1, r2 = Rh @ (g1 - p), Rh @ (g2 - p)
        R = _quat_to_R(q)
        bearing = math.atan2(r1[1], r1[0])
        o = np.concatenate([np.clip(r1 / 100.0, -3, 3), [min(np.linalg.norm(r1) / 100.0, 3)],
                            np.clip(r2 / 100.0, -3, 3), Rh @ v / 10.0, R.T @ np.array([0, 0, 1.0]),
                            np.asarray(raw["imu"][3:6], float) / 5.0, [math.sin(bearing), math.cos(bearing)],
                            [min(float(raw["agl"][0]) / 50.0, 3.0)], self.last_a])
        return o.astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        raw, info = self.env.reset(seed=None if seed is None else int(seed))
        info = {"waypoints": info["waypoints"]}
        if self.randomize:
            self.sim.set_mass_delta(0, float(self.rng.uniform(-0.1, 0.1) * self.v["mass"]))
            for m in range(self.n_motors):
                self.sim.set_motor_efficiency(0, m, float(1.0 + self.rng.uniform(-0.05, 0.05)))
        self.vb = self.rng.normal(0, 0.08, 3)
        self.last_a = np.zeros(4)
        self.raw = raw
        self.start = np.asarray(raw["priv_state"][:3], float)
        return self.build_obs(raw), info

    def step(self, a):
        a = np.clip(np.asarray(a, float), -1, 1)
        q, thrust = self.action_to_command(a, self.raw["attitude"])
        raw, r, term, trunc, info = self.env.step(np.concatenate([q, [2 * thrust - 1]]))
        r -= self.action_cost * float(np.sum((a - self.last_a) ** 2))
        agl = float(raw["agl"][0])
        if agl < 3.0 and self.sim.time - self.env.t0 > 4.0:
            r -= self.low_agl_cost * (3.0 - agl)
        self.last_a = a
        self.raw = raw
        info["agl"] = agl
        return self.build_obs(raw), float(r), bool(term), bool(trunc), info

    def render(self):
        return self.env.render()

    def close(self):
        pass


# ----------------------------------------------------------------------------- controllers
class MissionController:
    """A racing controller (pid / lqr / mpc, tuned params welcome) following a line through the waypoints."""

    LINE = {"v_max": 10.0, "a_lat": 4.0, "a_acc": 3.0, "a_brake": 3.0, "approach": 8.0, "exit": 8.0, "lead": 0.05,
            "yaw_ahead": 8.0}

    def __init__(self, name, waypoints, start, model, **params):
        from aerosim.control.racing import make_race
        self.track = mission_track(waypoints, start)
        p = {**self.LINE, **params}
        self.rc = make_race(name, self.track, model, **p)
        self.rc.reset({"position": np.asarray(start, float)})

    def update(self, p, v, q, dt=0.01):
        return self.rc.update(p, v, q, dt)


def run_mission(race="mpc", inner="engine", vehicle="x500", seed=0, race_params=None, inner_params=None,
                randomize=True, weather="breezy", max_s=150.0, on_step=None, model=None, n_waypoints=4):
    """Fly one open-world mission with a classical controller. Returns reached / of, time, crash, tracking."""
    import time as _time

    from aerosim.control.inner import EngineInner, make_inner
    from aerosim.control.model import QuadModel
    env = MissionEnv(vehicle, randomize=randomize, noise=False, weather=weather, max_episode_s=max_s, seed=seed,
                     n_waypoints=n_waypoints)
    env.reset(seed=seed)
    sim = env.sim
    model = model or QuadModel.from_vehicle(env.v)
    if race_params is None:
        race_params = {}
    race_params = {"max_tilt_deg": math.degrees(env.max_tilt), **race_params}
    mc = MissionController(race, env.env.wps, env.start, model, **race_params)
    ic = make_inner(inner, model, **(inner_params or {})) if isinstance(inner, str) else inner
    engine = isinstance(ic, EngineInner)
    if not engine:
        ic.reset()
    dt = sim.dt
    every = max(1, int(round(0.01 / dt)))
    q_d, T = np.array([1.0, 0, 0, 0]), 0.0
    t0, wall0, k = sim.time, _time.time(), 0
    st = sim.state(0)
    done = crashed = False
    while True:
        if k % every == 0:
            q_d, T = mc.update(st["position"], st["velocity"], st["quaternion"], every * dt)
            if engine:
                sim.set_setpoint(0, attitude=q_d.tolist(), thrust=float(T))
        if not engine:
            sim.set_actuators(0, ic.update(st, q_d, T, dt).tolist())
        sim.step(1)
        k += 1
        st = sim.state(0)
        p = np.asarray(st["position"])
        if np.linalg.norm(env.env.wps[env.env.k] - p) < env.env.radius:
            env.env.k += 1
            if env.env.k >= len(env.env.wps):
                done = True
                env.env.k = len(env.env.wps) - 1
        if on_step is not None and k % every == 0:
            on_step(sim, st, q_d, T, env)
        crashed = bool(st["crashed"])
        if done or crashed or sim.time - t0 > max_s:
            break
    te = np.array(mc.rc.track_err) if mc.rc.track_err else np.zeros(1)
    reached = len(env.env.wps) if done else env.env.k
    return {"finished": done, "reached": int(reached), "of": len(env.env.wps), "time": round(sim.time - t0, 2),
            "crashed": crashed, "track_rms_m": round(float(np.sqrt(np.mean(te ** 2))), 3),
            "line_time_s": round(mc.rc.line.lap_time_estimate(), 2), "wall_s": round(_time.time() - wall0, 2),
            "min_agl": None}


class ControllerMissionTeacher:
    """DAgger teacher: a mission controller's command as MissionEnv's 4-vector action (true state)."""

    def __init__(self, spec, model=None):
        from aerosim.control.teacher import load_spec
        self.name, self.params = load_spec(spec)
        self.model = model

    def reset(self, env):
        from aerosim.control.model import QuadModel
        m = self.model or QuadModel.from_vehicle(env.v)
        p = {"max_tilt_deg": math.degrees(env.max_tilt), **self.params}
        p["max_tilt_deg"] = min(p["max_tilt_deg"], math.degrees(env.max_tilt))
        self.mc = MissionController(self.name, env.env.wps, env.start, m, **p)

    def act(self, env):
        ps = env.raw["priv_state"]
        q = np.asarray(env.raw["attitude"], float)
        q_d, T = self.mc.update(ps[:3], ps[3:6], q)
        return env.command_to_action(q_d, T, q)
