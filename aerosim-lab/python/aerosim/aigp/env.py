"""Training environment with the AI Grand Prix interface: bring your own learner.

`AigpRaceEnv` follows the Gymnasium API (reset/step, observation_space and
action_space when gymnasium is installed), so Stable-Baselines3, CleanRL, RLlib
or your own code can use it directly. It does no training itself.

What the policy sees by default is what the official simulator gives a team:

    image      640x360x3 uint8 from the forward camera (90 deg, tilted up 20 deg), 30 Hz
    imu        specific force (m/s^2) and body rates (rad/s), FRD, newest sample
    attitude   quaternion [w, x, y, z], NED
    gates      the gate table (centers and axes), fixed per episode
    image_age  seconds since the image was taken

and what it sends is collective thrust + body rates (CTBR, normalised to
[-1, 1]), or attitude + thrust, at 100 Hz: the two SET_ATTITUDE_TARGET forms.

Extras for training that the competition does NOT give (all off by default and
named `priv_*` so they are easy to keep out of a deployed policy):
    priv_state    true position, velocity, next-gate offset
    priv_depth    depth image
    priv_mask     gate-pixel mask from the segmentation channel
`image_mode="none"` skips rendering (about 10x faster) for state-based
curricula; `info` always carries the true state for rewards and logging.

Each reset can load a new random AIGP-style course and randomize the drone
(mass, per-motor thrust) and the start pose; see `randomize`.
"""
import json
import math

import numpy as np

import aerosim

from .. import camera_model
from . import courses, spec

try:  # Gymnasium is optional
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except Exception:  # noqa: BLE001
    gym = spaces = None
    _Base = object

VQ_PILLARS = [(-8, -6), (20, 6), (-30, 9), (-30, 17)]
MAX_RATE = math.radians(670.0)      # matches data/vehicles/aigp_archer.json max_rate
MAX_YAW_RATE = math.radians(400.0)


def default_reward(prev, now, info):
    """Progress toward the next gate, a bonus per gate, a penalty for crashing.

    prev/now: dicts with 'dist' (to the next gate) and 'gates' (passed so far)."""
    r = 0.0
    if now["gates"] > prev["gates"]:
        r += 10.0 * (now["gates"] - prev["gates"])
    else:
        r += prev["dist"] - now["dist"]
    if info["crashed"]:
        r -= 10.0
    return r - 0.01


class AigpRaceEnv(_Base):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, track="random", scenario="scenarios/racing_aigp_vq.json", control="ctbr",
                 image_mode="rgb", privileged=(), control_hz=100.0, max_episode_s=60.0, randomize=True,
                 reward_fn=default_reward, course_kwargs=None, camera=None, frame_delay=None, seed=None, vehicle=None):
        """
        track:        "random" (new course every reset, in the VQ hall), a track JSON path, or a dict
        scenario:     hall and vehicle; the Archer-like AIGP drone by default
        vehicle:      fly your own drone instead of the scenario's: a name in data/vehicles, a vehicle
                      file, a spec sheet, a URDF or a dict (see aerosim.vehicles, tools/my_drone.py)
        control:      "ctbr" (4 actions: roll/pitch/yaw rate, thrust) or "attitude" (5: quaternion, thrust)
        image_mode:   "rgb" (rendered, as the competition) or "none"
        privileged:   any of "state", "depth", "mask" to add priv_* observations
        randomize:    True for the default ranges, False for none, or a dict overriding
                      {"mass": 0.1, "motor": 0.06, "start_xy": 0.5, "start_yaw_deg": 10}
        camera:       None for the renderer's clean frames, or True / a dict of CameraParams fields /
                      a CameraParams for a real-camera model (motion blur, rolling shutter, auto
                      exposure, noise, vignetting, lens, mount error, JPEG). With randomize on, each
                      reset draws a new camera (see aerosim.camera_model.DEFAULT_RANGES).
        frame_delay:  None (frames arrive at capture) or True / a dict of FrameDelay fields
                      (latency_s, jitter_s, drop) / a FrameDelay. With randomize on, each reset
                      draws new latency, jitter and drop rate. image_age reports the real age.
        """
        self.scenario = scenario
        self.track_arg = track
        self.control = control
        self.image_mode = image_mode
        self.privileged = set(privileged)
        self.control_dt = 1.0 / control_hz
        self.max_episode_s = min(max_episode_s, spec.MAX_RUN_S)
        rz = {"mass": 0.10, "motor": 0.06, "start_xy": 0.5, "start_yaw_deg": 10.0}
        if randomize is False:
            rz = {k: 0.0 for k in rz}
        elif isinstance(randomize, dict):
            rz.update(randomize)
        self.rand = rz
        self.randomize_sensors = randomize is not False
        self.reward_fn = reward_fn
        self.cam_model = None
        cp = camera_model.params_from(camera)
        if cp is not None:
            self.cam_model = camera_model.CameraModel(spec.K, (spec.WIDTH, spec.HEIGHT), spec.camera_to_body(), cp,
                                                      seed=None if seed is None else seed + 1)
        if frame_delay is None or frame_delay is False:
            self.delay = None
        elif isinstance(frame_delay, camera_model.FrameDelay):
            self.delay = frame_delay
        else:
            self.delay = camera_model.FrameDelay(**(frame_delay if isinstance(frame_delay, dict) else {}),
                                                 seed=None if seed is None else seed + 2)
        self.course_kwargs = dict(avoid=VQ_PILLARS, **(course_kwargs or {}))
        self.rng = np.random.default_rng(seed)
        self.sim = aerosim.Simulation()
        if vehicle is None:
            self.sim.load_scenario(scenario)
        else:
            from aerosim.vehicles.resolve import scenario_with_vehicle
            sc = scenario_with_vehicle(scenario, vehicle)
            self.sim.load_scenario_json(json.dumps(sc))
            v = sc["vehicles"][0]["vehicle"]
            self._mass, self._n_motors = float(v["mass"]), len(v.get("rotors") or [0] * 4)
        if vehicle is None:
            self._mass, self._n_motors = spec.MASS, 4
        self.vehicle = vehicle
        self.steps_per_action = max(1, int(round(self.control_dt / self.sim.dt)))
        self.frame_dt = 1.0 / spec.FRAME_RATE
        self.track = None
        self._img = None
        self._img_t = 0.0
        self._next_frame = 0.0
        self._prev = None
        if spaces is not None:
            n_act = 4 if control == "ctbr" else 5
            self.action_space = spaces.Box(-1.0, 1.0, (n_act,), np.float32)
            obs = {"imu": spaces.Box(-np.inf, np.inf, (6,), np.float32),
                   "attitude": spaces.Box(-1.0, 1.0, (4,), np.float32),
                   "image_age": spaces.Box(0.0, np.inf, (1,), np.float32),
                   "gates": spaces.Box(-np.inf, np.inf, (self.MAX_GATES, 7), np.float32),
                   "next_gate": spaces.Box(0, 1, (self.MAX_GATES,), np.float32)}
            if image_mode == "rgb":
                obs["image"] = spaces.Box(0, 255, (360, 640, 3), np.uint8)
            if "state" in self.privileged:
                obs["priv_state"] = spaces.Box(-np.inf, np.inf, (9,), np.float32)
            if "depth" in self.privileged:
                obs["priv_depth"] = spaces.Box(0.0, np.inf, (360, 640), np.float32)
            if "mask" in self.privileged:
                obs["priv_mask"] = spaces.Box(0, 1, (360, 640), np.uint8)
            self.observation_space = spaces.Dict(obs)

    # ------------------------------------------------------------------ helpers
    MAX_GATES = 32

    def _load_track(self, seed):
        if isinstance(self.track_arg, dict):
            tr = self.track_arg
        elif self.track_arg == "random":
            tr = courses.random_course(int(seed), **self.course_kwargs)
        else:
            with open(self.track_arg) as f:
                tr = json.load(f)
        self.sim.load_track_json(json.dumps(tr))
        self.track = tr
        self.gate_table = np.zeros((self.MAX_GATES, 7), np.float32)   # center xyz, axis xyz, valid
        for k, g in enumerate(spec.load_gates(tr)[: self.MAX_GATES]):
            self.gate_table[k, :3] = g.center
            self.gate_table[k, 3:6] = g.normal
            self.gate_table[k, 6] = 1.0

    def _randomize(self):
        r = self.rand
        if r["mass"]:
            self.sim.set_mass_delta(0, float(self.rng.uniform(-r["mass"], r["mass"]) * self._mass))
        if r["motor"]:
            for m in range(self._n_motors):
                self.sim.set_motor_efficiency(0, m, float(1.0 + self.rng.uniform(-r["motor"], r["motor"])))
        if r["start_xy"] or r["start_yaw_deg"]:
            st = self.track["start"]
            p = np.array(st["position"], dtype=float)
            p[:2] += self.rng.uniform(-r["start_xy"], r["start_xy"], 2)
            yaw = math.radians(st.get("yaw_deg", 0.0) + self.rng.uniform(-r["start_yaw_deg"], r["start_yaw_deg"]))
            self.sim.teleport(0, p.tolist(), yaw=yaw)
            self.sim.step(1)

    def _next_gate_center(self):
        gates = self.sim.gates()
        k = min(self.sim.race_stats(0)["next_gate"], len(gates) - 1)
        return np.array(gates[k]["center"]), k

    def _progress(self, st):
        c, _ = self._next_gate_center()
        return {"dist": float(np.linalg.norm(c - np.array(st["position"]))),
                "gates": int(self.sim.race_stats(0)["gates_passed"])}

    def _render(self, immediate=False):
        if self.image_mode == "none" and not ({"depth", "mask"} & self.privileged):
            return
        cam = dict(self.sim.camera(0))
        t = self.sim.time
        if self.cam_model is not None and self.image_mode == "rgb":
            st = self.sim.state(0)
            v_body = spec.quat_to_R(st["quaternion"]).T @ np.asarray(st["velocity"])
            cam["rgb"] = self.cam_model.apply(cam["rgb"], cam.get("depth"), st["imu_gyro"], v_body)
        if self.delay is None or immediate:
            self._img, self._img_t = cam, t
            return
        self.delay.push(t, cam)

    def _deliver(self):
        if self.delay is None:
            return
        for tc, cam in self.delay.pop(self.sim.time):
            self._img, self._img_t = cam, tc

    def _obs(self, st):
        q = np.asarray(st["quaternion"], np.float32)
        imu = np.concatenate([st["imu_accel"], st["imu_gyro"]]).astype(np.float32)
        nxt = np.zeros(self.MAX_GATES, np.float32)
        _, k = self._next_gate_center()
        nxt[min(self._track_index(k), self.MAX_GATES - 1)] = 1.0
        o = {"imu": imu, "attitude": q, "image_age": np.array([self.sim.time - self._img_t], np.float32),
             "gates": self.gate_table.copy(), "next_gate": nxt}
        if self.image_mode == "rgb":
            o["image"] = np.array(self._img["rgb"], np.uint8)
        if "state" in self.privileged:
            c, _ = self._next_gate_center()
            p = np.asarray(st["position"])
            o["priv_state"] = np.concatenate([p, st["velocity"], c - p]).astype(np.float32)
        if "depth" in self.privileged:
            o["priv_depth"] = np.array(self._img["depth"], np.float32)
        if "mask" in self.privileged:
            o["priv_mask"] = self._gate_mask(np.asarray(self._img["segmentation"]))
        return o

    def _track_index(self, sim_gate_index):
        """Map the sim's gate index (which may include start/finish markers) to the track table row."""
        name = self.sim.gates()[sim_gate_index]["name"]
        for k, g in enumerate(self.track["gates"]):
            if g["name"] == name:
                return k
        return 0

    def _gate_mask(self, seg):
        # segmentation holds scene-object ids; gate pixels are those of the track's gate bars
        ids = [o["id"] for o in self.sim.scene_objects() if o["group"].startswith("track") and o["kind"] == "gate_bar"]
        return np.isin(seg, np.array(ids)).astype(np.uint8)

    def _apply(self, a):
        a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
        if self.control == "ctbr":
            rates = [a[0] * MAX_RATE, a[1] * MAX_RATE, a[2] * MAX_YAW_RATE]
            self.sim.set_setpoint(0, body_rates=rates, thrust=float((a[3] + 1.0) / 2.0))
        else:
            q = a[:4] / (np.linalg.norm(a[:4]) + 1e-9)
            if q[0] < 0:
                q = -q
            self.sim.set_setpoint(0, attitude=q.tolist(), thrust=float((a[4] + 1.0) / 2.0))

    # ------------------------------------------------------------------ Gymnasium API
    def reset(self, seed=None, options=None):
        if gym is not None:
            super().reset(seed=seed)
            if seed is not None:
                self.rng = self.np_random
        elif seed is not None:
            self.rng = np.random.default_rng(seed)
        course_seed = (options or {}).get("course_seed", int(self.rng.integers(0, 2**31 - 1)))
        self._load_track(course_seed)
        self.sim.reset()
        if self.cam_model is not None:
            if self.randomize_sensors:
                self.cam_model.randomize(self.rng)
            self.cam_model.reset()
        if self.delay is not None:
            if self.randomize_sensors:
                self.delay.randomize(self.rng)
            self.delay.reset()
        self.sim.set_mode(0, "ctbr" if self.control == "ctbr" else "attitude_thrust")
        self._randomize()
        self.sim.set_setpoint(0, body_rates=[0, 0, 0], attitude=[1, 0, 0, 0], thrust=0.0)
        self._render(immediate=True)
        st = self.sim.state(0)
        self._next_frame = self.sim.time + self.frame_dt
        self._prev = self._progress(st)
        self.t0 = self.sim.time
        info = {"course_seed": course_seed, "track": self.track["name"] if "name" in self.track else "",
                "true_state": st}
        return self._obs(st), info

    def step(self, action):
        self._apply(action)
        for _ in range(self.steps_per_action):
            self.sim.step(1)
            if self.sim.time >= self._next_frame:
                self._next_frame += self.frame_dt
                self._render()
            self._deliver()
        st = self.sim.state(0)
        rs = self.sim.race_stats(0)
        now = self._progress(st)
        info = {"crashed": bool(st["crashed"]), "race": rs, "true_state": st}
        if self.cam_model is not None:
            info["camera"] = dict(self.cam_model.last)
        reward = float(self.reward_fn(self._prev, now, info))
        self._prev = now
        terminated = bool(rs["finished"] or rs["dnf"] or st["crashed"])
        truncated = (self.sim.time - self.t0) >= self.max_episode_s
        return self._obs(st), reward, terminated, bool(truncated and not terminated), info

    def render(self, *, cinematic=True):
        """Render a fresh spectator frame, or return the cached sensor image with cinematic=False."""
        if cinematic:
            return self.sim.camera(0, cinematic=True)["rgb"]
        return None if self._img is None else np.asarray(self._img["rgb"], np.uint8)

    def close(self):
        pass


class OpenWorldNavEnv(_Base):
    """Fly a drone between waypoints over the lab's 6 x 6 km open world, GPS or GPS-denied.

    Same control interface as AigpRaceEnv (CTBR or attitude + thrust, 100 Hz). The world
    (terrain, town, roads, forests, lakes, wind turbines, power lines) comes from
    data/arenas/open_world.json; weather and wind come from the preset.

    vehicle: any drone aerosim.vehicles.load_vehicle takes (default the X500); see tools/my_drone.py.

    Observations: image (forward camera), imu, attitude, baro_alt, agl (downward
    rangefinder), goal (next waypoint, NED metres) and, unless gps=False, gps_pos
    (noisy NED position from the GPS model). With gps=False the policy has to work
    out where it is from the camera and IMU, which is the GPS-denied case.
    priv_state (true position and velocity) is available as for the race env.
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, vehicle="vehicles/x500.json", control="ctbr", image_mode="rgb", gps=True, privileged=(),
                 n_waypoints=4, leg_m=(60.0, 200.0), agl_m=(15.0, 60.0), radius_m=8.0, weather="breezy",
                 area_m=2200.0, control_hz=100.0, max_episode_s=180.0, camera=None, seed=None):
        self.control = control
        self.image_mode = image_mode
        self.gps = gps
        self.privileged = set(privileged)
        self.n_wp, self.leg, self.agl, self.radius, self.area = n_waypoints, leg_m, agl_m, radius_m, area_m
        self.max_episode_s = max_episode_s
        self.rng = np.random.default_rng(seed)
        from aerosim.vehicles import load_vehicle
        self.vehicle = load_vehicle(vehicle)      # a name, vehicle file, spec sheet, URDF or dict
        veh = {"vehicle": self.vehicle, "name": "agent", "position": [0, 0, 0], "mode": control if control == "ctbr"
               else "attitude_thrust", "camera": camera or {"width": 320, "height": 240, "hfov_deg": 90,
                                                            "uptilt_deg": 0, "max_depth": 1500}}
        sc = {"name": "open world training", "mode": "general", "physics_rate": 500, "seed": 1,
              "geo": {"lat": 40.0, "lon": -83.0, "alt": 250.0}, "environment": "arenas/open_world.json",
              "weather": {"preset": weather}, "vehicles": [veh]}
        self.sim = aerosim.Simulation()
        self.sim.load_scenario_json(json.dumps(sc))
        self.steps_per_action = max(1, int(round(1.0 / control_hz / self.sim.dt)))
        self.frame_dt = 1.0 / spec.FRAME_RATE
        cam = veh["camera"]
        self.img_shape = (cam["height"], cam["width"], 3)
        self._img = None
        self._img_t = 0.0
        if spaces is not None:
            n_act = 4 if control == "ctbr" else 5
            self.action_space = spaces.Box(-1.0, 1.0, (n_act,), np.float32)
            obs = {"imu": spaces.Box(-np.inf, np.inf, (6,), np.float32),
                   "attitude": spaces.Box(-1.0, 1.0, (4,), np.float32),
                   "baro_alt": spaces.Box(-np.inf, np.inf, (1,), np.float32),
                   "agl": spaces.Box(-np.inf, np.inf, (1,), np.float32),
                   "goal": spaces.Box(-np.inf, np.inf, (3,), np.float32),
                   "image_age": spaces.Box(0.0, np.inf, (1,), np.float32)}
            if gps:
                obs["gps_pos"] = spaces.Box(-np.inf, np.inf, (3,), np.float32)
            if image_mode == "rgb":
                obs["image"] = spaces.Box(0, 255, self.img_shape, np.uint8)
            if "state" in self.privileged:
                obs["priv_state"] = spaces.Box(-np.inf, np.inf, (6,), np.float32)
            self.observation_space = spaces.Dict(obs)

    def _clear_spot(self, max_tries=200):
        for _ in range(max_tries):
            n, e = self.rng.uniform(-self.area, self.area, 2)
            if self.sim.terrain_surface(n, e) in ("grass", "field", "road", "paved", "sand", "rock"):
                return float(n), float(e)
        return 0.0, 0.0

    def _plan(self, n, e):
        wps, h = [], 0.0
        for _ in range(self.n_wp):
            for _ in range(100):
                a = self.rng.uniform(-math.pi, math.pi)
                d = self.rng.uniform(*self.leg)
                n2, e2 = n + d * math.cos(a), e + d * math.sin(a)
                if abs(n2) < 2900 and abs(e2) < 2900 and self.sim.terrain_surface(n2, e2) != "water":
                    break
            h = self.sim.terrain_height(n2, e2) + self.rng.uniform(*self.agl)
            wps.append(np.array([n2, e2, -h]))
            n, e = n2, e2
        return wps

    def _obs(self, st):
        p = np.asarray(st["position"])
        o = {"imu": np.concatenate([st["imu_accel"], st["imu_gyro"]]).astype(np.float32),
             "attitude": np.asarray(st["quaternion"], np.float32),
             "baro_alt": np.array([st["baro_alt"]], np.float32),
             "agl": np.array([st["agl"]], np.float32),
             "goal": self.wps[min(self.k, len(self.wps) - 1)].astype(np.float32),
             "image_age": np.array([self.sim.time - self._img_t], np.float32)}
        if self.gps:
            o["gps_pos"] = self._gps_ned(st).astype(np.float32)
        if self.image_mode == "rgb":
            o["image"] = np.array(self._img["rgb"], np.uint8)
        if "state" in self.privileged:
            o["priv_state"] = np.concatenate([p, st["velocity"]]).astype(np.float32)
        return o

    def _gps_ned(self, st):
        lat, lon, alt = st["gps"]
        if lat == 0.0 and lon == 0.0:
            return np.asarray(st["position"], float)
        r = 6378137.0
        n = math.radians(lat - 40.0) * r
        e = math.radians(lon + 83.0) * r * math.cos(math.radians(40.0))
        return np.array([n, e, -(alt - 250.0)])

    def _render(self):
        if self.image_mode == "rgb":
            self._img = self.sim.camera(0)
            self._img_t = self.sim.time

    def reset(self, seed=None, options=None):
        if gym is not None:
            super().reset(seed=seed)
            if seed is not None:
                self.rng = self.np_random
        elif seed is not None:
            self.rng = np.random.default_rng(seed)
        self.sim.reset()
        n, e = self._clear_spot()
        self.sim.teleport(0, [n, e, -(self.sim.terrain_height(n, e) + 0.3)], yaw=float(self.rng.uniform(-math.pi, math.pi)))
        self.sim.set_mode(0, "ctbr" if self.control == "ctbr" else "attitude_thrust")
        self.sim.set_setpoint(0, body_rates=[0, 0, 0], attitude=[1, 0, 0, 0], thrust=0.0)
        self.sim.step(1)
        self.wps = self._plan(n, e)
        self.k = 0
        self.t0 = self.sim.time
        self._next_frame = self.sim.time + self.frame_dt
        self._render()
        st = self.sim.state(0)
        self._dist = float(np.linalg.norm(self.wps[0] - np.asarray(st["position"])))
        return self._obs(st), {"waypoints": [w.tolist() for w in self.wps], "true_state": st}

    def step(self, action):
        AigpRaceEnv._apply(self, action)
        for _ in range(self.steps_per_action):
            self.sim.step(1)
            if self.sim.time >= self._next_frame:
                self._next_frame += self.frame_dt
                self._render()
        st = self.sim.state(0)
        p = np.asarray(st["position"])
        d = float(np.linalg.norm(self.wps[self.k] - p))
        reward = self._dist - d - 0.01
        if d < self.radius:
            reward += 10.0
            self.k += 1
            if self.k < len(self.wps):
                d = float(np.linalg.norm(self.wps[self.k] - p))
        self._dist = d
        crashed = bool(st["crashed"])
        if crashed:
            reward -= 10.0
        done = self.k >= len(self.wps)
        terminated = crashed or done
        truncated = (self.sim.time - self.t0) >= self.max_episode_s and not terminated
        self.k = min(self.k, len(self.wps) - 1) if not done else self.k
        info = {"crashed": crashed, "reached": self.k if not done else len(self.wps), "true_state": st}
        obs = self._obs(st) if not done else self._obs_done(st)
        return obs, float(reward), bool(terminated), bool(truncated), info

    def _obs_done(self, st):
        k = self.k
        self.k = len(self.wps) - 1
        o = self._obs(st)
        self.k = k
        return o

    def render(self, *, cinematic=True):
        """Render a fresh spectator frame, or return the cached sensor image with cinematic=False."""
        if cinematic:
            return self.sim.camera(0, cinematic=True)["rgb"]
        return None if self._img is None else np.asarray(self._img["rgb"], np.uint8)

    def close(self):
        pass
