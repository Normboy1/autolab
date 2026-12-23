"""Gymnasium environments for agricultural robots on the lab's farm (data/arenas/farm.json).

FarmRobotEnv   skid-steer ground robot: under-canopy row driving in corn, lane changes
               at the headland, orchard alleys, or your own waypoints
FarmDroneEnv   multirotor over the farm: field scouting at low height, or a 20 L spray
               drone flying the rows while its tank drains

Neither trains anything: plug in your own learner. Observation keys that start
with priv_ are ground truth for training only (a real robot does not get them).
"""
import json
import math
import os

import numpy as np

import aerosim

from .robot import PRESETS, GroundRobot

try:  # Gymnasium is optional
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except Exception:  # noqa: BLE001
    gym = spaces = None
    _Base = object

FARM_ARENA = "arenas/farm.json"


def load_layout():
    bases = [os.environ.get("AEROSIM_DATA", ""), "data", os.path.join(os.path.dirname(__file__), "..", "..", "..", "data")]
    try:
        bases.insert(1, aerosim.data_dir())
    except Exception:  # noqa: BLE001
        pass
    for base in bases:
        p = os.path.join(base, "farm", "farm_layout.json")
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f)
    raise FileNotFoundError("data/farm/farm_layout.json (run tools/farm_world.py)")


def _in_block(n, e, blk):
    (cn, ce), (ln, le) = blk["center"], blk["size"]
    return abs(n - cn) <= ln / 2 and abs(e - ce) <= le / 2


class FarmGround:
    """Field-scale ground detail the terrain grid (1 m) is too coarse for."""

    def __init__(self, layout, seed=0):
        self.layout = layout
        self.seed = seed
        r = np.random.default_rng(seed)
        self.wet_waves = [(r.uniform(0.02, 0.08), r.uniform(0.02, 0.08), r.uniform(0, 2 * math.pi)) for _ in range(3)]

    def relief(self, n, e):
        """Ridges under the crop rows, furrows between them, and soil clods (m)."""
        for name in ("corn", "soy"):
            blk = self.layout[name]
            if _in_block(n, e, blk):
                e0 = blk["rows_east"][0]
                ridge = 0.04 * math.cos(2 * math.pi * (e - e0) / blk["row_spacing"])
                clods = 0.012 * math.sin(n * 7.3 + e * 3.1) * math.sin(n * 2.9 - e * 5.7)
                return ridge + clods
        return 0.006 * math.sin(n * 1.7) * math.sin(e * 2.3)

    def wetness(self, n, e):
        """0..1: wet, slippery patches (shifts with the episode seed)."""
        w = sum(math.sin(a * n + p) * math.sin(b * e + 0.5 * p) for a, b, p in self.wet_waves) / 3.0
        return float(np.clip(1.6 * w - 0.4, 0.0, 1.0))

    def canopy(self, n, e):
        """Share of sky blocked overhead, for GNSS."""
        if _in_block(n, e, self.layout["corn"]):
            return 0.85
        if _in_block(n, e, self.layout["soy"]):
            return 0.1
        orch = self.layout["orchard"]
        if orch["trees"]:
            t = np.asarray(orch["trees"])
            d = np.min(np.hypot(t[:, 0] - n, t[:, 1] - e))
            if d < 1.3:
                return 0.8
            if d < 3.5:
                return 0.45
        return 0.0


def _farm_scenario(vehicle, weather="clear", extra_vehicle=None):
    v = {"config": vehicle, "name": "agent", "position": [-20, -10, 0], "mode": "ctbr"}
    if extra_vehicle:
        v.update(extra_vehicle)
    return {"name": "farm", "mode": "general", "physics_rate": 500, "seed": 1,
            "geo": {"lat": 40.0, "lon": -83.0, "alt": 250.0}, "environment": FARM_ARENA,
            "weather": {"preset": weather}, "vehicles": [v]}


class FarmRobotEnv(_Base):
    """Ground robot on the farm.

    task:   "row" (drive one corn lane end to end under the canopy),
            "rows" (several corn lanes, turning at the headland between them),
            "orchard" (orchard alleys with headland turns), or "waypoints" (pass your own list
            in reset(options={"waypoints": [[n, e], ...], "start": [n, e, yaw]}))
    robot:  "under_canopy" or "utility" (see aerosim.farm.robot.PRESETS)
    action: [forward speed, yaw rate] in [-1, 1], scaled by the robot's limits, at control_hz
    obs:    image (rgb camera), lidar (2D scan), imu (6), wheel_odom (2), gnss (3, NaN when
            lost), gnss_quality (0 none, 1 float, 2 RTK fixed), goal (next waypoint, NED)
            and, if asked for, priv_state (true n, e, yaw, speed) and priv_depth
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(self, task="row", robot=None, image_mode="rgb", image_size=(320, 240), lidar=True,
                 privileged=(), control_hz=20.0, camera_hz=15.0, max_episode_s=None, n_lanes=3, wet=True,
                 weather="clear", seed=None):
        self.task = task
        robot = robot or ("utility" if task == "orchard" else "under_canopy")
        self.robot_spec = PRESETS[robot]
        self.image_mode = image_mode
        self.image_size = image_size
        self.use_lidar = lidar
        self.privileged = set(privileged)
        self.dt = 1.0 / control_hz
        self.cam_dt = 1.0 / camera_hz
        self.n_lanes = n_lanes
        self.use_wet = wet
        self.max_episode_s = max_episode_s or (200.0 if task in ("row", "waypoints") else 600.0)
        self.layout = load_layout()
        self.sim = aerosim.Simulation()
        # the core needs a vehicle; park the stand-in far from the fields, the robot itself lives in Python
        self.sim.load_scenario_json(json.dumps(_farm_scenario("vehicles/x500.json", weather,
                                                              {"position": [250, 250, 0], "mode": "position"})))
        self.rng = np.random.default_rng(seed)
        self.ground = FarmGround(self.layout)
        self.robot = GroundRobot(self.sim, self.robot_spec, micro_relief=self.ground.relief, rng=self.rng)
        self._lidar_n = int(270 / 0.5) + 1
        if spaces is not None:
            w, h = image_size
            obs = {"imu": spaces.Box(-np.inf, np.inf, (6,), np.float32),
                   "wheel_odom": spaces.Box(-np.inf, np.inf, (2,), np.float32),
                   "gnss": spaces.Box(-np.inf, np.inf, (3,), np.float32),
                   "gnss_quality": spaces.Box(0, 2, (1,), np.float32),
                   "goal": spaces.Box(-np.inf, np.inf, (3,), np.float32)}
            if image_mode == "rgb":
                obs["image"] = spaces.Box(0, 255, (h, w, 3), np.uint8)
            if lidar:
                obs["lidar"] = spaces.Box(0.0, 20.0, (self._lidar_n,), np.float32)
            if "state" in self.privileged:
                obs["priv_state"] = spaces.Box(-np.inf, np.inf, (4,), np.float32)
            if "depth" in self.privileged:
                obs["priv_depth"] = spaces.Box(0.0, np.inf, (h, w), np.float32)
            self.observation_space = spaces.Dict(obs)
            self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

    # ---------------------------------------------------------------- tasks
    def _lane_points(self, lane, forward=True, margin=1.5):
        a, b = lane["north_start"] - margin, lane["north_end"] + margin
        if not forward:
            a, b = b, a
        return (a, lane["east"]), (b, lane["east"])

    def _plan(self, options):
        if options and "waypoints" in options:
            wps = [tuple(w[:2]) for w in options["waypoints"]]
            st = options.get("start", [wps[0][0] - 3, wps[0][1], 0.0])
            return (st[0], st[1], st[2]), wps
        if self.task == "orchard":
            lanes = self.layout["orchard"]["alleys"]
        else:
            lanes = self.layout["corn"]["lanes"]
        n = 1 if self.task == "row" else self.n_lanes
        i0 = int(self.rng.integers(0, len(lanes) - n + 1))
        step = 1 if self.task == "row" else int(self.rng.choice([1, 2])) if self.task == "rows" else 1
        idx = [min(len(lanes) - 1, i0 + k * step) for k in range(n)]
        wps = []
        for k, i in enumerate(idx):
            a, b = self._lane_points(lanes[i], forward=(k % 2 == 0))
            if wps:   # headland turn: go out past the row ends before entering the next lane
                prev = wps[-1]
                out = prev[0] + (3.0 if k % 2 == 1 else -3.0)
                wps.append((out, prev[1]))
                wps.append((out, a[1]))
            wps += [a, b]
        first = wps[0]
        start = (first[0] - 2.5, first[1] + self.rng.uniform(-0.05, 0.05), self.rng.uniform(-0.08, 0.08))
        return start, wps

    # ---------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        if gym is not None:
            super().reset(seed=seed)
            if seed is not None:
                self.rng = self.np_random
        elif seed is not None:
            self.rng = np.random.default_rng(seed)
        self.robot.rng = self.rng
        self.ground = FarmGround(self.layout, seed=int(self.rng.integers(0, 2**31 - 1)))
        self.robot.relief = self.ground.relief
        self.robot.wet = self.ground.wetness if self.use_wet else None
        start, self.wps = self._plan(options)
        self.robot.reset(*start)
        self.k = 0
        self.t = 0.0
        self._next_cam = 0.0
        self._img = None
        self._img_t = 0.0
        self._dist = self._goal_dist()
        self._render()
        return self._obs(), {"waypoints": [list(w) for w in self.wps], "start": list(start)}

    def _goal_dist(self):
        g = self.wps[self.k]
        return math.hypot(g[0] - self.robot.n, g[1] - self.robot.e)

    def _render(self):
        if self.image_mode == "rgb" or "depth" in self.privileged:
            w, h = self.image_size
            self._img = self.robot.camera(w, h)
            self._img_t = self.t

    def _obs(self):
        r = self.robot
        f, w = r.imu()
        g, q = r.gnss(self.ground.canopy(r.n, r.e))
        goal = self.wps[min(self.k, len(self.wps) - 1)]
        gz = -r.ground(goal[0], goal[1])
        o = {"imu": np.concatenate([f, w]).astype(np.float32),
             "wheel_odom": r.wheel_odometry().astype(np.float32),
             "gnss": g.astype(np.float32), "gnss_quality": np.array([q], np.float32),
             "goal": np.array([goal[0], goal[1], gz], np.float32)}
        if self.image_mode == "rgb":
            o["image"] = np.array(self._img["rgb"], np.uint8)
        if self.use_lidar:
            o["lidar"] = r.lidar()[0]
        if "state" in self.privileged:
            o["priv_state"] = np.array([r.n, r.e, r.yaw, float(np.linalg.norm(r.v[:2]))], np.float32)
        if "depth" in self.privileged:
            o["priv_depth"] = np.array(self._img["depth"], np.float32)
        return o

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        v_cmd = a[0] * self.robot_spec.max_speed
        w_cmd = a[1] * 1.5
        sub = 4
        for _ in range(sub):
            self.robot.step(v_cmd, w_cmd, self.dt / sub)
        self.t += self.dt
        if self.t >= self._next_cam:
            self._next_cam += self.cam_dt
            self._render()
        d = self._goal_dist()
        reward = self._dist - d - 0.005
        reached = False
        if d < 0.6:
            reward += 5.0
            self.k += 1
            reached = self.k >= len(self.wps)
            if not reached:
                d = self._goal_dist()
        self._dist = d
        if self.robot.crop_contact:
            reward -= 0.2
        crashed = self.robot.collided is not None or self.robot.tipped
        if crashed:
            reward -= 10.0
        terminated = crashed or reached
        truncated = self.t >= self.max_episode_s and not terminated
        k_obs = self.k
        self.k = min(self.k, len(self.wps) - 1)
        obs = self._obs()
        self.k = k_obs if reached else self.k
        info = {"reached": min(k_obs, len(self.wps)), "of": len(self.wps), "crop_damage_m": self.robot.crop_damage,
                "crop_contact": self.robot.crop_contact, "collided": self.robot.collided, "tipped": self.robot.tipped,
                "surface": self.robot.surface(), "true_pose": [self.robot.n, self.robot.e, self.robot.z,
                                                              self.robot.roll, self.robot.pitch, self.robot.yaw]}
        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self, *, cinematic=True):
        """Render a fresh spectator frame, or return the cached sensor image with cinematic=False."""
        if cinematic:
            return self.robot.camera(*self.image_size, cinematic=True)["rgb"]
        return None if self._img is None else np.asarray(self._img["rgb"], np.uint8)

    def close(self):
        pass


class FarmDroneEnv(_Base):
    """Multirotor over the farm.

    task "scout": fly a lawnmower pattern over a field at low height (crop scouting, imaging)
    task "spray": the 20 L spray drone flies along crop rows a set height above the crop;
                  action[4] > 0 opens the nozzles, the tank drains (mass falls with it) and
                  coverage is scored only while spraying over the crop at the right height
    action: CTBR (roll, pitch, yaw rate, thrust) in [-1, 1] at 100 Hz, plus the spray switch
    obs:    image (downward-tilted camera), imu, attitude, gps_pos, agl, goal, tank (L)
    """
    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(self, task="scout", image_mode="rgb", privileged=(), control_hz=100.0, camera_hz=15.0,
                 max_episode_s=240.0, spray_height=2.5, tank_l=20.0, flow_l_min=6.0, weather="clear", seed=None):
        self.task = task
        self.image_mode = image_mode
        self.privileged = set(privileged)
        vehicle = "vehicles/ag_sprayer.json" if task == "spray" else "vehicles/x500.json"
        self.max_rate = math.radians(120.0 if task == "spray" else 400.0)
        self.sim = aerosim.Simulation()
        self.sim.load_scenario_json(json.dumps(_farm_scenario(vehicle, weather)))
        self.steps = max(1, int(round(1.0 / control_hz / self.sim.dt)))
        self.cam_dt = 1.0 / camera_hz
        self.max_episode_s = max_episode_s
        self.spray_height = spray_height
        self.tank_l, self.flow = tank_l, flow_l_min / 60.0
        self.layout = load_layout()
        self.rng = np.random.default_rng(seed)
        if spaces is not None:
            n_act = 5 if task == "spray" else 4
            self.action_space = spaces.Box(-1.0, 1.0, (n_act,), np.float32)
            obs = {"imu": spaces.Box(-np.inf, np.inf, (6,), np.float32),
                   "attitude": spaces.Box(-1.0, 1.0, (4,), np.float32),
                   "gps_pos": spaces.Box(-np.inf, np.inf, (3,), np.float32),
                   "agl": spaces.Box(-np.inf, np.inf, (1,), np.float32),
                   "goal": spaces.Box(-np.inf, np.inf, (3,), np.float32),
                   "tank": spaces.Box(0.0, np.inf, (1,), np.float32)}
            if image_mode == "rgb":
                obs["image"] = spaces.Box(0, 255, (240, 320, 3), np.uint8)
            if "state" in self.privileged:
                obs["priv_state"] = spaces.Box(-np.inf, np.inf, (6,), np.float32)
            self.observation_space = spaces.Dict(obs)

    def _plan(self):
        blk = self.layout["corn"] if self.rng.random() < 0.5 else self.layout["soy"]
        h = blk["ground"] + blk["crop_height"]
        if self.task == "spray":
            lanes = blk["rows_east"]
            swath = 6.0                                       # m sprayed per pass (estimate)
            k = int(swath / blk["row_spacing"])
            i0 = int(self.rng.integers(0, max(1, len(lanes) - 3 * k)))
            es = [lanes[min(len(lanes) - 1, i0 + j * k)] for j in range(3)]
            z = -(h + self.spray_height)
        else:
            (cn, ce), (ln, le) = blk["center"], blk["size"]
            es = list(np.linspace(ce - le / 2 + 4, ce + le / 2 - 4, 4))
            z = -(h + 6.0)
        (cn, _), (ln, _) = blk["center"], blk["size"]
        wps = []
        for j, e in enumerate(es):
            a, b = cn - ln / 2, cn + ln / 2
            if j % 2:
                a, b = b, a
            wps += [np.array([a, e, z]), np.array([b, e, z])]
        return blk, wps

    def reset(self, seed=None, options=None):
        if gym is not None:
            super().reset(seed=seed)
            if seed is not None:
                self.rng = self.np_random
        elif seed is not None:
            self.rng = np.random.default_rng(seed)
        self.sim.reset()
        self.blk, self.wps = self._plan()
        start = self.wps[0] - np.array([12.0 if self.wps[0][0] < self.wps[1][0] else -12.0, 0, 0])
        g = self.sim.terrain_height(start[0], start[1])
        self.sim.teleport(0, [float(start[0]), float(start[1]), -(g + 0.6)],
                          yaw=0.0 if self.wps[0][0] < self.wps[1][0] else math.pi)
        self.sim.set_mode(0, "ctbr")
        self.sim.set_setpoint(0, body_rates=[0, 0, 0], thrust=0.0)
        self.tank = self.tank_l if self.task == "spray" else 0.0
        self.sim.set_mass_delta(0, self.tank)                 # 1 kg a litre (water-based mix)
        self.sim.step(1)
        self.k = 0
        self.t0 = self.sim.time
        self.sprayed_m = 0.0
        self._next_cam = self.sim.time
        self._img = None
        self._img_t = 0.0
        self._render()
        st = self.sim.state(0)
        self._dist = float(np.linalg.norm(self.wps[0] - st["position"]))
        return self._obs(st), {"waypoints": [w.tolist() for w in self.wps], "field": self.blk is self.layout["corn"]
                               and "corn" or "soy"}

    def _render(self):
        if self.image_mode == "rgb":
            self._img = self.sim.camera(0)
            self._img_t = self.sim.time

    def _obs(self, st):
        lat, lon, alt = st["gps"]
        if lat == 0.0 and lon == 0.0:
            gp = np.asarray(st["position"], float)
        else:
            r = 6378137.0
            gp = np.array([math.radians(lat - 40.0) * r, math.radians(lon + 83.0) * r * math.cos(math.radians(40.0)),
                           -(alt - 250.0)])
        o = {"imu": np.concatenate([st["imu_accel"], st["imu_gyro"]]).astype(np.float32),
             "attitude": np.asarray(st["quaternion"], np.float32), "gps_pos": gp.astype(np.float32),
             "agl": np.array([st["agl"]], np.float32),
             "goal": self.wps[min(self.k, len(self.wps) - 1)].astype(np.float32),
             "tank": np.array([self.tank], np.float32)}
        if self.image_mode == "rgb":
            o["image"] = np.array(self._img["rgb"], np.uint8)
        if "state" in self.privileged:
            o["priv_state"] = np.concatenate([st["position"], st["velocity"]]).astype(np.float32)
        return o

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.sim.set_setpoint(0, body_rates=[a[0] * self.max_rate, a[1] * self.max_rate, a[2] * self.max_rate * 0.6],
                              thrust=float((a[3] + 1.0) / 2.0))
        spraying = self.task == "spray" and a[4] > 0 and self.tank > 0
        dt = self.steps * self.sim.dt
        for _ in range(self.steps):
            self.sim.step(1)
        if self.sim.time >= self._next_cam:
            self._next_cam += self.cam_dt
            self._render()
        st = self.sim.state(0)
        p = np.asarray(st["position"])
        reward = 0.0
        if spraying:
            self.tank = max(0.0, self.tank - self.flow * dt)
            self.sim.set_mass_delta(0, self.tank)
            crop_top = self.blk["ground"] + self.blk["crop_height"]
            over = abs(p[0] - self.blk["center"][0]) < self.blk["size"][0] / 2 and \
                abs(p[1] - self.blk["center"][1]) < self.blk["size"][1] / 2
            h_ok = abs((-p[2] - crop_top) - self.spray_height) < 1.0
            v = float(np.linalg.norm(st["velocity"][:2]))
            if over and h_ok:
                self.sprayed_m += v * dt
                reward += 0.2 * v * dt
            else:
                reward -= 0.05                                 # spray off target is wasted (and drift)
        d = float(np.linalg.norm(self.wps[self.k] - p))
        reward += self._dist - d - 0.002
        if d < 2.0:
            reward += 5.0
            self.k += 1
            if self.k < len(self.wps):
                d = float(np.linalg.norm(self.wps[self.k] - p))
        self._dist = d
        crashed = bool(st["crashed"])
        if crashed:
            reward -= 10.0
        done = self.k >= len(self.wps)
        self.k = min(self.k, len(self.wps) - 1)
        terminated = crashed or done
        truncated = (self.sim.time - self.t0) >= self.max_episode_s and not terminated
        info = {"crashed": crashed, "reached": self.k + (1 if done else 0), "tank_l": self.tank,
                "sprayed_m": self.sprayed_m, "true_state": st}
        return self._obs(st), float(reward), bool(terminated), bool(truncated), info

    def render(self, *, cinematic=True):
        """Render a fresh spectator frame, or return the cached sensor image with cinematic=False."""
        if cinematic:
            return self.sim.camera(0, cinematic=True)["rgb"]
        return None if self._img is None else np.asarray(self._img["rgb"], np.uint8)

    def close(self):
        pass
