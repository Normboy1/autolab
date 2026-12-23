"""Gymnasium environments for autonomous driving in a generated city. Bring your own learner:
nothing here trains.

    from aerosim.driving import LidarVisionDrivingEnv, VisionDrivingEnv
    env = LidarVisionDrivingEnv()     # front camera + 32-beam roof lidar
    env = VisionDrivingEnv()          # three front cameras, no lidar
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step([steer, accel])

Both drive the same car in the same cities with the same traffic; only the sensors differ, so
a lidar + camera policy and a camera-only policy can be compared on equal terms.

Each reset builds a new city (layout, buildings, signal timing), a new route, traffic and
pedestrians, and with randomize on a new weather, grip and sensor noise. Tasks:

    route        drive a random route of about 250 to 700 m through signalised intersections
    pedestrian   the same, and a pedestrian steps off the kerb into the car's path mid-block
    lead_brake   the same, and the car ahead brakes hard without warning

Action: [steer, accel] in [-1, 1]: road-wheel angle as a share of full lock, and acceleration
as a share of full throttle (+) or full braking (-), at control_hz (20 Hz).

Observation (Dict):
    camera_<name>   (H, W, 3) uint8: front (both), front_left / front_right (vision-only default)
    lidar_range     (beams, columns) float32 metres, 0 = no return       (lidar envs)
    lidar_intensity (beams, columns) float32 0..1                         (lidar envs)
    lidar_points    (beams*columns, 4) float32 x, y, z, intensity in the sensor frame, zero-padded;
    lidar_count     (1,) how many rows of lidar_points are real
    speed           (1,) wheel speed m/s
    imu             (6,) specific force and body rates, FRD
    steering        (1,) road-wheel angle, rad
    gnss            (3,) noisy position NED (about 1 m, drifting), compass (1,) noisy heading
    route           (10, 2) the next 10 route points, 5 m apart, NED: what a navigation unit
                    gives after matching the car to its map
    command         (4,) one-hot: follow lane / turn left / go straight / turn right at the next
                    intersection; command_distance (1,) metres to it
  Ground truth for training only, named priv_* so it is easy to keep out of a deployed policy:
    priv_state (6: n, e, yaw, vx, vy, yaw rate), priv_signal (4: red, yellow, green one-hot and
    distance to the stop line, for the next signal on the route), priv_objects (16 x 7: nearest
    road users, relative x, y in the car frame, heading, speed, length, width, is_pedestrian),
    priv_depth and priv_segmentation for the front camera.

info: true state, every infraction as it happens, and at the end info["driving"]: route
completion, infractions and a driving score (completion x penalty factors, in the manner of
the CARLA leaderboard).
"""
import dataclasses
import json
import math

import numpy as np

import aerosim

from .. import camera_model
from .car import Car, CarSpec, LidarSpec
from .city import DRIVABLE, PAINT, City
from .traffic import Traffic

try:  # Gymnasium is optional
    import gymnasium as gym
    from gymnasium import spaces
    _Base = gym.Env
except Exception:  # noqa: BLE001
    gym = spaces = None
    _Base = object

PENALTY = {"collision_pedestrian": 0.5, "collision_vehicle": 0.6, "collision_static": 0.65, "red_light": 0.7,
           "off_road": 0.8, "route_deviation": 0.7, "blocked": 0.7}
COMMANDS = ["follow", "left", "straight", "right"]
WEATHERS = ["clear", "clear", "breezy", "rain", "fog", "dusk"]


def intensity_lookup(class_of):
    """Lidar return strength by what was hit: retro-reflective paint and signals are bright."""
    paint = {PAINT["road"]: 0.08, PAINT["sidewalk"]: 0.22, PAINT["line_white"]: 0.75, PAINT["line_yellow"]: 0.6,
             PAINT["crosswalk"]: 0.75, PAINT["stop_line"]: 0.75, PAINT["park"]: 0.18}
    cls = {"car": 0.45, "pedestrian": 0.3, "signal": 0.5, "signal_lamp": 0.9, "ego": 0.4}

    def f(ids):
        out = np.full(ids.shape, 0.28, np.float32)          # buildings, trees, poles
        out[ids == -1] = 0.2                                  # bare ground
        for k, v in paint.items():
            out[ids == -10 - k] = v
        if class_of:
            keys = np.array(list(class_of.keys()))
            vals = np.array([cls.get(class_of[k], 0.3) for k in keys], np.float32)
            m = np.isin(ids, keys)
            if m.any():
                order = np.argsort(keys)
                out[m] = vals[order][np.searchsorted(keys[order], ids[m])]
        return out
    return f


class CityDrivingEnv(_Base):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, cameras=("front",), lidar=True, task="route", image_size=(320, 240), lidar_spec=None,
                 n_cars=14, n_pedestrians=18, control_hz=20.0, camera_hz=10.0, max_episode_s=150.0, randomize=True,
                 new_city_every_reset=True, privileged=(), camera_effects=None, city_kwargs=None, route_length=(250.0, 700.0),
                 seed=None):
        self.cam_names = tuple(cameras)
        self.use_lidar = bool(lidar)
        self.task = task
        self.image_size = tuple(image_size)
        self.lidar_spec = lidar_spec or LidarSpec()
        self.n_cars, self.n_peds = n_cars, n_pedestrians
        self.dt = 1.0 / control_hz
        self.cam_every = max(1, int(round(control_hz / camera_hz)))
        self.max_episode_s = max_episode_s
        self.randomize = randomize
        self.new_city = new_city_every_reset
        self.privileged = set(privileged)
        self.city_kwargs = dict(city_kwargs or {})
        self.route_length = route_length
        self.rng = np.random.default_rng(seed)
        self.car_spec = CarSpec()
        self.city = None
        self.sim = None
        cp = camera_model.params_from(camera_effects)
        self.cam_models = {}
        if cp is not None:
            w, h = self.image_size
            for name in self.cam_names:
                hfov = self.car_spec.sensors[name][3]
                f = w / 2 / math.tan(math.radians(hfov) / 2)
                K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
                yaw = math.radians(self.car_spec.sensors[name][1])
                # camera (x right, y down, z forward) to body FRD for a camera turned by yaw
                R = np.array([[-math.sin(yaw), 0, math.cos(yaw)], [math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0]])
                self.cam_models[name] = camera_model.CameraModel(K, (w, h), R, dataclasses.replace(cp))
        if spaces is not None:
            w, h = self.image_size
            L = self.lidar_spec
            obs = {f"camera_{n}": spaces.Box(0, 255, (h, w, 3), np.uint8) for n in self.cam_names}
            if self.use_lidar:
                obs["lidar_range"] = spaces.Box(0.0, L.max_range, (L.beams, L.columns), np.float32)
                obs["lidar_intensity"] = spaces.Box(0.0, 1.0, (L.beams, L.columns), np.float32)
                obs["lidar_points"] = spaces.Box(-np.inf, np.inf, (L.beams * L.columns, 4), np.float32)
                obs["lidar_count"] = spaces.Box(0, L.beams * L.columns, (1,), np.float32)
            obs.update({"speed": spaces.Box(-np.inf, np.inf, (1,), np.float32),
                        "imu": spaces.Box(-np.inf, np.inf, (6,), np.float32),
                        "steering": spaces.Box(-1.0, 1.0, (1,), np.float32),
                        "gnss": spaces.Box(-np.inf, np.inf, (3,), np.float32),
                        "compass": spaces.Box(-np.inf, np.inf, (1,), np.float32),
                        "route": spaces.Box(-np.inf, np.inf, (10, 2), np.float32),
                        "command": spaces.Box(0, 1, (4,), np.float32),
                        "command_distance": spaces.Box(0, np.inf, (1,), np.float32)})
            if "state" in self.privileged:
                obs["priv_state"] = spaces.Box(-np.inf, np.inf, (6,), np.float32)
            if "signal" in self.privileged:
                obs["priv_signal"] = spaces.Box(0, np.inf, (4,), np.float32)
            if "objects" in self.privileged:
                obs["priv_objects"] = spaces.Box(-np.inf, np.inf, (16, 7), np.float32)
            if "depth" in self.privileged:
                obs["priv_depth"] = spaces.Box(0.0, np.inf, (h, w), np.float32)
            if "segmentation" in self.privileged:
                obs["priv_segmentation"] = spaces.Box(-200, 100000, (h, w), np.int32)
            self.observation_space = spaces.Dict(obs)
            self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

    # ------------------------------------------------------------------ world
    def _build_world(self, city_seed, weather):
        self.city = City(seed=city_seed, **self.city_kwargs)
        sc = {"name": "city driving", "mode": "general", "physics_rate": 500, "seed": 1,
              "environment": self.city.arena(weather), "weather": {"preset": weather},
              # the core needs a vehicle; park a stand-in far outside the city, the car lives in Python
              "vehicles": [{"config": "vehicles/x500.json", "name": "parked", "position": [5000, 5000, 0]}]}
        if self.sim is None:
            self.sim = aerosim.Simulation()
        self.sim.load_scenario_json(json.dumps(sc))

    def _ego_objects(self):
        self.ego_handles = []
        s = self.car_spec
        col = [0.10, 0.13, 0.20]                   # dark blue paint: the hood shows at the bottom of the front cameras
        self.ego_handles.append(self.sim.add_object("ego_body", [0, 0, -0.68], [s.length, s.width, 0.86], 0.0, col, 0.0, False, "ego", "ego"))
        self.ego_handles.append(self.sim.add_object("ego_cabin", [0, 0, -1.28], [s.length * 0.5, s.width * 0.88, 0.36], 0.0,
                                                    [0.15, 0.17, 0.2], 0.0, False, "ego", "ego"))

    def _pose_ego(self):
        c = self.car
        yaw = c.yaw
        self.sim.set_object_poses(np.array(self.ego_handles, np.int32),
                                  np.array([[c.n, c.e, -0.68], [c.n - math.cos(yaw) * 0.35, c.e - math.sin(yaw) * 0.35, -1.28]]),
                                  np.array([yaw, yaw]))

    # ------------------------------------------------------------------ route bookkeeping
    def _route_info(self):
        """Stop lines and turns along the route, as arc lengths on the route polyline."""
        city, seq = self.city, self.route_seq
        s = 0.0
        self.stops, self.turns = [], []
        for el in seq:
            P = city.element_path(el)
            if el[0] == "lane":
                L = city.lanes[el[1]]
                if city.nodes[L.end_node].signal:
                    self.stops.append((s + P.length, L.end_node, L.heading))
            else:
                c = city.connectors[el[1]]
                self.turns.append((s, c.turn))
            s += P.length
        self.limits = []

    def _progress(self):
        s, lat, d = self.route.project([self.car.n, self.car.e])
        return s, lat

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        if gym is not None:
            super().reset(seed=seed)
            if seed is not None:
                self.rng = self.np_random
        elif seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        rng = self.rng
        weather = options.get("weather", str(rng.choice(WEATHERS)) if self.randomize else "clear")
        city_seed = options.get("city_seed", int(rng.integers(0, 2**31 - 1)) if (self.new_city or self.city is None) else self.city.seed)
        self._build_world(city_seed, weather)
        self.t = 0.0
        self.car = Car(self.sim, self.car_spec, rng=rng)
        for m in self.cam_models.values():
            m.rng = rng
            m.reset()
        self._ego_objects()
        self.car.ego_ids = {self.sim.dynamic_object_id(h) for h in self.ego_handles}
        if self.randomize:
            self.car.spec = CarSpec(mu=float(rng.uniform(0.85, 1.0)))
        # route and start
        self.route_seq = self.city.random_route(rng, min_length=self.route_length[0], max_length=self.route_length[1])
        self.route = self.city.route_polyline(self.route_seq)
        self._route_info()
        p, yaw = self.route.at(4.0)
        self.car.reset(p[0], p[1], yaw, speed=0.0)
        # reset() clears the tyre wetness along with the previous motion.
        self.car.wet = float(self.randomize and weather == "rain")
        self._pose_ego()
        self.traffic = Traffic(self.sim, self.city, rng, self.n_cars, self.n_peds, ego=self.car)
        self.scenario = {}
        self._setup_task(options)
        self.traffic.refresh_ids()
        for h in self.ego_handles:
            self.traffic.class_of[self.sim.dynamic_object_id(h)] = "ego"
        self.intensity = intensity_lookup(self.traffic.class_of)
        self.traffic.update(0.0, self.t)
        self.gnss_bias = rng.normal(0, 0.8, 2) if self.randomize else np.zeros(2)
        self.infractions = []
        self.stop_index = 0
        self.prev_s = 4.0
        self.max_s = 4.0
        self.stuck_t = 0.0
        self.off_road = False
        self.speeding_s = 0.0
        self.k = 0
        self._sense(cameras=True, lidar=True)
        self.result = None
        info = {"city_seed": city_seed, "weather": weather, "route_length_m": self.route.length, "task": self.task}
        return self._obs(), info

    def _setup_task(self, options):
        rng, city = self.rng, self.city
        if self.task == "pedestrian":
            s_at = float(np.clip(rng.uniform(55, 110), 30, self.route.length - 30))
            # find a mid-block spot on a lane, not in an intersection
            for _ in range(40):
                p, yaw = self.route.at(s_at)
                if city.paint_kind_at(p[0], p[1]) in DRIVABLE and not city._near_intersection(p[0], p[1], 8.0):
                    break
                s_at += 7.0
            right = np.array([-math.sin(yaw), math.cos(yaw)])
            x = 1.0
            while x < 15 and city.paint_kind_at(*(p + right * x)) != PAINT["sidewalk"]:
                x += 0.25
            kerb = p + right * (x + 1.2)                             # on the sidewalk, right side
            ped = self.traffic.add_pedestrian_at(kerb)
            ped.yaw = math.atan2(-right[1], -right[0])
            self.scenario = {"ped": ped, "trigger_s": s_at - float(rng.uniform(18, 28)), "speed": float(rng.uniform(1.2, 1.9)),
                             "at_s": s_at, "walk_m": x + 1.2 + 4.0}
        elif self.task == "lead_brake":
            # a car about 25 m ahead on the ego's lane that brakes hard at a random moment
            L = self.route_seq[0][1]
            lead = self.traffic.spawn_car(lane=L, s=min(30.0, self.city.lanes[L].path.length - 5), v=6.0)
            if lead is not None:
                lead.route = list(self.route_seq) + []
                lead.k, lead.s = 0, min(30.0, self.city.lanes[L].path.length - 5)
                self.traffic._extend(lead)
                self.scenario = {"lead": lead, "brake_at": float(rng.uniform(6, 14)), "v0": lead.v0}

    def _run_task(self):
        sc = self.scenario
        if self.task == "pedestrian" and "ped" in sc:
            ped = sc["ped"]
            if self.max_s >= sc["trigger_s"] and ped.v == 0.0 and not sc.get("done"):
                ped.v = sc["speed"]
                sc["started_t"] = self.t
            if ped.v > 0 and sc.get("started_t") is not None and self.t - sc["started_t"] > sc["walk_m"] / sc["speed"]:
                ped.v = 0.0
                sc["done"] = True
        if self.task == "lead_brake" and "lead" in sc and self.t >= sc["brake_at"]:
            lead = sc["lead"]
            # Traffic.update integrates the velocity once, including the stop and hold.
            lead.v0 = 0.0 if self.t < sc["brake_at"] + 5.0 else sc["v0"]

    # ------------------------------------------------------------------ sensing
    def _sense(self, cameras, lidar):
        w, h = self.image_size
        if cameras:
            self.images = {}
            for name in self.cam_names:
                img = self.car.camera(name, w, h)
                if name in self.cam_models:
                    v_body = np.array([self.car.vx, self.car.vy, 0.0])
                    img = dict(img)
                    img["rgb"] = self.cam_models[name].apply(img["rgb"], img["depth"], (0.0, 0.0, self.car.r), v_body)
                self.images[name] = img
        if lidar and self.use_lidar:
            self.scan = self.car.lidar(self.lidar_spec, self.intensity)

    def _obs(self):
        c = self.car
        o = {f"camera_{n}": np.array(self.images[n]["rgb"], np.uint8) for n in self.cam_names}     # copies: callers keep them
        if self.use_lidar:
            L = self.lidar_spec
            pts = np.zeros((L.beams * L.columns, 4), np.float32)
            n = len(self.scan["points"])
            pts[:n] = self.scan["points"]
            o.update(lidar_range=self.scan["range_image"].copy(), lidar_intensity=self.scan["intensity_image"].copy(), lidar_points=pts,
                     lidar_count=np.array([n], np.float32))
        s, _ = self._progress()
        route_pts = np.array([self.route.at(s + 5.0 * (k + 1))[0] for k in range(10)], np.float32)
        cmd, dist = "follow", 0.0
        for s_turn, turn in self.turns:
            if s_turn > s - 2.0:
                cmd, dist = turn, max(0.0, s_turn - s)
                break
        oh = np.zeros(4, np.float32)
        oh[COMMANDS.index(cmd)] = 1.0
        o.update(speed=np.array([c.wheel_speed()], np.float32), imu=c.imu(),
                 steering=np.array([c.steering_angle()], np.float32),
                 gnss=c.gnss(bias=self.gnss_bias) if self.randomize else c.gnss(sigma=0.3),
                 compass=np.array([c.compass()], np.float32), route=route_pts, command=oh,
                 command_distance=np.array([dist if cmd != "follow" else 1e3], np.float32))
        if "state" in self.privileged:
            o["priv_state"] = np.array([c.n, c.e, c.yaw, c.vx, c.vy, c.r], np.float32)
        if "signal" in self.privileged:
            sig = np.zeros(4, np.float32)
            nxt = self._next_stop(s)
            if nxt is not None:
                s_stop, node, heading = nxt
                st = self.city.signal_state(node, heading, self.t)
                sig[["red", "yellow", "green"].index(st)] = 1.0
                sig[3] = s_stop - s
            else:
                sig[3] = 1e3
            o["priv_signal"] = sig
        if "objects" in self.privileged:
            o["priv_objects"] = self._objects_table()
        if "depth" in self.privileged and "front" in self.images:
            o["priv_depth"] = np.array(self.images["front"]["depth"], np.float32)
        if "segmentation" in self.privileged and "front" in self.images:
            o["priv_segmentation"] = np.array(self.images["front"]["segmentation"], np.int32)
        return o

    def _next_stop(self, s):
        for st in self.stops:
            if st[0] > s - 1.0:
                return st
        return None

    def _objects_table(self, k=16):
        c = self.car
        rows = []
        cy, sy = math.cos(c.yaw), math.sin(c.yaw)
        for a in self.traffic.cars + self.traffic.peds:
            dn, de = a.n - c.n, a.e - c.e
            d = math.hypot(dn, de)
            rows.append((d, [cy * dn + sy * de, -sy * dn + cy * de, math.atan2(math.sin(a.yaw - c.yaw), math.cos(a.yaw - c.yaw)),
                             a.v, a.length, a.width, 1.0 if a.kind == "pedestrian" else 0.0]))
        rows.sort(key=lambda r: r[0])
        out = np.zeros((k, 7), np.float32)
        for i, (_, r) in enumerate(rows[:k]):
            out[i] = r
        return out

    # ------------------------------------------------------------------ step
    def _infraction(self, kind, detail=""):
        ev = {"t": round(self.t, 2), "kind": kind, "detail": detail, "position": [round(self.car.n, 2), round(self.car.e, 2)]}
        self.infractions.append(ev)
        self.new_infractions.append(ev)

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        steer = a[0] * self.car_spec.max_steer
        accel = a[1] * (self.car_spec.max_accel if a[1] >= 0 else self.car_spec.max_brake)
        self.new_infractions = []
        self._run_task()
        self.car.step(steer, accel, self.dt)
        self.t += self.dt
        self.traffic.update(self.dt, self.t)
        self._pose_ego()
        self.k += 1
        self._sense(cameras=self.k % self.cam_every == 0, lidar=self.k % self.cam_every == 0)
        c = self.car
        s, lat = self._progress()
        # progress only counts forwards, and only near the route
        ds = 0.0
        if abs(lat) < 4.0 and s > self.max_s:
            ds = min(s - self.max_s, 3.0)
            self.max_s = s
        terminated, reason = False, ""
        if c.collided is not None:
            what = self.traffic.class_of.get(c.collided, "static")
            kind = {"car": "collision_vehicle", "pedestrian": "collision_pedestrian"}.get(what, "collision_static")
            self._infraction(kind, f"hit a {what if what != 'static' else 'building, tree or pole'} at {c.impact_speed:.1f} m/s")
            terminated, reason = True, kind
        # red light: the front bumper crossed a stop line on red
        while self.stop_index < len(self.stops) and s + self.car_spec.length / 2 > self.stops[self.stop_index][0]:
            s_stop, node, heading = self.stops[self.stop_index]
            if abs(lat) < 4.0 and self.city.signal_state(node, heading, self.t) == "red":
                self._infraction("red_light", f"entered intersection {node} on red")
            self.stop_index += 1
        off = not c.on_road()
        if off and not self.off_road:
            self._infraction("off_road", "wheels on the sidewalk or grass")
        self.off_road = off
        if abs(lat) > 6.0 and not terminated:
            self._infraction("route_deviation", f"{abs(lat):.1f} m off the route")
            terminated, reason = True, "route_deviation"
        limit = 13.4
        if c.speed > limit * 1.1:
            self.speeding_s += self.dt
        # blocked: standing still for 40 s when nothing ahead asks for it
        self.stuck_t = self.stuck_t + self.dt if c.speed < 0.1 else 0.0
        if self.stuck_t > 40.0 and not terminated:
            self._infraction("blocked", "did not move for 40 s")
            terminated, reason = True, "blocked"
        done_route = self.max_s >= self.route.length - 6.0
        if done_route and not terminated:
            terminated, reason = True, "route_complete"
        truncated = self.t >= self.max_episode_s and not terminated
        # reward: metres of route progress, a little for staying centred, penalties for infractions
        r = 0.1 * ds - 0.01 * min(abs(lat), 4.0)
        for ev in self.new_infractions:
            r -= {"collision_pedestrian": 25, "collision_vehicle": 20, "collision_static": 15, "red_light": 10,
                  "off_road": 3, "route_deviation": 10, "blocked": 10}.get(ev["kind"], 5)
        if reason == "route_complete":
            r += 10.0
        info = {"t": self.t, "route_progress_m": self.max_s, "route_length_m": self.route.length, "lateral_m": lat,
                "speed": c.speed, "infractions": list(self.new_infractions), "on_road": not off,
                "true_state": {"n": c.n, "e": c.e, "yaw": c.yaw, "vx": c.vx, "vy": c.vy, "yaw_rate": c.r}}
        if terminated or truncated:
            info["driving"] = self.summary(reason or "time_up")
        return self._obs(), float(r), bool(terminated), bool(truncated), info

    def summary(self, reason):
        completion = min(1.0, self.max_s / max(self.route.length - 6.0, 1.0))
        factor = 1.0
        counts = {}
        for ev in self.infractions:
            counts[ev["kind"]] = counts.get(ev["kind"], 0) + 1
            factor *= PENALTY.get(ev["kind"], 1.0)
        return {"end": reason, "route_completion": round(completion, 4), "penalty_factor": round(factor, 4),
                "driving_score": round(completion * factor, 4), "infraction_counts": counts,
                "infractions": self.infractions, "time_s": round(self.t, 2), "distance_m": round(self.car.odometer, 1),
                "speeding_s": round(self.speeding_s, 2), "city_seed": self.city.seed, "task": self.task}

    # ------------------------------------------------------------------ rendering
    def render(self, width=640, height=360, *, cinematic=True, view=None):
        """Spectator chase, original high chase, or a named car camera at the current pose."""
        from .car import yaw_quat

        c = self.car
        if view is None:
            view = "chase" if cinematic else "high"
        if view in c.spec.sensors:
            return c.camera(view, width, height, cinematic=cinematic)["rgb"]
        if view == "chase":
            back, side, up, angle, tilt, fov = 7.65, -1.96, 2.31, 10.8, -7.1, 70.0
        elif view == "high":
            back, side, up, angle, tilt, fov = 9.0, 0.0, 4.2, 0.0, -14.0, 80.0
        else:
            raise ValueError(f"Unknown camera {view!r}. Choose chase, high or one of {tuple(c.spec.sensors)}")
        north = c.n - back * math.cos(c.yaw) - side * math.sin(c.yaw)
        east = c.e - back * math.sin(c.yaw) + side * math.cos(c.yaw)
        img = self.sim.render_view([north, east, 0.0], yaw_quat(c.yaw + math.radians(angle)), width, height,
                                   fov, tilt, 300.0, [0.0, 0.0, -up], cinematic=cinematic)
        return np.asarray(img["rgb"], np.uint8)

    def close(self):
        pass


class LidarVisionDrivingEnv(CityDrivingEnv):
    """Front camera + 32-beam spinning roof lidar (plus speed, IMU, GNSS, route)."""

    def __init__(self, **kw):
        kw.setdefault("cameras", ("front",))
        super().__init__(lidar=True, **kw)


class VisionDrivingEnv(CityDrivingEnv):
    """Cameras only: front, front-left and front-right (plus speed, IMU, GNSS, route). No lidar."""

    def __init__(self, **kw):
        kw.setdefault("cameras", ("front", "front_left", "front_right"))
        super().__init__(lidar=False, **kw)
