"""The live world: many vehicles and scenery models on one clock, steered while running.

Each vehicle is a full :class:`flightsim.simulator.Simulation` (same physics, sensors, faults
and flight-software adapters as batch runs) advanced one physics tick at a time by the world.
All vehicles share one wind field and one physics rate. Commands and faults are injected at
the vehicle's current tick, so the flight software sees them exactly as it sees scripted ones.

The world is transport-agnostic: :mod:`flightsim.world.api` exposes it as operations that the
WebSocket/REST server (and the MAVLink / ROS 2 / gRPC bridges) call.
"""

from __future__ import annotations

import copy
import hashlib
from collections import deque
import math
import os
import threading
import time
import tomllib

from ..environment import EnvironmentParams, Wind
from ..faults import FAULT_TYPES, build_fault
from ..fsw import FSWError, make_fsw
from ..runner import default_fsw_spec
from ..scenario import DEFAULT_SIM, KNOWN_COMMANDS
from ..simulator import Simulation
from .navigation import Route
from .training import TrainingJob
from .urdf import MESH_FORMATS, URDFError, URDFModel, mesh_model_description

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_EXTS = (".urdf", ".xacro") + tuple(MESH_FORMATS)


class WorldError(ValueError):
    """A request the world cannot satisfy (bad name, bad parameters). Reported to the caller."""


# ----------------------------------------------------------------------------- assets

class AssetRegistry:
    """Publishes model files under opaque URLs.

    A mesh is served as ``/assets/<token>/<file>`` where the token stands for the mesh's
    directory, so files the mesh refers to (textures, .mtl, .bin) resolve next to it.
    Only registered directories are ever served.
    """

    def __init__(self):
        self._dirs: dict[str, str] = {}
        self._lock = threading.Lock()

    def register(self, path: str) -> str:
        d, base = os.path.split(os.path.abspath(path))
        token = hashlib.sha1(d.encode()).hexdigest()[:16]
        with self._lock:
            self._dirs[token] = d
        return f"/assets/{token}/{base}"

    def resolve(self, token: str, rel: str) -> str | None:
        d = self._dirs.get(token)
        if d is None:
            return None
        p = os.path.realpath(os.path.join(d, rel))
        if not (p == d or p.startswith(os.path.realpath(d) + os.sep)) or not os.path.isfile(p):
            return None
        return p


# ----------------------------------------------------------------------------- models

def load_model(path: str, assets: AssetRegistry, package_paths=(), scale=(1, 1, 1), color=None):
    """Returns (viewer description, URDFModel or None)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".urdf", ".xacro"):
        m = URDFModel(path, package_paths)
        return m.describe(assets.register), m
    return mesh_model_description(path, assets.register, scale, color), None


class SceneModel:
    """Static scenery: a URDF or a mesh placed in the world."""

    def __init__(self, name, path, desc, pos, yaw_deg):
        self.name, self.path, self.desc = name, path, desc
        self.pos = [float(v) for v in pos]
        self.yaw_deg = float(yaw_deg)

    def info(self):
        return {"name": self.name, "path": self.path, "pos": self.pos, "yaw_deg": self.yaw_deg, "model": self.desc}


# ----------------------------------------------------------------------------- vehicles

class LiveVehicle:
    def __init__(self, world: "World", name: str, spec: dict):
        self.world = world
        self.name = name
        self.spec = spec
        self.spawn_t = world.t
        self.model_path = spec.get("model")
        self.model_desc = None
        self.model_info = {}
        vehicle = {}
        if self.model_path:
            desc, urdf = load_model(self.model_path, world.assets, world.package_paths)
            self.model_desc = desc
            if urdf is not None:
                derived, info = urdf.vehicle_params()
                vehicle.update(derived)
                self.model_info = info
        if spec.get("preset") and "preset" not in vehicle:
            vehicle["preset"] = spec["preset"]
        vehicle.update(spec.get("vehicle", {}))
        if vehicle.get("preset"):
            # preset is the base; URDF-derived and explicit values override it
            from ..presets import vehicle_preset
            vehicle = {**vehicle_preset(vehicle["preset"]), **vehicle}

        pos = list(spec.get("pos", [0.0, 0.0, 0.0])) + [0.0, 0.0, 0.0]
        scenario = {
            "scenario": {"name": name, "duration": 1e9, "seed": int(spec.get("seed", world.seed)),
                         "default_asserts": False},
            "sim": {**world.sim_cfg},
            "vehicle": vehicle,
            "environment": copy.deepcopy(world.env_dict),
            "battery": spec.get("battery", {}),
            "sensors": spec.get("sensors", {}),
            "initial": {"pos": pos[:3], "yaw_deg": float(spec.get("yaw_deg", 0.0))},
            "fsw": {"params": spec.get("params", {})},
        }
        self.fsw_spec = spec.get("fsw") or world.default_fsw
        if not self.fsw_spec:
            raise WorldError("no flight software: give 'fsw' (py:/cmd:/tcp: spec)")
        try:
            fsw = make_fsw(self.fsw_spec, timeout=float(world.sim_cfg.get("fsw_timeout", 2.0)))
        except Exception as exc:  # Importing user Python can raise application-specific exceptions.
            raise WorldError(f"cannot load flight software: {exc}") from exc
        try:
            self.sim = Simulation(scenario, fsw)
        except ValueError as e:
            fsw.close()
            raise WorldError(str(e)) from e
        self.sim.wind = world.wind          # one shared wind field
        self.k = 0
        self.stopped = False
        self.route = None
        self._event_idx = 0
        try:
            ready = self.sim.fsw.start(self.sim._init_message())
            self.sim.fsw_info = ready if isinstance(ready, dict) else {}
            self.sim.event("fsw_start", str(self.sim.fsw_info.get("name", fsw.name)),
                           str(self.sim.fsw_info.get("version", "")))
        except FSWError as err:
            self.sim._fsw_failed(err)
        except Exception as exc:
            fsw.close()
            raise WorldError(f"cannot start flight software: {exc}") from exc
        self.sim._collect_output()

    def tick(self):
        if self.stopped:
            return
        if self.route and self.route.active:
            self.route.tick()
        if not self.sim.step(self.k, update_wind=False, log=False):
            self.stopped = True
            self.sim.event("vehicle", "stopped", self.sim.vehicle.crash_reason or
                           (self.sim.fsw_error and self.sim.fsw_error.kind) or "")
        self.k += 1

    def command(self, cmd: dict):
        if cmd.get("cmd") not in KNOWN_COMMANDS:
            raise WorldError(f"unknown command '{cmd.get('cmd')}' (known: {', '.join(sorted(KNOWN_COMMANDS))})")
        c = {k: v for k, v in cmd.items() if k not in ("t", "vehicle")}
        c["t"] = self.sim.t
        self.sim.commands.append(c)         # live commands are all due now, preserve FIFO order

    def fault(self, spec: dict):
        spec = {k: v for k, v in spec.items() if k != "vehicle"}
        spec["t"] = self.sim.t
        try:
            f = build_fault(spec)
        except (ValueError, KeyError, TypeError) as e:
            raise WorldError(str(e)) from e
        self.sim.faults.faults.append(f)
        return f.describe()

    def clear_faults(self):
        for f in self.sim.faults.faults:
            if f.active:
                f.active, f.done = False, True
                f.deactivate(self.sim)
                self.sim.event("fault_end", f.type, "cleared")

    def new_events(self):
        ev = self.sim.events[self._event_idx:]
        self._event_idx = len(self.sim.events)
        return ev

    def close(self):
        try:
            self.sim.fsw.close()
        except Exception:  # noqa: BLE001
            pass

    def state(self):
        s = self.sim
        st = s.vehicle.state
        b = s.battery
        log = s.fsw_log
        return {
            "name": self.name, "t": round(s.t, 3),
            "pos": [round(v, 4) for v in st.pos], "vel": [round(v, 4) for v in st.vel],
            "q": [round(v, 6) for v in st.q], "omega": [round(v, 4) for v in st.omega],
            "rotor_speed": [round(v, 2) for v in s.vehicle.rotor_speed],
            "motor_cmd": [round(v, 4) for v in s.motor_cmd],
            "mode": s.fsw_mode, "armed": bool(log.get("armed", 0.0)) if log else None,
            "on_ground": st.on_ground, "crashed": s.vehicle.crashed, "crash_reason": s.vehicle.crash_reason,
            "battery": {"v": round(b.voltage, 3), "a": round(b.current, 2), "soc": round(b.soc, 4)},
            "faults": s.faults.active_names(),
            "fsw_error": None if s.fsw_error is None else {"kind": s.fsw_error.kind, "message": str(s.fsw_error)[:500]},
            "stopped": self.stopped,
            "route": self.route.state() if self.route else None,
            "sensors": dict(s.sensors.latest),
            "setpoint": [log.get("sp_n"), log.get("sp_e"), log.get("sp_alt")] if "sp_n" in log else None,
        }

    def info(self):
        return {"name": self.name, "fsw": self.fsw_spec, "model_path": self.model_path, "model": self.model_desc,
                "rotors": [{"joint": r["joint"], "motor": r["motor"], "direction": r["direction"]}
                           for r in self.model_info.get("rotors", [])],
                "com": self.model_info.get("com"), "warnings": self.model_info.get("warnings", []),
                "vehicle": self.sim.vparams.to_dict(), "origin": self.sim.scenario["initial"]["pos"],
                "spawn_t": round(self.spawn_t, 3)}


# ----------------------------------------------------------------------------- world

class World:
    def __init__(self, config: dict | None = None, base_dir: str | None = None, model_dirs=()):
        config = copy.deepcopy(config or {})
        self.config = config
        self.base_dir = os.path.abspath(base_dir or os.getcwd())
        meta = config.get("world", {})
        self.name = meta.get("name", "world")
        self.landscape = meta.get("landscape", "grid")
        self.training = TrainingJob()
        self.seed = int(meta.get("seed", 1))
        self.speed = float(meta.get("speed", 1.0))
        self.paused = bool(meta.get("paused", False))
        self.sim_cfg = {**DEFAULT_SIM, **config.get("sim", {})}
        self.physics_rate = int(self.sim_cfg["physics_rate"])
        self.dt = 1.0 / self.physics_rate
        self.env_dict = config.get("environment", {})
        self.env = EnvironmentParams.from_dict(self.env_dict)
        self.wind = Wind(self.env, self.seed)
        self.default_fsw = self.norm_fsw(meta.get("fsw")) or default_fsw_spec()
        self.model_dirs = [self._abs(d) for d in list(meta.get("model_dirs", [])) + list(model_dirs)]
        if not self.model_dirs:
            self.model_dirs = [os.path.join(REPO_ROOT, "models")]
        self.package_paths = self.model_dirs + [self._abs(p) for p in meta.get("package_paths", [])]
        self.assets = AssetRegistry()
        self.vehicles: dict[str, LiveVehicle] = {}
        self.models: dict[str, SceneModel] = {}
        self.t = 0.0
        self.k = 0
        self.lock = threading.RLock()
        self.listeners = []            # callables(event dict)
        self.recent_events = deque(maxlen=300)   # replayed to clients that connect later
        self.rtf = 0.0
        self._thread = None
        self._running = False
        self.revision = 0              # bumps when vehicles/models change (viewer reloads them)
        for m in config.get("model", []):
            self.add_model(m)
        for v in config.get("vehicle", []):
            self.spawn(v)

    @classmethod
    def from_file(cls, path, model_dirs=()):
        with open(path, "rb") as f:
            cfg = tomllib.load(f)
        return cls(cfg, base_dir=os.path.dirname(os.path.abspath(path)), model_dirs=model_dirs)

    # -------------------------------------------------------------- paths
    def _abs(self, p):
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.base_dir, p))

    def norm_fsw(self, spec):
        """Make a py:<file>:<Class> spec's file path absolute (relative to the world file)."""
        if not spec or not spec.startswith("py:"):
            return spec
        path, _, cls_name = spec[3:].rpartition(":")
        if path.endswith(".py") or os.sep in path:
            return f"py:{self._abs(path)}:{cls_name}"
        return spec

    def resolve_model_path(self, p: str) -> str:
        """Model files must live under a model directory (the server never reads arbitrary paths)."""
        cands = [p] if os.path.isabs(p) else [os.path.join(d, p) for d in self.model_dirs] + [self._abs(p)]
        for c in cands:
            c = os.path.realpath(c)
            if os.path.isfile(c) and any(c.startswith(os.path.realpath(d) + os.sep) for d in self.model_dirs):
                if not c.lower().endswith(MODEL_EXTS):
                    raise WorldError(f"'{p}' is not a model file ({', '.join(MODEL_EXTS)})")
                return c
        raise WorldError(f"model '{p}' not found under the model directories ({', '.join(self.model_dirs)})")

    def available_models(self):
        out = []
        for d in self.model_dirs:
            for root, dirs, files in os.walk(d):
                dirs[:] = [x for x in dirs if not x.startswith(".")]
                for f in sorted(files):
                    if f.lower().endswith((".urdf", ".xacro")) or (
                            f.lower().endswith(tuple(MESH_FORMATS)) and "meshes" not in root.split(os.sep)):
                        p = os.path.join(root, f)
                        out.append({"path": os.path.relpath(p, d), "kind": "urdf" if f.endswith((".urdf", ".xacro"))
                                    else "mesh"})
        return out

    # -------------------------------------------------------------- events
    def emit(self, ev: dict):
        if ev.get("type") == "event":
            self.recent_events.append(ev)
        for fn in list(self.listeners):
            try:
                fn(ev)
            except Exception:  # noqa: BLE001
                pass

    def _changed(self, what, name):
        self.revision += 1
        self.emit({"type": "world_changed", "what": what, "name": name, "revision": self.revision})

    # -------------------------------------------------------------- vehicles
    def _unique(self, base, taken):
        if base not in taken:
            return base
        i = 2
        while f"{base}{i}" in taken:
            i += 1
        return f"{base}{i}"

    def spawn(self, spec: dict) -> LiveVehicle:
        spec = dict(spec)
        if spec.get("model"):
            spec["model"] = self.resolve_model_path(spec["model"])
        if spec.get("fsw"):
            spec["fsw"] = self.norm_fsw(spec["fsw"])
        with self.lock:
            name = spec.get("name") or self._unique("uav", self.vehicles)
            if name in self.vehicles:
                raise WorldError(f"vehicle '{name}' already exists")
            try:
                v = LiveVehicle(self, name, spec)
            except (URDFError, ValueError) as e:
                raise WorldError(str(e)) from e
            self.vehicles[name] = v
            self._changed("vehicle_added", name)
            return v

    def remove(self, name):
        with self.lock:
            v = self._vehicle(name)
            del self.vehicles[name]
            v.clear_faults()
            v.close()
            self._changed("vehicle_removed", name)

    def restart(self, name, fsw=None):
        """Reload a controller at its original spawn, keeping the rest of the world running."""
        with self.lock:
            old = self._vehicle(name)
            spec = dict(old.spec)
            if fsw is not None:
                spec["fsw"] = self.norm_fsw(fsw)
            new = LiveVehicle(self, name, spec)
            if new.sim.fsw_error:
                new.close()
                raise WorldError(str(new.sim.fsw_error))
            old.clear_faults()
            old.close()
            self.vehicles[name] = new
            self._changed("vehicle_restarted", name)
            return new.info()

    def run_route(self, name, waypoints, speed, policy):
        with self.lock:
            v = self._vehicle(name)
            if v.stopped or v.sim.vehicle.crashed or v.sim.fsw_error:
                raise WorldError("reset the vehicle before starting a route")
            if v.route and v.route.active:
                raise WorldError("a route is already running")
            if v.sim.fsw_mode in ("LAND", "FAILSAFE_LAND", "RTL"):
                raise WorldError("wait for landing before starting a route")
            v.route = Route(v, waypoints, speed, policy)
            v.sim.event("route", "started", f"{len(waypoints)} waypoints")
            return v.route.state()

    def _vehicle(self, name) -> LiveVehicle:
        v = self.vehicles.get(name)
        if v is None:
            raise WorldError(f"no vehicle '{name}' (have: {', '.join(self.vehicles) or 'none'})")
        return v

    def command(self, name, cmd: dict):
        with self.lock:
            targets = list(self.vehicles.values()) if name == "*" else [self._vehicle(name)]
            for v in targets:
                v.command(cmd)
                if v.route and v.route.active:
                    v.route.finish("cancelled")
            return [v.name for v in targets]

    def fault(self, name, spec: dict):
        if spec.get("type") not in FAULT_TYPES:
            raise WorldError(f"unknown fault '{spec.get('type')}' (known: {', '.join(sorted(FAULT_TYPES))})")
        with self.lock:
            return self._vehicle(name).fault(spec)

    def clear_faults(self, name):
        with self.lock:
            self._vehicle(name).clear_faults()

    # -------------------------------------------------------------- scenery
    def add_model(self, spec: dict) -> SceneModel:
        path = self.resolve_model_path(spec["path"])
        with self.lock:
            name = spec.get("name") or self._unique(os.path.splitext(os.path.basename(path))[0], self.models)
            if name in self.models:
                raise WorldError(f"model '{name}' already exists")
            try:
                desc, _ = load_model(path, self.assets, self.package_paths, spec.get("scale", (1, 1, 1)),
                                     spec.get("color"))
            except (URDFError, ValueError) as e:
                raise WorldError(str(e)) from e
            pos = (list(spec.get("pos", [0, 0, 0])) + [0, 0, 0])[:3]
            m = SceneModel(name, path, desc, pos, spec.get("yaw_deg", 0.0))
            self.models[name] = m
            self._changed("model_added", name)
            return m

    def remove_model(self, name):
        with self.lock:
            if name not in self.models:
                raise WorldError(f"no model '{name}'")
            del self.models[name]
            self._changed("model_removed", name)

    def move_model(self, name, pos=None, yaw_deg=None):
        with self.lock:
            m = self.models.get(name)
            if m is None:
                raise WorldError(f"no model '{name}'")
            if pos is not None:
                m.pos = [float(v) for v in (list(pos) + [0, 0, 0])[:3]]
            if yaw_deg is not None:
                m.yaw_deg = float(yaw_deg)
            self._changed("model_moved", name)

    # -------------------------------------------------------------- stepping
    def step(self, n=1):
        """Advance the whole world n physics ticks (caller holds no lock; this takes it)."""
        with self.lock:
            for _ in range(n):
                self.wind.update(self.dt)
                for v in self.vehicles.values():
                    v.tick()
                self.k += 1
                self.t = self.k * self.dt
            for v in self.vehicles.values():
                v.sim._collect_output()
                for e in v.new_events():
                    self.emit({"type": "event", "vehicle": v.name, "world_t": round(self.t, 3), **e})

    def state(self):
        with self.lock:
            w = self.wind.velocity
            return {"type": "state", "t": round(self.t, 3), "paused": self.paused, "speed": self.speed,
                    "rtf": round(self.rtf, 2), "revision": self.revision,
                    "wind": [round(x, 3) for x in w], "training": self.training.state,
                    "vehicles": [v.state() for v in self.vehicles.values()]}

    def info(self):
        with self.lock:
            return {"name": self.name, "landscape": self.landscape, "t": round(self.t, 3),
                    "physics_rate": self.physics_rate,
                    "speed": self.speed, "paused": self.paused, "revision": self.revision,
                    "home": {"lat": self.env.home_lat, "lon": self.env.home_lon, "alt": self.env.home_alt},
                    "default_fsw": self.default_fsw, "model_dirs": self.model_dirs,
                    "vehicles": [v.info() for v in self.vehicles.values()],
                    "models": [m.info() for m in self.models.values()],
                    "fault_types": sorted(FAULT_TYPES), "commands": sorted(KNOWN_COMMANDS)}

    # -------------------------------------------------------------- real-time loop
    def start(self):
        if self._thread:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="flightsim-world", daemon=True)
        self._thread.start()

    def stop(self):
        self.training.cancel.set()
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        with self.lock:
            for v in self.vehicles.values():
                v.close()

    def _run(self):
        last = time.perf_counter()
        debt = 0.0                     # sim seconds owed to keep pace with the wall clock
        rtf_t0, rtf_sim0 = last, self.t
        while self._running:
            now = time.perf_counter()
            wall = now - last
            last = now
            if self.paused:
                debt = 0.0
                time.sleep(0.02)
                rtf_t0, rtf_sim0 = now, self.t
                continue
            debt = min(debt + wall * self.speed, 0.25 * max(self.speed, 1.0))   # never spiral
            n = int(debt / self.dt)
            if n:
                n = min(n, max(1, int(0.05 * self.physics_rate)))   # yield to the server every 50 ms of sim
                self.step(n)
                debt -= n * self.dt
            if now - rtf_t0 >= 1.0:
                self.rtf = (self.t - rtf_sim0) / (now - rtf_t0)
                rtf_t0, rtf_sim0 = now, self.t
            if not n:
                time.sleep(min(0.005, self.dt))

    def set_speed(self, speed):
        speed = float(speed)
        if not (0.0 < speed <= 100.0) or math.isnan(speed):
            raise WorldError("speed must be in (0, 100]")
        self.speed = speed

    def set_paused(self, paused):
        self.paused = bool(paused)
