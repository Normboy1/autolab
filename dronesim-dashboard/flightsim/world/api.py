"""Transport-agnostic world API.

Every transport (WebSocket, REST, and the MAVLink / ROS 2 / gRPC bridges) calls
:meth:`Api.call` with an operation name and a params dict, and gets a JSON-able result
or an :class:`ApiError`. ``GET /api`` (op ``api.describe``) lists every operation with
its parameters, so clients can be generated or discovered at run time.
"""

from __future__ import annotations

from .core import World, WorldError

API_VERSION = "1.0"


class ApiError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _req(p, key, typ=None):
    if key not in p:
        raise ApiError("bad_request", f"missing parameter '{key}'")
    v = p[key]
    if typ is not None and not isinstance(v, typ):
        raise ApiError("bad_request", f"parameter '{key}' must be {typ.__name__ if isinstance(typ, type) else typ}")
    return v


OPS: dict[str, dict] = {}


def op(name, summary, params=None):
    def deco(fn):
        OPS[name] = {"fn": fn, "summary": summary, "params": params or {}}
        return fn
    return deco


class Api:
    def __init__(self, world: World):
        self.world = world

    def call(self, name: str, params: dict | None = None):
        spec = OPS.get(name)
        if spec is None:
            raise ApiError("unknown_op", f"unknown operation '{name}' (see api.describe)")
        if params is not None and not isinstance(params, dict):
            raise ApiError("bad_request", "params must be an object")
        try:
            return spec["fn"](self, params or {})
        except WorldError as e:
            raise ApiError("rejected", str(e)) from e
        except (TypeError, ValueError, KeyError) as e:
            raise ApiError("bad_request", f"{type(e).__name__}: {e}") from e

    # ------------------------------------------------------------------ meta
    @op("api.describe", "List operations and their parameters.")
    def _describe(self, p):
        return {"version": API_VERSION,
                "ops": {n: {"summary": s["summary"], "params": s["params"]} for n, s in sorted(OPS.items())}}

    @op("world.info", "World, vehicles (with model descriptions), scenery, fault and command catalogues.")
    def _info(self, p):
        return self.world.info()

    @op("world.state", "Current state of every vehicle (the same message the stream pushes).")
    def _state(self, p):
        return self.world.state()

    # ------------------------------------------------------------------ sim clock
    @op("sim.pause", "Pause simulation time.")
    def _pause(self, p):
        self.world.set_paused(True)
        return {"paused": True}

    @op("sim.resume", "Resume simulation time.")
    def _resume(self, p):
        self.world.set_paused(False)
        return {"paused": False}

    @op("sim.set_speed", "Set the time scale (1 = real time).", {"speed": "number in (0, 100]"})
    def _speed(self, p):
        self.world.set_speed(_req(p, "speed", (int, float)))
        return {"speed": self.world.speed}

    @op("sim.step", "Advance N physics ticks (use while paused for frame-by-frame).", {"ticks": "int, default 1"})
    def _step(self, p):
        n = int(p.get("ticks", 1))
        if not 1 <= n <= 1_000_000:
            raise ApiError("bad_request", "ticks must be 1..1000000")
        self.world.step(n)
        return {"t": self.world.t}

    # ------------------------------------------------------------------ vehicles
    @op("vehicle.spawn", "Add a vehicle flown by its own flight software instance.",
        {"name": "string (optional)", "model": "URDF/mesh path under a model dir (optional)",
         "preset": "airframe preset, e.g. x500 (optional)", "fsw": "py:/cmd:/tcp: spec (optional)",
         "pos": "[north, east, alt] m", "yaw_deg": "number", "vehicle": "{param: value} overrides",
         "params": "FSW params", "battery": "{...}", "sensors": "{...}", "seed": "int"})
    def _spawn(self, p):
        v = self.world.spawn(p)
        return v.info()

    @op("training.start", "Search speed policies in separate seeded X500 simulations.",
        {"candidates": "integer 1–32, default 8", "seed": "integer, default 1"})
    def _train(self, p):
        with self.world.lock:
            return self.world.training.start(p.get("candidates", 8), p.get("seed", 1))

    @op("training.cancel", "Stop the current policy search.")
    def _cancel(self, p):
        self.world.training.cancel.set()
        return self.world.training.state

    @op("vehicle.route", "Arm, take off and approach each waypoint. A manual command cancels guidance.",
        {"name": "string", "waypoints": "[[north, east, altitude], ...]", "speed": "max m/s, default 6",
         "policy": "optional {gain, brake} approach weights"})
    def _route(self, p):
        return self.world.run_route(_req(p, "name", str), _req(p, "waypoints", list),
                                    p.get("speed", 6), p.get("policy"))

    @op("vehicle.restart", "Return to spawn with fresh battery, sensors and flight software.",
        {"name": "string", "fsw": "optional replacement spec (empty uses world default)"})
    def _restart(self, p):
        return self.world.restart(_req(p, "name", str), _req(p, "fsw", str) if "fsw" in p else None)

    @op("vehicle.remove", "Remove a vehicle.", {"name": "string"})
    def _remove(self, p):
        self.world.remove(_req(p, "name", str))
        return {"removed": p["name"]}

    @op("vehicle.command", "Send a flight command: arm, disarm, takeoff{alt}, goto{n,e,alt,speed?,yaw_deg?}, "
        "mission{waypoints:[[n,e,alt],...],speed?,then?}, hold, land, rtl, set_param{name,value}. "
        "name='*' sends to all.",
        {"name": "string or '*'", "cmd": "string", "...": "command arguments"})
    def _command(self, p):
        name = _req(p, "name", str)
        cmd = {k: v for k, v in p.items() if k != "name"}
        _req(cmd, "cmd", str)
        return {"sent_to": self.world.command(name, cmd)}

    @op("vehicle.fault", "Inject a fault now (same types and fields as scenario [[faults]]; "
        "'duration' optional). wind_gust acts on the shared wind field, so on every vehicle.", {"name": "string", "type": "fault type", "...": "fault fields"})
    def _fault(self, p):
        name = _req(p, "name", str)
        spec = {k: v for k, v in p.items() if k != "name"}
        return {"injected": self.world.fault(name, spec)}

    @op("vehicle.clear_faults", "End all active faults on a vehicle.", {"name": "string"})
    def _clear(self, p):
        self.world.clear_faults(_req(p, "name", str))
        return {"cleared": p["name"]}

    # ------------------------------------------------------------------ scenery
    @op("model.available", "Model files (URDF and meshes) found in the model directories.")
    def _available(self, p):
        return {"model_dirs": self.world.model_dirs, "models": self.world.available_models()}

    @op("model.add", "Place a URDF or mesh in the world as scenery.",
        {"path": "path under a model dir", "name": "string (optional)", "pos": "[north, east, alt] m",
         "yaw_deg": "number", "scale": "[x,y,z] (meshes)", "color": "[r,g,b,a] (meshes)"})
    def _add_model(self, p):
        _req(p, "path", str)
        return self.world.add_model(p).info()

    @op("model.move", "Move a scenery model.", {"name": "string", "pos": "[north, east, alt]", "yaw_deg": "number"})
    def _move_model(self, p):
        self.world.move_model(_req(p, "name", str), p.get("pos"), p.get("yaw_deg"))
        return {"moved": p["name"]}

    @op("model.remove", "Remove a scenery model.", {"name": "string"})
    def _remove_model(self, p):
        self.world.remove_model(_req(p, "name", str))
        return {"removed": p["name"]}
