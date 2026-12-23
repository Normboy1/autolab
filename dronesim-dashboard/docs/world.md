# Live 3D world

`flightsim world` runs a persistent simulation with many vehicles and scenery models. You watch and
steer it in a browser, and you control it from your own software over WebSocket or REST while it runs.
Batch scenario runs (`flightsim run` / `flightsim test`) are unchanged. The world uses the same physics,
sensors, faults and flight-software adapters.

```bash
flightsim world worlds/demo.toml              # viewer at http://127.0.0.1:8080
flightsim world                               # empty world: spawn from the viewer or the API
flightsim world worlds/demo.toml --models ~/ros2_ws/src --port 9000 --paused
```

| Option | Meaning |
|---|---|
| `--host` | bind address, default `127.0.0.1` (localhost only) |
| `--port` | default `8080` |
| `--models DIR` | extra directory that URDFs and meshes may be loaded from (repeatable) |
| `--token T` | require a bearer token for the API, the stream and model assets (or set `$FLIGHTSIM_TOKEN`) |
| `--paused` | start with simulation time stopped |

## Architecture

```
 your autonomy code ──┐   viewer (browser, Three.js)   QGC / ROS 2 / gRPC (bridges)
                      │            │                           │
              REST /api/<op>   WebSocket /ws  ◄── state stream, events
                      └──────────┬─┴───────────────────────────┘
                           Api (flightsim/world/api.py)       one operation set for every transport
                                  │
                           World (flightsim/world/core.py)    one clock, shared wind, real-time pacing
                    ┌─────────────┼─────────────┐
               LiveVehicle   LiveVehicle   SceneModel ...
               Simulation    Simulation    (URDF / mesh)
                   │             │
                 FSW (py:/cmd:/tcp:) per vehicle, lockstep
```

* **World**: advances every vehicle one physics tick at a time (500 Hz by default) on one clock, with one
  shared wind field. Real-time pacing runs at the chosen speed (½× to 100×). It pauses, and while paused
  it can single-step.
* **LiveVehicle**: a full `Simulation` advanced by the world. Commands and faults are injected at the
  vehicle's current tick, so its flight software sees them exactly like scripted scenario commands. A
  vehicle in the world flies bit-identical physics to a batch run (`tests/test_world.py`).
* **Api**: the only way in. Every transport calls `Api.call(op, params)`, so the WebSocket, REST and
  bridges behave identically. `GET /api` lists every operation and its parameters.

## World files

```toml
[world]
name = "demo"
landscape = "alpine"                  # optional airfield scenery, defaults to "grid"
seed = 1
speed = 1.0
model_dirs = ["../models"]            # where URDFs/meshes may be loaded from (relative to this file)
package_paths = []                    # extra roots for package:// lookups
fsw = "cmd:./build/autopilot --sitl"  # default flight software (reference autopilot if omitted)

[sim]                                 # same keys as a scenario's [sim]
physics_rate = 500
controller_rate = 250

[environment]                         # same keys as a scenario's [environment]
wind = [2.0, 1.0, 0.0]
turbulence = 0.4

[[vehicle]]
name = "alpha"
model = "x500/x500.urdf"              # URDF: visual + mass properties + rotor layout
pos = [0, 0, 0]                       # north, east, altitude (m) from home
yaw_deg = 0
fsw = "tcp:127.0.0.1:5760"            # per-vehicle flight software (optional)
vehicle = { max_thrust_per_motor = 9.0 }   # explicit overrides win over URDF and preset
params = { cruise_speed = 6 }         # passed to the FSW in its init message

[[model]]                             # scenery
path = "scenery/building.urdf"        # URDF, or a bare .stl/.obj/.dae/.glb/.gltf/.ply
pos = [45, 25, 0]
yaw_deg = 20
```

Vehicle parameters are layered: the **preset** (e.g. `x500`) first, then values derived from the
**URDF**, then explicit `vehicle = {...}` overrides.

## URDF models

The loader (`flightsim/world/urdf.py`) uses only the standard library. It supports:

* links, `fixed` / `revolute` / `continuous` / `prismatic` joints, named and inline materials
* `box`, `cylinder`, `sphere` and `mesh` geometry. Mesh formats: **STL, COLLADA (.dae), OBJ (+ MTL),
  glTF/GLB, PLY**
* mesh paths: `package://pkg/...` (found under model dirs, `package_paths`, `ROS_PACKAGE_PATH`,
  `AMENT_PREFIX_PATH`, or any parent directory of the URDF holding `package.xml`), `file://`, `model://`,
  relative paths
* `.xacro` files, when the `xacro` command is installed (otherwise run `xacro model.xacro > model.urdf`)

Frames follow ROS REP-103 (x forward, y left, z up). COLLADA files are treated as Z-up like ROS tools do,
and glTF (Y-up by spec) is rotated to Z-up.

### Drone URDFs

For a vehicle, flightsim derives:

| From the URDF | How |
|---|---|
| mass | sum of all link `<inertial>` masses |
| centre of mass | mass-weighted, all joints at zero; the viewer places the visual relative to it |
| `ixx`, `iyy`, `izz` | each link's inertia rotated into the root frame and moved to the CoM (parallel-axis theorem). Products of inertia are reported, not used |
| `arm_length`, `rotor_z` | mean rotor hub distance from the CoM, and hub height (FRD) |
| motor order | each rotor's quadrant maps to flightsim's quad-X slots: 0 front-right, 1 rear-left, 2 front-left, 3 rear-right |
| landing-gear height | the lowest visual point below the CoM (viewer) |

Rotors are declared in a `<flightsim>` element, which other URDF tools ignore:

```xml
<flightsim>
  <preset>x500</preset>                       <!-- optional base parameter set -->
  <rotor joint="rotor_0_joint" direction="ccw"/>
  <rotor joint="rotor_1_joint" direction="ccw"/>
  <rotor joint="rotor_2_joint" direction="cw"/>
  <rotor joint="rotor_3_joint" direction="cw"/>
  <param name="max_thrust_per_motor" value="8.55"/>   <!-- any [vehicle] key -->
</flightsim>
```

Without it, `continuous` joints whose name or child link contains `rotor` or `prop` are used. The vehicle
must be a quad-X with four rotors; anything else is rejected with an explanation. `models/x500/` is a
complete example as a ROS package, with meshes from PX4's X500 model.

## API

Every operation is available as:

* **REST**: `POST /api/<op>` with a JSON body, returning `{"ok": true, "result": ...}` or
  `{"ok": false, "error": {"code", "message"}}`. Status codes: 400 bad request, 404 unknown op,
  409 rejected (e.g. no such vehicle), 401 unauthorized, 403 cross-origin.
* **WebSocket**: `/ws`, sending `{"id": 1, "op": "...", "params": {...}}` and receiving
  `{"type": "response", "id": 1, "ok": ..., ...}`.
* **Python**: `flightsim.world.client.WorldClient(url).call("op", **params)`, plus helper methods.

| Operation | Parameters | |
|---|---|---|
| `api.describe` | | all operations (also `GET /api`) |
| `world.info` | | world, vehicles with model descriptions, scenery, catalogues (`GET /api/info`) |
| `world.state` | | state snapshot (`GET /api/state`) |
| `sim.pause` / `sim.resume` | | |
| `sim.set_speed` | `speed` | time scale, 1 = real time |
| `sim.step` | `ticks` | advance N physics ticks (frame-by-frame while paused) |
| `vehicle.spawn` | `name`, `model`, `preset`, `fsw`, `pos`, `yaw_deg`, `vehicle`, `params`, `battery`, `sensors`, `seed` | |
| `vehicle.route` | `name`, `waypoints`, `speed`, optional `policy = {gain, brake}` | Automatic climb and waypoint approaches. A manual command cancels guidance. |
| `vehicle.restart` | `name`, optional `fsw` | Reset one vehicle at spawn. Omit `fsw` to keep its controller, use an empty string for the world default. |
| `training.start` | `candidates` (1–32), `seed` | Start one isolated search per server. |
| `training.cancel` | | Stop the current search. |
| `vehicle.remove` | `name` | |
| `vehicle.command` | `name` (or `"*"`), `cmd`, args | `arm`, `disarm`, `takeoff{alt}`, `goto{n,e,alt,speed,yaw_deg}`, `mission{waypoints:[[n,e,alt]...],speed,then}`, `hold`, `land`, `rtl`, `set_param{name,value}` |
| `vehicle.fault` | `name`, `type`, fields, `duration` | any scenario fault type, starting now |
| `vehicle.clear_faults` | `name` | |
| `model.available` | | URDFs and meshes in the model directories (`GET /api/models`) |
| `model.add` | `path`, `name`, `pos`, `yaw_deg`, `scale`, `color` | |
| `model.move` / `model.remove` | `name`, `pos`, `yaw_deg` | |

Commands go to the vehicle's flight software, which may refuse them. For example, the reference autopilot
refuses `arm` until its estimator has a GNSS fix, about 1 s after spawn. Refusals arrive as events.

### Stream

On connect the server sends `hello` (world info and the last 300 events). It then pushes:

```json
{"type": "state", "t": 12.34, "paused": false, "speed": 1.0, "rtf": 1.0, "revision": 4, "wind": [2, 1, 0],
 "vehicles": [{"name": "alpha", "t": 12.3, "pos": [n, e, d], "vel": [...], "q": [w, x, y, z],
               "omega": [...], "rotor_speed": [...], "motor_cmd": [...], "mode": "HOLD", "armed": true,
               "on_ground": false, "crashed": false, "battery": {"v": 16.4, "a": 9.8, "soc": 0.97},
               "faults": [], "fsw_error": null, "setpoint": [n, e, alt]}]}
{"type": "event", "vehicle": "alpha", "world_t": 12.3, "t": 12.3, "kind": "mode", "name": "HOLD", "detail": ""}
{"type": "world_changed", "what": "vehicle_added", "name": "bravo", "revision": 5}
```

Set the state rate per connection with `{"op": "stream", "params": {"rate": 30}}` (0 to 120 Hz, 0 = off).
`pos` is NED in metres from home, and `q` rotates body FRD to NED. A slow client drops messages
instead of slowing the world.

## Viewer

Use the cloud icon in Alpine Range to select **Dusk**, **Rain**, **Fog** or **Night**.
You can also open `/?weather=rain`, optionally adding `&cam=fpv`. Rain follows simulation
time and horizontal wind. The settings affect only the viewer. The map stays clear
when planning routes, and sensors and flight dynamics keep their configured conditions.

![The X500 on its pad at dusk in the live Alpine Range viewer](alpine-dusk.jpg)

* **Flight** selects vehicles, plans and launches routes, and sends manual commands.
* **Training** fits a waypoint speed policy and compares it with a constant speed limit.
  See [the training guide](training.md) for the Python environment, observations and reward.
* **Systems** restarts flight software, injects faults and shows sensor ages and telemetry.
* **World** manages fleet commands, spawning and scenery placement.
* **Follow** starts close to the aircraft and pulls back during climb. Drag to rotate or scroll to
  zoom. Click Follow again to restore automatic framing.
* **Orbit** gives a wider view of the airfield. **Map** looks straight down for route planning.
* **FPV** shows the [body-mounted view](alpine-fpv.jpg) with a pitch ladder and bank indication. The heading
  strip shows aircraft heading. Toggle **Labels** to hide the flight overlays.
* **Space** pauses and resumes the simulation. **Esc** cancels picking or exits full view.
* **Event log** expands at the bottom and supports filtering and clearing.

The state stream includes `training` with status, flight counts, scores, best weights and validation
results. Each vehicle includes `sensors` with its latest timestamped samples and `route` with waypoints,
status, elapsed time, speed limit, score and count reached (null before launch).

* Deep links: `/?vehicle=bravo&cam=follow`. With a token: `/?token=...` (stored in a same-origin cookie, then
  removed from the URL).
* The viewer works offline. Three.js (MIT) and Rajdhani (SIL Open Font License) are bundled under
  `flightsim/world/viewer/vendor`. The [alpine panorama](../flightsim/world/viewer/alpine-dusk.webp)
  was created with the built-in image generator. The X500 fairing, lights and optical pod are visual
  details. The simulation still uses the airframe properties from the URDF.
* Automation hook: `window.flightsim` exposes the scene, camera and `api(op, params)`.

<details>
<summary>Alpine panorama generation prompt</summary>

Create a 3:1 ultra-wide panoramic skybox texture for a realistic 3D flight simulator. Full bleed edge to edge environment, seamless horizontal strip. Camera level at the bottom of a broad alpine valley, looking across distant layered jagged ridgelines of snowy rock, mist suspended in the foothills, a dark silhouetted belt of distant fir trees along the very bottom. Top 58 percent is sky. Spectacular ominous blue-hour storm clouds, deep petrol blue slate and gunmetal shadows, a vivid narrow break of fiery crimson and vermilion sunset along the horizon over the peaks concentrated slightly left of center, giving the underside of the turbulent clouds glowing red edges and snow ridges thin warm rim light. Crisp, photoreal, cinematic landscape photography with high contrast, heavy atmosphere. Keep mountains and horizons continuous at left and right edges. No nearby foreground, roads, buildings, vehicles, water, people, text, UI or borders.

</details>

## Security

* Binds to `127.0.0.1` unless `--host` is given. A warning is printed when listening publicly without a token.
* Browser requests whose `Origin` differs from the server's are refused, which blocks other web pages from
  driving the simulator (cross-site WebSocket hijacking, CSRF). REST calls must be `application/json`.
* Models load only from the model directories. Mesh files are served only from directories of loaded models,
  under opaque URLs. Paths that escape those directories are refused.
* `--token` protects the API, the stream and model assets (constant-time comparison).
* A `cmd:` flight-software spec runs a program on the server. With a token set, treat API access as shell
  access on that host.

## Limits (current)

* Vehicles are quad-X multicopters (flightsim's vehicle model). URDFs with other rotor layouts are refused.
* Scenery is visual only: vehicles do not collide with models or with each other yet. Ground contact is modelled.
* One shared wind field. `wind_gust` therefore acts on every vehicle.
* SDF (Gazebo) models are not read directly. Convert them to URDF, or export meshes.
* MAVLink, ROS 2 and gRPC bridges are the next milestone. They call the same `Api`.
