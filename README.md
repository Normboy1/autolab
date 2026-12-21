# AeroSim Lab

A personal aerospace simulation laboratory with an integrated drone racing
environment: **one repository, one shared C++20 simulation engine, two modes.**

* **General aerospace**: fixed-wing and multirotor aircraft at an outdoor airfield,
  configurable weather, onboard sensors, telemetry, recording and replay.
* **Drone racing**: an indoor arena inspired by AI Grand Prix and A2RL venues,
  illuminated gates, a 3D circuit with a tunnel, split-S and banked turns, ordered
  checkpoint validation, lap timing, collision detection and race statistics.

The engine (`core/`) has no dependency on Unreal, a GPU or CUDA. It runs headless
(`aerosim-headless`), from Python (`import aerosim`), and inside the Unreal Engine 5
application (`unreal/AeroSimLab`). Inspired by publicly demonstrated simulators; it
contains no proprietary code and no combat features.

| Part | State |
|---|---|
| Core engine, vehicles, sensors, racing, telemetry (C++20) | built and tested (Linux, GCC 13, `-Werror`) |
| Python bindings (pybind11) and headless runner | built and tested |
| Unreal Engine 5.4 app (engineering UI, cameras, input, editor gate tools) | **source written, not compiled yet** |
| CI for Windows, Linux, macOS ARM64 | green on GitHub Actions |
| Farm world for agricultural robots: row crops, orchard, skid-steer robot with field sensors, spray and scouting drones, Gymnasium envs | built and tested in the lab ([docs/farm.md](docs/farm.md)) |
| Betaflight in the loop: real Betaflight 4.5 firmware (SITL) flies a lab quad over UDP, with arming, stick mapping and a flight test | built and tested against Betaflight 4.5.2 ([docs/betaflight.md](docs/betaflight.md)) |
| Real-camera model: motion blur, rolling shutter, auto exposure, noise, lens, mount error, JPEG, late and dropped frames, randomized per episode | built and tested in the lab ([docs/camera.md](docs/camera.md)) |
| Run scoring: gate margins and sequence, path tracking, estimator error, freezes, latency, strikes, repeat-run aggregates | built and tested in the lab ([docs/scoring.md](docs/scoring.md)) |
| Autonomous driving: generated city with lanes, signals, traffic and pedestrians; two Gymnasium envs, lidar + camera and camera only; car with tyre slip; road paint and moving objects in the engine | built and tested in the lab; road paint and moving objects not drawn in Unreal yet ([docs/driving.md](docs/driving.md)) |
| AI Grand Prix match-up: published camera, gates, MAVLink + video protocol, Gymnasium training envs (race + open world), reference camera-only flyer | built and tested in the lab; not tried against the official sim ([docs/aigp.md](docs/aigp.md)) |

## Quick start (core, tests, Python)

Needs CMake 3.21+, a C++20 compiler and Python 3.9+. Eigen, nlohmann/json and
pybind11 are used from the system when installed and downloaded otherwise.

```bash
cmake --preset release
cmake --build --preset release -j
ctest --preset release                       # 10 suites: 7 C++ (incl. MAVLink, terrain), 2 headless runs, Python

./build/release/apps/headless/aerosim-headless --scenario scenarios/racing_aigp.json \
    --autopilot gates --out out/race --camera-every 2
PYTHONPATH=python python -c "import aerosim; print(aerosim.run_race()[1]['lap_times'])"
PYTHONPATH=python python tools/render_previews.py --out previews     # needs matplotlib
./build/release/apps/headless/aerosim-headless --scenario scenarios/general_open_world.json \
    --autopilot mission --duration 900 --out out/open_world
PYTHONPATH=python python tools/render_open_world.py --out previews
```

Windows (Developer PowerShell): the same commands; the binaries land in
`build/release/apps/headless/Release/`.

## Repository

```
core/                 libaerosim: include/aerosim/*.hpp, src/*.cpp, tests/
apps/headless/        aerosim-headless command-line runner
python/               pybind11 module + aerosim package (aerosim.aigp: AI Grand Prix, aerosim.farm: farm robots, aerosim.betaflight, aerosim.camera_model, aerosim.scoring, aerosim.driving) + pytest suite
unreal/AeroSimLab/    UE 5.4 project: AeroSimCore plugin (compiles core/src) + AeroSimLab game module
data/                 vehicles/ tracks/ arenas/ scenarios/ props/ validation/
docs/                 architecture.md  python.md  unreal.md  mavlink.md  open_world.md  aigp.md  farm.md  ground_effect.md  betaflight.md  camera.md  scoring.md  driving.md
tools/                render_previews.py  render_open_world.py  aigp_tracks.py  aigp_eval.py  render_aigp_previews.py
                      farm_world.py  render_farm_previews.py  betaflight_fly.py  aigp_score.py  driving_world.py  render_driving_previews.py
cmake/                dependency resolution
```

## What is modelled

* 6-DOF rigid body, RK4, fixed 500 Hz step (configurable), full inertia tensor.
* Multirotors with any rotor layout: first-order motors with separate spin-up / down,
  ideal or **measured** propellers (UIUC wind-tunnel table for the X500), rotor drag,
  body drag, LiPo voltage sag, **ground effect** per rotor against whatever is under it
  ([docs/ground_effect.md](docs/ground_effect.md)). With ground effect off it matches the
  original Python flightsim to ~1e-14.
* Fixed wing: Beard & McLain coefficient model with stall blending (Aerosonde-class
  parameters), momentum propeller, wheeled ground roll and take-off.
* Control: rate (acro), angle, alt-hold, velocity, position; fixed-wing manual,
  stabilized, autopilot (airspeed / altitude / course). Reference gate-following and
  waypoint pilots.
* Environment: ISA atmosphere, mean wind + turbulence, presets (clear, breezy, windy,
  fog, rain, dusk, indoor), sun position.
* Sensors: IMU (noise, bias, random walk, saturation), GPS (latency, correlated
  drift), barometer, magnetometer, RGB / depth / segmentation camera (CPU ray caster
  in the core; GPU scene captures in Unreal).
* Open world: a 6 x 6 km valley with hills, a peak, lakes, forests, farm fields, roads,
  an airfield, a town of about 280 buildings, a wind farm and a radio mast. Vehicles land
  on slopes, crash into trees and water, and fly terrain-following missions. See
  `docs/open_world.md`.
* MAVLink v2: a PX4 SITL bridge (PX4's flight stack flies a lab vehicle in lockstep,
  `--px4`) and a ground-station link for QGroundControl, MAVSDK or pymavlink (`--gcs`).
  See `docs/mavlink.md`.
* Vehicles, tracks, arenas and scenarios are JSON in `data/`.

See `docs/` for details, the Python API and the Unreal build and controls.
