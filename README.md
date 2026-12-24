# AutoLab

A lab for **making, training and testing autonomous systems** in simulation: build a vehicle, give it a
flight model grounded in real component data, train or write its autonomy, test it against real
autopilot firmware and in Monte Carlo campaigns, and command whole fleets on a simulated Earth.

| Make | Train | Test | Operate |
|---|---|---|---|
| Vehicles from CAD (Stork, Kestrel), bring-your-own drone, URDF models | Racing policies (DAgger, PPO), vision detectors (YOLO), controllers (MPC, LQR, PID) | ArduPlane SITL in the loop, deterministic flight-software harness, Monte Carlo with randomised physics, autotune | Matrix: a web command center for a fleet flying anywhere on Earth |

| Folder | What it is |
|---|---|
| [`matrix/`](matrix/) | Matrix command center: globe with NASA imagery and elevation, real-time fleet sim, web UI, WebSocket/REST API |
| [`aerosim-lab/`](aerosim-lab/) | Simulation lab (C++ engine + Python): flight physics, ArduPilot SITL, racing, control, surveillance autonomy, dogfight game. Imported from `aerosim-lab` with history |
| [`dronesim-dashboard/`](dronesim-dashboard/) | flightsim: deterministic SITL harness for flight software, 3D world viewer and API. Imported from `DroneSIMDashboard` with history |

`aerosim-lab/` and `dronesim-dashboard/` keep their full git histories (merged from the
`aerosim-lab` and `DroneSIMDashboard` repositories).

Everything here is simulation. Nothing commands a real aircraft unless you deliberately connect a
real autopilot, and the real-aircraft parameter files in `aerosim-lab/data/ardupilot` are
SITL-oriented (see `aerosim-lab/docs/flight_physics.md` before flying hardware).

## Matrix quick start

```
.venv/bin/python matrix/tools/fetch_earth.py     # once: NASA Earth imagery + elevation (~130 MB)
.venv/bin/python -m matrix.server                # http://127.0.0.1:8090/
```

Matrix needs only the Python standard library plus numpy, and imports the aerosim flight model.
Set up an environment with `python -m venv .venv && .venv/bin/pip install numpy opencv-python`, then
build the aerosim engine (`aerosim-lab/README.md`, CMake). The Stork render meshes come from a
purchased model pack and are not in the repository; the flight model works without them.

## Tests

```
.venv/bin/python -m pytest -q matrix/tests
cd aerosim-lab && PYTHONPATH=python ../.venv/bin/python -m pytest -q python/tests
cd dronesim-dashboard && ../.venv/bin/python -m pytest -q tests
```
