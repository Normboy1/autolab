# AeroSim Lab: engineering guide

This guide explains what AeroSim Lab is and which design choices matter. It lists
what the project has measured and what remains unproven. It also shows how to
check every result yourself. The [README](../README.md) is the feature list. The
other files in `docs/` cover each subsystem in depth.

**In one paragraph.** AeroSim Lab is a deterministic C++20 flight and robotics
simulator. It is built to develop and test autonomy software that will later
run on real vehicles. It runs real flight firmware in the loop: Betaflight 4.5,
PX4 and ArduPlane. It speaks MAVLink v2 byte for byte. It models the problems
that make autonomy fail in the field: camera latency and dropped frames,
rolling shutter, wind and turbulence, rotor ground effect, battery sag and
per-unit manufacturing spread. On top of it sit camera-only racing, classical
and learned controllers, a fixed-wing CAD-to-flight pipeline and a driving
experiment. Every one reports results with its failure cases.

---

## 1. Ten-minute tour

| If you care about | Read | Then look at |
|---|---|---|
| Simulation architecture | [architecture.md](architecture.md) | `core/include/aerosim/simulation.hpp`, `core/src/rigid_body.cpp` |
| Flight dynamics and validation | [flight_physics.md](flight_physics.md), [ground_effect.md](ground_effect.md) | `core/tests/test_vehicles.cpp` |
| Real firmware in the loop | [betaflight.md](betaflight.md), [mavlink.md](mavlink.md), [flight_physics.md](flight_physics.md) | `core/src/mavlink_bridge.cpp`, `python/aerosim/fdm/` |
| GNSS-denied, camera-only navigation | [aigp.md](aigp.md), [camera.md](camera.md) | `python/aerosim/aigp/estimator.py`, `vision.py` |
| Control (PID, LQR, MPC) | [control.md](control.md) | `python/aerosim/control/` |
| Learning (DAgger, PPO) | [control.md](control.md#teach-a-neural-network-dagger-with-a-controller-as-the-teacher), [models.md](models.md) | `tools/bc_race.py`, `tools/race_expert.py`, `tools/train_race.py` |
| Evaluation method | [scoring.md](scoring.md), [autonomy_lab.md](autonomy_lab.md) | `python/aerosim/scoring.py`, [braking-trials.csv](braking-trials.csv) |
| Airframe design to flight | [fixed_wing_cad.md](fixed_wing_cad.md), [custom_drones.md](custom_drones.md) | `tools/cad/`, `python/aerosim/fixedwing.py` |

---

## 2. Design decisions and why

**One engine, many front ends.** The headless runner, the Python package and the
Unreal Engine 5 app all call the same `aerosim::Simulation`. Unreal only
renders. It never runs its own physics on a vehicle. A run with graphics and a
batch run in CI therefore give the same trajectory for the same scenario and
seed. A controller that passes in CI is the controller you watch in the app.

**Determinism as a feature.** The simulator uses a fixed 500 Hz step and RK4
integration. Each subsystem has its own seeded random stream, using the lab's
own generator rather than `std::` distributions, which differ between standard
libraries. A failure seen once can be replayed exactly, on Linux, macOS or
Windows.

**Physics from data, not from tuning.** Propellers come from UIUC wind-tunnel
tables or APC blade-element data. Fixed-wing aerodynamics come from AeroSandbox
buildups with documented post-stall corrections. Turbulence follows
MIL-F-8785C Dryden. Ground effect is computed per rotor against whatever
surface is below it. Where a number is a guess, the docs say so. For example,
[aigp.md](aigp.md) marks every parameter as *published*, *reported* or *guess*.

**Real firmware, simulated physics.** Testing against a simplified autopilot
hides the bugs that matter. The lab drives the actual Betaflight 4.5 SITL, the
PX4 flight stack in lockstep and ArduPlane 4.7.3 with EKF3. Only the physics is
simulated. The companion autonomy uses only the autopilot's estimated state,
just as it would on the aircraft.

**Model the sensor's bad day.** The camera model adds motion blur, rolling
shutter, auto exposure, noise, lens distortion, mount error, JPEG artefacts,
latency and dropped frames, all randomized per episode. Training-only signals
are prefixed `priv_*` so they cannot leak into a policy you deploy.

**Errors don't cross boundaries.** C++ loaders throw internally, but the public
API returns `false` and a message. Python raises a normal `RuntimeError` and
Unreal never sees a C++ exception.

---

## 3. Results

All numbers are from the lab simulator in December 2026, with the scripts named
so they can be rerun.

### Camera-only racing with no GPS ([aigp.md](aigp.md))

A non-learned stack flies through gates using only the camera, the IMU and the
attitude. It detects gates, solves PnP and runs a Kalman filter with
latency compensation.

| Run | Result |
|---|---|
| Physical-qualifier-style hall, 2 laps, camera only | 63.94 s |
| VQ2-style course, camera only | 33.90 s |
| 30 random courses, ideal gate sightings | 29 / 30 finished |
| Random courses, camera only | 17 / 30 before detector and approach fixes; 10 / 12 in a partial rerun after them |

Each estimator rule in [aigp.md](aigp.md) exists because it fixed a specific
crash, for example rejecting sightings more than 45° off a gate's axis. Ideas
that made things worse are listed as well.

### Camera realism vs. performance ([camera.md](camera.md))

On the same course for the first 12 seconds, the position estimate error grows
from 0.22 m (clean frames) to 0.93 m (default real-camera model) to 2.26 m
(harsh settings, which ends in a gate strike). That gap is the sim-to-real
problem in numbers, and it is what a policy has to learn to handle.

### Classical control vs. learned policies (`runs/bench/bench.md`)

VQ2-style track, 12 episodes: one nominal drone and 11 with randomized mass,
motor efficiency and start pose. Each controller's gains were auto-tuned with
CMA-ES ([control.md](control.md)).

| Controller | Finished | Mean time | Line RMS |
|---|---|---|---|
| LQR racing loop, simulator attitude loop | **12 / 12** | 19.39 s | 0.18 m |
| MPC racing loop, MPC inner loop (per-motor, OSQP) | 11 / 12 | **17.11 s** | 0.27 m |
| PID racing loop, PID inner loop | 11 / 12 | 18.92 s | 0.27 m |
| Neural policy trained by DAgger (`runs/race_bc`) | 12 / 12 | 39.31 s | – |
| Same controllers, default gains | 0 / 12 | – | – |

Tuning is the difference between finishing nothing and finishing almost
everything. The fastest controller is not the most reliable one.

### Learning to race ([control.md](control.md), `runs/bc.log`, `runs/train_ft.log`)

DAgger from a privileged expert (`tools/race_expert.py`) took the student network
from 0 of 18 to 17 of 18 finished in 14 iterations, using only what a deployed drone can observe.
Fine-tuning that network with PPO currently **degrades** it: it finished 3/3
races after the critic warm-up, then 2/3, then 1/3, all failures being
collisions. See [section 5](#5-open-problems).

### City braking with paired trials ([autonomy_lab.md](autonomy_lab.md))

Two lidar-only planners ran on the same 160 encounters, dry and wet.

| | Finished | Contacts |
|---|---|---|
| Reactive | 126 / 160 | 26 |
| Predictive (projects pedestrian motion 3 s ahead) | **159 / 160** | **0** |

The predictive planner's one failure is a timeout, not a collision. The guide
for that experiment shows how to replay it. The raw trials are in
[braking-trials.csv](braking-trials.csv).

### Fixed-wing UAV from CAD to landing ([fixed_wing_cad.md](fixed_wing_cad.md))

A parametric airframe is balanced to a 12 % static margin, analysed with
vortex-lattice and buildup methods and then flown in the simulator. It flies a
five-leg survey mission and lands autonomously in calm, breezy and windy
conditions. In wind, it touches down 10 m from the aim point and 4.2 m off the
centreline.

---

## 4. What is verified, and what is not

Honesty about the edge of the evidence matters more than any single result.

| Claim | Status |
|---|---|
| Multirotor model matches the reference Python flight sim | to about 1e-14 m (`test_vehicles`) |
| MAVLink messages match pymavlink | byte for byte, 18 messages, plus damaged-stream parsing (`test_mavlink`) |
| Betaflight 4.5 SITL flies a lab quad | yes: arms, holds height within 0.6 m, follows rate steps (`test_betaflight`, with the firmware built) |
| PX4 and QGroundControl | tested against stand-ins over the real protocol, **not yet against real PX4 or QGroundControl** |
| AI Grand Prix interface | follows the published spec, **not tested against the official simulator** |
| Unreal Engine 5 app | **source written, not compiled yet** |
| Any result against a real aircraft | **none yet.** [flight_physics.md](flight_physics.md#closing-the-loop-with-real-flights) gives the plan to close the loop |
| CI | 10 test suites (7 C++, 2 headless runs, Python) on Windows, Linux and macOS ARM64 |

---

## 5. Open problems

1. **PPO fine-tuning destabilizes the DAgger policy.** Once the actor is
   unfrozen, collisions climb within 4 million steps. Next steps: a KL penalty
   or behaviour-cloning loss toward the DAgger policy, a lower actor learning
   rate and curriculum on the track.
2. **Camera-only racing on new courses.** 10 / 12 in the partial rerun is not
   yet 30 / 30. A full rerun after the fixes, then a learned detector trained on
   the lab's labelled gate images ([models.md](models.md)), are next.
3. **Sim-to-real.** The first real flight with the same ArduPlane parameters,
   compared metric for metric against the simulation of the same mission, is
   the most valuable experiment left.
4. **CPU rendering speed.** The camera renderer takes about 0.1 s a frame, so
   vision training runs at 25–30 steps a second against about 10,000 without
   images. The Unreal GPU path or a batched renderer would fix this.

---

## 6. Reproduce it

Needs CMake 3.21+, a C++20 compiler and Python 3.9+.

```bash
cmake --preset release
cmake --build --preset release -j
ctest --preset release                                     # all 10 suites
```

```bash
python -m pip install numpy opencv-python-headless gymnasium pymavlink pytest
PYTHONPATH=python python tools/aigp_eval.py --camera render --seeds 0 30 --out eval.json   # camera-only racing
PYTHONPATH=python python tools/autonomy_lab.py                                            # city braking + Ridgeview replay
PYTHONPATH=python python tools/bench_controllers.py --episodes 12                         # controller benchmark
```

Subsystem docs list their own commands and extra dependencies, for example
Stable-Baselines3 for learning and the firmware builds for Betaflight and
ArduPilot.

---

## 7. Code map

```
core/                 C++20 engine: rigid body, vehicles, propulsion, sensors, terrain, scene, racing, MAVLink
core/tests/           7 C++ test suites
apps/headless/        aerosim-headless: batch runs, CI, frame output
python/bindings.cpp   pybind11 bindings
python/aerosim/       aigp (camera-only racing, Gymnasium envs, protocol server and client),
                      control (PID / LQR / MPC), fdm (ArduPlane quadplane model), betaflight,
                      camera_model, scoring, driving, farm, fixedwing, openworld
python/tests/         pytest suite
tools/                training, tuning, benchmarking, evaluation, rendering, CAD
data/                 vehicles, props, tracks, arenas, scenarios, ArduPilot parameters (JSON / .parm)
unreal/AeroSimLab/    UE 5.4 app: AeroSimCore plugin compiles core/src; Slate UI
```

## Scope

The lab has no weapons or combat features. It covers flight, navigation,
racing, driving, agriculture and observation, and it contains no proprietary
code. Everything it copies from a public competition or product is marked as
such in the docs.
