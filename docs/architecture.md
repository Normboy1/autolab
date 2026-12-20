# Architecture

```
                         +-----------------------------------------------+
                         |              data/ (JSON)                     |
                         |  vehicles  tracks  arenas  scenarios  props   |
                         +-----------------------+-----------------------+
                                                 |
 +------------------------------------------------v-------------------------------------------------+
 |  core/  libaerosim  (C++20, Eigen, nlohmann/json; no Unreal, no GPU, no CUDA)                     |
 |                                                                                                   |
 |  SimClock ---- fixed timestep, pause, time scale, frame-rate independent                         |
 |  RigidBody --- 6-DOF RK4 (Newton + Euler with full inertia tensor)                               |
 |  Environment - ISA atmosphere, wind + Gauss-Markov turbulence, weather presets, sun              |
 |  Propulsion -- motor lag, propellers (ideal / measured UIUC table / momentum), LiPo battery       |
 |  Vehicles ---- Multirotor (any rotor layout, rotor drag)  |  FixedWing (Beard & McLain aero+stall)|
 |  Control ----- multirotor rate/angle/alt-hold/velocity/position  |  fixed-wing manual/stab/autop. |
 |  Sensors ----- IMU, GPS (latency, drift), baro, mag, RGB/depth/segmentation camera (CPU)         |
 |  Terrain ----- open-world heightfield: hills, lakes, forest canopy, fields, roads, levelled sites  |
 |  Scene ------- oriented boxes: collision (sphere-OBB) + ray casting; arena / airfield / town gens. |
 |  Racing ------ gates, ordered checkpoints, direction, laps, splits, collisions, DNF, stats        |
 |  Telemetry --- frames, JSONL / CSV writer + loader, interpolated replay                          |
 |  Simulation -- ties it together; both modes (General, Racing) are one class                      |
 |  MAVLink ----- v2 codec, PX4 SITL lockstep bridge (TCP), ground-station link (UDP)                |
 +-------+---------------------------+-------------------------------+-----------------------------+
         |                           |                               |
  apps/headless               python/ (pybind11)            unreal/AeroSimLab (UE 5.4)
  aerosim-headless            import aerosim                  AeroSimCore plugin compiles core/src
  CI, batch runs, frames      experiments, RL, analysis       AeroSimWorld actor: steps the core on
                                                              the fixed clock, mirrors the scene,
                                                              drives vehicle pawns; Slate UI;
                                                              Enhanced Input; scene captures
```

Design rules

* **One engine.** Every front-end calls `aerosim::Simulation`. Racing and general
  aerospace are two configurations of the same object (`SimMode`), so a vehicle,
  sensor or controller added once works everywhere.
* **The core owns physics, collisions and rules.** Unreal never runs Chaos physics on
  the vehicles; it renders what the core says. A headless run and a GUI run of the
  same scenario and seed produce the same trajectory.
* **Determinism.** Fixed step, per-subsystem seeded RNG streams (our own generator,
  not `std::` distributions, which differ between standard libraries).
* **Frames.** NED world, FRD body, metres, radians. Unreal conversion lives in one
  header (`AeroSimConversions.h`): `UE = 100 * (n, e, -d)`, quaternion
  `(w, x, y, z) -> (w, -x, -y, z)`.
* **Errors don't cross the boundary.** Loaders throw internally;
  `Simulation::load_scenario_*` returns `false` and a message, so Unreal (and
  Python, which raises `RuntimeError`) never see a C++ exception.

Validation

* `test_vehicles`: the multirotor model reproduces the original Python **flightsim**
  trajectories (ideal rotors, and the X500 with the measured UIUC prop table and rotor
  drag) to about 1e-14 m.
* Free fall vs. the analytic solution; torque-free tumbling conserves angular momentum
  and energy; ISA and turbulence statistics.
* Controllers: alt-hold in wind, position mode, rate tracking, fixed-wing altitude /
  airspeed / course hold, runway take-off.
* Sensors, scene ray casting, camera depth and segmentation, racing rules, scenario
  loading, determinism and reset, telemetry round trip, a full 3-lap race.
* `test_terrain`: deterministic generation, level sites, lakes, road grades, terrain
  ray casts, landing on slopes, water and tree crashes, the camera's segmentation, every
  building standing on the ground, and ten minutes of the open-world missions.
* `test_mavlink`: every MAVLink message byte for byte against pymavlink, the parser on
  damaged streams, PX4 lockstep in closed loop over TCP, and a ground station that takes
  off, flies to a point and lands the X500 over UDP (see `docs/mavlink.md`).
