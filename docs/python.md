# Python interface

Build (any platform): `cmake --preset release && cmake --build --preset release`, then
`export PYTHONPATH=$PWD/python` (Windows: `set PYTHONPATH=%CD%\python`).  Or
`pip install .` (scikit-build-core builds the module).

```python
import numpy as np
import aerosim

sim = aerosim.Simulation()                       # 500 Hz physics by default
sim.load_scenario("scenarios/racing_aigp.json")  # relative to data/ (or AEROSIM_DATA)

# manual flight: sticks in [-1, 1], throttle 0..1 (alt-hold: 0.5 = hold altitude)
sim.set_mode(0, "althold")
sim.set_input(0, throttle=0.8, pitch=-0.2)
sim.step(500)                                    # 1 s, lock-step
print(sim.state(0)["altitude"], sim.state(0)["rotor_rpm"])

# autonomy: velocity / position setpoints (NED)
sim.set_mode(0, "velocity")
sim.set_setpoint(0, velocity=[4, 0, -0.5], yaw=0.0)

# or drive the motors directly (your own controller / RL policy)
sim.set_actuators(0, [0.6, 0.6, 0.6, 0.6])

# sensors
cam = sim.camera(0, width=160, height=120)       # rgb (H,W,3) uint8, depth (H,W) m, segmentation ids
imu = sim.state(0)["imu_accel"]

# racing
print(sim.race_stats(0))                         # laps, splits, best lap, collisions, missed gates
for e in sim.events():                           # gate_passed, lap_completed, collision, ...
    print(e)

# environment, faults, track editing
sim.set_weather("windy", wind=[5, 2, 0], turbulence=1.5)
sim.set_motor_efficiency(0, 2, 0.6)              # motor 3 loses 40 % thrust
sim.move_gate(0, [-17, -4, -2.5], yaw=0.0)

# recording
tel = sim.telemetry_arrays(0)                    # numpy arrays: t, position, velocity, euler, ...
sim.save_telemetry("flight.jsonl")               # or .csv; replay with sim.replay_sample(0, t)
```

Open world (details in `docs/open_world.md`):

```python
sim.load_scenario("scenarios/general_open_world.json")
sim.terrain_height(900, 900)                     # ground / trees / water height at a point
sim.height_above_ground(0)
pilot = aerosim.WaypointPilot.from_mission(sim, 0)   # the scenario's terrain-following mission
```

MAVLink (details in `docs/mavlink.md`):

```python
px4 = aerosim.Px4Bridge(port=4560, vehicle=1)     # PX4 SITL connects here
px4.wait()
while px4.step(sim): pass                        # lockstep: PX4 sets the motors
gcs = aerosim.GcsLink(remote="127.0.0.1:14550")  # QGroundControl
gcs.update(sim)                                  # after each step: telemetry out, commands in
```

`aerosim.run_race()` flies a racing scenario with the reference gate-following pilot.
`tools/render_previews.py` shows larger examples (3D track, FPV strip, telemetry).
