# Bring your own drone

Describe your drone once and the whole lab flies it: the open world, the race tracks, the
classical controllers and their auto-tuner, DAgger and PPO training, the videos.

```bash
export PYTHONPATH=python
.venv/bin/python tools/my_drone.py new my_hex --frame hex_x        # a spec-sheet template to fill in
.venv/bin/python tools/my_drone.py build my_hex.yaml               # -> data/vehicles/my_hex.json, report, flight test
.venv/bin/python tools/train_open_world.py dagger --vehicle my_hex --teacher mpc --out runs/ow_my_hex
```

## 1. Describe it

Any mix of the four inputs works. For each quantity the precedence is: `overrides` > URDF > thrust test > spec sheet > estimate.

### Spec sheet (YAML or JSON)

The spec sheet holds what you know from the parts list:

```yaml
name: my_hex
frame: hex_x                 # quad_x quad_plus hex_x hex_plus octo_x octo_plus y6 x8, or rotors: [...]
wheelbase_mm: 680            # motor-to-motor diagonal (or arm_length_mm)
mass_g: 3400                 # all-up weight
motor: {kv: 400, mass_g: 110, max_power_w: 450}   # or max_thrust_g per motor from the maker's table
prop: {diameter_in: 13, pitch_in: 4.4}
battery: {cells: 6, capacity_mah: 10000, mass_g: 1250}
camera: {width: 640, height: 480, hfov_deg: 90, uptilt_deg: -30}
gains: {max_speed: 12}
```

What you leave out is estimated, and `build` lists the estimates so you know what to measure:

- **Thrust**: KV × cells with a typical prop's coefficients.
- **Inertia**: point masses for the motors on the arms, with the battery and body at the centre.
- **Motor time constant**: from the prop size.
- **Drag**: from the span.
- **Battery**: sized from the mass.

For a layout the named frames don't cover, list the rotors yourself: `rotors: [{position: [x, y, z], spin: 1}, ...]`. Positions are metres from the centre of mass in FRD (x forward, y right, z down). `spin: 1` means counter-clockwise seen from above.

### Thrust-stand data (`thrust_test: motor_test.csv`)

Give one motor + prop, one row per throttle step.

**Columns** are found by name, and the unit is read from the name, so stand exports (RCbenchmark / Tyto style) work as they are:

| Column | Units | Required? |
|---|---|---|
| throttle | 0–1, %, or ESC µs | yes |
| thrust | g, kgf, N, lbf, oz | yes |
| rpm | | optional, recommended |
| current | A | optional |
| voltage | V | optional |
| torque | N·m | optional |
| power | W | optional |

**What you get:**

- Max thrust and rotor speed at full throttle, extrapolated if the test stops short.
- The yaw torque ratio.
- The hover current, for flight time.
- With rpm: a measured static propeller table, which the engine's `table` prop model then uses.

`fit_rms_pct` tells you how well the engine's motor model reproduces your thrust curve. See `data/vehicles/examples/quad7_stand.yaml`; its CSV is illustrative, not a measured motor.

### URDF (`urdf: my_drone.urdf`, or `my_drone.py from-urdf my_drone.urdf --prop-in 10 --cells 4`)

| What | Where it comes from |
|---|---|
| Mass, centre of mass and inertia | Every link's `<inertial>`, with joints at zero |
| Rotors | Continuous/revolute joints named prop / rotor / propeller (`urdf_options: {rotor_pattern: ...}` to change) |
| Spins | RotorS / PX4 Gazebo motor plugins (`turningDirection`), else `cw` / `ccw` in the name, else the joint axis |
| Full motor model, when the plugins are present | `motorConstant`, `maxRotVelocity`, `momentConstant`, `timeConstantUp/Down`, `rotorDragCoefficient` |
| Visuals (meshes, boxes, cylinders) | Kept, posed in the body frame |

The URDF's x forward, y left, z up frame is converted to the lab's FRD frame. Rotor positions end up relative to the real centre of mass, so a nose-heavy airframe loads its front motors harder, in the check and in flight.

Run `xacro` first if your model is a `.xacro`. See `data/vehicles/examples/urdf_quad.yaml`.

### Full vehicle file

You can write the `data/vehicles/*.json` format directly (see `x500.json`). `my_drone.py check my_file.json` validates it.

## 2. Check it: `my_drone.py build` / `check`

**Static report:**

- Thrust-to-weight, and the hover thrust and motor command.
- Each rotor's share of the hover. It catches a centre of mass the rotors cannot hold level.
- Whether the rotors control all four axes. It catches wrong spins.
- Spare roll / pitch / yaw acceleration at hover.
- Hover power, current and time.
- Motor lag.
- Warnings: thrust-to-weight under 1.7, low authority, weak yaw, slow motors.

**Flight test** in the open world, flown with the engine's own controllers (their gains scale with your inertia):

1. Take off to 15 m.
2. Hover: measures position hold, body-rate noise, the motor commands actually needed and the current.
3. Fly a 40 m box.
4. A full-speed dash: speed reached and tilt.
5. A controlled landing.

It prints PASS or FAIL.

The examples:

| example | input | rotors | T/W | hover cmd (pred. / flown) | hover time | check |
|---|---|---|---|---|---|---|
| hex_survey | spec sheet only | 6 | 3.1 | 0.57 / 0.58 | 30–44 min | PASS |
| quad7_stand | thrust-stand CSV | 4 | 6.6 | 0.39 / 0.41 | ~22–28 min | PASS |
| urdf_quad | URDF + Gazebo plugins | 4 | 2.8 | 0.60 / 0.62 (front 0.634, rear 0.604) | ~20 min | PASS |

## 3. Fly and train it

`--vehicle` accepts a name in `data/vehicles` (or `examples/`), a vehicle file, a spec sheet, or a URDF.

### Open world (`tools/train_open_world.py`, `aerosim.openworld`)

```bash
# teach a network from a controller (DAgger): minutes, reliable
.venv/bin/python tools/train_open_world.py dagger --vehicle my_hex --teacher mpc --out runs/ow_my_hex
# reinforcement learning, from scratch or from the DAgger network
.venv/bin/python tools/train_open_world.py ppo --vehicle my_hex --init runs/ow_my_hex/best --freeze-obs-norm --log-std -2 --lr 3e-5 --out runs/ow_my_hex_ppo
# compare on the same missions
.venv/bin/python tools/train_open_world.py eval --vehicle my_hex runs/ow_my_hex/best controller:mpc controller:pid
# chase-camera video with map and HUD
.venv/bin/python tools/train_open_world.py video --vehicle my_hex runs/ow_my_hex/best
```

**Episodes:** each one is a new mission of waypoints 60–200 m apart, 15–60 m above the terrain, somewhere in the 6 × 6 km valley, in breezy weather. The drone takes off from a clear spot, and its mass and motor efficiency are randomised.

**Observation** (`MissionEnv`, 23 numbers):

- GPS position and a noisy velocity.
- The next two waypoints.
- Gravity in the body frame, and the body rates.
- Height above ground.
- The last action.

**Action:** roll / pitch × your drone's tilt limit, a heading step, and thrust with 0 meaning your drone's hover. So the same network shape works for a 1 kg quad and a 9 kg octocopter.

**Controllers:** `run_mission(race, inner, vehicle=...)` flies the same missions. The PID / LQR / MPC racing controllers follow a smooth line through the waypoints, on the engine's attitude loop or on their own inner loops, all built for your drone's rotor layout.

### Auto-tune controllers for your drone

```bash
.venv/bin/python tools/tune_controllers.py mission mpc --vehicle my_hex            # open-world missions
.venv/bin/python tools/tune_controllers.py inner lqr --vehicle my_hex              # attitude loop on the step bench
.venv/bin/python tools/tune_controllers.py race mpc --inner engine --vehicle my_hex  # the race tracks
```

A tuned `best.json` works as a DAgger teacher (`--teacher runs/tune/mission_mpc_on_engine_my_hex/best.json`) and with `controller:<best.json>` in `eval` / `video`.

### Race tracks

These take `--vehicle`:

- `tools/bench_controllers.py`
- `tools/tune_controllers.py race ...`
- `tools/race_video.py controller:... --vehicle my_hex`: the motor panels show your rotor layout and hover line.
- `AigpRaceEnv(vehicle=...)`
- `aerosim.control.runner.run_race(..., vehicle=...)`

The AIGP gates are 1.5 m. A big airframe has to thread them precisely, since the collision radius is the arm plus half a prop.

## Limits

- **Estimates are estimates.** Replace them with measurements as you get them (`overrides:` or the spec keys): thrust from a stand, inertia from CAD or a swing test, the motor time constant from a step on the stand.
- **Motor model:** the engine runs rotor speed linear in the command, with a first-order lag. Real ESCs vary; `fit_rms_pct` shows the size of that error for your motor.
- **Rotors:** fixed-pitch rotors on a rigid frame only. Tilt-rotors, tricopters (servo yaw) and VTOLs are not modelled.
- **Unreal:** the viewer still draws its built-in quad mesh. The URDF visuals are kept in the vehicle file (`visual`) for viewers that load them.
- **Learned policies don't transfer between drones.** The Archer's racing policies were trained on the Archer; train again for yours (that is what the tools are for).

## Fixed-wing aircraft

The tools above build multirotors. For a fixed-wing aircraft designed in CAD (the Kestrel 2.2, a
CadQuery model whose mass, balance and aerodynamics come from the solids), and for the take-off,
survey and landing autopilot that flies it, see [fixed_wing_cad.md](fixed_wing_cad.md).
