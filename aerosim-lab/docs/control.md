# Classical control: PID, LQR and MPC, tuned, benchmarked and distilled

`python/aerosim/control/` flies the race with model-based controllers at two levels:

```
 racing line (planner.py) ──► racing controller (racing.py) ──► attitude + thrust ──► inner loop (inner.py) ──► 4 motors
   spline through gates        pid | lqr | mpc, 100 Hz                                engine | pid | lqr | mpc, 500 Hz
```

- **Racing level**: follow a time-parameterised racing line with a PID, LQR or MPC on position and velocity. The output is the attitude and collective thrust, the same thing a policy or MAVLink `SET_ATTITUDE_TARGET` sends.
- **Inner level**: track that attitude and thrust by commanding the four motors directly (`set_actuators`). The alternative, `engine`, is the simulator's own attitude controller, which is what you get over MAVLink.

Every racing controller works on every inner loop, so there are 3 × 4 combinations.

## The pieces

| file | what |
|---|---|
| `model.py` | `QuadModel` from the vehicle file: mass, inertia, quad-X mixing matrix, motor lag, thrust curve (`T = fmax · 0.98 · u²`, hover u ≈ 0.54). It also has a mixer that keeps roll/pitch before collective before yaw, the quaternion and attitude-error maths, and `accel_to_attitude` (desired acceleration + heading → attitude + thrust, tilt-limited). |
| `planner.py` | `RacingLine`: a cubic spline through an approach point, the centre and an exit point of every gate (all laps). It has a speed profile limited by `v_max`, lateral acceleration `a_lat` and accelerate/brake limits (forward–backward pass). Provides `project(p)` and `ref(s)`. |
| `racing.py` | `RacePID`: PD + integral on position error, with acceleration feed-forward. `RaceLQR`: per-axis discrete LQR on [position error, velocity error, integral]. `RaceMPC`: point-mass MPC in OSQP over 15 × 50 ms, with an octagonal tilt constraint and penalties on acceleration and jerk. All three share drag feed-forward, a lead along the line and yaw toward the line ahead. |
| `inner.py` | `PIDInner`: cascaded attitude P → rate PID with a filtered D-term. `LQRInner`: per axis, state [angle error, rate, angular acceleration] including the motor lag, with the measured acceleration taken from rotor speeds; discrete Riccati at 500 Hz. `MPCInner`: OSQP over 12 × 6 ms; state [attitude error, rates, 4 rotor thrusts with lag]; inputs are per-motor thrust commands with hard 0..fmax bounds. |
| `bench.py` | Attitude step bench: hover in the VQ2 hall and fly ±25° roll/pitch steps, ±45° yaw and a combined step. A shared altitude hold sets the collective. Reports tilt and yaw error, settling time, saturation and drift. |
| `runner.py` | `run_race(race, inner, track, seed, randomize, race_params, inner_params)`: one race; returns finished, time, gates, line-tracking error, saturation. |
| `teacher.py` | `ControllerTeacher`: maps a controller's command into the policies' 4-vector action, for DAgger. `ControllerPolicy`: lets a controller be flown by the policy tools as `controller:<spec>`. |

```python
from aerosim.control.runner import run_race
run_race("mpc", "lqr", track="vq2", seed=0)                     # defaults
run_race("pid", "engine", race_params={"v_max": 11, "kp_xy": 5})
```

## Auto-tuning ("training" the gains): `tools/tune_controllers.py`

The tuner uses CMA-ES over each controller's gains or weights. For the racing level it also tunes the racing line (`v_max`, `a_lat`, `a_acc`, `a_brake`, approach/exit distances, tilt limit, drag feed-forward, lead, yaw look-ahead). Parameters that span decades are searched on a log scale.

Each candidate flies the same episodes in parallel: the nominal drone plus randomised ones (mass, motor efficiency, start pose).

- **Race cost**: race time + 3 × RMS distance from the line. A DNF costs 60 + 3 per missed gate.
- **Inner cost**: `bench.score`. It is mostly tilt tracking and settling, plus some yaw, drift and saturation. A crash costs 1000.

```bash
export PYTHONPATH=python
.venv/bin/python tools/tune_controllers.py inner lqr                       # -> runs/tune/inner_lqr/best.json
.venv/bin/python tools/tune_controllers.py race mpc --inner engine         # -> runs/tune/race_mpc_on_engine/best.json
.venv/bin/python tools/tune_controllers.py race pid --inner runs/tune/inner_pid/best.json --out runs/tune/race_pid_on_tuned_pid
.venv/bin/python tools/tune_controllers.py race mpc --inner engine --max-tilt 40   # a teacher for DAgger (see below)
```

Options: `--iters`, `--popsize`, `--episodes`, `--sigma`, `--workers`, `--track`. Each run writes `history.jsonl` and `best.json`, which holds the parameters, the cost and every episode of the best candidate.

A `best.json` can be passed anywhere a controller name is accepted.

## Benchmark against the learned policies: `tools/bench_controllers.py`

```bash
.venv/bin/python tools/bench_controllers.py --episodes 12          # defaults + everything in runs/tune + policies + reference
.venv/bin/python tools/bench_controllers.py --entry mpc:engine --entry runs/tune/race_mpc_on_engine/best.json:engine \
    --entry policy:runs/race_bc/best --entry reference
```

Every entry flies the same drones. Seed 0 is nominal; the other seeds are randomised. Every entry gets the true state.

The script writes `runs/bench/bench.md`, `bench.json` and `bench.png`: finish rate, mean, best and nominal time, line-tracking error and failure reasons.

## Teach a neural network: DAgger with a controller as the teacher

```bash
.venv/bin/python tools/bc_race.py --teacher runs/tune/race_mpc_on_engine_tilt40/best.json --out runs/race_bc_mpc
```

The student sees only what a deployed policy sees: the 25-number observation, with estimator noise. It is trained to reproduce the controller's action, labelled on the states the student itself visits.

The policies' attitude action spans ±40° of tilt. A teacher should therefore be tuned with `--max-tilt 40`; `ControllerTeacher` clips to that limit anyway.

The result is a normal SB3 policy directory. `eval_policy.py`, `race_video.py`, `race_mavlink.py`, and PPO fine-tuning all work on it.

## Flying a controller with the policy tools and over MAVLink

```bash
.venv/bin/python tools/race_video.py controller:runs/tune/race_mpc_on_engine/best.json      # -> runs/controllers/*.mp4
.venv/bin/python tools/race_mavlink.py controller:runs/tune/race_mpc_on_engine/best.json
```

Over MAVLink the controller sees the client's state estimate, not the truth. It sends `SET_ATTITUDE_TARGET` (attitude + thrust), so it runs on the engine's attitude loop.

## Notes

- The bench reports tilt and yaw error separately. On the 90° yaw swing even the engine's own controller overshoots by about 20°, so a single combined error hid the roll/pitch behaviour.
- The bench gives every controller the same altitude hold on the collective. With a fixed hover thrust, a randomised (heavier) drone sinks about 3 m whatever the attitude controller does.
- The thrust curve has a 0.98 factor. Without it, the open-loop collective of the inner loops sank about 3 m over the bench.
