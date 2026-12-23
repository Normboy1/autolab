# Train and test a waypoint policy

Use Python 3.11 or later from a source checkout. The demo uses the rig, meshes and reference
controller in this repository. All training and rendering run locally.

![Alpha on its pad at the alpine airfield with the perimeter survey ready to fly](alpine-dusk.jpg)

## Fly the first route

```bash
python3.11 -m flightsim world worlds/demo.toml
```

1. Open [the viewer](http://127.0.0.1:8080). Select **Alpha**. Click **Map** to inspect the five survey waypoints.
2. Click **Run mission**. Guidance waits for sensor initialization, arms, climbs and sends position commands.
   If paused, press Space. Watch the path and event log. **Stop mission** commands a hold in flight or disarms on the ground.
3. Try **Draw route**. Each click adds a waypoint at the altitude set in the panel. Undo a point, finish with **Done** or Enter, or press Esc to cancel. Review the plan before launching.
4. Try **FPV** for a body-mounted view. **Follow** tracks the selected aircraft. Drag to orbit and scroll to zoom.
5. Use **Reset vehicle** to return to the original spawn with a new battery, estimator and controller. Other vehicles and the shared wind clock keep running. Recreate the world from its seed for exact replay.

The visual terrain, buildings, trees and vehicles have no collision geometry in the live simulator.
Ground contact uses a flat plane. The FPV view is for the operator. The learning example receives numerical state.

## Learn a speed limit

Open **Training** and choose **Start training**. Training uses isolated X500 worlds with the bundled
reference controller. It can run while the displayed world is paused. The selected vehicle and its
current faults are independent of the training runs.

By default the search samples eight pairs of weights with a seeded random generator. The baseline
uses a constant 8 m/s limit. Each candidate and the baseline fly identical approaches to
`[18, -6, 5]` and `[18, 6, 5]` metres in mean wind `[2, 1, 0]` m/s with turbulence. The highest
mean reward among candidates selects the policy. Two final flights compare it against the baseline
at a new waypoint `[16, 9, 5]` with a different seed and wind `[-1, 3, 0]`. Look at the completion
status and both scores. The trained policy can lose. A single validation case cannot establish robustness.

Choose **Use policy in flight** to load the learned weights into the Flight panel, select a one-waypoint
approach at 5 m and set the speed cap to 8 m/s. Click **Run mission** to fly it in the current wind.
You can switch to other routes or back to constant guidance. **Export** saves the best weights as JSON.
**Import** accepts the same two fields, `gain` and `brake`, from a local file. Export results before
closing the server or starting another search.

### Program the policy in Python

Run the same trainer without the viewer, or send the result to a running simulator.

```bash
python3.11 examples/world_client/train_approach.py --seed 1 --out runs/approach.json
python3.11 examples/world_client/train_approach.py --seed 2 --candidates 12 --fly alpha
```

To replace the speed policy with your own algorithm, use the dependency-free
[`NavigationEnv`](../flightsim/world/training.py). It has a Gym-style interface and runs as fast as the CPU permits.
The following example uses the exported weights. Replace the line computing the action to try a different policy.

```python
import json
from pathlib import Path

from flightsim.world.navigation import ApproachPolicy
from flightsim.world.training import NavigationEnv

policy = ApproachPolicy(**json.loads(Path("runs/approach.json").read_text()))
with NavigationEnv(waypoints=[[16, 9, 5]], speed=8, wind=(-1, 3, 0)) as env:
    obs, info = env.reset(seed=3)
    while True:
        action = min(env.speed, policy(obs))
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print(info["status"], info["score"], info["elapsed"])
            break
```

- **Observation** contains north, east and altitude errors (target minus vehicle, metres) followed by
  north, east and upward velocity (m/s). It uses simulator truth. The underlying autopilot still runs
  on simulated sensors.
- **Action** is the horizontal speed limit from 0.5 m/s to the configured cap. Every step advances 0.25 s.
  The supplied policy multiplies horizontal distance by `gain` and subtracts closing speed times `brake`.
- **Reward** credits the decrease in 3D distance. Each interval costs
  `dt * (1 + 0.1 * speed² / (1 + distance))`. Each waypoint earns 10 points within 1.5 m at up to
  1.5 m/s. A timeout, crash, controller failure or failsafe incurs a 25 point penalty.
- **Episode** starts with an automatic climb on reset. Timeouts set `truncated`. Reaching the last
  waypoint or failing sets `terminated`. Inspect `info["status"]` to distinguish outcomes.
  Use `env.world.fault("learner", {"type": "gps_dropout"})` after reset to test loss of navigation.

## Program the flight software

The speed policy runs above the flight controller. To change the motor logic or estimator, start with
[the reference controller](../examples/reference_fsw/fsw.py) or [the C example](../examples/c_fsw/hover_fsw.c).
The [protocol](protocol.md) describes the initialization message, sensor packets and four motor outputs.

In **Systems**, enter a controller spec and click **Restart with controller**. For the demo, try
`py:../examples/reference_fsw/fsw.py:ReferenceFSW`. File paths for Python controllers are relative to
the world file. Executable commands such as `cmd:./build/autopilot` run from the server's working directory.
Use `tcp:127.0.0.1:5760` for an existing protocol server. An empty field restores the world default.
Use trusted controllers only. Python files and commands execute on the simulator host.

Automatic routes require support for `arm`, `takeoff`, `goto`, `hold` and `disarm`. Use manual commands
or a scripted scenario for controllers with a narrower interface. The Systems panel shows sensor ages,
GNSS fix status, motor commands, faults and telemetry history. Compare a clean flight with a fault run.
For repeatable pass/fail checks after tuning, run the [scenario suite](scenarios.md).
