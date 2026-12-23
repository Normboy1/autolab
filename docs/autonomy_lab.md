# City braking and Ridgeview flight

**Can a car brake earlier for a pedestrian who steps into traffic without stopping for someone who waits at the curb?** The city experiment compares two planners on the same streets. The [Ridgeview circuit](#ridgeview-circuit) shows how to connect an external Python controller to a simulated aircraft and inspect the resulting flight.

## City braking

![At 1.5 seconds the car is already slowing. The orange lidar track shows a pedestrian moving into the lane.](city-braking.jpg)

In the wet-road example, the predictive planner requests braking at **0.80 s**. The reactive planner waits until **2.00 s** and makes contact at **2.35 s**. The predictive car clears the crossing at **7.30 s**. Pause at 1.5 s and switch planners to see how their speeds diverge while the pedestrian walks.

The example uses seed 5. The [320 scored runs](braking-trials.csv) use city seeds 100 through 119. Each seed pairs the same lane, initial speed and encounter across both planners and both road conditions. Half the trials have reduced tire grip. Each table entry counts completed runs.

| Encounter | Reactive | Predictive | Reactive contacts | Predictive contacts |
|---|---:|---:|---:|---:|
| Pedestrian crosses | 11 / 40 | 39 / 40 | 21 | 0 |
| Lead car brakes | 35 / 40 | 40 / 40 | 5 | 0 |
| Pedestrian waits | 40 / 40 | 40 / 40 | 0 | 0 |
| Clear lane | 40 / 40 | 40 / 40 | 0 | 0 |
| **Total** | **126 / 160** | **159 / 160** | **26** | **0** |

**The one predictive timeout is worth watching.** Select *Replay timeout · seed 116*. On the wet crossing, the car brakes at 1.30 s, stops at 3.60 s, then moves again. At eight seconds it has reached 44.17 m along the lane. The finish is at 44.86 m. The trial fails on progress even though the car avoided contact. The reactive planner also has eight timeouts across the study.

### How to read the results

- The [planner](../python/aerosim/driving/benchmark.py) receives only forward lidar point coordinates, noisy wheel speed and the cruise setting. It clusters returns and associates them between scans. The bumper lidar takes a horizontal scan at 10 Hz with 0.4° spacing, 2.5 cm range noise and 2.5% dropout. The car steps at 20 Hz. The camera is for replay only.
- Both planners brake for an occupied lane. The predictive variant also projects lateral motion for up to three seconds and allows for sudden braking by a lead car. The two changes are evaluated together.
- The evaluator checks scene collisions and ground footprint overlap. A pass requires the car to travel 5 m beyond the encounter, or settle within 8 m behind the braking car for half a second. For that stop, ego speed must be below 0.2 m/s and lead speed below 0.3 m/s. Every run has an eight-second limit.
- The dotted markers show the first acceleration requests below −0.6 m/s². Neither planner crossed that threshold in the waiting or empty-lane controls. The table in the replay reports the median across runs of each run's 95th percentile absolute jerk. Jerk uses a 250 ms moving average of acceleration and excludes collision impulses. For crossing trials the median fell from 23.06 to 7.80 m/s³. Contact ends a run early, so the two sets of jerk measurements cover different durations.

**Scope.** These synthetic encounters use a single straight curb lane, fixed steering and at most one other road user. The test omits occlusions by other traffic, turns, intersections and real sensor data. Its results describe this scenario generator and these two hand-written controllers. [Waymo's account of simulation testing](https://waymo.com/blog/2020/04/off-road-but-not-offline--simulation27/) informed the use of varied scenarios and comfort metrics. This is an independent lab experiment.

## Ridgeview circuit

![Chase camera over the lake with the simulated trajectory, waypoint map, and terrain profile](ridgeview-flight.jpg)

The [nine-waypoint circuit](../data/scenarios/ridgeview_lab.json) took 400.0 simulated seconds with the supplied adapter. The minimum sampled height above ground was 122.3 m. All 2,001 adapter calls returned valid commands. Drag the aircraft view to orbit, switch to *Wing* or *Overhead*, or select a point on the altitude chart to inspect the terrain clearance. The flight log includes every command and fallback.

The simulator uses the lab's [Aerosonde](../data/vehicles/aerosonde.json) at 500 Hz. The swept-wing mesh is an original, unarmed visual stand-in inspired by [Anduril's Fury](https://www.anduril.com/fury). Its shape has no effect on dynamics. The [adapter](../python/aerosim/ridgeview.py) is a local Python interface. A future Shield AI Hivemind integration would need a separate wrapper and testing with an authorized SDK. This project includes neither that SDK nor validated Fury flight data.

### Try a controller

Save the following as `my_adapter.py` in the repository root. It follows the example course and requests a slightly lower airspeed.

```python
from dataclasses import replace
from aerosim.ridgeview import FlightSample, Guidance, lake_circuit

def decide(sample: FlightSample) -> Guidance:
    return replace(lake_circuit(sample), airspeed_mps=24.0)
```

After [building the replay](#reproduce-the-replay), run either command from the repository root. The first writes a separate flight log. The second updates the flight in the existing replay and keeps its city data.

```bash
PYTHONPATH=python:. python tools/autonomy_lab.py --flight-only --out out/flight --adapter my_adapter:decide
PYTHONPATH=python:. python tools/autonomy_lab.py --reuse-city --adapter my_adapter:decide
```

The callback runs every 0.2 simulated seconds. Position, velocity and resolved waypoint use north, east, down coordinates in meters and meters per second. Quaternion order is `w, x, y, z`. Waypoint indices start at zero.

| Command field | Accepted values |
|---|---|
| `sequence` | Integer copied from the current sample |
| `heading_deg` | Clockwise from north, 0 inclusive to 360 exclusive |
| `airspeed_mps` | 20 through 31 |
| `altitude_m` | Up from the local datum, from the pilot's terrain-aware reference (1 cm tolerance) through 650 m |

An exception or invalid response leaves the native mission pilot's current command active for that tick. The next tick retries the callback. Only use trusted modules. They execute in process and a blocking callback pauses simulation indefinitely. The checks do not guarantee clearance for a different trajectory. This interface controls the offline simulation only.

## Reproduce the replay

From the repository root, build the in-tree Python extension using the [quick start](../README.md#quick-start-core-tests-python). Use the same Python environment for CMake and the commands below.

```bash
python -m pip install numpy opencv-python-headless gymnasium pytest
PYTHONPATH=python python -m pytest -q python/tests/test_autonomy_lab.py
PYTHONPATH=python python tools/autonomy_lab.py
```

Open `previews/environments/lab/index.html` in a modern browser. The file embeds the recordings, results and [Three.js runtime](../tools/portfolio/vendor/THREE-LICENSE). The 3D aircraft view needs WebGL 2. The route map and recorded charts remain available without it. For another sample of cities, use `--start-seed 120 --cities 20 --out out/review`.

To rerun the timeout alone without rendering, run this Python snippet with `PYTHONPATH=python` in the same environment.

```python
from aerosim.driving.benchmark import run_case

print(run_case("crossing", seed=116, wet=True, policy="predictive"))
```
