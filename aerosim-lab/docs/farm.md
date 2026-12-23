# Farm world for agricultural robots

A 600 x 600 m farm with row crops, an orchard and a farmstead, a skid-steer
ground robot with the sensors field robots carry, two farm drones, and
Gymnasium environments for all of them. Like the AIGP environments, nothing
here trains a policy: bring your own learner.

Every value is marked **typical** (a common real-world figure, not from one
product or farm), **class estimate** (a guess for a kind of machine) or
**lab choice** (picked for the simulation).

## The world (`data/arenas/farm.json`, made by `tools/farm_world.py`)

| Part | What | Status |
|---|---|---|
| Ground | rolling terrain at 1 m resolution, levelled field sites, a farm road, woodlots | lab choice |
| Corn | 80 x 40 m block, 0.76 m (30-inch) rows running north, 2.2 m tall, closed canopy from 0.9 m up, gaps where plants are missing | row spacing and height typical; layout lab choice |
| Soybeans | 60 x 30 m block, 0.76 m rows, 0.7 m tall, 90 weeds in the inter-rows | typical; weed count lab choice |
| Orchard | 8 rows x 14 apple-style trees, 5.5 m between rows, 3.5 m in the row, 0.9 m trunks, 2-2.8 m canopies, a few missing trees | typical high-density spacing |
| Farmstead | barn, machine shed, two grain bins, house, tractor, sprayer, hay bales | lab choice |
| Hazards | rocks in crop lanes, a fence north of the fields, utility poles along the road | lab choice |
| Soil | ridges under the rows and furrows between them (4 cm), clods (1 cm), wet slippery patches that move each episode | typical scale, lab choice |

`data/farm/farm_layout.json` lists every lane, row, tree, weed and rock, for
building tasks and rewards.

## Watching a field run

![Ground robot travelling under the corn canopy](rows-spectator.jpg)

Call `env.render()` after a reset or step to see the current robot or drone view.
For a larger frame, use `env.robot.camera(960, 540, cinematic=True)["rgb"]` on a robot
or `env.sim.camera(0, width=960, height=540, cinematic=True)["rgb"]` on a drone.

The [spectator renderer](camera.md#spectator-rendering) grows corn and soy plants along
the planted segments. It adds orchard branches, fruit, grass, machinery, barn roofs and
round grain bins. Plants are static and simplify with distance. Physics, lidar, depth,
segmentation and policy observations use the original boxes. A visible gap between
stalks may still count as crop contact. The Unreal app has no farm-specific renderer.

## Ground robot (`aerosim.farm.robot`)

The core simulates aircraft; the ground robot is simulated in Python on top of
the core's terrain, collision and camera (`render_view`, `raycast`,
`sphere_collision`, new in the bindings).

| Preset | Size (L x W x H) | Top speed | For | Status |
|---|---|---|---|---|
| `under_canopy` | 0.54 x 0.32 x 0.35 m, 15 kg | 1.5 m/s | driving between 30-inch rows under the canopy | class estimate |
| `utility` | 1.4 x 1.1 x 0.9 m, 180 kg | 2.2 m/s | orchard alleys, headlands, carrying tools | class estimate |

Physics (kinematic with slip): wheel speeds lag their commands; traction depends
on the surface (tilled soil 0.82, grass 0.9, road 0.97) and drops on wet patches;
skid-steer turns lose part of their turn rate; the body pitches and rolls with
the ground under its four wheels; cross-slopes push it downhill (so furrows keep
it centred); slopes slow it uphill; it tips over past 35 deg (under-canopy) or
28 deg (utility). Touching crop stalks slows it to a third and counts as crop
damage; touching anything else solid ends the episode.

Sensors (rates and noise are class estimates):

| Sensor | Detail |
|---|---|
| RGB camera | 320 x 240 by default, 15 Hz, 90 deg (100 deg on the utility robot), with depth and segmentation for training |
| 2D lidar | 270 deg at 0.5 deg, 0.05-20 m, 1 cm noise, mounted low |
| IMU | specific force and body rates |
| Wheel encoders | wheel surface speed: on soft soil they read more than the real speed, as real encoders do |
| RTK GNSS | 2 cm in the open; float (15-80 cm) under the orchard and corn canopy, with dropouts under the corn |

## Drones

* Scouting: the X500 quadcopter over the fields.
* Spraying: `data/vehicles/ag_sprayer.json`, a 20 L quad sprayer in the class of
  the DJI Agras T25 (32 kg with battery, 52 kg loaded, 1.9 m across). The tank
  adds 1 kg a litre and drains at 6 L/min while the nozzles are open, so the
  drone gets lighter as it sprays. Inertia, rotor thrust, motor lag, drag and
  battery are class estimates; its battery draw is low compared with real
  sprayers, so do not read flight time from it.

## Environments (`aerosim.farm.env`)

| | `FarmRobotEnv` | `FarmDroneEnv` |
|---|---|---|
| Tasks | `row` (one corn lane end to end), `rows` (several lanes with headland turns), `orchard` (alleys), `waypoints` (your own) | `scout` (lawnmower over a field, 6 m over the crop), `spray` (fly the rows 2.5 m over the crop with the nozzles on) |
| Action | forward speed and yaw rate in [-1, 1], 20 Hz | CTBR in [-1, 1] at 100 Hz, plus the spray switch |
| Observations | image, lidar, imu, wheel_odom, gnss, gnss_quality, goal | image, imu, attitude, gps_pos, agl, goal, tank |
| Training-only | `priv_state`, `priv_depth` | `priv_state` |
| Reward (default) | progress to the next waypoint, +5 a waypoint, -0.2 a step in the crop, -10 for a collision or tip-over | progress, +5 a waypoint, +0.2 a metre sprayed on target, small penalty for spraying off target, -10 for a crash |
| `info` | crop damage (m), collisions, tip-over, surface, true pose | tank, metres sprayed, true state |

```python
from aerosim.farm.env import FarmRobotEnv
env = FarmRobotEnv(task="rows")          # under-canopy robot, camera + lidar
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Speed on one core: about 600 robot steps a second without the camera, about 10
a second with it at 320 x 240 (the camera uses all cores; set
`AEROSIM_RENDER_THREADS=1` when running many environments in parallel).

Tests (`python/tests/test_farm.py`) drive a corn lane and the orchard with a
ground-truth controller to show the tasks can be done, and check slip, GNSS
under canopy, crop contact, tip-over and the sprayer's tank.

## Not done

* Plants are boxes; no wind on leaves, no growth stages, no fruit.
* No manipulators (weeding arms, pickers); weeds and trees are there as targets.
* Spray is a switch with a flow rate; there is no droplet or drift model.
* The robot is kinematic with slip, not a full terramechanics model; wheel sinkage
  in mud is not modelled.
* The Unreal app does not show the farm yet.
