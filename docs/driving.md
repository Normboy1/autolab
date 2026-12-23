# Autonomous driving environments

Two Gymnasium environments for self-driving cars in a generated city, the same in every way
except the sensors:

| Env | Sensors |
|---|---|
| `LidarVisionDrivingEnv` | front camera + 32-beam spinning roof lidar |
| `VisionDrivingEnv` | three front cameras (front, front-left, front-right), no lidar |

Both also give wheel speed, IMU, steering angle, noisy GNSS and compass, and the route ahead.
Nothing here trains: plug in your own learner, as with the drone and farm envs.

```python
from aerosim.driving import LidarVisionDrivingEnv, VisionDrivingEnv
env = VisionDrivingEnv(task="pedestrian", camera_effects=True)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([steer, accel])   # both in [-1, 1]
```

## Watching a drive

The [city braking experiment](autonomy_lab.md#city-braking) compares matched
drives with synchronized camera, bumper lidar and speed traces. The report
includes wet and dry results and an example that misses the time limit.

![Cinematic chase camera passing oncoming traffic on a wet street](city-spectator.jpg)

After reset, call `env.render()` for the lower, offset chase camera. Choose `view="high"`
for the raised camera, or use a sensor name such as `"front"`, `"front_left"`,
`"front_right"` or `"rear"`. These calls capture the current pose without taking a step.

```python
chase = env.render(960, 540)
windshield = env.render(960, 540, view="front")
reference = env.render(960, 540, view="front", cinematic=False)
```

The [spectator renderer](camera.md#spectator-rendering) adds car bodies, glass, wheels,
pedestrians, street lighting, storefronts and wet pavement. The cars move with traffic.
Lights on the cars are decorative. The intersection signals follow the city signal plan.
Keep using the observation returned by `reset()` or `step()` for training with the
configured sensor noise and frame rate.

## The world

* **City** (`aerosim.driving.city.City`): a 4 x 4 grid of two-way streets, about 330 x 330 m,
  rebuilt from a new seed every reset (block sizes, buildings, parks, trees, signal offsets).
  East-west avenues and one north-south avenue have two lanes each way; other streets one.
  3.5 m lanes, 4 m sidewalks, rounded kerbs, double yellow centre lines, dashed lane dividers,
  edge lines, zebra crosswalks and stop lines on every leg, buildings 7 to 60 m tall, parks,
  street trees, and a ring of buildings around the outside.
* **Road paint** is a new engine feature: flat coloured polygons on the ground that the camera
  renders and the lidar hits. Segmentation and lidar report painted ground as object id
  `-10 - kind` (0 road, 1 sidewalk, 2 white line, 3 yellow line, 4 crosswalk, 5 stop line, 6 park).
* **Signals**: every 3- and 4-way intersection has a fixed-time two-phase signal (18 s green,
  3 s yellow, 2 s all red per phase) with its own offset. Heads hang over the far side of the
  intersection and their lamps change colour in the camera image.
* **Traffic** (`aerosim.driving.traffic`): 14 cars by default follow the lane graph with the
  Intelligent Driver Model: they keep a time gap to whatever is on their path (cars, the ego
  car, pedestrians), stop for red and for yellow when they can, yield before turning left, and
  turn at random. 18 pedestrians walk the sidewalks and cross at crosswalks with the walk
  signal. They are moving scene objects (another new engine feature), so cameras see them,
  the lidar hits them and the car can hit them.

## The car

A mid-size sedan (`aerosim.driving.car`): single-track model with tyre slip and friction
limits above walking pace, kinematic below it, steering rate limit and lag, engine power limit,
brakes to about 0.9 g, drag and rolling resistance, no reverse. Grip drops on wet roads.
Collision is checked against every solid object. Values are typical of the class, not one model.

## Sensors

| Sensor | Default |
|---|---|
| Cameras | 320 x 240 at 10 Hz, 90 deg, on the roof front; front-left and front-right turned 55 deg; a rear camera is defined too. Any size: `image_size=(w, h)`. Optional real-camera model: `camera_effects=True` (see docs/camera.md) |
| Lidar | 32 beams from -25 to +15 deg, 0.4 deg columns (900), 10 Hz, 1 to 100 m, 2 cm noise, 2% dropouts. Each column fires from where the car is at that moment and is reported in that moment's sensor frame, so a scan taken while moving is skewed as on a real car. Intensity depends on what was hit (lane paint and signal lamps are bright, asphalt dark). Change it with `lidar_spec=LidarSpec(...)` |
| Wheel speed, IMU, steering angle | every step |
| GNSS, compass | about 1 m of noise plus a per-episode bias; 2 deg compass noise |

## Tasks

| `task` | What happens |
|---|---|
| `route` | drive a random route of 250 to 700 m through signalised intersections in traffic |
| `pedestrian` | the same, and a pedestrian steps off the kerb into the car's path mid-block |
| `lead_brake` | the same, and the car ahead brakes hard without warning, then drives on |

Action: `[steer, accel]` in [-1, 1]: road-wheel angle as a share of full lock (33 deg), and
acceleration as a share of full throttle (+) or full braking (-), at 20 Hz.

Observation keys are listed in `aerosim/driving/env.py`. Besides the sensors, `route` gives the
next 10 route points 5 m apart (what a navigation unit gives after matching the car to its
map) and `command` the manoeuvre at the next intersection (follow, left, straight, right) with
its distance. Ground truth for training is under `priv_*` and off unless asked for:
`privileged=("state", "signal", "objects", "depth", "segmentation")`.

## Reward, infractions, score

Reward: 0.1 per metre of route progress, a small penalty for being off the route centre, and
penalties for infractions; +10 for finishing. Infractions end the episode where a real test
would (any collision, more than 6 m off the route, standing still for 40 s); a red light or
wheels on the sidewalk are recorded and penalised without ending it. At the end,
`info["driving"]` gives route completion, every infraction with time and place, and a driving
score: completion times a factor per infraction (0.5 pedestrian, 0.6 vehicle, 0.65 static
object, 0.7 red light, 0.8 off road), in the manner of the CARLA leaderboard.

## Checks

`python/tests/test_driving.py` (13 s): lane graph and paint (every turn path keeps the car's
width on asphalt, lanes keep right of the centre line), the signal plan never shows two
greens, car dynamics (0 to 100 km/h in about 10 s, braking near 0.9 g, kinematic turning
circle at walking pace, wet-road understeer within friction), lidar geometry and intensity,
lidar skew while moving (1 m at 20 m/s and 10 Hz, as expected), both envs' spaces and a
clean drive by a reference driver on ground truth, the pedestrian and hard-braking hazards
(a driver that ignores them hits them; one that watches finishes clean), and red-light
detection. Both envs pass Gymnasium's `check_env`.

`tools/driving_world.py` writes one city as `data/arenas/driving_city.json` and its lane graph
as `data/driving/city_lanes.json` for other tools. The Unreal app does not draw ground paint
or moving objects yet.
