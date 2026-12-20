# AI Grand Prix match-up

The Anduril AI Grand Prix (AIGP) gives every team the same drone, a simulator
for the virtual rounds and a real drone for the physical ones. The autonomy
code is the team's job. This part of the lab copies what has been published
about that setup, so code written here can move to the official simulator
with as little change as possible.

Everything below is marked **published** (in an official AIGP document),
**reported** (in a team's public write-up or code) or **guess** (chosen by the
lab where nothing public exists). When official material for Season 2 appears,
check the guesses first.

## Sources

* Official technical spec VADR-TS-002, issue 00.02 (May 2026), theaigrandprix.com
* AIGP website: rules pages, Season 1 results, Season 2 announcement
* Public team repositories and write-ups from Season 1 virtual qualifier 2
  (VQ2) and the physical qualifier (PQ), for example on GitHub:
  click-b8/AI-GrandPrix-, jhk-a1/ai-grand-prix-work-2, bojro/aigp-sim,
  Etienne-Sasenarine/AI-Grand-Prix
* A Drone Champions League (DCL) article on the physical qualifier

## What matches

| Item | Lab | Status |
|---|---|---|
| Link | MAVLink 2 over UDP | published |
| Sim sends | HEARTBEAT, ATTITUDE, HIGHRES_IMU, TIMESYNC; never position or GPS | published |
| Client sends | HEARTBEAT (at least 2 Hz), SET_ATTITUDE_TARGET, SET_POSITION_TARGET_LOCAL_NED (each under 100 Hz) | published |
| MAVLink port | UDP 14550 | reported |
| IMU rate | HIGHRES_IMU at 200 Hz | reported |
| Command style | collective thrust + body rates (CTBR), or attitude + thrust | CTBR reported, both allowed by the spec |
| Camera | 640x360, 30 Hz, fx = fy = 320, cx = 320, cy = 180, tilted up 20 deg, at the body origin | published (the spec says "VFoV 90" but those intrinsics give 90 deg horizontal; the lab uses the intrinsics) |
| Video | JPEG frames in UDP chunks on port 5600, 24-byte header: frame_id u32, chunk_id u16, total_chunks u16, jpeg_size u32, payload_size u32, sim_time_ns u64 | published; byte order little-endian is a **guess**; VQ2 teams report H.264 in that round |
| Gates | 2.7 m outer, 1.5 m opening, 0.26 m deep | published |
| Gate colour | orange, sRGB about (249, 61, 11), with orange walls and floor marks nearby | reported (VQ2) |
| Run cap | 8 minutes | published |
| Physics rate | official 120 Hz; the lab runs 500 Hz | published; lab differs |
| Drone | Neros Archer B2: 1.745 kg, 8-inch props, Betaflight 4.4.3 on an H743, Jetson Orin NX, IMX477 camera at 30 fps tilted 20 deg | reported (PQ) |
| Chassis | 280 x 280 x 160 mm | published |
| Thrust-to-weight 3.5, inertia, motor lag, drag | `data/vehicles/aigp_archer.json` | **guess**; Neros has not published them |

### Tracks

* `aigp_vq2_style.json`: 15 gates, point to point, about 243 m, in a 100 x 54 m
  hall with orange wall panels, floor markings and pillars. Teams describe the
  VQ2 course this way; its exact coordinates are not public, so the layout is
  a **reconstruction**.
* `aigp_pq_hall.json`: the physical-qualifier format: 10 gates with gate 9 a
  stacked double gate (fly the lower one, then turn and fly the upper one back,
  11 crossings a lap), 2 laps, closest gates 7.54 m apart. The organizers gave
  teams a coordinate table at the event; the lab's layout matches the reported
  format, not that table.
* `aerosim.aigp.courses.random_course(seed)`: endless new courses with the same
  rules (1.5 m openings, at least 7.5 m apart, turns up to 110 deg, heights
  1.6 to 4.8 m, some stacked doubles, loops and point to point).

Season 2 will be held outside the US. Its venue, course and any new sensors
(Neros has said it may open the flight controller and add cameras) are not
published yet.

## Training environments (`aerosim.aigp.env`)

Two Gymnasium environments for your own learner (Stable-Baselines3, CleanRL,
RLlib or plain PyTorch). The lab trains nothing itself.

| | `AigpRaceEnv` | `OpenWorldNavEnv` |
|---|---|---|
| World | VQ-style hall; random AIGP-style course each reset, or a track file | 6 x 6 km open world: terrain, town, roads, forests, lakes, turbines, power lines, wind |
| Drone | Archer-like AIGP drone | X500 by default (any lab multirotor) |
| Policy sees | image 640x360 RGB at 30 Hz, IMU, attitude quaternion, gate table, next-gate one-hot, image age | image, IMU, attitude, baro altitude, height above ground, next waypoint, GPS position (or none with `gps=False`) |
| Policy sends | CTBR (roll, pitch, yaw rate, thrust) or attitude + thrust, in [-1, 1], at 100 Hz | same |
| Training-only extras | `priv_state`, `priv_depth`, `priv_mask` (gate pixels) | `priv_state` |
| Randomized per reset | course, drone mass +-10 %, each motor +-6 %, start +-0.5 m and +-10 deg | start spot, heading, waypoints (60-200 m legs, 15-60 m above ground) |
| Default reward | progress to the next gate, +10 a gate, -10 a crash (pass `reward_fn` to change) | progress to the next waypoint, +10 a waypoint, -10 a crash |

```python
from aerosim.aigp.env import AigpRaceEnv
env = AigpRaceEnv()                       # camera, CTBR, random course each reset
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Speed on one CPU core: about 10,000 steps a second with `image_mode="none"`
and 25-30 steps a second with the camera (the CPU ray-caster takes about 0.1 s
a frame). Run many environments in parallel (for example SB3's SubprocVecEnv),
or start from state and add vision later. Everything named `priv_*` is not
available in the competition: leave it out of the policy you deploy, or use it
only for a teacher, a critic or auxiliary losses.

Hover thrust on the Archer-like drone is about 0.29, so action[3] = -0.43.

## The reference flyer (`python/aerosim/aigp/`)

A non-learned camera-only stack, kept as a baseline and a working example of
the interface: it uses only what the competition gives.

It uses only what a team gets: attitude, IMU, the camera and the gate table.

| Module | Job |
|---|---|
| `vision.py` | finds orange square rings, takes the opening's four corners, PnP (IPPE_SQUARE) for range and facing |
| `estimator.py` | Kalman filter on position and velocity, driven by the IMU, corrected by gate sightings against the gate table, with frame-latency compensation |
| `pilot.py` | gate-to-gate guidance: speed from the next turn, lateral speed limits, a reposition move for stacked gates, repulsion from other gate frames |
| `racer.py` | ties them together; `command()` returns attitude + thrust or CTBR |
| `links.py` | runs a racer inside the lab (in-process), with the real camera or ideal sightings |
| `server.py` | serves a lab race over the AIGP protocol (MAVLink + JPEG video) |
| `client.py` | the team side of that protocol; point it at the lab server or the official sim |

Estimator rules that made camera-only flying work (each fixed a crash seen in testing):

* ignore sightings closer than 3 m (the gate fills the frame) or farther than 20 m
* ignore sightings from more than about 45 deg off a gate's axis: the 0.26 m deep
  frame hides part of the opening and PnP reads a farther gate
* only sightings under 10 m correct velocity, and by at most 0.15 m/s each
* reject a sighting more than 0.8 m + 6 % of range from where the filter
  expects it, unless the last good one was over 3 s ago
* a gate looks the same from both sides, so match the axis, not the direction;
  the gate just passed stays a candidate (needed for the stacked double gate)

Detector and pilot changes that cut crashes on new courses:

* search the orange mask twice, as is and after a 9x9 opening: thin far gates and
  panels seen through a near gate's opening touch its inner edge and break up the
  hole; the opening removes them and the near gate's thick bars survive
* approach each gate along its axis, removing the sideways offset by 3 m before
  the plane, instead of chasing an aim point: chasing made the drone cut in at an
  angle and clip a post

Tried and left off: steering on the raw sighting of the target gate close in
(`Racer.servo`), treating the target's own frame as an obstacle, and trusting
sightings down to 2 m. Each made more courses crash.

## Results (lab, December 2026)

| Run | Result |
|---|---|
| Reference flyer, PQ-style hall course, camera only | 2 laps in 63.94 s. The real PQ best was 65.93 s for two laps on a different course |
| Reference flyer, VQ2-style course, camera only | finished in 33.90 s |
| Reference flyer, 30 random courses, ideal gate sightings | 29/30 finished |
| Reference flyer, random courses, camera only | 17/30 before the detector and approach fixes; a partial rerun after them finished 10 of 12 (stopped when training moved to you) |

`tools/aigp_eval.py` scores the reference flyer on random courses; use it as a
pattern for scoring your own policy.

## Running it

```bash
pip install opencv-python-headless pymavlink gymnasium
# in-process, camera only
PYTHONPATH=python python -c "
import json, aerosim
from aerosim.aigp import racer, links, vision
t = json.load(open('data/tracks/aigp_pq_hall.json'))
s = aerosim.Simulation(); s.load_scenario('scenarios/racing_aigp_pq.json')
print(links.SimLink(s, camera='render').run(racer.Racer(t, detector=vision.GateDetector())))"

# over the AIGP protocol, two terminals
PYTHONPATH=python python -m aerosim.aigp.server --scenario scenarios/racing_aigp_pq.json --rate 0.25
PYTHONPATH=python python -m aerosim.aigp.client --track data/tracks/aigp_pq_hall.json

# score the reference flyer on random courses; draw the pictures
PYTHONPATH=python python tools/aigp_eval.py --camera render --seeds 0 30 --out eval.json
PYTHONPATH=python python tools/render_aigp_previews.py --out previews
```

`--rate 0.25` runs the server at a quarter of real time because the lab
renders the camera on the CPU (about 0.1 s a frame). Every message carries sim
time, so the client sees a consistent clock either way.

To use your own code, replace `Racer` with any object that has `on_attitude`,
`on_imu`, `on_frame` and `command`. To try the official sim, run the client
with its address; the guesses above (who opens port 14550 first, the header
byte order) are the likely places to adjust.

## Not done

* Not tested against the official AIGP simulator (the lab has no copy).
* No H.264 video path (VQ2 used it); JPEG only.
* SET_POSITION_TARGET_LOCAL_NED is served with the lab's position and
  velocity controllers, which may not behave like the official ones.
* The physical drone's Betaflight/MSP interface is not modelled; Elodin
  publishes a Betaflight SITL harness for that.
* Unreal: the new tracks load through the same JSON files, but the Unreal app
  was not rebuilt or checked for this round.
