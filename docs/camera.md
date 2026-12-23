# Real-camera model

The lab's renderer gives a perfect picture: taken in an instant, every row at once, no noise,
no lens, delivered the moment it is taken. A drone camera does none of that, and a policy that
only ever saw perfect pictures tends to fall apart on real ones. `aerosim.camera_model` turns
rendered frames into what a camera delivers, and can draw a different camera every episode.

| Effect | What it does | Parameter(s) |
|---|---|---|
| Motion blur | Averages the view over the exposure while the drone turns and moves. Turning is exact; moving uses the rendered depth, so near things smear more than far ones | `exposure_s`, `blur_samples` |
| Rolling shutter | Each row is read a little later than the one above, so fast turns lean and bend vertical edges | `readout_s` (0 = global shutter) |
| Auto exposure and gain | Brings the picture towards mid grey: longer exposure first (more blur), then analog gain (more noise) once exposure is maxed | `auto_exposure`, `ae_target`, `ae_speed`, `exposure_min_s`, `exposure_max_s`, `gain_max`, `scene_brightness` |
| Sensor noise | Poisson-Gaussian, in linear light, growing with gain | `shot_noise`, `read_noise` |
| Colour | White-balance error per channel | `white_balance` |
| Vignetting | Corners darker than the middle (cos^4 falloff) | `vignetting` |
| Lens | Radial distortion, OpenCV k1/k2 model. Off by default because the AIGP camera is published as a pinhole | `k1`, `k2` |
| Mount error | The camera sits a little rolled, tilted or panned against its nominal mount | `mount_error_deg` |
| Compression | JPEG round trip, as the AIGP video stream does | `jpeg_quality` |
| Delivery | Frames arrive late, with jitter, in order, and some never arrive | `FrameDelay(latency_s, jitter_s, drop)` |

Geometry (rolling shutter, blur, lens, mount) is one resampling pass; photometry runs in
linear light and ends in sRGB 8-bit. A 640x360 frame takes about 40 ms on one CPU core with
OpenCV installed (`pip install opencv-python-headless`); without OpenCV it still works, slower.

Defaults describe a typical small rolling-shutter CMOS camera of the kind on racing drones.
They are reasonable guesses, not measurements of the AIGP camera; every one is a parameter.

## Use it

In the race env (each reset draws a new camera and a new delay when `randomize` is on):

```python
from aerosim.aigp.env import AigpRaceEnv
env = AigpRaceEnv(camera=True, frame_delay=True)                  # defaults and default ranges
env = AigpRaceEnv(camera={"readout_s": 0.015, "jpeg_quality": 70},
                  frame_delay={"latency_s": 0.04, "jitter_s": 0.008, "drop": 0.03})
obs, info = env.reset()
obs, r, term, trunc, info = env.step(action)
info["camera"]        # {"exposure_s": ..., "gain": ..., "blur_px": ...} for the last frame
obs["image_age"]      # how old the picture is, delay included
```

With the in-process link and the AIGP protocol server:

```python
links.SimLink(sim, camera="render", camera_effects=True, frame_delay=True).run(racer)
AigpSimServer(sim, camera=True, frame_delay={"latency_s": 0.03}, jpeg_quality=80)
```

On its own, for any rendered frame:

```python
from aerosim.camera_model import CameraModel, CameraParams, FrameDelay
cam = CameraModel(K, (width, height), cam_to_body=R_cb, params=CameraParams(readout_s=0.01))
cam.randomize(rng)                                               # new sensor, lens, light
out = cam.apply(rgb, depth, body_rates=gyro, velocity_body=v_body)
```

`DEFAULT_RANGES` lists what `randomize()` draws: readout 4 to 20 ms, maximum exposure 6 to
16 ms, light level 0.35 to 2.5x, noise, vignetting 0.1 to 0.5, mild barrel or pincushion,
white balance within 6 percent, mount error about 0.5 degrees of roll and pan and 1.5 degrees
of tilt, JPEG quality 60 to 95. `FrameDelay.randomize()` draws latency 15 to 60 ms, jitter up
to 10 ms and up to 5 percent dropped frames. Pass your own ranges to either.

## What it does to the reference flyer

The camera-only reference stack (gate detector, estimator, pilot) was tuned on clean frames.
On the PQ hall course, first 12 seconds:

| Camera | Gates | Position estimate error at the end |
|---|---|---|
| Clean renderer | 4 | 0.22 m |
| Default camera model, 30 ms delay, 3% drops | 4 | 0.93 m |
| Harsh: dim (0.3x), 20 ms readout, JPEG 60, barrel lens, 60 ms delay, 8% drops | 2, then hit a gate | 2.26 m |

Over four random courses scored with `tools/aigp_score.py --camera render` (seeds 0 to 3), it
finished 3 of 4 on clean frames and 2 of 4 with `--real-camera --delay` (the default camera and
30 ms delay with 2 percent drops), with the estimate off by 0.71 m RMS on average.

That gap is the point: it is what a policy has to learn to handle before it meets a real
camera. Score runs with `aerosim.scoring` (docs/scoring.md) to see where it goes wrong.

## Tests

`python/tests/test_camera_model.py`: identity with everything off; rolling-shutter lean and
blur length against the formulas (f x rate x time); near objects smear more than far ones
when moving; auto exposure settles to mid grey and runs out of gain in the dark; noise grows
with gain; vignetting; distortion leaves the centre and bends the edges; a 2 degree tilt moves
the view by f x tan(2 degrees); frame delay keeps order, latency and drop rate; and the race
env reports the real image age.

## Spectator rendering

The headless C++ engine can shade the same camera rays in two ways. The default RGB
image uses the reference materials that feed training and detector evaluation. Set
`cinematic=True` for the spectator view. Both paths return the same depth, segmentation
and camera pose. Rendering does not advance the simulation clock.

```python
import aerosim

sim = aerosim.Simulation()
sim.load_scenario("scenarios/racing_aigp_vq.json")
onboard = sim.camera(0, width=960, height=540, cinematic=True)
trackside = sim.render_view([-46.5, -20.5, -2.15], [1, 0, 0, 0],
                            width=960, height=540, cinematic=True)
```

| View | Default | How to switch |
|---|---|---|
| `sim.camera()`, `sim.render_view()`, car and robot cameras | Reference RGB | Pass `cinematic=True` |
| Gymnasium `reset()` and `step()` observations | Reference RGB with the configured camera model | Call `env.render()` separately to watch |
| Race, navigation and farm `env.render()` | Fresh spectator frame at the current pose | Pass `cinematic=False` to read the cached sensor frame, which may be delayed or disabled |
| City `env.render()` | Offset chase camera | Choose a [view](driving.md#watching-a-drive). With no explicit view, `cinematic=False` returns the original high chase. |
| Headless frame export | Reference RGB | Add `--cinematic` alongside `--camera-every` and `--out` |
| `tools/race_video.py` | Cinematic FPV and telemetry | Use `--reference` for reference RGB. A detector overlay automatically uses reference lighting. |

The racing halls use reflective floors, emissive rails, cladding and striped posts.
Outdoors, the sun and cloud cover drive sky colour, shadows and haze. The lake reflects
the sky and city pavement reflects lights in wet weather.

In the city and on the farm, a CPU rasterizer draws 3D details at the positions of
the simulated objects. A depth test combines those surfaces with the original camera
rays. A local shadow map covers nearby foliage, traffic and scenery. More distant
shadows and reflections can still show the simplified boxes. This extra work takes
CPU time and memory per frame. The Unreal frontend has its own renderer.

**Use reference RGB for pixel-aligned training data.** A visual detail such as a
wheel or leaf can differ from the shape recorded by depth and segmentation. A
spectator frame also bypasses sensor noise and frame delay.

To generate a gallery after building the extension, run the following command from
the project root with OpenCV installed.

```bash
PYTHONPATH=python python tools/render_environments.py --compare --width 1600
```

Open `previews/environments/index.html` in a browser. City includes chase, front and
daylight views. Farm includes aerial, row robot, orchard, spray drone and farmstead views.
The slider accepts mouse, touch and keyboard input. Keep the 20 PNGs alongside the HTML file.
