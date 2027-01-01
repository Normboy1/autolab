# Valley radar

A small aircraft flies over the aerosim valley with a side-looking X-band radar and tracks the cars on its roads.
It works from simulated raw echoes: nothing in the processing is told where the cars are.

![The aircraft, its radar beam and the cars it is tracking](../docs/media/radar.jpg)

```
python3 lab.py demo radar                  # 3D replay at http://127.0.0.1:8103/
.venv/bin/python -m radar.mission          # fly and process it again, about two and a half minutes on 4 cores
.venv/bin/python -m pytest -q radar/tests
```

## Results

Two 100-second flights on the same route with the same 13 cars, and different noise and echo strength. The replay shows flight 1.

| | Flight 1 | Flight 2 |
|---|---|---|
| Cars tracked, of the time they were in view | 91% | 91% |
| Position error, median / RMS | 2.7 m / 9.0 m | 3.0 m / 8.2 m |
| Tracks matching no car | 3.9% | 1.3% |
| Cars found per look, STAP / conventional | 90% / 89% | 89% / 88% |
| Other detections per sweep, STAP / conventional | 14 / 49 | 14 / 49 |

**STAP barely changes how many cars are found here.** It cuts the other detections by a factor of 3.5. The aircraft is slow, so ground
clutter covers a narrow band of speeds and most cars drive outside it. On a faster aircraft the clutter spreads over the cars' speeds.

"In view" means within 0.85 to 4.3 km, inside the scan, in line of sight, and moving towards or away from the radar at more than 3 m/s.
The time a track needs to form counts against it. A track counts as correct within 120 m of a car.

## How it works

| Step | Where |
|---|---|
| The engine flies an Aerosonde on autopilot in wind; the array follows its real attitude and crab angle | `valley.py` |
| Clutter from every patch of ground: surface type, slope and shadows behind hills, plus 346 buildings and masts | `valley.py` |
| Nine beams a second; pulse compression, STAP, detection, angle and speed | `gmti/` |
| Strong cars also show up in neighbouring beams at the wrong angle, so only the strongest return is kept | `mission.py` |
| Returns that don't move over the ground (buildings) are dropped | `mission.py` |
| Each car tracked on the terrain with an extended Kalman filter | `track.py` |

The receive array has gain, phase and coupling errors and one dead channel out of 16, and is calibrated from simulated chamber data.
`gmti/` is a copy of the signal processing in the airborne-gmti-radar project, which has its own tests and studies.

## Limits

- Ground reflectivity uses representative values per surface type, not measurements. Trees and water do not move.
- Radar power (20 W peak) and antenna size are plausible for this aircraft but not taken from a product.
- All nine beams of a sweep use the aircraft's position at the start of that second. They would take 0.14 s.
- The radar knows its own position and attitude, and the terrain height, exactly.
- Cars are point reflectors of 10 m² on average, and drive at constant speed along their road.
- One route and one set of cars. Cars moving across the line of sight are invisible to this kind of radar, and are not counted.
