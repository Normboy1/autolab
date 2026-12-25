# City: a self-driving Honda Civic in Los Angeles traffic (simulation)

A complete driving stack (lidar perception, tracking, prediction, planning, control) driving a model of a 2000 Civic
with bolt-on actuators through 1.2 x 1.05 km of downtown Los Angeles, built from OpenStreetMap: 56 signalised
junctions, one-way streets up to six lanes wide, 480 buildings. About 130 cars, trucks, buses and motorcycles are kept
around the car. They change lanes, cut in and queue; pedestrians cross, and 1 in 20 jaywalks.

    .venv/bin/python -m city.viewer                                               # watch it: http://127.0.0.1:8095/
    CITY_AREA=losangeles .venv/bin/python -m city.benchmark --first 600 --n 18    # random trips, scored
    CITY_AREA=losangeles .venv/bin/python -m city.edge_cases                      # staged dangers
    .venv/bin/python -m pytest city/tests

## Results (25 December 2026)

Trips are scored like the CARLA leaderboard: share of the trip completed times a penalty per offence.

| Los Angeles | trips | mean score | finished in time | no incident |
|---|---|---|---|---|
| first attempt (developed on these) | 0-17 | 0.64 | 3 / 18 | 12 / 18 |
| exam 1, unseen | 400-417 | 0.92 | 12 / 18 | 18 / 18 |
| exam 2, unseen, after the steering and traffic fixes | 500-517 | 0.95 | 15 / 18 | 17 / 18 (ran one red light) |
| **exam 3, unseen, the current version** | 600-617 | **1.00** | **18 / 18** | **18 / 18** |

The rows are not strictly comparable. The time limit was relaxed after the first (from 60 s + length/3 to
60 s + length/2 m/s): some trips took even the simulator's own drivers, who see everything, longer than that. And from
exam 2 on, other cars slow down for corners; before, they took them at full speed. Each exam is also a different set
of 18 trips, so part of the difference is luck.

Staged dangers (`edge_cases --first 3000`, 160 random variants): 131 of 131 that a perfect driver with a 0.5 s reaction
could have avoided were avoided. Of the 29 that could not be, 13 were avoided anyway. Each variant is also driven by a
"blind" control car, and only counts if that one crashes.

Hardware gates (`CITY_AREA=annarbor .venv/bin/python -m city.civic_gates`): **7 of 8 pass, so the verdict is still "not
ready for hardware"**. Passing: the 18 km benchmark, 150 ms latency, half-speed steering with weak brakes, watchdog,
e-stop, degraded GPS, jaywalker. Failing: ride comfort (99th-percentile jerk 20 m/s^3, limit 6), because it brakes
abruptly.

## What dense traffic broke, and the fixes

- **Drove into stopped cars.** Queues side by side merged into one lidar blob over 12 m long, which was discarded as
  "a wall". Blobs are now split, never dropped, and raw lidar points in our lane brake the car even with no track.
- **Every car seemed a metre too close.** The smallest rectangle around an L-shaped view is ambiguous. Edge-based
  fitting plus completing the hidden side cut the typical position error from 0.6-1.0 m to 0.2-0.8 m.
- **Phantom cut-ins.** Vehicles are now predicted along their lanes unless they really move over.
- **Too polite to merge.** It now rolls on looking for a gap, slots in ahead of a stopped car, or takes another route.
- **The traffic itself was broken.** Up to 44 of 45 background cars used to end up stuck, which flattered early scores.

- **Weaved off the road with slow steering.** It sped up out of a turn before the wheels had caught up. It now slows
  down whenever the wheel angle or its place on the line lags behind.
- **Ran a red light from exactly on the junction edge.** A rounding tie made it think it was already inside.

## What this does not show

- It is a simulation. The lidar is modelled; location, traffic-light colour and the map are taken as perfect.
- About 17 km of exam driving on the current version is far too little to claim safety. Human drivers go very roughly a million km between
  police-reported crashes.
- No freeways, night, rain, cyclists in traffic, emergency vehicles, road works or hand signals.
- It does not overtake a stalled car: it stops behind it.
- Turning buses in the background traffic occasionally clip other background cars.

Map data (c) OpenStreetMap contributors (ODbL). Do not publish the Civic 3D model: its licence is unclear.
