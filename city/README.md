# City: a self-driving Honda Civic in Los Angeles traffic (simulation)

A complete driving stack (lidar perception, tracking, prediction, planning, control) driving a model of a 2000 Civic
with bolt-on actuators through 1.2 x 1.05 km of downtown Los Angeles, built from OpenStreetMap: 56 signalised
junctions, one-way streets up to six lanes wide, 480 buildings. About 130 cars, trucks, buses and motorcycles are kept
around the car. They change lanes, cut in and queue; pedestrians cross, and 1 in 20 jaywalks.

    .venv/bin/python -m city.viewer                                               # watch it: http://127.0.0.1:8095/
    CITY_AREA=losangeles .venv/bin/python -m city.benchmark --first 800 --n 36    # random trips, scored
    CITY_AREA=losangeles .venv/bin/python -m city.edge_cases                      # staged dangers
    .venv/bin/python -m pytest city/tests

## Results (25 December 2026)

Trips are scored like the CARLA leaderboard: share of the trip completed times a penalty per offence.

| Los Angeles | trips | mean score | finished in time | no incident |
|---|---|---|---|---|
| first attempt (developed on these) | 0-17 | 0.64 | 3 / 18 | 12 / 18 |
| exam 1, unseen | 400-417 | 0.92 | 12 / 18 | 18 / 18 |
| exam 2, unseen, after the steering and traffic fixes | 500-517 | 0.95 | 15 / 18 | 17 / 18 (ran one red light) |
| exam 3, unseen | 600-617 | 1.00 | 18 / 18 | 18 / 18 |
| exam 4, unseen, with smooth braking and going round stopped cars | 720-737 | 0.94 | 17 / 18 | 16 / 18 (two contacts) |
| exam 5, unseen, after more fixes | 740-775 | 0.87 | 31 / 36 | 30 / 36 (contacts below walking pace) |
| **exam 6, unseen, the current version** | 800-835 | **0.97** | **32 / 36** | **36 / 36** |
| the exam 3 version, with the traffic of that time, on the same trips | 800-835 | 0.95 | 32 / 36 | 34 / 36 (two trips with contacts) |

The rows are not strictly comparable. The time limit was relaxed after the first (from 60 s + length/3 to
60 s + length/2 m/s): some trips took even the simulator's own drivers, who see everything, longer than that. And from
exam 2 on, other cars slow down for corners; before, they took them at full speed. For exam 6 the traffic changed again
(see "Changes to the simulated traffic and map"). Exams 1 to 6 are also different sets of trips, so part of the
difference is luck. After each failed exam its trips were used to find the faults, so they no longer count as unseen.
In exam 6 the four unfinished trips ran out of time; the long waits in them were at red lights or in a queue.

Staged dangers (`edge_cases --first 6000`, 176 random variants): 167 of 167 that a perfect driver with a 0.5 s reaction
could have avoided were avoided. Of the 9 that could not be, 4 were avoided anyway. Each variant is also driven by a
"blind" control car, and only counts if that one crashes.

Hardware gates (`CITY_AREA=annarbor .venv/bin/python -m city.civic_gates`): **8 of 8 pass**: the 18 km benchmark, 150 ms
latency, half-speed steering with weak brakes, watchdog, e-stop, degraded GPS, ride comfort and jaywalker. Comfort was the
last to pass: 99th-percentile jerk went from 20 to 5.55 m/s^3 on the worst of 20 drives, against a limit of 6. These are
minimum checks, passed in simulation. They mean "worth testing on a real car, on a closed lot with a safety driver", not
"safe on a road".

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

- **Braked abruptly.** It now brakes only as hard as the distance needs, eases off just before standing still, and waits
  for a second look before slamming the brakes for a car that is far off or behind.
- **Stood behind stalled cars for ever.** On streets with another lane its way it changes lane, passes and comes back.
- **Clipped standing cars with its front corner.** The nose swings wide in a turn. It now checks the whole outline of
  standing cars against everything its body sweeps, and rehearses tight manoeuvres before driving them.

## Changes to the simulated traffic and map

Some failures were the simulator's fault, and fixing those made the exam fairer but also easier:

- Rings of background cars each waiting for the next now resolve: after 12 to 18 s one squeezes past.
- Background cars no longer drive into our car while it is standing or creeping.
- One driver in three holds back when our car signals to change lanes at low speed.
- At one junction a mapping error laid two opposite roads on top of each other; they are now apart.

## What this does not show

- It is a simulation. The lidar is modelled; location, traffic-light colour and the map are taken as perfect.
- 31 km of exam driving on the current version is far too little to claim safety. Human drivers go very roughly a million
  km between police-reported crashes.
- No freeways, night, rain, cyclists in traffic, emergency vehicles, road works or hand signals.
- On a street with one lane each way it waits behind a stalled car: it does not pass through the oncoming lane.
- Turning buses in the background traffic occasionally clip other background cars.

Map data (c) OpenStreetMap contributors (ODbL). Do not publish the Civic 3D model: its licence is unclear.
