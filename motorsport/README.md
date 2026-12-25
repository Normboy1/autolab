# motorsport

Autonomous cars racing each other on 25 real circuits, on a lap-time model checked against real F1 telemetry.
**[Watch a race in the browser](https://normboy1.github.io/autolab/)**, nothing to install.

![A car's view in the rain: its planned path, green to accelerate and red to brake, and a box around the car it has detected](../docs/media/race-rain.jpg)

```
.venv/bin/python -m motorsport.app                 # watch a race: http://127.0.0.1:8099/
.venv/bin/python -m motorsport.race                # one car alone on every circuit
.venv/bin/python -m motorsport.race --cars 8 --laps 5 --first-seed 202    # the races below
.venv/bin/python -m motorsport.race --cars 8 --laps 5 --first-seed 303 --rain --rain-at 75
.venv/bin/python -m motorsport.replay --out runs/site                     # build the web page
.venv/bin/python -m motorsport.validation          # calibrate on Spain 2022, predict the rest
.venv/bin/python -m pytest -q motorsport/tests
```

| Module | What it does |
|---|---|
| `track.py` | 25 real circuits from the [TUM racetrack database](https://github.com/TUMFTM/racetrack-database) (LGPL-3.0, pinned commit, fetched on demand into `runs/`, not committed). Periodic arc-length spline: position, heading, curvature, track edges, Frenet projection |
| `raceline.py` | Minimum-curvature racing line: minimises ∫κ² ds + L²∫(dκ/ds)² ds inside the track edges (Gauss–Newton; each step is a banded box-QP solved by interior point). About 1 s per circuit |
| `vehicle.py` | Point-mass car: aero downforce and drag, load-sensitive tyres, friction ellipse, rear-wheel traction, power limit, air density from altitude (`aerostudio.atmosphere`, ISA) |
| `lapsim.py` | Quasi-steady-state lap simulation (corner limit + forward/backward passes), ~30 ms per lap |
| `dynamics.py` | A car that can slide: single-track model, saturating tyres, load transfer, steering and pedal lag, 200 Hz |
| `driver.py` | The autonomous driver: steering, speed and brake balance at the limit of grip, plus overtaking |
| `sensing.py` | What the car knows: position from noisy sensors, other cars from lidar and radar, grip learned from its tyres |
| `race.py` | Standing starts, rain, slipstream, DRS, lap timing, contact detection, scoring |
| `app.py`, `web/` | Live 3D viewer: a TV director that finds the closest fight, four other cameras, a rain button, what each car sees and plans |
| `replay.py` | The public web page: recorded races in the same viewer |
| `telemetry.py` | Fastest qualifying laps from [FastF1](https://github.com/theOehrly/Fast-F1) (public timing data, cached in `runs/`) |
| `validation.py` | Calibrate on one lap, predict the others, write `runs/motorsport/validation.json` and speed-trace plots |

## The autonomous driver

Nothing keeps a car on its line except its own steering, throttle and brakes. Too much of any of them and it slides.

- **Steering:** the slip angles the tyres need for the coming corner, plus corrections, after
  [Kapania & Gerdes (2015)](https://doi.org/10.1080/00423114.2015.1055279). It countersteers when the rear goes past its grip peak.
- **Speed:** a lap-time plan that uses 95% of the grip it believes it has, worked out separately for the front and rear axles.
- **Racing:** follow at a safe gap, start a pass only on a straight, leave a car's width when alongside, give way when behind.

It is never given the simulator's true state:

- **Where it is:** gyro, accelerometers and a two-antenna RTK GNSS receiver, all with noise. In the tests the position error stays
  under 12 cm.
- **Who is near:** lidar and radar, 120 m ahead and 45 m behind. A car hidden behind another is remembered for 0.6 s, then lost.
- **How much grip there is:** learned from how hard the tyres push for the slip they are given. A rain sensor tells it that it is
  raining, not how slippery it is.

**Alone:** no trips off the road on any of the 25 circuits, dry or with rain starting mid-run. The steering was tuned on 6 of them.
Rain takes away 35% of the grip over 25 seconds. In the dry, against the fastest dry 2022
qualifying lap:

| Circuit | Driver [s] | Real F1 [s] | Gap |
|---|---|---|---|
| Sakhir | 92.37 | 90.56 | +2.0% |
| São Paulo | 73.02 | 70.88 | +3.0% |
| Mexico City | 80.45 | 77.78 | +3.4% |
| Austin | 98.72 | 94.36 | +4.6% |
| Catalunya (car model fitted here) | 82.82 | 78.75 | +5.2% |
| Suzuka | 93.95 | 89.30 | +5.2% |
| Spa | 110.78 | 103.67 | +6.9% |
| Budapest | 82.85 | 77.38 | +7.1% |
| Spielberg | 70.17 | 64.98 | +8.0% |
| Monza | 86.92 | 80.16 | +8.4% |

**Racing:** one five-lap, eight-car race on each of the 25 circuits, with random seeds not used in tuning. The quickest cars start at the back.

| | Finished | Overtakes | Contacts | Off the track |
|---|---|---|---|---|
| Dry | 200 of 200 | 61 | 6 | 2 |
| Rain after 75 s | 200 of 200 | 136 | **35** | 0 |

Rain is the weak spot: every car stayed on the road, but they touched about six times as often. The cause is not traced yet.

**What broke on the way**

- **Spun when braking into corners.** The speed plan treated the four tyres as one. Braking lifts load off the rear, so it now
  plans each axle separately.
- **Slid wide, then spun tightening its line.** It now steers by its direction of travel, not where the nose points.
- **53 contacts in the first 6 races.** Following distance, leaving room and backing out of passes the next corner can't fit
  brought that to 0 in 12 races on the same circuits.
- **Off the road in the rain on 12 of 25 circuits.** A straight says nothing about cornering grip, so it reached the next braking
  zone still believing the road was dry. While it rains, it now expects to lose grip until its tyres show otherwise: 0 of 25.

**Limits:** flat circuits (the data has no hills), no tyre wear, pit stops, gears or lost downforce in traffic. Every car
uses dry tyres. Sensor delay, GNSS outages and false detections are not modelled. Cars that touch are counted but pass through each other.

## Checks

**Tracks.** The spline length of all 19 circuits with a known official length is within 0.16 % of it.
Suzuka's net heading change over a lap is 0, correctly, since it is a figure-of-eight.

**Physics (unit tests, closed form).** Corner speed √(μgR); with downforce v² = μmg / (m/R − ½μρC_LA);
top speed where P/v = drag + rolling resistance; constant speed on a circle; Frenet round trip; the
minimum-curvature line on a circle is the outermost circle.

**Against real laps (2022 qualifying, fastest lap of each session).** The car's power, drag area,
downforce area and tyre grip were fitted to **one** lap (Spain). Then, with those parameters frozen,
every other circuit was predicted:

| Circuit | Role | Driver | Real [s] | Sim [s] | Error | Speed RMS [km/h] | Top speed real / sim [km/h] |
|---|---|---|---|---|---|---|---|
| Catalunya | calibration | LEC | 78.750 | 78.852 | +0.13 % | 12.2 | 318 / 320 |
| Budapest | held out | RUS | 77.377 | 78.877 | +1.94 % | 14.5 | 312 / 312 |
| Suzuka | held out | VER | 89.304 | 89.605 | +0.34 % | 16.2 | 331 / 321 |
| Austin | held out | SAI | 94.356 | 94.486 | +0.14 % | 17.4 | 321 / 318 |
| Sakhir | held out | LEC | 90.558 | 88.736 | −2.01 % | 12.7 | 318 / 318 |
| Spielberg | held out | VER | 64.984 | 67.766 | +4.28 % | 18.1 | 322 / 316 |
| Mexico City | held out | VER | 77.775 | 77.079 | −0.90 % | 11.5 | 349 / 341 |
| São Paulo | held out | VER | 70.881 | 69.504 | −1.94 % | 13.5 | 330 / 327 |
| Monza | held out, low-downforce | LEC | 80.161 | 83.859 | +4.61 % | 15.7 | 343 / 323 |
| Spa | held out, low-downforce | VER | 103.665 | 106.048 | +2.30 % | 14.4 | 340 / 326 |
| Silverstone | excluded: wet (intermediates) | VER | 99.129 | — | — | — | — |
| Montreal | excluded: wet (intermediates) | VER | 81.299 | — | — | — | — |

On the 7 dry held-out circuits with ordinary downforce, the mean lap-time error is **1.65 %** and the
mean speed-trace RMS is **14.8 km/h**. Wet laps are excluded automatically, by the tyre compound FastF1
reports for the lap.

## Status and limits

- **Experimental.** For the lap-time model, there is no accepted pass criterion yet, and the numbers above are a first baseline.
- **One fixed set-up.** Teams take wing off at Monza and Spa; a single drag/downforce set cannot follow
  that, which shows as low top speed there (323 vs 343 km/h at Monza).
- **Parameters are effective values, not a real car's.** The fitted power (527 kW at the wheels) is lower
  than a real power unit's, and the load sensitivity sits at its upper bound (0.4). Both absorb what the
  model leaves out: DRS, gears and shift time, transient yaw, tyre temperature, track evolution.
- **A minimum-curvature line is not the fastest line.** It brakes for every flick of an S-bend (Suzuka's
  Esses); a minimum-time line would straighten them.
- **Track data quality varies.** The edges come from satellite images; Spielberg's +4.3 % may be partly that.

## Next

1. Minimum-lap-time optimal control (dynamic bicycle model, Pacejka tyres, solved as one NLP), compared with
   the QSS result and the telemetry.
2. Fewer contacts in the rain: find out why they happen, then fix it.
3. Set-up and strategy studies: the downforce/drag trade-off per circuit, tyre degradation and
   pit-stop timing.
