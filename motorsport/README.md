# motorsport

Autonomous cars racing each other on 25 real circuits, on a lap-time model checked against real F1 telemetry.

![Eight autonomous cars entering the first corner at Suzuka](../docs/media/race.jpg)

```
.venv/bin/python -m motorsport.app                 # watch a race: http://127.0.0.1:8099/
.venv/bin/python -m motorsport.race                # one car alone on every circuit
.venv/bin/python -m motorsport.race --cars 8 --laps 5 --first-seed 101    # the races below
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
| `race.py` | Standing starts, slipstream, DRS, lap timing, contact detection, scoring |
| `app.py`, `web/` | Live 3D viewer: four cameras, timing tower, any of the 25 circuits |
| `telemetry.py` | Fastest qualifying laps from [FastF1](https://github.com/theOehrly/Fast-F1) (public timing data, cached in `runs/`) |
| `validation.py` | Calibrate on one lap, predict the others, write `runs/motorsport/validation.json` and speed-trace plots |

## The autonomous driver

Nothing keeps a car on its line except its own steering, throttle and brakes. Too much of any of them and it slides.

- **Steering:** the slip angles the tyres need for the coming corner, plus corrections, after
  [Kapania & Gerdes (2015)](https://doi.org/10.1080/00423114.2015.1055279). It countersteers when the rear goes past its grip peak.
- **Speed:** a lap-time plan that uses 95% of the grip, worked out separately for the front and rear axles.
- **Racing:** follow at a safe gap, start a pass only on a straight, leave a car's width when alongside, give way when behind.

**Alone:** no trips off the road on any of the 25 circuits. The steering was tuned on 6 of them. Against the fastest dry 2022
qualifying lap:

| Circuit | Driver [s] | Real F1 [s] | Gap |
|---|---|---|---|
| Sakhir | 91.60 | 90.56 | +1.1% |
| São Paulo | 72.43 | 70.88 | +2.2% |
| Mexico City | 79.91 | 77.78 | +2.7% |
| Austin | 98.02 | 94.36 | +3.9% |
| Suzuka | 93.04 | 89.30 | +4.2% |
| Catalunya (car model fitted here) | 82.26 | 78.75 | +4.5% |
| Spa | 109.92 | 103.67 | +6.0% |
| Budapest | 82.40 | 77.38 | +6.5% |
| Spielberg | 69.81 | 64.98 | +7.4% |
| Monza | 86.48 | 80.16 | +7.9% |

**Racing:** one five-lap, eight-car race on each of the 25 circuits, with a random seed not used in tuning: 200 of 200 cars finished,
60 overtakes, 3 contacts, 1 trip off the track. The quickest cars start at the back.

**What broke on the way**

- **Spun when braking into corners.** The speed plan treated the four tyres as one. Braking lifts load off the rear, so it now
  plans each axle separately.
- **Slid wide, then spun tightening its line.** It now steers by its direction of travel, not where the nose points.
- **53 contacts in the first 6 races.** Following distance, leaving room and backing out of passes the next corner can't fit
  brought that to 0 in 12 races on the same circuits.

**Limits:** flat circuits (the data has no hills), no tyre wear, pit stops, gears, rain or lost downforce in traffic. The driver knows
its own grip and every car's position exactly. Cars that touch are counted but pass through each other.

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
2. Imperfect sensing for the driver: noisy positions, and grip it has to estimate.
3. Set-up and strategy studies: the downforce/drag trade-off per circuit, tyre degradation and
   pit-stop timing.
