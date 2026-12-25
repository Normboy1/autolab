# motorsport

Real circuits, a racing line, a lap-time simulation checked against real F1 telemetry, and (next) an
autonomous race driver running in real time.

```
.venv/bin/python -m motorsport.validation          # calibrate on Spain 2022, predict the rest
.venv/bin/python -m pytest -q motorsport/tests
```

| Module | What it does |
|---|---|
| `track.py` | 25 real circuits from the [TUM racetrack database](https://github.com/TUMFTM/racetrack-database) (LGPL-3.0, pinned commit, fetched on demand into `runs/`, not committed). Periodic arc-length spline: position, heading, curvature, track edges, Frenet projection |
| `raceline.py` | Minimum-curvature racing line: minimises ∫κ² ds + L²∫(dκ/ds)² ds inside the track edges (Gauss–Newton; each step is a banded box-QP solved by interior point). About 1 s per circuit |
| `vehicle.py` | Point-mass car: aero downforce and drag, load-sensitive tyres, friction ellipse, rear-wheel traction, power limit, air density from altitude (`aerostudio.atmosphere`, ISA) |
| `lapsim.py` | Quasi-steady-state lap simulation (corner limit + forward/backward passes), ~30 ms per lap |
| `telemetry.py` | Fastest qualifying laps from [FastF1](https://github.com/theOehrly/Fast-F1) (public timing data, cached in `runs/`) |
| `validation.py` | Calibrate on one lap, predict the others, write `runs/motorsport/validation.json` and speed-trace plots |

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

- **Experimental.** There is no accepted pass criterion yet, and the numbers above are a first baseline.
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
2. An autonomous driver: MPC on the dynamic model, following the racing line in real time against a
   simulated car, with a 3D web view (as in Matrix).
3. Set-up and strategy studies: the downforce/drag trade-off per circuit, DRS zones, tyre degradation and
   pit-stop timing.
