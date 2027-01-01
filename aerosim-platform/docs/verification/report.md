# Verification report, milestones 1 and 2

Measured on 2026-12-29 on an Apple M4 (4 fast and 6 efficient cores), macOS, Apple clang 17, release build. Which test verifies which
requirement: [trace.md](trace.md). To repeat: `ctest --test-dir build/release`.

## Accuracy

| Check | Compared with | Result | Limit |
|---|---|---|---|
| Orbit without J2, 10 orbits, 1 s step | Kepler's equation | 0.02 mm | 1 m |
| Order of the integrator | 4, in theory | 4.12 | 4 ± 0.3 |
| Drift of the node from J2 | First-order theory, −5.002°/day | −4.989°/day, 0.3 % off | 1 % |
| Energy over 10 orbits, J2 included | Constant | 7e-15 relative | 1e-9 |
| Orbit with J2, 1500 s | JSBSim's own integrator | 1.5 cm | 100 m |
| Air from 1 to 20 km | US Standard Atmosphere 1976, table I | 0.007 % | 0.2 % |
| Aircraft altitude after 10 s: 60 against 120 Hz, then 120 against 240 Hz | Should shrink | 0.58 m, then 0.29 m | Shrinks |

The aircraft error halves with the step, so in this manoeuvre the coupled aircraft model behaves as first order, although the engine's own orbit integrator is fourth
order. The aircraft models themselves come from JSBSim and are not validated here against flight data.

## Flight computer

A Cessna 172P flies a rectangle of 7 by 7 km with two changes of height. Unless it says otherwise: turbulence of severity 3 and a wind of 8 m/s. Height and airspeed count
from 70 s after each new waypoint. The limits were set before the software was written, with two exceptions, named below.

| Check | Result | Limit |
|---|---|---|
| Healthy, no turbulence: distance from the line, height, airspeed | 8.1 m, 1.1 m, 0.3 m/s | 50 m, 15 m, 3 m/s |
| Height in turns between legs of the same height, no turbulence | 4.6 m | 8 m, set after measuring |
| 441 flights with one sensor fault each: bank | 30° | 45° |
| height | 16 m | 40 m |
| airspeed | 7.0 m/s | 10 m/s |
| slowest report, once the error is beyond the limit | 1.6 s | 2 s |
| 100 ms delay, up to 50 ms jitter and 20 % loss on every link, 6 weather seeds: bank, height, airspeed | 31°, 34 m, 8.3 m/s | 45°, 40 m, 10 m/s |
| longest time from measuring to moving the controls | 325 ms | |
| `CONTROL` hangs, in level flight and at more than 20° of bank | Noticed within 100 ms; bank at most 27° | 45° |
| False reports: 3 flights of 75 minutes in the tests, and 100 of 30 minutes | None | None |
| Worst time from release to finish of `CONTROL`, by hand and simulated | 5.1 ms, 5.1 ms | 10 ms |
| Use of the heap after the start | 0 | 0 |

The 441 flights: five of the seven units (each kind, and both ends of the triples); every signal with a bias up and down, a bias too small to notice, a drift, noise and freezing; the whole
unit silent, frozen or sending impossible values; from the start, in level flight and in a climbing turn.

**How much delay it can take.** The same delay on every link, with 50 ms jitter and 20 % loss; the worst of three seeds:

| Delay each way | Pitch rate, RMS | Height error | |
|---|---|---|---|
| 0 ms | 2.2°/s | 28 m | |
| 100 ms | 2.8°/s | 29 m | Required |
| 200 ms | 3.2°/s | 30 m | |
| 300 ms | 3.7°/s | 33 m | |
| 400 ms | 29°/s | 618 m | Out of control |

**Changes to a requirement after measuring.** FSW-006 now says that an error must *stay* beyond the limit, because noise goes in and out of it: strong noise in a climb rate took 2.2 s to
report, and noise in the GPS velocity 13 s. It also leaves out a GPS position that has been wrong by the same amount since the first one: a single receiver has nothing to
compare it with.

## Determinism

One scenario with four aircraft and a spacecraft, one of them flown by the flight computer over bad links with a fault, gives the same 64-bit hash with 1, 2, 3, 8 and 64 threads. A recording made with clang
and replayed with GCC differs from the first moment, in the 13th digit; `replay` finds it and names the two builds. Bit-identical replay is promised on one build only.

## Robustness

| Check | Result |
|---|---|
| Thread checker (TSan) over all tests, JSBSim included | No races |
| Memory and undefined-behaviour checker (ASan, UBSan), JSBSim included | No errors |
| Every single flipped bit position tried, one per byte, and every possible cut, in a small recording | All detected |
| clang-tidy with the rules in `.clang-tidy` | No findings; the rules left out are listed there |
| 52 bugs planted on purpose, `tools/mutate.py` | All caught. Earlier rounds missed one in the engine, five in the flight software and two in the sensors and command link, which led to better tests |

## Speed

`aerosim bench scenarios/first_flight.json --copies 32`: 64 aircraft and 32 spacecraft for 120 s. Best of three.

| Threads | Seconds | Steps per second | Speed-up |
|---|---|---|---|
| 1 | 4.07 | 246 000 | 1.00 |
| 2 | 2.08 | 480 000 | 1.95 |
| 4 | 1.06 | 941 000 | 3.83 |
| 8 | 0.81 | 1 238 000 | 5.04 |
| 10 | 0.74 | 1 355 000 | 5.52 |

Past four threads the work runs on the slower efficiency cores.

With a flight computer in every aircraft (`scenarios/flight_computer.json --copies 16`): 226 000 steps per second on one thread and 1 104 000 on ten. One aircraft with its
sensors, links and flight computer runs about 1000 times faster than real time.

## Found and fixed on the way

- JSBSim's starting-condition wind setter made the aircraft begin sideways, or at 45 m/s instead of 55, without an error. The aircraft is now trimmed in
  calm air and then moved with the wind.
- JSBSim writes files that an aircraft asks for even when its output is off. They are now discarded.
- The first demo flight dived into the ground: after a pulse, the slack in the `c172x` elevator leaves it 0.025 rad off trim, and nobody is flying. The demo now uses the
  `c172p`, which has no slack. The benchmark had counted the steps of aircraft that had already stopped; it now refuses to.
- A small elevator command had no effect. JSBSim's `c172x` has cable slack, which is realistic, but the recording did not show it. It now holds
  the real surface positions too.

In milestone 2:

- **The pitch loop was unstable on slow links.** With the first gains, 100 ms of delay made the pitch rate swing at 45°/s RMS. Bank and position looked normal, so the first survey of
  faults did not show it; the height limit did. The gain is halved, and the tests now limit the pitch rate itself.
- The check of the GPS called a healthy receiver wrong when packets were lost, and could forget the start of a drift. It now uses the times of measurement, and two overlapping sums.
- Without GPS from the start, the aircraft held whatever height it had at the moment, and so wandered.
- The test "the control task hangs in a turn" hung it two seconds before the turn. The tests now check the bank at that moment.
- Tests running side by side shared temporary files, which failed on GitHub and not here.

## Not verified

- **The flight computer on Windows and Linux.** Milestone 1 passes there in GitHub Actions. Milestone 2 runs there when it is pushed.
- **Real timing.** The processor times of the tasks are estimates, and the scheduler is simulated. M4 measures them.
- A hang of `MONITOR`, two faults at once (beyond the steps down in FSW-011), and GPS drifts slower than about 1.3 m/s, which go unnoticed.
- Other aircraft: the gains are for the Cessna 172P. Take-off and landing are not flown.
- Landing and ground contact: an aircraft stops 2 m above the ground.
- Orbits leave out air drag, the Moon, the Sun and calendar dates. The spacecraft's attitude is prescribed, not simulated.
- Everything in milestones 3 to 5.
