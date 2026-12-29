# Verification report, milestone 1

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

## Determinism

One scenario with three aircraft and a spacecraft, two aircraft in turbulence, gives the same 64-bit hash with 1, 2, 3, 8 and 64 threads. A recording made with clang
and replayed with GCC differs from the first moment, in the 13th digit; `replay` finds it and names the two builds. Bit-identical replay is promised on one build only.

## Robustness

| Check | Result |
|---|---|
| Thread checker (TSan) over all tests, JSBSim included | No races |
| Memory and undefined-behaviour checker (ASan, UBSan), JSBSim included | No errors |
| Every single flipped bit position tried, one per byte, and every possible cut, in a small recording | All detected |
| clang-tidy with the rules in `.clang-tidy` | No findings; the rules left out are listed there |
| 22 bugs planted on purpose, `tools/mutate.py` | All caught. The first round caught 21, which led to a better attitude test |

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

## Found and fixed on the way

- JSBSim's starting-condition wind setter made the aircraft begin sideways, or at 45 m/s instead of 55, without an error. The aircraft is now trimmed in
  calm air and then moved with the wind.
- JSBSim writes files that an aircraft asks for even when its output is off. They are now discarded.
- The first demo flight dived into the ground: after a pulse, the slack in the `c172x` elevator leaves it 0.025 rad off trim, and nobody is flying. The demo now uses the
  `c172p`, which has no slack. The benchmark had counted the steps of aircraft that had already stopped; it now refuses to.
- A small elevator command had no effect. JSBSim's `c172x` has cable slack, which is realistic, but the recording did not show it. It now holds
  the real surface positions too.

## Not verified

- **Windows and Linux.** The build files and the GitHub Actions job for them are written, but have not run yet.
- Landing and ground contact: an aircraft stops 2 m above the ground.
- Orbits leave out air drag, the Moon, the Sun and calendar dates. The spacecraft's attitude is prescribed, not simulated.
- Everything in milestones 2 to 5.
