# Verification report, milestone 1

29 December 2026, Apple M4, macOS. The [trace table](trace.md) lists the tests for each requirement. All tests use stored data, so they give the same result on any day.

**Result:** 37 of 37 requirements proven, 83 tests pass.

## Against independent sources

| What | Reference | Limit | Measured |
|---|---|---|---|
| SGP4, 666 positions of 33 satellites | Published test set | 0.05 m | 0.004 m |
| J2000 to TEME, 30 dates from 2000 to 2030 | ERFA 2.0.1 | 0.02″ | 0.0012″ |
| Direction of the Sun | ERFA | 0.02° | 0.006° |
| Direction of the Moon | ERFA | 0.2° | 0.046° |
| 33 passes: times | Skyfield 1.55 | 1 s | 0.15 s |
| 33 passes: highest elevation | Skyfield | 0.1° | 0.006° |
| Station from public elements, first 24 h | NASA trajectory | 5 km | 1.9 km |
| Station integrated from one NASA state, after 24 h | NASA trajectory | 5 km | 1.1 km |

NASA's trajectory is made from tracking up to the day it was published, and is itself a prediction after that. The comparisons run into the predicted part.

### How far elements can be trusted

| Hours after the elements were measured | 0 | 24 | 48 | 72 | 96 |
|---|---|---|---|---|---|
| Largest distance from NASA's trajectory, km | 0.6 | 1.9 | 5.0 | 10 | 18 |

This is why the laboratory fetches new elements.

### What each force is worth

Error of the integrated space station after 24 hours, leaving out one thing at a time:

| Forces | Error |
|---|---|
| All | 1.1 km |
| Without air drag | 2.3 km |
| Without Sun and Moon | 1.1 km |
| Gravity: only the Earth's flattening | 2.7 km |
| Gravity: a round Earth | 273 km |

What remains lies along the orbit, as an error in air density would. The model is an average atmosphere and knows nothing of the Sun's activity; milestone 2 replaces it. Over one
day the Sun and Moon make no measurable difference at this height. This is one day of one satellite, not a statistic.

## Against physics

| What | Limit | Measured |
|---|---|---|
| Two-body orbit returns to its start, 10 s steps | 0.02 m | 0.015 m |
| Order of the integrator | 4 ± 0.3 | passes |
| Gravity: no work around a closed loop, no sources outside the Earth | | passes |
| Satellite: energy in, out and stored, over 5 orbits with faults | 0.02 % | 0.00004 % |

## Faults

Each was caused after two healthy hours; the satellite had to name it, name no other, and withdraw the report when it was gone.

| Fault | Reported after | Why |
|---|---|---|
| Battery heater stuck on | 4 s | |
| Battery thermometer frozen | 59 s | A living sensor never repeats exactly; it waits for a minute of repeats |
| One or two array strings lost | 8 min | Can be seen only in sunlight, and the satellite was in shadow |
| Battery heater dead | 4 h 10 min | Can be seen only when the heater is next switched on |

No false report in 48 simulated hours. A covered radiator is not diagnosed on board; the ground station's temperature limits are there for it.

## Telemetry

The decoder in Python read ten minutes of packets from C++ with random damage to a fifth of them: no false value came out, and at least 99 % of the undamaged packets did.

## Tests of the tests

40 bugs were planted, one at a time. The first run caught 35. One of the other five changed nothing the program does and was replaced by a real one; the rest
showed missing tests, for terrestrial time, the position of the pole, a packet marker cut in two, and the Earth's angle passing a full turn. With those added, all are caught.

The checks also found: the Sun 0.1° off, because the textbook series keeps the Earth's perihelion still; a malformed command that could end a display's connection; and
a green "all well" light while the satellite was reporting a fault.

Other checks: address and undefined-behaviour sanitizers, no findings; Apple clang 17 and GCC 15 without warnings; the page in Chrome, 9 checks.

## Not verified

- **Windows and Linux.** The build for them is set up but has not run yet.
- **The satellite's power and heat model** is checked for energy balance, not against a real satellite. Its values are chosen.
- **Attitude.** Not simulated. The station is drawn in its usual attitude, Hubble simply pointing away from the Earth.
- **Air density** by itself; only its effect on one orbit.
- **Detection rates.** Each fault was tried once, at one moment. Milestone 3 measures them over many.
- **Refraction and terrain** at ground stations are left out.
