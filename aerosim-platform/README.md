# AEROSIM

Simulates civilian aircraft and spacecraft, runs flight software against them, and keeps the evidence that both work. C++20, with
[JSBSim](https://github.com/JSBSim-Team/jsbsim) for the aircraft.

**Milestones 1 and 2 of 5 are finished: the simulation engine, and a flight computer that flies in it.** The Qt display and FreeRTOS bench come next; see the
[roadmap](docs/roadmap.md).

![Map, altitude and bank of a nine-minute flight. The flight computer reports a wrong airspeed sensor, a frozen inertial unit, a drifting GPS and a hung control task, and keeps flying](docs/faults.png)

One flight, four failures: the flight computer votes out a wrong airspeed sensor and a frozen inertial unit, navigates without GPS, and when its own control task
hangs in the middle of a turn, another task rolls the wings level.

| What it does | Measured |
|---|---|
| Six-degree-of-freedom aircraft, trimmed at the start, in wind and turbulence | Air within 0.007 % of the 1976 standard atmosphere |
| Orbits with the Earth's flattening (J2) | 1.5 cm from JSBSim's own orbit after 1500 s |
| Exact replay | The same bits with 1 to 64 threads |
| Speed | 1.36 million steps a second on 10 threads; 3.8 times faster with 4 threads than with 1 |
| Flight computer: five tasks at fixed rates, joined to the aircraft only by checked packets | On its route within 8 m, in a steady 8 m/s wind |
| Any one sensor wrong, frozen, noisy or silent | 441 flights in turbulence: bank at most 30°, altitude within 17 m |
| Slow links that lose packets | Within its limits at 100 to 150 ms delay each way and 20 % loss |
| False alarms | None in 50 flight hours in turbulence |
| Tests | All 36 requirements traced to passing tests; 52 of 52 planted bugs caught; no races or memory errors |

## Build and run

Needs CMake 3.21, a C++20 compiler and Python 3.11. JSBSim and GoogleTest are downloaded once, at fixed versions.

```bash
cmake -S . -B build/release
cmake --build build/release --parallel
ctest --test-dir build/release --parallel 8

build/release/aerosim run scenarios/first_flight.json --out flight.asp   # two Cessnas and a space station
build/release/aerosim run scenarios/faults.json --out faults.asp           # the flight in the picture
build/release/aerosim replay flight.asp --threads 8                      # simulate again, compare bit for bit
build/release/aerosim export flight.asp                                  # CSV
build/release/aerosim bench scenarios/first_flight.json
```

Tested on macOS with Apple clang 17 and GCC 15. GitHub Actions builds and tests it on Linux and Windows as well.

## Documents

| | |
|---|---|
| [Architecture](docs/architecture.md) | Parts, decisions and the reasons for them |
| [Requirements](docs/requirements/SRS.md) | What it must do, by milestone |
| [Interface control document](docs/icd.md) | Frames, units, recording format, scenario files, packets, fault codes |
| [Verification report](docs/verification/report.md) | Results, limits, and what is not verified |
| [Requirements to tests](docs/verification/trace.md) | Generated and checked by the build |

## Limits

For civilian simulation and laboratory use. It is not certified, and does not claim to meet DO-178C or MISRA C++. JSBSim is LGPL 2.1 and is downloaded, not
copied into this repository.
