# AEROSIM

Simulates civilian aircraft and spacecraft, runs flight software against them, and keeps the evidence that both work. C++20, with
[JSBSim](https://github.com/JSBSim-Team/jsbsim) for the aircraft.

**Milestone 1 of 5 is finished: the simulation engine.** The flight computer, Qt display and FreeRTOS bench come next; see the [roadmap](docs/roadmap.md).

![Two Cessnas for two minutes: one in calm air with an elevator pulse at 10 s, one in gusts](docs/first-flight.png)

| What it does | Measured |
|---|---|
| Six-degree-of-freedom aircraft, trimmed at the start, in wind and turbulence | Air within 0.007 % of the 1976 standard atmosphere |
| Orbits with the Earth's flattening (J2) | 1.5 cm from JSBSim's own orbit after 1500 s |
| Exact replay | The same bits with 1 to 64 threads |
| Speed | 1.36 million steps a second on 10 threads; 3.8 times faster with 4 threads than with 1 |
| Tests | All 24 requirements traced to passing tests; 22 of 22 planted bugs caught; no races or memory errors |

## Build and run

Needs CMake 3.21, a C++20 compiler and Python 3.11. JSBSim and GoogleTest are downloaded once, at fixed versions.

```bash
cmake -S . -B build/release
cmake --build build/release --parallel
ctest --test-dir build/release --parallel 8

build/release/aerosim run scenarios/first_flight.json --out flight.asp   # two Cessnas and a space station
build/release/aerosim replay flight.asp --threads 8                      # simulate again, compare bit for bit
build/release/aerosim export flight.asp                                  # CSV
build/release/aerosim bench scenarios/first_flight.json
```

Tested on macOS with Apple clang 17 and GCC 15. Linux and Windows builds are set up in GitHub Actions but not yet confirmed.

## Documents

| | |
|---|---|
| [Architecture](docs/architecture.md) | Parts, decisions and the reasons for them |
| [Requirements](docs/requirements/SRS.md) | What it must do, by milestone |
| [Interface control document](docs/icd.md) | Frames, units, recording format, scenario files |
| [Verification report](docs/verification/report.md) | Results, limits, and what is not verified |
| [Requirements to tests](docs/verification/trace.md) | Generated and checked by the build |

## Limits

For civilian simulation and laboratory use. It is not certified, and does not claim to meet DO-178C or MISRA C++. JSBSim is LGPL 2.1 and is downloaded, not
copied into this repository.
