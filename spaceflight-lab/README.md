# Spaceflight Laboratory

Follows the space station, Hubble and Tiangong with public data, flies a simulated satellite beside them, and receives its telemetry in a ground station
you can use in the browser. C++20 for the physics, Python for the ground software, React and three.js for the display.

![The display: the Earth with four orbits, telemetry charts, a fault reported by the simulated satellite, and the space station's distance from NASA's trajectory](docs/overview.jpg)

Every value is marked **published** (from NASA or another agency), **computed** (from published data) or **simulated**. LabSat-1, the satellite whose telemetry
you see, does not exist.

| Checked against | Result |
|---|---|
| Published SGP4 test set, 33 satellites, 666 positions | Within 4 mm |
| NASA's space station trajectory, positions from public orbital elements | Within 1.9 km for a day after the elements were measured |
| The same trajectory, integrated from one state with gravity, drag, Sun and Moon | 1.1 km off after 24 hours |
| ERFA, the standard astronomy library: direction of the Earth | Within 0.0012 arcseconds |
| Skyfield: 33 passes over ground stations | Within 0.15 s and 0.006° |
| Energy in the satellite's power and heat model | Balances to 4 parts in 10 million |
| Tests | All 37 requirements of milestone 1 proven; 40 of 40 planted bugs caught |

The [verification report](docs/verification.md) has the details, and what is not verified.

## Run it

Needs CMake 3.21, a C++20 compiler, Python 3.11 and Node 22.

```bash
cmake -S . -B build/release
cmake --build build/release --parallel --config Release
pip install -e "ground[test]"
cd web && npm ci && npm run build && cd ../ground
python -m spacelab_ground            # then open http://localhost:8300
```

It downloads fresh data at most every two hours. With `--offline` it uses the copies in this repository.

**To try:** speed time up to 600×, cause a fault, and watch the satellite find it. Losing array strings 2, 3 and 4 makes it switch off its payload to save the battery.

## Test it

```bash
python tools/verify.py               # every test, and a passing one for each requirement
python tools/mutate.py               # plants 40 bugs, one at a time (needs macOS or Linux)
cd web && npm run browser            # the real page in Chrome
```

## Documents

| | |
|---|---|
| [Architecture](docs/architecture.md) | Parts, decisions and reasons |
| [Requirements](docs/requirements.md) and [their tests](docs/trace.md) | All milestones |
| [Interfaces](docs/icd.md) | Frames, units, packets byte by byte, messages |
| [Verification report](docs/verification.md) | Results and limits |
| [Data](data/README.md) | Sources, dates and licences |

## Limits

For civilian simulation and study. Not certified, and not for operating a spacecraft or avoiding collisions. LabSat-1's numbers are plausible, not those of a real
satellite. It has no propulsion, and the project has no launch simulation.
