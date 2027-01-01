# AutoLab

[![tests](https://github.com/Normboy1/autolab/actions/workflows/tests.yml/badge.svg)](https://github.com/Normboy1/autolab/actions/workflows/tests.yml)
[![767 flight software](https://github.com/Normboy1/autolab/actions/workflows/boeing.yml/badge.svg)](https://github.com/Normboy1/autolab/actions/workflows/boeing.yml)

**Flight software, self-driving and the simulators to prove them.** C and C++ where timing matters, Python for the rest,
and every result measured against real data, real firmware or trips the software had never seen.

![A racing drone, a Boeing 767, a self-driving car in Los Angeles and a racing car at Suzuka, all flying or driving themselves in simulation](docs/media/autolab.webp)

**[Watch autonomous cars race in your browser](https://normboy1.github.io/autolab/)**, nothing to install.

*All four are flying or driving themselves: a drone race under model predictive control, a 767 on C flight software, a Lexus ES 350 in
downtown Los Angeles, and racing cars at Suzuka. Simulation only: nothing here has run on a real vehicle.*

## Results

| | Measured result | Evidence |
|---|---|---|
| **767 flight software in C** | 25 of 25 built requirements traced to code and passing tests, 100% MC/DC coverage, 8 of 8 test flights including an engine failure and failed sensors | [boeing/ofp](boeing/ofp/) |
| **Real-time kernel** | A simulated FreeRTOS that gives the same task order as the real FreeRTOS 11.1 on ten comparison programs | [boeing/rtos](boeing/rtos/) |
| **Self-driving in LA traffic** | 36 of 36 unseen trips without an incident, 35 finished in time; the first version finished 3 of 18, under a stricter time limit | [city](city/) |
| **Autonomous racing on real tracks** | Alone, no trips off the road on 25 real circuits, dry or in the rain, and 2.0% to 8.4% slower than real F1 qualifying in the dry. In 50 eight-car races all 400 cars finished; contacts were 6 in the dry and 35 in the rain | [motorsport](motorsport/) |
| **Drone racing** | Model predictive control finishes 11 of 12 races with varied drones, averaging 17.1 s. A neural network finishes 12 of 12, but takes 39.3 s | [aerosim-lab](aerosim-lab/docs/guide.md#3-results) |
| **Lap-time model** | Fitted to one real F1 lap, then predicted 7 other circuits with a mean error of 1.65% (4.6% at worst, at low-downforce Monza, which is outside those 7) | [motorsport](motorsport/) |
| **Airflow simulation** | Lift within 0.8% and drag within 3.7% of NASA's reference for the NACA 0012 wing section at 10° | [aerostudio](aerostudio/) |

## Start here: flight software for a 767

![The 767 in a turn, with flight display, engine display and live task timeline](docs/media/boeing.jpg)

An autopilot built the way avionics software is built, following the shape of DO-178C (practice, not certified):

- **Written requirements** trace to [C code](boeing/ofp/src/fc.c) with no heap and a fixed 50 Hz step, then to the tests that prove them.
- **Real-time tasks** with a watchdog, priority inheritance and a 10 ms deadline. Hang a task or cause a priority inversion from the
  viewer and watch what happens.
- **Tests that are tested.** At 100% MC/DC coverage, the first test suite still caught only 117 of 263 planted bugs. Stall protection
  could have pushed the nose the wrong way unnoticed. The requirements and tests were then rewritten; [the story is here](boeing/ofp/README.md).

One command checks all of it: `.venv/bin/python -m boeing.ofp.verify`.

## Self-driving in Los Angeles

![A Lexus ES 350 following its planned path through downtown Los Angeles](docs/media/city.jpg)

Lidar perception, tracking, prediction, planning and control through 56 real signalled junctions, with about 130 other vehicles,
pedestrians and jaywalkers. Each version sat an exam on trips it had never seen. [What broke and how it was fixed](city/README.md)
includes the failed exams. It now drives a 2008 Lexus ES 350, modelled from
federal test measurements, and passes all 9 of its hardware checks, in simulation. Alongside it, [drive](drive/) is the C safety controller that
decides what the computer is allowed to do to the steering and brakes.

## Racing on real circuits

![A car's view in the rain: its planned path, green to accelerate and red to brake, and a box around the car it has detected](docs/media/race-rain.jpg)

Eight cars that drive themselves at the limit of grip, on 25 real circuits from Monza to Suzuka. They brake, slide, countersteer,
use the slipstream and overtake. They work out where they are, who is near and how slippery the road is from noisy sensors, so when it
rains they slow down by themselves. The car's grip and power were fitted to a real F1 lap. [How the driver works, and what broke on the
way](motorsport/README.md#the-autonomous-driver).

## Commanding a fleet

![Matrix, a web command center with drones in formation over a valley](docs/media/matrix.jpg)

[Matrix](matrix/) runs a drone fleet over a 6 × 6 km valley, live in the browser or on a phone: missions, formations and dogfights,
on the same flight model that is tested with real ArduPilot firmware.

## Finding cars by radar

![A radar aircraft over the valley, with tracked cars and the radar picture before and after clutter removal](docs/media/radar.jpg)

[radar](radar/) puts a 16-channel radar on a small aircraft flown by the aerosim engine. It finds the cars on the valley's roads from raw
echoes, through clutter, hills and buildings, with one channel dead. Cars in its view were tracked 91% of the time.

## Checked against the real world

| Simulated and real F1 lap at Suzuka | Simulated airflow against NASA and wind-tunnel data |
|---|---|
| ![Speed traces of the real and simulated lap](docs/media/f1-suzuka.png) | ![Lift, drag and pressure compared with published data](docs/media/naca0012.png) |

## Run it

Needs Python 3.11+, CMake and a C/C++ compiler. Checked from a fresh copy on macOS; GitHub runs the same commands on Linux.

```
python3 lab.py setup          # install and build, a few minutes
python3 lab.py demo boeing    # or: race, city, matrix, drive, radar
python3 lab.py test           # every test suite, about 2 minutes
```

Some 3D models have licences that don't allow sharing, so a fresh copy draws simple shapes in their place. The simulations are the same.

## All ten projects

| Project | What it is | State |
|---|---|---|
| [boeing](boeing/) | 767 flight model, C flight program, simulated FreeRTOS, live flight deck | Working; one requirement open |
| [city](city/) | Self-driving stack in simulated LA traffic | Working; all 9 hardware checks pass in simulation |
| [drive](drive/) | Safety controller and in-car screen for a real Lexus ES 350, with a [bench build plan](drive/bench/) | Simulation; hardware not bought yet |
| [aerosim-lab](aerosim-lab/) | C++20 engine: aircraft, racing, sensors, control, learning, with Betaflight and ArduPilot firmware in the loop | Working; the Unreal app is not compiled yet |
| [matrix](matrix/) | Drone fleet command center | Working |
| [dronesim-dashboard](dronesim-dashboard/) | Repeatable fault-injection tests for any drone autopilot, in any language | Working |
| [aerostudio](aerostudio/) | Airflow simulation with published pass criteria | Milestone 1 of 4 |
| [motorsport](motorsport/) | Autonomous cars racing on 25 real circuits, with a lap model checked against F1 data | Working |
| [radar](radar/) | Airborne radar that tracks traffic in the aerosim valley, from raw echoes to tracks | Working, in simulation |
| [nav](nav/) | Flying without GPS | Step 1 of 6: sensors and baselines |

```mermaid
flowchart LR
  E["aerosim-lab<br/>C++ engine"] --> M["matrix"] --> N["nav"]
  F["dronesim-dashboard"] --> M
  E --> RD["radar"]
  E -. real firmware .- A["ArduPilot, Betaflight"]
  AS["aerostudio"] -- air model --> B["boeing"] & R["motorsport"]
  D["drive"] --- C["city"]
```

Map data © OpenStreetMap contributors.
