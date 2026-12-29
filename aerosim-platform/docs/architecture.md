# Architecture

AEROSIM simulates civilian aircraft and spacecraft, runs flight software against them, and records evidence that both work.
Parts marked M2 to M5 are designed but not built; see the [roadmap](roadmap.md).

```mermaid
flowchart LR
  subgraph host[Development computer]
    SC[Scenario JSON] --> EN[Engine<br/>fixed steps, thread pool]
    EN --> AC[Aircraft<br/>JSBSim]
    EN --> SP[Spacecraft<br/>RK4, J2]
    EN --> LOG[(Recording<br/>.asp)]
    LOG --> CLI[aerosim: run, replay, export, bench]
    LOG -.M3.-> GUI[Qt 6 display]
    EN -.M2.-> SIL[Flight computer<br/>software in the loop]
  end
  EN -.M4.-> LINK[Serial or UDP link] -.-> HW[FreeRTOS target<br/>QEMU, then a board]
```

## Parts

| Part | Files | Job | Depends on |
|---|---|---|---|
| State | `state.hpp` | The one definition of a vehicle's state: fields, units, order | nothing |
| Model | `model.hpp` | Interface of anything simulated: `step()`, `state()` | State |
| Aircraft | `aircraft.*` | Adapter around JSBSim. No JSBSim type leaves this file | Model, JSBSim |
| Spacecraft | `orbit.*` | Orbital mechanics and the spacecraft model | Model, Eigen |
| Engine | `engine.*`, `thread_pool.*` | Steps all models, collects states in a fixed order | Model |
| Recording | `log.*` | Writes and checks the binary format in the [interface document](icd.md) | State |
| Scenario | `scenario.*` | Reads and checks JSON | nothing |
| Command line | `apps/aerosim.cpp` | `run`, `replay`, `export`, `info`, `bench` | all |

## Decisions

**Time is a count.** A vehicle at rate *r* is at time *n / r* after *n* steps. Nothing adds up small time steps, so 120 Hz stays exact.
Each vehicle's rate is a multiple of the recording rate, so all vehicles meet at every recorded moment.

**Deterministic with threads.** Each model is touched by one thread at a time and shares nothing with the others. Workers fill slots
chosen in advance, and one thread writes them out in vehicle order. The number of threads can change the speed but not the result.
Vehicles do not affect each other in M1, so a worker may run up to 64 recorded moments ahead before all wait for each other. Coupled
vehicles would need that to be 1.

**What "deterministic" does not cover.** Bit-identical results are promised for the same build on the same kind of processor. Compilers and
maths libraries round differently, so the recording names the build that made it, and `replay` says so when they differ.

**Failures are contained.** A model that throws or gives a non-finite state is frozen and marked `FAULT`. The others continue.

**Units and frames.** SI and radians everywhere outside `aircraft.cpp`, which converts JSBSim's feet and slugs. Frames are in the
[interface document](icd.md).

**Existing lab code.** The lab already has parts that later milestones use instead of new ones:

| Already in the repository | Used for |
|---|---|
| `boeing/ofp/src/fc.c`: C99 autopilot with traced requirements and voting between sensors | M2 flight software. Its gains are for a 767, so it needs new ones for the Cessna |
| `boeing/rtos/app/`: the same autopilot as five FreeRTOS tasks, and a simulated kernel checked against the real one | M2 scheduling, M4 target |
| `boeing/ofp/verify.py`: requirement tracing | Pattern for `tools/trace.py` |
| `aerosim-lab/cmake/Dependencies.cmake` | Pattern for dependencies |

`aerosim-lab` itself stays separate: it is a drone and racing engine on a flat Earth, and orbits and JSBSim need a round one.
