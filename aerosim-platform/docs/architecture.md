# Architecture

AEROSIM simulates civilian aircraft and spacecraft, runs flight software against them, and records evidence that both work.
Parts marked M3 to M5 are designed but not built; see the [roadmap](roadmap.md).

```mermaid
flowchart LR
  subgraph host[Development computer]
    SC[Scenario JSON] --> EN[Engine<br/>fixed steps, thread pool]
    EN --> AC[Aircraft<br/>JSBSim]
    EN --> SP[Spacecraft<br/>RK4, J2]
    EN --> LOG[(Recording<br/>.asp)]
    LOG --> CLI[aerosim: run, replay, export, bench]
    LOG -.M3.-> GUI[Qt 6 display]
    AC --> SE[Sensors<br/>noise, faults] --> LK[Links<br/>delay, loss, damage] --> FC[Flight computer<br/>5 tasks]
    FC --> LK2[Command link] --> AC
  end
  EN -.M4.-> LINK[Serial or UDP link] -.-> HW[FreeRTOS target<br/>QEMU, then a board]
```

The flight computer:

```mermaid
flowchart LR
  P1[Packets from 7 units] --> IN[INPUTS, 50 Hz<br/>check, vote]
  IN --> CO[CONTROL, 50 Hz<br/>attitude, height, speed]
  IN --> GU[GUIDANCE, 10 Hz<br/>position, wind, route]
  GU --> CO --> P2[Command packets]
  MO[MONITOR, 100 Hz<br/>watchdog, backup law] --> P2
  IN --> MO
  CO -.finished frames.-> MO
  IN & CO & GU & MO -.-> TE[TELEMETRY, 20 Hz] --> P3[Telemetry packets]
```

## Parts

| Part | Files | Job | Depends on |
|---|---|---|---|
| State | `state.hpp` | The one definition of a vehicle's state: fields, units, order | nothing |
| Model | `model.hpp` | Interface of anything simulated: `step()`, `state()` | State |
| Aircraft | `aircraft.*` | Adapter around JSBSim. No JSBSim type leaves this file | Model, JSBSim |
| Spacecraft | `orbit.*` | Orbital mechanics and the spacecraft model | Model, Eigen |
| Flight software | `fsw/` | Voting, guidance, control, monitoring. A library of its own: no simulation header, heap, exceptions or RTTI | its own `Os` and `Io` interfaces |
| Piloted aircraft | `flight.*` | Joins aircraft, sensors, links and flight computer into one model | those |
| Sensors, links | `sensors.*`, `link.*` | Turn the truth into packets with noise and faults, and carry them badly if asked | State, packets |
| Simulated OS | `sim_os.*` | Fixed-priority, preemptive scheduling on simulated time | `fsw::Os` |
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

**The flight software does not know that it is simulated.** It is compiled as a separate library that includes nothing from the simulation. It sees packets, a clock and an
operating system through two small interfaces, `fsw::Os` and `fsw::Io`. M4 supplies those from FreeRTOS and a serial line, and leaves the rest as it is.

**Jobs instead of threads.** A task is a job that runs once a period and never blocks: `begin` calculates, `end` gives out the results. The simulated OS puts the task's
processor time, and any interruption, between the two, so the effect of a late task on the flight is real and still the same in every run. The processor times are
estimates until M4 measures them. The lab's simulated FreeRTOS kernel is not used here: it holds its state in globals, so only one computer could run
at a time, and the engine runs dozens in parallel.

**Three units and the middle value.** With three units, one wrong unit can never pull the vote beyond the other two, whatever it says. That holds from the first wrong value, before
anything has been detected. With two left that disagree, neither is believed. GPS is single, so it is checked against itself: its position must move as its velocity says.

**Faults show their effect, not only a flag.** Every loss has a next step down: route, attitude and power, neutral controls. If the control task stops, the monitor flies. A hang of
`MONITOR` itself is not covered: real computers have a hardware watchdog for that, and M4 can have one.

**Units and frames.** SI and radians everywhere outside `aircraft.cpp`, which converts JSBSim's feet and slugs. Frames are in the
[interface document](icd.md).

**Existing lab code.** The lab already has parts that later milestones use instead of new ones:

| Already in the repository | Used for |
|---|---|
| `boeing/ofp/src/fc.c`: C99 autopilot with traced requirements and voting between sensors | Its structure (persistence counters, cascaded loops, integrators that stop at the limits) was carried over to `fsw/`. The code was not: it assumes two jet engines and at least 110 knots |
| `boeing/rtos/app/`: the same autopilot as five FreeRTOS tasks, and a simulated kernel checked against the real one | The task split and the watchdog were carried over; the tasks are used again in M4 |
| `boeing/ofp/verify.py`: requirement tracing | Pattern for `tools/trace.py` |
| `aerosim-lab/cmake/Dependencies.cmake` | Pattern for dependencies |

`aerosim-lab` itself stays separate: it is a drone and racing engine on a flat Earth, and orbits and JSBSim need a round one.
