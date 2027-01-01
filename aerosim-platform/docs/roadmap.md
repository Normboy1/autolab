# Roadmap

Each milestone ends with a working program, passing tests and updated documents. No milestone starts on top of a failing one.

| | Milestone | Finished when |
|---|---|---|
| **M1** (done) | **Engine**: JSBSim aircraft, orbiting spacecraft, threads, recording, replay, traced tests | Every M1 requirement in the [SRS](requirements/SRS.md) has a passing test |
| **M2** (done) | **Flight computer, software in the loop**: scheduler, sensor interface, health monitor, fault detection, injected sensor faults and link delay | The aircraft flies a mission through every single-fault case |
| M3 | **Qt 6 display**: instruments, graphs, 3D aircraft and orbit, cameras, playback | It runs live and from a recording at 60 frames a second |
| M4 | **Laboratory bench**: the same flight software on FreeRTOS, in QEMU first, then on a Cortex-M board | The M2 missions pass in lockstep on the emulated target, and on a board if one is available |
| M5 | **Release**: profiling, performance limits, Docker image, installers, verification report, interview scenarios | A clean computer goes from clone to demo with the README alone |

## Risks

| Risk | Answer |
|---|---|
| No development board is here yet | QEMU emulates one. Until a real board is used, reports say "emulated target", not "hardware" |
| Windows cannot be tested on this Mac | GitHub Actions builds and tests it |
| JSBSim is LGPL 2.1 and linked statically | The full source and build files are public, so anyone can relink. A closed product would need a shared library |
| Results differ in the last digits between compilers | Bit-exact replay on one build; tolerances against theory on all |

## Limits of the claims

This follows ideas from aerospace practice: written requirements, traced tests, defined interfaces, contained failures. It is **not**
certified and does not claim to meet DO-178C, DO-331 or MISRA C++. It is for civilian simulation and laboratory use.
