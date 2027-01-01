# Software requirements

Generated from `srs.toml` by `tools/trace.py`. Do not edit.

Finished milestone: M2. Later requirements are planned, not built.

## Simulation engine

| | Due | Requirement |
|---|---|---|
| SIM-001 | M1 | The engine shall advance every vehicle with a fixed step, set per vehicle from 1 to 2000 Hz. |
| SIM-002 | M1 | Simulation time shall be derived from an integer step count, so that rounding error does not accumulate. |
| SIM-003 | M1 | Two runs of one scenario on the same build shall give bit-identical recordings. |
| SIM-004 | M1 | The recording shall be bit-identical for any number of worker threads from 1 to 64. |
| SIM-005 | M1 | If a vehicle's state becomes non-finite or its model reports an error, the engine shall freeze that vehicle, mark it FAULT, and continue the others. |
| SIM-006 | M1 | An exception in a worker thread shall reach the caller, and shall not end the process or block other work. |

## Aircraft model

| | Due | Requirement |
|---|---|---|
| AIR-001 | M1 | The aircraft shall be simulated in six degrees of freedom by JSBSim, from its published aircraft files. |
| AIR-002 | M1 | At the start, the aircraft shall be trimmed: over the next 10 s without control input, altitude shall stay within 5 m and true airspeed within 0.5 m/s. |
| AIR-003 | M1 | Temperature, pressure and density shall agree with the 1976 US Standard Atmosphere within 0.2 % from 0 to 20 km. |
| AIR-004 | M1 | Steady wind and seeded turbulence shall be configurable, and the same seed shall give the same turbulence. |
| AIR-005 | M1 | Halving the step shall reduce the integration error: the difference between 120 and 240 Hz shall be smaller than between 60 and 120 Hz. |
| AIR-006 | M1 | When the aircraft comes within 2 m of the ground, that vehicle shall stop and be marked ENDED. Landing is not simulated yet. |

## Spacecraft model

| | Due | Requirement |
|---|---|---|
| ORB-001 | M1 | Without J2, the propagated orbit shall match the analytic two-body solution within 1 m after 10 orbits (400 km, 1 s step). |
| ORB-002 | M1 | With J2, the drift of the ascending node shall match first-order theory within 1 %. |
| ORB-003 | M1 | Orbital energy, including J2, shall be conserved within 1e-9 relative over 10 orbits (400 km, 1 s step). |
| ORB-004 | M1 | The J2 orbit shall agree with JSBSim's own orbital integration within 100 m over 1500 s. |
| ORB-005 | M1 | Geodetic latitude, longitude and height on WGS 84 shall convert to Earth-fixed coordinates and back within 1 mm, up to 2000 km. |

## Recording and replay

| | Due | Requirement |
|---|---|---|
| LOG-001 | M1 | Every run shall be recordable in the binary format of the interface control document, with the scenario inside it. |
| LOG-002 | M1 | The reader shall detect any damaged record and any recording that was cut short. |
| LOG-003 | M1 | The replay command shall run the recorded scenario again, compare every record bit for bit, and name the first difference. |
| LOG-004 | M1 | Recordings shall export to CSV with names and units. |

## Scenarios

| | Due | Requirement |
|---|---|---|
| CFG-001 | M1 | Scenarios shall be JSON. Unknown keys, wrong types and out-of-range values shall be rejected with a message that names the key. |

## Flight software

| | Due | Requirement |
|---|---|---|
| FSW-001 | M2 | The flight computer shall run its tasks at fixed rates and priorities behind one operating-system interface. |
| FSW-002 | M2 | The flight computer shall see and move the vehicle only through sensor and command packets. |
| FSW-003 | M2 | It shall monitor deadlines, sensor validity and task health, and report each fault with a time and a code. |
| FSW-004 | M2 | After any single injected sensor fault, in turbulence of severity 3, bank shall stay under 45 degrees, and in level flight altitude within 40 m and airspeed within 10 m/s of what is commanded. |
| FSW-005 | M2 | Latency, jitter, loss and damage shall be injectable on every link between simulation and flight computer. |
| FSW-006 | M2 | A sensor fault whose error stays beyond the comparison limit shall be reported within 2 s, unless it is a GPS position that has been wrong by the same amount since the first one. One hour of healthy flight in turbulence of severity 3 shall give no report. |
| FSW-007 | M2 | With healthy sensors, in a steady 8 m/s wind, the aircraft shall fly its route within 50 m of the line on straight legs, and in level flight within 15 m of the commanded altitude and 3 m/s of the commanded airspeed. |
| FSW-008 | M2 | Every packet shall carry a checksum and a sequence number. Damaged, repeated and late packets shall not be used. |
| FSW-009 | M2 | With 100 ms delay, 50 ms jitter and 20 % loss on every link at once, the limits of FSW-004 shall hold. |
| FSW-010 | M2 | If the control task stops, another task shall take over within 100 ms and keep bank under 45 degrees for 60 s. |
| FSW-011 | M2 | With no trustworthy air data the aircraft shall hold attitude and power. With no trustworthy attitude the controls shall return to where they were at engagement. |
| FSW-012 | M2 | The flight software shall use no heap memory, exceptions or run-time type information. |

## Laboratory test bench

| | Due | Requirement |
|---|---|---|
| HIL-001 | M4 | The same flight software source shall run on FreeRTOS on an ARM Cortex-M target, first emulated in QEMU. |
| HIL-002 | M4 | The simulation shall run in lockstep and in real time with a target over a serial or UDP link. |

## Engineering display

| | Due | Requirement |
|---|---|---|
| GUI-001 | M3 | A Qt 6 application shall show attitude, altitude, velocity, health and live graphs. |
| GUI-002 | M3 | It shall show aircraft and spacecraft in 3D with selectable cameras, live and from a recording. |

## Verification

| | Due | Requirement |
|---|---|---|
| VER-001 | M1 | Each finished requirement shall be traced to at least one passing automated test, checked by the build. |
| VER-002 | M1 | Speed against real time and against the number of threads shall be measurable with one command. |
| VER-003 | M5 | Processor time and memory shall be profiled for each subsystem, and slowdowns over 20 % shall fail the regression check. |
