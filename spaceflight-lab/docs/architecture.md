# Architecture

```mermaid
flowchart LR
  subgraph public [Published data]
    N[NASA station trajectory]
    C[CelesTrak elements]
    E[Earth rotation]
  end
  subgraph core [core: C++20, all the physics]
    T[tracks and passes]
    S[LabSat-1: orbit, power, heat, health monitor]
  end
  subgraph ground [ground: Python]
    K[catalog: fetch, check, keep]
    D[decoder] --> M[limits and alarms]
    H[station and web server]
  end
  W[web: React and three.js]
  I[(interfaces/telemetry.toml)]
  N & C & E --> K --> T
  S -- CCSDS packets --> D
  M --> H
  T -- JSON --> H
  H <-- web socket --> W
  I -.-> S & D & W
```

| Folder | What | Depends on |
|---|---|---|
| `core/` | Time, frames, forces, SGP4, passes, the simulated satellite, and the `spacelab` program | Eigen, nlohmann/json, Vallado's SGP4 |
| `ground/` | Data catalog, packet decoder, limits, web server | websockets |
| `web/` | Display | React, three.js |
| `interfaces/` | The telemetry definition that all three read | |
| `data/` | Stored public data, and reference results for the tests | |
| `tools/` | Generators, `verify.py`, `mutate.py` | |

## Decisions

**Physics only in C++.** The browser reads between computed points and turns the Earth, nothing more, and tests hold it to 1 m of the physics program. Two
implementations of the same physics would drift apart.

**Separate programs, joined by bytes.** The satellite and the ground station share no memory, so telemetry has to survive a real encoder, a stream that can be cut or
damaged, and a decoder written in another language. Either side can be replaced, for example by a processor board.

**One telemetry definition.** The C++ header is generated from `telemetry.toml`, and a test fails if it is out of date. The ground software and the browser learn the
fields when they start.

**SGP4 is not rewritten.** Public orbital elements are only right with the model they were fitted with, so Vallado's published code is used at a fixed version and
checked against its published results. The numerical integrator, frames and forces are this project's own.

**The health monitor sees only sensors.** It gets the values that go into the packets, never the simulation's truth or the list of faults that were caused. The ground
station watches limits separately, so either can catch what the other misses.

**One clock.** All objects are shown at the time of the telemetry. When time runs fast, the page says "Simulated time" and the real satellites are shown where they
are predicted to be.

**Time is an integer.** Whole microseconds, so that steps add up exactly and the same seed gives the same bytes.

**Stored data.** Each source has a dated copy in the repository. Tests never use the network, and the laboratory still starts when a server is down.

## What happens when things go wrong

| Problem | Response |
|---|---|
| A download fails or returns an error page | The last good copy, or the stored one, with the reason shown |
| NASA's file contains a manoeuvre | Not supported yet: the comparison is left out and the page says so |
| Damaged packets | Refused by checksum and counted; reading goes on at the next marker |
| The satellite program stops | A critical event in the log |
| The browser loses the connection | Says "Not connected", stops its clock, and tries again |
| The ground station is killed | The satellite program ends when its input closes |

## Relation to aerosim-platform

The aircraft platform next door has its own simple orbit model (flattening only). Its height formula was taken over from there; everything else here is new,
because following real satellites needs true time, Earth orientation and published models.
