# Interfaces

## Units and frames

Metres, seconds, radians, kilograms inside the C++ code. JSON uses kilometres and degrees where its field says so.

| Frame | Meaning | Used for |
|---|---|---|
| J2000 (EME2000) | Fixed in space | Integration, NASA's trajectory, telemetry position |
| TEME | True equator, mean equinox of date | SGP4, all positions sent to the display |
| ECEF (ITRF) | Turns with the Earth, polar motion included | Gravity, ground stations, latitude and longitude on WGS 84 |

J2000 to TEME: IAU 1976 precession and IAU 1980 nutation (terms from 0.0005 arcseconds). The published daily corrections to that nutation, about 0.1 arcseconds or
4 m at the station, are not applied.

Times are UTC. In C++, whole microseconds since 1970 without leap seconds.

## Telemetry packets

CCSDS space packets (133.0-B), big-endian. The fields of each packet are in [telemetry.toml](../interfaces/telemetry.toml).

| Bytes | Content |
|---|---|
| 0 to 3 | Marker `1A CF FC 1D` |
| 4 to 5 | Version 0, telemetry, secondary header present, packet number (100 to 104) |
| 6 to 7 | `11`, then a 14-bit count for each packet number, 0 after 16383 |
| 8 to 9 | Bytes after this field, less one |
| 10 to 17 | Time (301.0-B day-segmented): days since 1958 (2), milliseconds of the day (4), microseconds (2) |
| 18 on | Fields, in the order of the definition |
| last 2 | CRC-16 (polynomial 0x1021, start 0xFFFF) over byte 4 to the end of the fields |

| Packet | Number | Every |
|---|---|---|
| orbit | 100 | 1 s |
| power | 101 | 1 s |
| thermal | 102 | 5 s |
| status | 103 | 5 s |
| event | 104 | when something happens |

## The `spacelab` program

| Command | Output |
|---|---|
| `tracks --elements F --rotation F --start TIME --minutes N [--step S] [--ephemeris F] [--state x,y,z,vx,vy,vz]` | JSON: positions, ground points, sunlight, Earth angle, Sun |
| `passes --elements F --rotation F --stations F --start TIME --hours N [--elevation DEG] [--state ...]` | JSON: rise, highest point and set |
| `telemetry --rotation F [--start TIME] [--seed N] [--rate R] [--seconds N]` | Packets |

`telemetry` reads lines from standard input: `rate R` (0 to 600), `fault NAME on` or `off`, `quit`. These control the simulation. They are not commands to a
spacecraft, which come in milestone 3. Exit codes: 0 fine, 1 error with the reason on standard error, 2 wrong use.

## Web socket

JSON at `ws://localhost:8300/socket`, only from pages of the same server.

| From the ground station | When | Content |
|---|---|---|
| `hello` | On connecting and after a restart | Definitions, sources, history, events, orbits |
| `telemetry` | 5 times a second | Newest values, limit states, link counts, new events and history points |
| `tracks` | When the window moves on | 200 minutes of orbits, a point a minute |
| `passes` | Every 6 mission hours | The next 24 hours |
| `problem` | After a command that was refused | The reason |

| To the ground station | |
|---|---|
| `{"cmd": "rate", "value": 0, 1, 10, 60 or 600}` | Speed of time |
| `{"cmd": "fault", "name": "...", "on": true}` | Cause or remove a fault |
| `{"cmd": "now"}` | Restart |
