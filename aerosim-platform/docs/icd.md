# Interface control document

## 1. Frames

| Name | Definition |
|---|---|
| ECI | Origin at the Earth's centre, z through the north pole, not rotating. x points at longitude 0 at simulation time 0 |
| ECEF | Same origin and z, turning with the Earth at 7.292115e-5 rad/s |
| NED | North, east, down at the vehicle, on the WGS 84 ellipsoid |
| Body | x forward, y right, z down. For the spacecraft: x along the track, y opposite to the orbit normal, z towards the Earth's centre |

ECI is not tied to a calendar date: there is no sidereal time, precession or polar motion.

## 2. Vehicle state

All fields are 64-bit IEEE 754, in this order. A field that does not apply to a vehicle is 0.

| Field | Unit | Meaning |
|---|---|---|
| `t` | s | Simulation time |
| `lat`, `lon`, `alt` | rad, rad, m | Geodetic position, WGS 84 |
| `rx`, `ry`, `rz` | m | Position, ECI |
| `vx`, `vy`, `vz` | m/s | Velocity, ECI |
| `qw`, `qx`, `qy`, `qz` | - | Rotation from ECI to body. `qw` is never negative |
| `roll`, `pitch`, `yaw` | rad | Attitude relative to NED; yaw is true heading, 0 to 2π. Aircraft only |
| `p`, `q`, `r` | rad/s | Body rates relative to ECI |
| `tas` | m/s | True airspeed. Aircraft only |
| `mach` | - | Aircraft only |
| `alpha`, `beta` | rad | Angle of attack, sideslip. Aircraft only |
| `rho`, `pressure`, `temperature` | kg/m³, Pa, K | Air at the vehicle. Aircraft only |
| `wind_n`, `wind_e`, `wind_d` | m/s | Where the air moves to, turbulence included. Aircraft only |
| `elevator`, `aileron`, `rudder`, `throttle` | - | Commands, −1 to 1; throttle 0 to 1. Aircraft only |
| `elevator_pos`, `aileron_pos`, `rudder_pos` | rad | Where the surfaces really are; `aileron_pos` is the left one. Aircraft only |
| `fc_mode`, `fc_waypoint` | - | Flight computer: mode (section 6), and the waypoint it is flying to, from 0 |
| `fc_faults` | bits | Bit *c* is 1 while the fault with code *c* is active (section 6) |
| `fc_eas`, `fc_alt`, `fc_roll`, `fc_pitch`, `fc_heading` | m/s, m, rad | What the flight computer believes, from its sensors |
| `fc_eas_cmd`, `fc_alt_cmd`, `fc_roll_cmd` | m/s, m, rad | What it is steering to |
| `fc_off_track` | m | How far right of its line it believes it is |
| `fc_delay` | s | From measuring to moving the controls, for the last command obeyed |

The `fc_` fields come from telemetry packets, 20 a second, and are 0 for vehicles without a flight computer. They can differ from the truth in
the other fields: that is what they are for.

A command and a position can differ for good reason: the elevator of JSBSim's `c172x` has slack, and ignores commands under about 0.06.

Status: 0 `OK`, 1 `ENDED` (within 2 m of the ground), 2 `FAULT` (model error or non-finite state). After 1 or 2 the state stays as it was.

## 3. Recording (`.asp`), version 1

Little-endian, no padding. CRC is CRC-32 (IEEE 802.3, as in zlib).

| Part | Content |
|---|---|
| Start | 8 bytes `ASPLOG01`; u32 header length; header, JSON in UTF-8; u32 CRC of the header |
| State record, repeated | u32 `0x314D5246`; u32 vehicle; u64 moment; u32 status; the state fields; u32 CRC of everything before it in the record |
| End | u32 `0x31444E45`; u64 number of state records; u64 FNV-1a hash of all state records; u32 CRC of the end record |

The header has `format`, `fields` (names in order), `scenario` (complete), `build` (version, compiler, system, processor, JSBSim version) and
`model_hash` (of the aircraft files used). Records are ordered by moment, then vehicle. Moment *k* is at time *k / record_hz*. A file without a valid
end was cut short; everything before the first bad record can be used.

## 4. Scenario

```json
{
  "name": "example", "duration_s": 60, "record_hz": 20,
  "vehicles": [
    {"type": "aircraft", "name": "cessna", "model": "c172x", "rate_hz": 120,
     "lat_deg": 40, "lon_deg": -83, "alt_m": 1500, "airspeed_mps": 55, "heading_deg": 90,
     "wind_mps": [5, 0, 0], "turbulence": 3, "seed": 1,
     "inputs": [{"t": 5, "elevator": -0.1}, {"t": 6, "elevator": 0}]},
    {"type": "spacecraft", "name": "sat", "rate_hz": 20, "j2": true,
     "a_km": 6778.137, "e": 0.001, "i_deg": 51.6, "raan_deg": 0, "argp_deg": 0, "nu_deg": 0}
  ]
}
```

| Key | Allowed | Default |
|---|---|---|
| `duration_s` | 0 < x ≤ 1 000 000, a whole number of recorded moments | required |
| `record_hz` | 1 to 1000, whole | 20 |
| `rate_hz` | 1 to 2000, whole, a multiple of `record_hz` | 120 aircraft, 20 spacecraft |
| `airspeed_mps` | 10 to 400, true airspeed | required |
| `alt_m` | 0 to 25 000 above the ellipsoid; the ground is at 0 | required |
| `turbulence` | 0 (off) to 7: severity of the MIL-F-8785C model in JSBSim | 0 |
| `inputs` | In order of time. `elevator`, `aileron`, `rudder`, `throttle` are added to the trimmed position and hold until changed | none |
| `a_km`, `e` | Lowest point at least 120 km up; 0 ≤ `e` < 0.95 | required |

`"flight_computer"` in an aircraft puts the flight computer at the controls (then without `inputs`):

```json
"flight_computer": {
  "route": [{"lat_deg": 40.0, "lon_deg": -82.9, "alt_m": 1000, "airspeed_mps": 52}],
  "faults": [{"t": 60, "until": 90, "where": "air1", "signal": "airspeed", "kind": "bias", "value": 20},
             {"t": 120, "where": "CONTROL", "kind": "hang"}],
  "links": [{"where": "all", "delay_ms": 100, "jitter_ms": 50, "loss": 0.2, "damage": 0.01}]
}
```

| Key | Meaning |
|---|---|
| `route` | 1 to 32 waypoints; after the last, the first again. `airspeed_mps` here is equivalent airspeed |
| `faults`, sensors | `where`: `air1` to `air3`, `iru1` to `iru3`, `gps`. `kind`: `bias` (adds `value`), `drift` (adds `value` each second), `noise` (standard deviation `value`), `frozen`, `silent`, `invalid` (not a number). `signal`: one of those in section 5; needed for the first three, otherwise all |
| `faults`, tasks | `where`: a task of section 6. `kind`: `hang`, or `slow` (takes `value` times as long) |
| `until` | End of the fault; default: never |
| `links` | `where`: a port of section 5 or `all`. Later entries replace earlier ones. Jitter is spread evenly from 0; `loss` and `damage` (one flipped bit) are shares of the packets |
| `rate_hz` | 50, 100, 200, 250, 500, 1000 or 2000; default here 200 |

## 5. Packets between vehicle and flight computer, version 1

One packet per datagram, little-endian. M4 adds framing for serial lines.

| Byte | Content |
|---|---|
| 0 | `0xA5` |
| 1 | Version, 1 |
| 2 | Port |
| 3 | Number of words, *n*, up to 16 |
| 4 to 7 | Sequence number, one more each time |
| 8 to 11 | Time of measurement, µs, wraps after 71 minutes. In a command: that of the sensor data it answers |
| 12 | *n* words of 32 bits: IEEE 754 floats unless said otherwise |
| 12 + 4*n* | CRC-32 of everything before it |

A receiver ignores a packet that is damaged, or whose number is not newer than the last. After a silence it accepts any number.

| Port | Rate | Words |
|---|---|---|
| 0 to 2: `air1` to `air3` | 50 Hz | `airspeed` (equivalent, m/s), `altitude` (m), `climb` (m/s) |
| 3 to 5: `iru1` to `iru3` | 50 Hz | `roll`, `pitch`, `heading` (rad), `p`, `q`, `r` (rad/s) |
| 6: `gps` | 10 Hz | `north`, `east` (latitude and longitude, whole numbers of 1e-7 degrees; faults are given in metres), `north_speed`, `east_speed` (m/s) |
| 7: `command` | 50 Hz | elevator, aileron, rudder, throttle: added to the positions at engagement. Positive is nose down, roll right, yaw left, more power |
| 8: `telemetry` | 20 Hz | u32 mode + 256 × waypoint; u32 fault bits 0 to 31; u32 bits 32 to 40; the `fc_` values of section 2 in that order without `fc_delay`; u32 length of the fault journal; one line of it: u32 number, u32 ms, u32 code + 256 if the fault began |

The simulated sensors have noise and a fixed error per unit, sized as for light aircraft: `src/sensors.cpp`.

## 6. Flight computer

| Task, highest priority first | Every | Deadline | Job |
|---|---|---|---|
| `MONITOR` | 10 ms | 2 ms | Watches deadlines, and takes over if `CONTROL` stops for 60 ms |
| `INPUTS` | 20 ms | 5 ms | Checks packets, votes between units |
| `TELEMETRY` | 50 ms | 10 ms | Reports. Above `CONTROL` so that it can still report when `CONTROL` hangs |
| `CONTROL` | 20 ms | 10 ms | Steering to commands |
| `GUIDANCE` | 100 ms | 50 ms | Position, wind, route |

| Mode | When | What it does |
|---|---|---|
| 0 Waiting | Not every group of sensors has been heard | Sends no commands |
| 1 Route | Normal | Flies the route. Without a first GPS position: straight on, at the height and speed of engagement |
| 2 Hold | No air data can be trusted | Usual pitch and power; still follows the course |
| 3 Neutral | No attitude can be trusted | Controls back to where they were at engagement |
| 4 Backup | `CONTROL` stopped | `MONITOR` keeps the wings level and the usual pitch |

Fault codes 0 to 34 are 5 × port + kind:

| Kind | Raised when | Goes away |
|---|---|---|
| 0 Silent | Nothing for 0.5 s (GPS 1.5 s) | After 1 s of good data |
| 1 Damaged | More than about one packet in ten is damaged. For information: the good ones are still used | When packets are good again |
| 2 Range | 5 impossible values in a row | After 1 s of good data |
| 3 Frozen | The same number 25 times in a row (GPS 10) | Never |
| 4 Disagrees | About 1 s beyond the limit | Never |

The limits, from the middle value of three units: airspeed 5 m/s, altitude 30 m, climb 4 m/s, roll and pitch 4°, heading 10°, rates 0.15 rad/s. For
the GPS: 25 m between its position and the sum of its velocity over the last 10 to 20 s. A drift slower than about 1.3 m/s is
therefore not noticed.

| Code | Meaning |
|---|---|
| 35 | No air data can be trusted |
| 36 | No attitude can be trusted |
| 37 | No GPS position; dead reckoning, if there was one before |
| 38 | `CONTROL` missed a deadline |
| 39 | `CONTROL` stopped, and `MONITOR` has taken over |
| 40 | Another task missed a deadline |

The target link is added here in M4.
