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

Flight control and sensor interfaces are added here in M2, and the target link in M4.
