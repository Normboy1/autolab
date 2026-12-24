# GPS-denied navigation

**Goal:** fly a Stork across the Ridgeview valley with GPS jammed or spoofed and still know where it is.
It uses only what it carries: an IMU, a barometer, a magnetometer, a pitot tube, a downward camera, and a map of the valley.

**Target:** a 10 km mission without GPS that ends within about 15 m of the true position.
The result must be measured over Monte Carlo runs, and every failure case explained.

## Status

| Step | What | State |
|---|---|---|
| 1 | Realistic sensors, flight harness, baselines | **done** |
| 2 | Visual odometry from the nadir camera + error-state Kalman filter (15 states) | next |
| 3 | Map matching: absolute fixes from the camera against the valley map | |
| 4 | Integrity: uncertainty, outlier rejection, spoof detection, "climb or go to a landmark" | |
| 5 | Monte Carlo: 1000 missions, error over time, failure analysis | |
| 6 | Matrix: GPS on/off per drone, estimated position against truth with its uncertainty | |

## Sensors (`sensors.py`)

| Sensor | Rate | Error model |
|---|---|---|
| IMU (ICM-42688 class) | 200 Hz | white noise, turn-on bias after ground calibration, bias random walk, range, quantisation |
| Barometer (MS5611 class) | 50 Hz | 0.25 m noise, weather drift of about 1 m per 10 min, static-port error growing with airspeed |
| Magnetometer | 50 Hz | valley field with 4° declination, noise, residual hard-iron offset, pusher-motor interference |
| Pitot | 25 Hz | 0.3 m/s noise, about 2 % scale error |
| GPS (u-blox class) | 5 Hz | 0.1 s latency, slowly correlated error. Modes: `ok`, `denied`, `spoofed` (a growing false offset) |
| Nadir camera | 10 Hz | 320 × 240, 60° field of view, rendered by the aerosim engine; pixel noise, exposure jitter |

## Harness (`harness.py`)

`Run` flies a mission with the Matrix autopilot and streams each measurement to any number of estimators, as it happens.
The autopilot flies on the true state, so this measures how well each estimator knows where the aircraft is.
Flying on the estimate comes later.

## Baselines (`baselines.py`)

These are what a drone falls back on today. Results below are for seed 1: GPS lost at 60 s, a 4 m/s wind, and 4.9 km flown without GPS.

| Time without GPS | Pure inertial | Airspeed dead reckoning |
|---|---|---|
| 30 s | 21 m | 28 m |
| 2 min | 404 m | 93 m |
| 4 min | 4.5 km | 167 m |
| 6 min | 14.7 km | 175 m |

- **Pure inertial:** the IMU's errors integrate twice, so the error grows roughly with the cube of time. A MEMS IMU on its own is useless within about two minutes.
- **Airspeed dead reckoning:** this is what ArduPilot does. It looks good here only because the mean wind is steady. A wind shift, or the pitot's scale error, turns straight into position drift with nothing to correct it. Step 5 will add wind shifts to the Monte Carlo runs.

## Honest limits

- The camera and the map in step 3 come from the same renderer. That is optimistic: real satellite imagery differs from what the camera sees in season, lighting and resolution. Step 3 will build the map under different lighting, with blur and colour shifts, and match on edges, not raw pixels.
- The valley is flat-earth and 6 km across. Earth curvature and rotation don't matter at this scale.

## Run

```
.venv/bin/python -m pytest -q nav/tests
```
