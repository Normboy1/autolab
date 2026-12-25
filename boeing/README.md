# 767 flight-software lab

Write flight software for a Boeing 767 and fly it, live in the browser or in scored test flights.

```
.venv/bin/python -m boeing.mesh 76682_max.zip                  # once: convert the 3D model
.venv/bin/python -m boeing.app --fsw boeing/my_fsw.py          # http://127.0.0.1:8098/
.venv/bin/python -m boeing.check --fsw boeing/my_fsw.py        # eight test flights, pass or fail
```

**[`my_fsw.py`](my_fsw.py) is your file.** It starts with wings-level and pitch hold only, so it fails the test flights.
Edit it, save it, press RESTART in the viewer. [`fsw.py`](fsw.py) is a complete worked example that passes all eight; run it by
leaving out `--fsw`.

**[`ofp/`](ofp/) is the same autopilot as real avionics software**: C, written requirements, traced tests, one-command verification.
**[`rtos/`](rtos/) runs that program as real-time tasks** on a simulated FreeRTOS, with task failures to try.

The 767 flies a loop of six waypoints by itself, and starts a new flight after a crash. Change a target and you have control; **Fly
route** gives it back. The route planner is part of the viewer, not of the flight program, and uses the exact position.

## The interface

`FlightSoftware.step(sensors, targets, dt)` is called 50 times a second and returns `Commands`.

| | |
|---|---|
| `targets` | `alt_ft`, `speed_kt`, `heading_deg`, `flaps`: what the viewer or the test flight asks for |
| `sensors` | Three airspeeds (`airspeed_kt`) and two angle-of-attack vanes (`aoa_deg`), which can fail; attitude, body rates, altitude, engines and position. The full list is in `B767.sensors()` in [`aircraft.py`](aircraft.py) |
| `Commands` | `aileron`, `elevator`, `rudder`, `trim`: −1 to 1, positive rolls right, pitches up, yaws right. `throttle` (left, right) and `speedbrake`: 0 to 1. `flaps` in degrees |
| `self.warnings` | A list of texts to show on the display |

If your software raises an error, the viewer shows it and the controls stay where they were. An endless loop freezes the
simulation; stop it with Ctrl-C.

## Test flights

`cruise`, `climb`, `descend_slow`, `turn`, `approach`, `engine_out`, `bad_airspeed`, `bad_aoa`. Each is judged on the aircraft's
true state: altitude, speed and heading over the last 30 s, plus bank angle, g and the airframe speed limit throughout.
`--only turn` runs one.

## What is real

- Published: dimensions, weights, thrust class and speed limits of the 767-200.
- Estimated: every aerodynamic coefficient and the inertias. Boeing does not publish them. It should fly like a large twin jet, but
  it has not been checked against flight data. **Simulation only: never use it for a real aircraft.**
- Not modelled: landing gear, take-off, landing, icing, hydraulics, structural flexing.

The 3D model is a download with an unknown licence, so neither the archive nor the converted file (`runs/boeing/`) is in git. Its
fuselage is the right length but its wings are about 4 m short in total span; the flight model uses the published span. Without it the
viewer draws a simple stand-in.

The viewer listens on this computer only. To open it through a tunnel, start it with `--token SECRET` and add `?token=SECRET` to the
address.
