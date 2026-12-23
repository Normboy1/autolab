# Stork flight physics and the sim-to-real stack

The goal: anything trained or tested here should transfer to the real Stork / Stork VTOL with as
little re-tuning as possible. To get there, **the simulated aircraft runs the same firmware as the
real one** (ArduPlane on the SpeedyBee F405 Wing). Only the physics is simulated, and the model is
built from measured or published component data, not from hand-tuned constants.

```
 ┌───────────────────────── companion computer (same code on the real aircraft) ─────────────────────────┐
 │ camera → YOLO detector → tracker → CompanionAutonomy (patrol / follow / orbit / RTL / alerts)         │
 │                    uses ONLY the autopilot's EKF estimate (MAVLink), like the real one                 │
 └──────────────────────────────────────── MAVLink tcp:5760+10I ─────────────────────────────────────────┘
                                                    │
                  ArduPlane 4.7.3 SITL: the real firmware, EKF3, TECS, L1, QuadPlane, failsafes
            SIM_* sensor models: IMU noise/bias, GPS noise + lag, baro, compass, pitot (randomized)
                                                    │  JSON physics interface, lock-step, 600 Hz
                                                    │  (servo/ESC PWMs out, true state back)
                 QuadplaneFDM (python/aerosim/fdm): rigid body + aero + props + motors + battery
                       + servos + atmosphere + wind/turbulence + ground contact
```

The camera renders from the **true** pose and geolocates targets with the **estimated** pose, so
navigation error ends up in target positions the same way it does in flight.

## Running it

```bash
# GCS + autonomy on ArduPilot (browser at http://127.0.0.1:8765, QGroundControl on udp 14550+10I)
PYTHONPATH=python .venv/bin/python tools/uav_server.py --airframe stork_vtol --fc ardupilot [--sitl-instance 1]

# one scripted flight with a report (summary.json, truth.jsonl, plot.png)
PYTHONPATH=python .venv/bin/python tools/sitl_flight_test.py --airframe stork_vtol --weather breezy

# Monte Carlo over randomized aircraft + weather + sensors
PYTHONPATH=python .venv/bin/python tools/sitl_montecarlo.py --airframe stork_vtol --n 20 --speedup 3

# check our .parm files against the firmware's real parameter table
PYTHONPATH=python .venv/bin/python tools/check_parm.py --airframe stork_vtol

# AUTOTUNE / QAUTOTUNE on the model (prints .parm lines)
PYTHONPATH=python .venv/bin/python tools/sitl_autotune.py --airframe stork
PYTHONPATH=python .venv/bin/python tools/sitl_autotune.py --airframe stork_vtol --tune fw
PYTHONPATH=python .venv/bin/python tools/sitl_autotune.py --airframe stork_vtol --tune q --speedup 3

# photos + chase video of a flown run
PYTHONPATH=python .venv/bin/python tools/sitl_media.py runs/sitl_montecarlo/stork_vtol/run_102

# physics unit tests
PYTHONPATH=python .venv/bin/python -m pytest python/tests/test_fdm.py
```

ArduPilot is at `~/CascadeProjetcs/ext/ardupilot` (tag ArduPlane-stable, V4.7.3; override with
`ARDUPILOT_DIR`), built with `./waf configure --board sitl && ./waf plane`.

## What is modelled, and where the numbers come from

| Part | Model | Source |
|---|---|---|
| Geometry, mass, CG, inertia | from the CAD build of the purchased Stork files, PLA Aero at 0.60 g/cm³, CG at the manual's mark | `tools/cad/stork_uav.py`, `data/vehicles/stork*_cad` |
| Wing/body aero | 360° CL/CD/Cm tables at 10/16/24 m/s from AeroSandbox AeroBuildup (low-Re airfoil polars + fuselage); post-stall normal force corrected to CD(90°) = 1.9 (Hoerner, flat plate at AR ≈ 9) | `aero_tables.json` |
| Rate and sideslip derivatives | vortex-lattice (CLq, Cmq, Clp, Cnr, Clb, Cnb, …) | `stork_uav.py` |
| Control surfaces | ailerons and ruddervator effectiveness vs alpha (−20..30°) from deflected-geometry AeroBuildup runs; mixed exactly like ArduPilot drives them | `aero_tables.json → control` |
| Servos | 20° throw, 360°/s, 15 ms lag, 0.25° deadband, per-surface trim error | typical 9 g digital servo |
| Pusher | APC 10x6E on a 910 kV 2812 | APC PER3 performance file (thrust ×0.93, power ×1.03, a typical wind-tunnel/computed gap); motor Rm 87 mΩ, I0 0.9 A @ 10 V from 2812-class spec sheets |
| Lift rotors | APC 7x4E on 1300 kV motors (T-Motor F90-class: 76 mΩ, 0.95 A) | APC PER3; motor spec |
| Motor dynamics | DC motor (Kv, Rm, I0 ∝ √speed, rotor inertia), ESC = duty × battery voltage, current limit, no regen | |
| Rotor effects | gyroscopic moments, reaction torque, H-force drag in edgewise flow, translational lift, ground effect (Cheeseman-Bennett) | |
| Battery | 4S3P 21700 (Molicel P45B class): OCV vs SOC curve, R0 13 mΩ/cell + RC branch, wiring 6 mΩ; voltage sag is what the autopilot sees | P45B datasheet / independent tests |
| Atmosphere | ISA with a temperature offset; density varies with altitude above the terrain's MSL height | |
| Wind | mean wind with 1/7 power-law shear (reference speed at 20 ft, MIL convention); MIL-F-8785C Dryden turbulence (u, v, w, and the roll gust p_g); random 1-cos discrete gusts | MIL-F-8785C |
| Ground | spring-damper contacts with friction (VTOL skids, FW belly points), crash detection on hard impact / rollover | |
| Hand launch | a 0.35 s push (~3.5 g) along the nose, so the IMU sees the throw and ArduPilot's throw detection runs as on the field | |

Checked numbers (static, 15.6 V; `test_fdm.py` pins them):

| | throttle | rpm | thrust | current |
|---|---|---|---|---|
| 10x6E / 910 kV | 50 % | 6 270 | 0.58 kgf | 5.2 A |
| 10x6E / 910 kV | 100 % | 11 580 | 2.02 kgf | 33 A |
| 7x4E / 1300 kV | 100 % | 17 970 | 1.30 kgf | 23 A |

VTOL hover thrust-to-weight ≈ 2.2. Cruise at 16 m/s takes ~5 A (~80 W) on the Stork, ~9 A on the
VTOL with its extra drag.

## ArduPilot configuration (`data/ardupilot/*.parm`)

These are the parameters to load on the real aircraft too. The servo outputs follow the Flightory
wiring: S1/S2 ailerons, S3/S4 V-tail, S6 throttle (Stork); S5–S8 lift motors, S9 pusher (VTOL).

Things the simulator caught that would have been bench or crash discoveries:

* **V-tail direction:** ArduPilot's V-tail mixer drives a non-reversed output trailing edge *up* for
  pitch-up, so with this servo installation SERVO3/4_REVERSED = 1. Without it the first VTOL
  transition flipped inverted. **Check this on the bench before flying:** in FBWA, pitch the plane
  nose down by hand and both ruddervators must deflect trailing edge up.
* **4.7 renamed and re-unit'd parameters:** ArduPilot ignores unknown names in a defaults file
  without saying so. `Q_ANGLE_MAX`, `Q_WP_SPEED` and `Q_LAND_SPEED` (cm/s) are now `Q_A_ANGLE_MAX`
  (deg), `Q_WP_SPD` and `Q_LAND_FINAL_SPD` (m/s), and `Q_PILOT_SPD_UP/DN` are in m/s, so "250" means 250 m/s.
  `tools/check_parm.py` boots the firmware and diffs every line. Run it after any firmware update.
* **Hover in wind:** Monte Carlo seed 102 (8 m/s at 6 m, ~11 m/s at 90 m, thrust −9 %, motors hot) could not
  hold position in VTOL mode. It blew 1.5 km downwind and drained the pack. The log showed why: the
  position controller pitched the nose down 12° to fight the wind. At 8 m/s airspeed that makes the wing
  produce about 14 N of *down*-force, more than half the aircraft's weight, so the lift motors saturated
  ("Potential VTOL Thrust Loss"). The fix is the stock QuadPlane wind handling, tuned for this aircraft:
  * `Q_WVANE_ENABLE 1` turns the nose into wind.
  * `Q_FWD_THR_USE 2` makes the pusher do the pushing, with a 3° tilt limit (`Q_FWD_PIT_LIM`).
  * `Q_FWD_THR_GAIN` must be about 2.5, not the 1.2 that AUW/thrust suggests. Prop thrust rises about with
    throttle² and falls with inflow, so 1.2 under-drives the pusher. The controller then saturates and
    ArduPilot opens the tilt limit back up (its motor-failure fallback).

  **On the real aircraft:** check `FWDT` in the log in a windy hover. `qft` (forward throttle) should carry
  the load while pitch stays within a few degrees of level.
* **VTOL landing in wind:** even with the pusher fix, airbraking at 90 m on whatever heading the last
  waypoint gave overshot the pad by about 170 m *downwind*. Hovering back against 11 m/s needed more than the
  lift motors had. The fix is ArduPilot's fixed-wing approach (`Q_OPTIONS` bit 4, `Q_RTL_MODE 2`,
  `Q_FW_LND_APR_RAD 80`): it circles down as a plane to `Q_RTL_ALT`, turns into the wind, and
  back-transitions upwind of the pad and low, where the wind is weaker.
* **Hand launch direction:** throwing at 12 m/s with a 7 m/s tailwind leaves about 5 m/s of airspeed. The Stork
  stalled into the ground within 2 s in every such draw. Always throw **into the wind**. The simulated
  operator now does (`sitl.launch_yaw`), and missions land into the wind too. The companion autonomy
  reads ArduPilot's own `WIND` estimate to pick the landing direction, as it will on the aircraft.
* **Approach speed:** with no landing airspeed set, TECS flies the glide slope at `AIRSPEED_CRUISE`
  (16 m/s, about 1.7 × stall). In a 7.5 m/s headwind the flare then ballooned the aircraft to 6 m, TECS pushed
  the nose 10° down to recover the sink rate, and it hit nose-first at about 3 m/s. The fix:
  `TECS_LAND_ARSPD 13`, `LAND_PF_ARSPD 12` (≈ 1.4 / 1.3 × the ~9.3 m/s stall), `TECS_LAND_SINK 0.5`.
* **Sensor rate:** SITL needs the physics at ≥ 1.8× the main loop (`SIM_RATE_HZ 600` for
  `SCHED_LOOP_RATE 300`), like the real IMU's rate requirement.

## Monte Carlo results (current configuration)

Eight randomized aircraft each, real ArduPlane 4.7.3, full missions (take-off, 4-leg survey at 90 m,
landing). `tools/sitl_montecarlo.py`; reports in `runs/sitl_montecarlo/<airframe>/report.json`.

| | landed | landing error | EKF horiz. error (median / p95) | draws included |
|---|---|---|---|---|
| Stork VTOL | 8 / 8 | 0.07 – 1.4 m | 0.04 – 0.57 m / 0.5 – 4.2 m | wind to 7.8 m/s (≈ 11 m/s at 90 m), gusts to 4.4, thrust ×0.89, mass ×1.10 |
| Stork (hand launch, belly landing) | 8 / 8 | 4 – 35 m (slide-out from the aim point) | 0.10 – 0.16 m / 0.6 – 1.1 m | wind to 7.8 m/s, gusts to 4.5, CG +10 mm, drag ×1.20 |

How the configuration got there (same seeds each time):

| change | VTOL | Stork |
|---|---|---|
| first config | seed 102 blown away in hover | 3 crashed on downwind throws |
| + pusher in hover (`Q_FWD_THR_*`), weathervane | seed 102 still lost | |
| + fixed-wing approach into wind for VTOL landing | 8 / 8 | |
| + throw and land into the wind | | 6 / 8 (2 nose-in at the flare) |
| + approach airspeed (`TECS_LAND_ARSPD`) | | 7 / 8 (gusty crosswind flare) |
| + AUTOTUNE rate gains | | **8 / 8**, landing error halved |

### Autotuned gains

Both airframes are tuned with ArduPilot's own tuners, flown by `tools/sitl_autotune.py` on the nominal
model in calm air. The gains are in the `.parm` files.

* **Stork and VTOL, fixed-wing rate loops (AUTOTUNE level 6):** P ended 5–15× above ArduPlane's defaults.
  The defaults let the pitch oscillate in gusty flares.
* **VTOL hover (QAUTOTUNE):**
  * Roll rate P 0.34 and pitch rate P 0.68, angle P about 6.7, max acceleration 520 / 448 deg/s².
  * QAUTOTUNE failed ("Twitch Size Determination Failed") until the starting gains were stiff enough
    to overshoot a little: P 0.25 for roll, 0.45 for pitch.
  * Yaw authority from 7" prop torque is tiny: max acceleration 12 deg/s². The tuner stopped at its P
    ceiling of 1.5, so that value isn't a real tune, and it hurt. While weathervaning it saturated
    individual motors. The heaviest, weakest draw (seed 106, thrust-to-weight 1.78) couldn't lift off
    for 60 s. The parm uses a conventional yaw P 0.5 / I 0.05. Expect slow yaw in hover; weathervaning
    does most of that work.
  * Monte Carlo with the tuned gains: 8/8 landed, 0.11–0.99 m from the pad, EKF p95 under 0.8 m.
    Seven seeds ran with yaw P 1.5; seed 106 was rerun with the final 0.5.
* **Tuning area:** pick flat ground. The cruise tune wanders between doublets, and the first VTOL attempt
  flew into a hillside. The script now steers back into a 250 m circle over flat ground at 120 m.

On the real aircraft, load these gains, then run AUTOTUNE and QAUTOTUNE again in calm air.

## Domain randomization

`python/aerosim/fdm/randomize.py` draws a plausible *real* aircraft for each run. Every range is a
build or environment tolerance: mass −5..+10 %, CG ±10 mm, drag ×0.90..1.25, prop thrust ×0.88..0.98,
motor resistance ×0.9..1.3, one weak lift motor, cell resistance ×0.9..1.6, servo speed/lag/deadband
and trim errors, ISA −15..+20 K, wind 0–8 m/s with turbulence and gusts, plus ArduPilot's own IMU,
GPS (noise, 80–250 ms lag), baro, compass and pitot noise. Train and test policies across these
draws, not on the nominal model.

## What is NOT modelled (know these before trusting a result)

* **Vortex-ring state** in fast vertical descent: keep `Q_LAND_SPEED`/descent rates conservative.
* **Rotational turbulence** q_g, r_g (only p_g), and terrain-induced turbulence/rotors near ridges.
* **Prop data is computed** (APC's blade-element PER3 files), scaled by the typical measured gap.
  A thrust-stand run of your exact motor/prop/ESC is the single best upgrade.
* **Cell model** is P45B-class from datasheets, not your pack. Log a real flight's voltage/current
  and fit `cell_r0`.
* **Structural flex, flutter and servo stall under load**, hinge-gap aero beyond a drag factor, ice, rain.
* **Lift prop assumed 7x4E** and **servo specs assumed** (typical 9 g digital). Put the real ones in
  `DEFAULTS` in `quadplane.py`.
* **Camera:** rendered imagery is not real imagery. The detector needs real footage (or heavy
  augmentation) before it can be trusted in the field.

## Closing the loop with real flights

1. Fly the real aircraft with the same `.parm` files and `LOG_BITMASK 65535`.
2. Compare the dataflash log against a SITL run of the same mission and wind (`summary.json` has the
   same metrics: cruise current, sink rate, bank/pitch peaks, transition time, hover throttle).
3. Fix the biggest discrepancy in `DEFAULTS` / `aero_scale`, re-run `test_fdm.py` with updated
   bounds, and narrow the randomization ranges around the measured values.
4. Use `Q_M_THST_HOVER` (learned in flight) and the cruise `TRIM_THROTTLE` as the first two checks:
   both have to match the sim within a few percent.
