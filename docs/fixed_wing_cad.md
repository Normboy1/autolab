# From CAD to flight: a fixed-wing UAV

The **Kestrel 2.2** is a 2.2 m pod-and-boom survey plane, built as a parametric CadQuery model. It takes off from the open-world airfield, flies a survey and lands, without manual tuning. Every number the simulator uses comes from the CAD solids, an aerodynamic analysis of the same geometry, or a stated catalogue figure.

```
.venv-cad/bin/python tools/cad/kestrel_uav.py                                  # CAD -> mass -> balance -> aero -> vehicle
PYTHONPATH=python .venv/bin/python tools/fly_fixed_wing.py design              # one-page design sheet
PYTHONPATH=python .venv/bin/python tools/fly_fixed_wing.py fly --weather windy # take-off, survey, landing
PYTHONPATH=python .venv/bin/python tools/fly_fixed_wing.py video runs/fixed_wing/kestrel_survey_calm
PYTHONPATH=python .venv/bin/python tools/fly_fixed_wing.py hangar              # stills of the CAD model at the airfield
```

`.venv-cad` is a separate environment, so the simulator's packages stay untouched:

```
python3.13 -m venv .venv-cad
.venv-cad/bin/pip install cadquery aerosandbox trimesh fast-simplification
```

## What the design script does (`tools/cad/kestrel_uav.py`)

1. **CAD.** The script builds every part as an OpenCascade solid:
   - SD7062 wing lofts with 3° dihedral and 2° washout.
   - Ailerons split off at the 75% chord hinge line.
   - Lofted fuselage pod and a 22 mm carbon boom.
   - NACA 0009 tail, with the elevator and rudder split at 62% chord.
   - Motor, spinner and a 13×8 prop.
   - Tricycle gear, with the main wheels about 15° behind the CG.
   - Equipment boxes: battery, ESC, autopilot, GPS mast, receiver, telemetry radio, servos and a camera gimbal.

   It exports `data/vehicles/kestrel_cad/kestrel.step` (assembly with colours), one STL per part, and a body-frame mesh with part labels and hinge lines for renderers.
2. **Mass properties.** The script computes each part's volume, area, centroid and inertia from its tessellated solid:
   - **Wing:** EPP foam core at 28 kg/m³, plus a glass skin at 0.16 kg/m².
   - **Tail:** 3 mm balsa.
   - **Pod:** a fibreglass shell.
   - **Boom:** carbon tube at 55 g/m.
   - **Equipment:** catalogue masses.

   Summed with the parallel-axis theorem, this gives the mass, CG and inertia tensor, converted from the CAD frame (x aft, z up) to the engine's frame (front-right-down, about the CG).
3. **Balance.** The wing slides along the pod until the static margin is 12% of the mean aerodynamic chord, as a designer would place it. The neutral point combines a vortex-lattice solution, which includes the wing's downwash on the tail, with the fuselage's destabilising contribution from the component buildup.
4. **Aerodynamics** (AeroSandbox), evaluated about the CG at the 16 m/s cruise:

   | Coefficients | Source |
   |---|---|
   | Lift curve, drag polar (CDp, Oswald e), stall angle | AeroBuildup with NeuralFoil section data; drag of the gear, gimbal and GPS mast added separately |
   | Static stability and damping derivatives (Cma, Cnb, Clb, Cmq, Clp, Cnr, ...) | Vortex lattice, plus the fuselage's contribution from AeroBuildup |
   | Control derivatives (Clda, Cmde, Cndr and cross terms) | AeroBuildup, ±5° deflections, central differences |

   Signs are converted to the engine's convention: positive aileron rolls right, positive elevator pitches nose down, positive rudder yaws nose left.
5. **Propulsion.** The 13×8 prop on a 4S, roughly 530 kV motor is described by its bench static thrust (19 N) and pitch speed (27.8 m/s). The script fits these to the engine's momentum model, T = ½ρ·S·C·((k·u)² − Va²).
6. **Trim.** The script solves for the angle of attack and elevator that hold level flight at cruise speed, and the throttle that balances drag. These go into the vehicle file as `gains.trim_elevator` and `gains.trim_throttle`, which the engine's own autopilot uses.

It writes `data/vehicles/kestrel.json`, a normal fixed-wing vehicle file that scenarios load with `"config": "vehicles/kestrel.json"`, and `kestrel_cad/design_report.json`, which records per-part masses, materials, polars and trim.

| | Kestrel 2.2 |
|---|---|
| Span / area / aspect ratio | 2.20 m / 0.496 m² / 9.8 |
| Mass / wing loading | 2.42 kg / 4.9 kg/m² |
| CG / neutral point (aft of the spinner) | 266 mm / about 293 mm, static margin 12% |
| Stall / cruise | 7.0 m/s / 16 m/s |
| Cruise L/D | 8.4 (13.7 maximum) |
| Cruise throttle and power | 0.71 / 88 W |

## Flying it (`python/aerosim/fixedwing.py`)

The engine's built-in fixed-wing autopilot uses gains tuned for the 13.5 kg Aerosonde. It holds cruise and turns with the Kestrel's trim values, as the tests check. But the Kestrel has about 20 times the pitch control power per degree of elevator. So `FixedWingPilot` **designs its own loops from the vehicle file**, using the successive-loop-closure method of Beard & McLain, chapter 6:
- **Roll, pitch, course and altitude:** gains come from the aerodynamic and inertia coefficients and a chosen natural frequency and damping.
- **Airspeed:** held with throttle, or with pitch when climbing or descending.
- **Scheduling:** every gain is recomputed from the dynamic pressure at each step.
- **Stiff airframes:** if the airframe is already stiffer in pitch than the target, the pitch bandwidth is raised so the loop keeps the correct sign.

The pilot drives the surfaces directly with `sim.set_actuators` and flies these phases:

- **Take-off:** ground roll holding the centreline with rudder, rotation at 1.45 × stall speed (10° pitch, below the 12° tail-strike limit), and climb-out with pitch holding airspeed.
- **Mission:** straight-line path following. Corners are flown as fillets: circular arcs sized for 85% of the 32° bank limit, with roll feed-forward. Altitude uses climb, hold and descend zones, and switching between them is bumpless.
- **Landing:** a 4.5° glide slope to the aim point at 11.5 m/s. At 3.5 m above the ground it flares with throttle at idle and the sink rate controlled, then rolls out holding the centreline.

Results on the survey mission (five 800 m legs at 100 m spacing, 110 m above datum; take off northbound, land southbound):

| Weather | Result | Survey cross-track (RMS / max) | Touchdown sink | Distance from aim point | Off centreline |
|---|---|---|---|---|---|
| Calm | landed | 0.31 / 1.5 m | 0.61 m/s | 9 m | 0.0 m |
| Breezy | landed | 0.43 / 2.4 m | 0.67 m/s | 6 m | 2.1 m |
| Windy | landed | 0.75 / 4.4 m | 1.26 m/s | 10 m | 4.2 m |

The flight lasts 7 minutes and uses 9.5% of the 6000 mAh pack, which suggests about an hour of endurance.

## Making your own

Change the `Design` dataclass at the top of `kestrel_uav.py`, or copy the file for a new airframe. Everything else follows from it: geometry, airfoils, surface hinge lines, motor/prop bench figures, battery, cruise speed and target static margin. Running the script rebuilds the CAD, re-balances and re-derives the vehicle file, and `fly_fixed_wing.py --vehicle <name>` flies it.

## Limits

- **Aerodynamics are engineering estimates.** These are linear derivatives at one flight condition, from vortex-lattice and buildup methods; there is no wind tunnel or CFD. The control derivatives from AeroBuildup assume ideal flap effectiveness: no hinge gaps, and no downwash on the elevator. They are probably high by 20–50%.
- **The engine's aerodynamic model is linear plus a stall blend** (Beard & McLain). Spins, deep stall and flap effects aren't modelled. The same deflection limit applies to all three surfaces.
- **Materials and equipment masses are typical values, not weighed parts.** Weigh the real parts and put them in `EQUIP` and `MATERIALS`.
- **Ground handling is simple.** The engine models the gear as a sphere with rolling friction, without nose-wheel steering or braking. The CAD gear only affects mass and drag.
- **The cinematic renderer doesn't draw the flying vehicle.** The video tool draws the CAD mesh over each frame, with live surfaces and a prop disc, but the terrain can't hide it.
