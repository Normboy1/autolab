# Designing drones with build123d

Aircraft are Python scripts: change a number, re-run, and get a CAD model, a mass and balance, and a vehicle file that flies in the simulator.

| Aircraft | What it is | Script |
|---|---|---|
| Heron | 3.2 m twin-boom pusher, 5.1 kg, long endurance | `tools/cad/heron_uav.py` |
| Wren | 7-inch quad, 1.0 kg | `tools/cad/multirotors.py wren` |
| Atlas | heavy-lift hexacopter, 8.1 kg including a 2.5 kg payload | `tools/cad/multirotors.py atlas` |

## Set up

```
python3.13 -m venv .venv-design
.venv-design/bin/pip install build123d-mcp aerosandbox trimesh fast-simplification matplotlib
```

Tested with build123d 0.13.0 and build123d-mcp 0.3.94. Keep this apart from `.venv-cad` (CadQuery, used by the Kestrel and Stork scripts): loading build123d 0.15 and CadQuery 2.8 in one process crashed Python.

`build123d-mcp` lets an AI assistant build, render and measure parts interactively. The repository's `.mcp.json` registers it for Claude Code.

## Design, then fly

```
.venv-design/bin/python tools/cad/heron_uav.py
.venv-design/bin/python tools/cad/multirotors.py atlas

export AEROSIM_DATA=$PWD/data
PYTHONPATH=python ../.venv/bin/python tools/fly_fixed_wing.py fly --vehicle heron --weather windy
```

Set `AEROSIM_DATA` if the engine was compiled in another checkout; otherwise it looks for vehicles there and reports `cannot open vehicles/heron.json`.

Each script writes `data/vehicles/<name>.json` and `<name>_cad/`: a STEP assembly in true millimetres, an STL per part, a four-view picture and a part-by-part mass report.

## Cost

`tools/cad/bom.py` counts the parts list from the CAD: printed grams, foam and plywood sheets, cuts packed onto 1 m stock tubes, and bought items. Each run prints it and saves `<name>_cad/cost.json`. Prices exclude shipping, tax, tools and labour, and each one is marked as seen in a shop or estimated.

## CFD

OpenFOAM runs in Docker (`opencfd/openfoam-default:2412`). Close the shape, run it, draw it, then copy the result where the design scripts look for it:

```
R=../runs/airframe_cfd
.venv-design/bin/python tools/cad/cfd_geometry.py heron $R/heron
python3 tools/cfd/airframe_cfd.py heron --procs 7
.venv-design/bin/python tools/cfd/cfd_pictures.py heron a4 heron_a4.png "Heron, 4 deg"
cp $R/heron/results.json data/vehicles/heron_cad/cfd.json
.venv-design/bin/python tools/cad/heron_uav.py
```

With `cfd.json` present, Heron takes its lift, drag and pitching moment from CFD, and the multirotors take their body drag from the 30° tilted case. **Delete or redo `cfd.json` after changing a shape:** nothing checks that it still matches.

## What stops a bad design

- **Fixed wing:** equipment outside the pod or overlapping, static margin off its 12 % target, an unstable or undamped axis, spar safety factor under 1.5 at 4 g, or poor trim.
- **Multirotor:** props too close to each other or the frame, colliding parts, too little ground clearance, a badly off-centre battery, or thrust the motor's KV cannot reach.

## Limits

- Motor thrust, equipment masses and material densities are typical values, not measurements. Weigh and bench-test real parts before relying on the numbers.
- Aerodynamics come from vortex-lattice and buildup methods. CFD replaces the main lift and drag terms, without propellers and with fully turbulent flow; nothing has been checked in a wind tunnel. Heron's side forces, damping and control power are still estimates.
- The spar check covers root bending only: not joints, booms, torsion or flutter. The multirotor frames have no strength check.
- These are concept layouts, not manufacturing drawings: no fasteners, moulds or wiring runs.
