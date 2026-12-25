# AeroStudio: architecture

AeroStudio is AutoLab's aerospace engineering environment. It takes a civilian aircraft (the Kestrel, the Stork, or a published benchmark geometry) through these steps, each a recorded, repeatable experiment:

1. parametric geometry
2. mesh
3. CFD
4. structural FEM
5. aeroelastic coupling
6. a flight model that flies in the existing AutoLab simulators

## 1. What already exists and is reused

| Need | Existing component (inspected) | How AeroStudio uses it |
|---|---|---|
| Parametric CAD | `aerosim-lab/tools/cad/kestrel_uav.py`, `stork_uav.py`, `stork_assembly.py` (CadQuery/OpenCascade, STEP + STL, mass properties from solids and materials) | The design dataclasses and builders become AeroStudio geometry *sources*. No rewrite: they are imported and wrapped as components with parameters. |
| Low-order aero for design | the same CAD scripts use AeroSandbox AeroBuildup + NeuralFoil | Kept as the "quick" aero fidelity level. AeroStudio's own panel and vortex-lattice solvers are checked against it. |
| 6-DoF flight | aerosim C++ engine (`core/src/rigid_body.cpp`, `vehicle.cpp`, `environment.cpp`) with vehicle JSONs (`data/vehicles/kestrel.json`, `stork*.json`); Python `QuadplaneFDM` with CAD-derived aero tables | AeroStudio does not write another 6-DoF. Its studies *export* the vehicle JSON and aero tables these simulators already read, which closes the loop from CFD to flight. |
| OpenFOAM workflow | `dronesim-dashboard/tools/cfd/x500_aero_sweep.py` (snappyHexMesh, simpleFoam k-ω SST, force tables over the sphere) | Its case-writing and force-parsing patterns move into the generic OpenFOAM adapter. |
| Atmosphere, wind, turbulence | aerosim `environment.cpp`, `fdm/components.py` (`Wind`, Dryden) | Reused for flight. AeroStudio adds a Python ISA-1976 model, validated against the standard table, for setting up analysis conditions. |
| Sensors and telemetry | `nav/sensors.py` (IMU, baro, mag, pitot, GPS, camera), flightsim telemetry | Reused for simulated flight-test telemetry. |
| Web 3D UI, live server | Matrix (`matrix/server.py`: stdlib HTTP + WebSocket, token, origin checks), three.js vendored in `dronesim-dashboard/.../vendor/three` | The AeroStudio dashboard is a new page set on the same server pattern and the same vendored three.js. One stack, all three operating systems, no game engine required. |
| Experiment patterns | aerosim `sitl_montecarlo.py`, flightsim scenarios and reports | Generalised into the experiment catalog (section 4). |

Not reused: Unreal or Godot. A browser plus ParaView covers interactive 3D and scientific visualization on every platform, and avoids a 20–60 GB engine dependency. aerosim's `unreal/` folder stays optional for cinematic renders.

## 2. Layers

```
                 ┌──────────────────────────────────────────────────────────────┐
  Interfaces     │  CLI (aerostudio ...)   Web dashboard   Python API   ParaView │
                 └───────────────┬───────────────────────────────┬──────────────┘
                                 │                               │
  Workflow       ┌───────────────▼───────────────┐   ┌───────────▼─────────────┐
                 │ Project / Study / Case / Run  │   │ Execution backends       │
                 │ catalog (SQLite), provenance, │   │ local process pool,      │
                 │ content-addressed artifacts   │   │ Docker (OpenFOAM),       │
                 └───────────────┬───────────────┘   │ remote (SSH agent)       │
                                 │                   └───────────┬─────────────┘
  Disciplines    ┌───────┬───────┼────────┬─────────┬────────────┼───────┐
                 │geometry│ mesh │ aero   │ struct  │ aeroelastic│ flight│
                 │CadQuery│C-grid│panel2d │beam FEM │static FSI  │export │
                 │airfoils│gmsh  │VLM     │tet FEM  │(VLM↔beam,  │to     │
                 │STEP/STL│snappy│OpenFOAM│CalculiX*│ CFD↔FEM*)  │aerosim│
                 └───────┴───────┴────────┴─────────┴────────────┴───────┘
  Foundations     units · ISA atmosphere · materials · numerics (numpy/scipy, optional torch GPU) · VTK I/O
```

`*` = later milestones.

## 3. Dependency graph

The graph is acyclic, and lower layers never import higher ones.

```
foundations (units, atmosphere, materials, numerics, io.vtk)
   ↑
geometry ── airfoils, wings, components, assemblies; CadQuery backend (optional, .venv-cad)
   ↑
mesh ────── structured 2D C-grid (own), gmsh 3D (optional), snappyHexMesh (in the OpenFOAM container)
   ↑
solvers ─── aero.panel2d, aero.vlm, aero.openfoam (adapter) · struct.beam, struct.fem3d · fsi.static
   ↑
workflow ── catalog, studies (sweeps), runners (local / docker / remote), provenance
   ↑
interfaces ─ CLI, dashboard server (Matrix pattern), exporters (aerosim vehicle JSON, VTK, CSV)
```

**Required external dependencies:** numpy, scipy, and the Python standard library.

**Optional external dependencies:**

| Dependency | Needed for |
|---|---|
| CadQuery (`.venv-cad`) | the CAD backend |
| Docker with `opencfd/openfoam-default` | RANS CFD, on any operating system |
| gmsh | 3D unstructured meshes |
| PyTorch | GPU linear algebra (CUDA, or Metal/MPS on Apple), with a numpy fallback |
| ParaView | viewing `.vtu` and `.vtm` output |
| CalculiX | a second, independent FEM solver for cross-checks |

Each optional dependency is detected at run time. A missing one disables that feature with a clear message. It never fails silently or substitutes fake physics.

## 4. The experiment model (what makes it a platform, not scripts)

- **Configuration:** a geometry, its parameters and a reference frame (`S_ref`, `c_ref`, `b_ref`, moment point).
- **Condition:** freestream conditions: Mach, Reynolds number or altitude and speed (through ISA), angle of attack (α), sideslip (β).
- **Case:** a configuration, a condition and a solver with its settings. It has a deterministic hash of all of these.
- **Study:** a set of cases, such as an α sweep, a grid-convergence family, or a parameter sweep.
- **Run:** one execution of a case on a backend. It records start and end times, wall time, the host, solver versions, the git SHA, the exit state, residual history, and its result artifacts.
- **Results:** scalars (CL, CD, CM, tip deflection), fields written as VTK for ParaView, and plots.

The catalog is a SQLite file plus a content-addressed artifact store (`runs/<case-hash>/`). A case whose hash already has a successful run is not rerun; it is looked up. The provenance travels with the results.

**Remote execution:** the same case specification is sent to an `aerostudio agent` on another machine, over SSH or HTTPS with a token, as Matrix already does. The agent runs it with its own local or Docker backend and returns the artifacts. The catalog doesn't care where a run happened.

## 5. Solvers: fidelity ladder and status

| Solver | Physics | Implementation | Status |
|---|---|---|---|
| `aero.panel2d` | 2D incompressible potential flow, linear-strength vortex panels, Kutta condition | own (numpy) | M1 |
| `aero.vlm` | 3D vortex lattice, horseshoe vortices, induced drag (Trefftz plane) | own | M2 |
| `aero.openfoam` | RANS: `simpleFoam` (incompressible, SA or k-ω SST) and `rhoSimpleFoam` (compressible, transonic) | adapter to OpenFOAM (Docker) | M1 (2D), M3 (3D) |
| `struct.beam` | Euler–Bernoulli / Timoshenko beams with bending and torsion, varying section | own (scipy.sparse) | M2 |
| `struct.fem3d` | linear elasticity, quadratic tetrahedra (TET10) | own (scipy.sparse, torch CG option) | M3 |
| `fsi.static` | static aeroelasticity: VLM loads ↔ beam deflection with relaxation; divergence and twist | own coupling | M2 |
| `fsi.cfd` | OpenFOAM loads ↔ FEM, mesh morphing | coupling (experimental) | M5 |
| flight | 6-DoF rigid body, propulsion, environment | aerosim (existing) | reuse, export from M2 |

## 6. Validated and experimental

A capability is **validated** only after it passes the criteria in `VALIDATION.md` against analytic solutions or published data, with the tests in CI. Until then the code, reports and dashboard label it **experimental**. Every result carries the label of the solver that produced it. Validation status is tracked in `aerostudio/validation/status.json`, which is generated by the validation runner, not edited by hand.

## 7. Platform compatibility

- **Code:** pure Python with numpy and scipy. Runs unchanged on Windows, macOS and Linux.
- **OpenFOAM:** runs in Docker (Docker Desktop on Windows and macOS, native Docker on Linux), or a native install if one is on `PATH`.
- **Files:** paths go through `pathlib`. Case files are written by the platform, not by shell scripts.
- **GPU:** CUDA, Apple Metal (MPS) or CPU, selected at run time through PyTorch when it is installed.

## 8. Engineering assumptions

- **Panel and VLM solvers:** incompressible, attached flow. Compressibility corrections (Prandtl–Glauert, Kármán–Tsien) are labelled as corrections, not physics. They are invalid near stall or in transonic flow.
- **RANS:** steady, fully turbulent, with SA or SST turbulence models. It cannot predict transition, and drag is therefore biased high against untripped experiments; compare with tripped data (Ladson).
- **Transonic cases:** ONERA M6 and the CRM at Mach 0.84–0.85 need a compressible solver. Cell counts feasible on a 16 GB laptop (around 1–3 million) give *trends*. They will not reach the grid-converged drag-workshop numbers, which use 10–100 million cells.
- **Structures:** linear elasticity and small deflections. Materials (aero-PLA, foam-and-glass, carbon) use catalogue properties, and 3D-printed parts are anisotropic: the layer direction is weaker.

## 9. Known limitations (stated up front)

- **Hardware:** 16 GB RAM and an 8 GB Docker VM cap 3D RANS at roughly 2–3 million cells. CRM drag-workshop accuracy needs a remote machine (the remote agent) or patience.
- **ONERA M6 and CRM geometry:** these come as STEP files from NASA's sites and are downloaded at setup, not committed.
- **Transition:** no transition model is planned before M5. Fully turbulent drag at Kestrel and Stork Reynolds numbers (around 300,000) is *wrong* for drag: real flow there is largely laminar. Low-Re drag stays with NeuralFoil and XFOIL-class methods until a transition model is validated.
- **Unsteady flow:** no flutter, gust response or dynamic stall in M1–M4. Static aeroelasticity only.
