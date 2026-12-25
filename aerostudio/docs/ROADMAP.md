# AeroStudio: roadmap

Each milestone ends with working solvers, passing validation tests, and results in the experiment catalog. Nothing is labelled validated until its criteria in `VALIDATION.md` pass.

## Repository structure

```
autolab/
├── aerostudio/                 the engineering environment (new)
│   ├── docs/                   ARCHITECTURE.md, VALIDATION.md, ROADMAP.md
│   ├── atmosphere.py           ISA 1976
│   ├── catalog.py              projects, cases (hashed), runs, provenance (SQLite + artifacts)
│   ├── runners.py              local and Docker execution backends (remote agent: M4)
│   ├── geometry/               airfoils (NACA, TMR sharp 0012, Kármán–Trefftz, files), wings, components,
│   │                           CadQuery bridge to aerosim-lab/tools/cad (M2)
│   ├── mesh/                   structured C-grid, OpenFOAM polyMesh writer; gmsh / snappy (M3)
│   ├── aero/                   panel2d, vlm (M2), openfoam adapter
│   ├── struct/                 beam (M2), fem3d (M3)
│   ├── fsi/                    static aeroelastic coupling (M2), CFD-FEM (M5)
│   ├── export/                 aerosim vehicle JSON, VTK for ParaView, CSV (M2)
│   ├── validation/             reference data (NASA TMR), validation cases, generated status.json
│   ├── web/                    dashboard pages served by the Matrix-pattern server (M4)
│   ├── tests/
│   └── __main__.py             CLI: python -m aerostudio ...
├── aerosim-lab/                flight engine, CAD scripts, vehicles (reused, not modified)
├── dronesim-dashboard/         flightsim, viewer, OpenFOAM sweep patterns (reused)
├── matrix/                     command center (server pattern reused by the dashboard)
└── nav/                        sensors (reused for simulated flight-test telemetry)
```

## Milestones

| | Scope | Validation gates |
|---|---|---|
| **M1: 2D aerodynamics vertical slice** | catalog and provenance; ISA; airfoil geometry; own panel solver; structured C-grid mesh generator; OpenFOAM adapter (Docker); NACA 0012 RANS (SA) at α = 0° and 10° | V-PAN-1/2/3, V-ISA-1, V-MESH-1, V-N12-1/2/4 |
| **M2: wings, structures, aeroelasticity, flight export** | VLM; beam FEM; static FSI (VLM ↔ beam); Kestrel geometry imported from the CadQuery design; Kestrel wing deflection and twist at cruise and 3 g; export updated aero derivatives to `kestrel.json` and fly it in aerosim | V-VLM-1, V-BEAM-1, V-FSI-1 |
| **M3: 3D CFD and FEM** | gmsh and snappyHexMesh pipeline; compressible RANS (`rhoSimpleFoam`); ONERA M6 case 2308; TET10 FEM; Stork airframe external aero in OpenFOAM against its current AeroBuildup tables | V-M6-1, V-M6-2, V-FEM-1 |
| **M4: platform** | study manager (sweeps, grid families, comparison); web dashboard (3D model, Cp and field views, telemetry playback, atmosphere controls, run comparison, export); remote agent (SSH/HTTPS); GPU paths (torch) with timing benchmarks; CI on Linux, macOS and Windows | P-REPRO, P-XPLAT, P-PROV |
| **M5: advanced and experimental** | CRM wing–body (DPW-6) on a remote machine; CFD-FEM static FSI with mesh morphing; transition modelling (γ–Reθ) for Kestrel and Stork Reynolds numbers; unsteady flutter screening | V-CRM-1, plus new criteria defined before each is built |

## What "done" means for M1

- `python -m aerostudio validate m1` runs every M1 case through the catalog and prints a pass/fail table against the criteria.
- It writes `validation/status.json`.
- It saves plots: Cp against the Gregory & O'Reilly data, the lift curve against Ladson, and the mesh.
