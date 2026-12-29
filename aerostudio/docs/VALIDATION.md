# AeroStudio: validation criteria

Each criterion is a number checked by an automated test (`aerostudio/validation/`). A capability becomes *validated* when all of its criteria pass; until then it is *experimental*.

**Reference data** are in `aerostudio/validation/data/`. They are US-government works from the NASA Turbulence Modeling Resource (TMR), retrieved through the Internet Archive because the live site's HTTPS certificate failed. Sources are cited in each file.

## Verification against exact or analytic solutions

| ID | Capability | Test | Pass criterion |
|---|---|---|---|
| V-PAN-1 | `aero.panel2d` | Kármán–Trefftz airfoil (exact conformal-map solution), α = 0°, 5°, 10° | at 300 panels: circulation CL error < 0.1 %, pressure-integrated CL error < 0.5 %, RMS ΔCp < 0.01; at 1200 panels: max \|ΔCp\| < 0.02 over 0.01 < x/c < 0.97 *(revised, see log)* |
| V-PAN-2 | `aero.panel2d` | Panel-count convergence, 150 → 1200 panels | observed order ≥ 0.9 for pressure-integrated CL and for RMS ΔCp *(revised, see log)* |
| V-PAN-3 | `aero.panel2d` | Symmetric airfoil at α = 0° | \|CL\| < 1e-6, Cp symmetric to 1e-6 |
| V-SUR-1 | `surrogate` | NACA 4-digit sections held out of training (99 of 496), α = −4° to 12°, against `aero.panel2d` | worst \|ΔCL\| < 0.01, RMS ΔCp < 0.02 |
| V-MESH-1 | `mesh.cgrid2d` | Cell quality on the NACA 0012 C-grid (449×129 points, 500 c farfield) | OpenFOAM `checkMesh` reports no failure other than aspect ratio; max non-orthogonality < 70°; max skewness < 4 *(revised, see log)* |
| V-MESH-2 | `mesh.cgrid2d` | Same solver, same settings, α = 10°: own grid against the TMR grid of the same size | CL within 1 %, CD within 5 % of the TMR-grid result |
| V-ISA-1 | atmosphere | ISA 1976, 0–20 km | T, p and ρ within 0.05 % of the standard table |
| V-BEAM-1 | `struct.beam` | Cantilever, tip load and uniform load | tip deflection and rotation within 0.1 % of Euler–Bernoulli |
| V-FEM-1 | `struct.fem3d` | Cantilever (TET10) | tip deflection within 2 % of Timoshenko beam theory, with mesh convergence shown |
| V-FSI-1 | `fsi.static` | Typical-section and straight-wing divergence | divergence dynamic pressure within 2 % of analytic |
| V-VLM-1 | `aero.vlm` | Elliptic-planform wing | CDi = CL²/(π AR e) with e > 0.98; CLα within 2 % of lifting-line theory |

## Validation against published data

V-N12 cases run on the NASA TMR NACA 0012 Family I grid, level 5 (449×129), fetched on demand and checked by SHA-256, so that they test the solver rather than our mesher. The TMR reference values below were computed on the next level up (897×257), so part of any difference is the discretisation error of the coarser level 5 grid.

| ID | Benchmark | Data | Pass criterion |
|---|---|---|---|
| V-N12-1 | NACA 0012, RANS SA, M 0.15, Re 6 million, α = 10° | NASA TMR SA results (CFL3D 897×257 grid: CL 1.0909, CD 0.01231; seven codes within 1 % CL and 4 % CD) | CL within 2 % of 1.0909; CD within 8 % of 0.01231 |
| V-N12-2 | NACA 0012, RANS, α = 0° | TMR SA: CD 0.00819 | \|CL\| < 0.005; CD within 8 % |
| V-N12-3 | NACA 0012 lift curve, α = 0°–10° | Ladson NASA TM-4074 (tripped, 3 grit levels) and McCroskey's fit dCL/dα = 0.1074/deg | RANS dCL/dα within 3 % of McCroskey's fit |
| V-N12-4 | NACA 0012 Cp, α = 10° | Gregory & O'Reilly (digitised, Re 2.88 million, upper surface) | RMS ΔCp < 0.05 over 0.02 < x/c < 0.98 |
| V-M6-1 | ONERA M6, case 2308 (M 0.84, α 3.06°, Re 14.6 million by root chord) | Schmitt & Charpin Cp at η = 0.2, 0.44, 0.65, 0.8, 0.9, 0.96, 0.99 | shock x/c at η = 0.44 and 0.65 within 0.05 of experiment; RMS ΔCp < 0.08 per station |
| V-M6-2 | ONERA M6 forces | TMR SA-neg grid-convergence data (4 codes) | CL within 3 %, CD within 10 % of the finest-grid consensus *(experimental at feasible cell counts)* |
| V-CRM-1 | NASA CRM wing–body, DPW-6 geometry, M 0.85, CL 0.5 | AIAA Drag Prediction Workshop results | α at CL 0.5 and CD within the DPW participant scatter *(expected to stay experimental on local hardware)* |

## Platform-level criteria

| ID | Criterion |
|---|---|
| P-REPRO | Rerunning a case with the same hash gives scalars that match to 1e-10 (own solvers) or within the solver's convergence tolerance (OpenFOAM). |
| P-XPLAT | The test suite passes on macOS; Linux and Windows run in CI with a test matrix. *(The CI matrix is planned; until it runs, cross-platform support is untested.)* |
| P-PROV | Every result file can be traced to its case hash, solver version, git SHA and host. |

## Criteria revision log

Criteria are written before the code is tested. When a criterion turns out to be wrong for the method, it is revised here in the open, with the reason. It is never loosened quietly.

| Date | ID | Was | Now | Reason |
|---|---|---|---|---|
| 2026-12-23 | V-PAN-1 | max \|ΔCp\| < 0.02 at 300 panels | RMS ΔCp < 0.01 at 300; max \|ΔCp\| < 0.02 at 1200 | The maximum error sits at the leading-edge suction peak (α = 10°: 0.065 at 300 panels, 0.031 at 600, 0.016 at 1200), where flat panels with midpoint collocation converge at first order. The test is no easier: the method must reach the same 0.02 bound, at a panel count suited to its convergence order. |
| 2026-12-23 | V-PAN-2 | order of CL error ≥ 1.5 | order ≥ 0.9 (pressure CL and RMS ΔCp) | The measured order of pressure-integrated CL is 1.0, with the error halving exactly at each doubling: −0.71 %, −0.35 %, −0.17 %, −0.08 %. A first-order scheme can't meet 1.5. Circulation CL converges faster (−0.03 % at 300 panels) but less regularly, so it is held by the V-PAN-1 bound instead. |
| 2026-12-23 | V-MESH-1 | `checkMesh` passes | `checkMesh` reports nothing but aspect ratio | A wall-resolved grid (first cell 2e-6 c, y+ ≈ 1) with a 500 c farfield has cells with aspect ratio ~3e7 by construction. checkMesh flags anything above 1000. The NASA TMR grids, which every TMR reference code uses, give the same flag (max 2.9e7). Non-orthogonality and skewness are still held to the same limits. |
| 2026-12-23 | V-N12-1..4 | grid: own C-grid | grid: TMR Family I level 5 | Keeps validation of the solver apart from development of the mesher. The mesher is held to V-MESH-1 and the new V-MESH-2. |
| 2026-12-26 | V-SUR-1 | *(not changed)* | *(not changed)* | The first network failed: worst ΔCL 0.017, at NACA 6206, a corner of the range that was held out. Training now includes a margin of sections just outside the range, chosen on validation sections; the final test used a new split. |
