"""3D RANS on a whole airframe with OpenFOAM in Docker: lift, drag and pitching moment.

    python3 tools/cfd/airframe_cfd.py heron --procs 4                    # angles of attack 0, 4, 8 deg
    python3 tools/cfd/airframe_cfd.py atlas --procs 2                    # wind from the front, tilted, side
    python3 tools/cfd/airframe_cfd.py heron --cases a4 --coarsen 1.35 --tag coarse     # mesh sensitivity

Needs body.stl and ref.json from tools/cad/cfd_geometry.py in ../runs/airframe_cfd/<name>/.
Steady incompressible simpleFoam, k-omega SST, wall functions, snappyHexMesh. No propellers. The flow is
turbulent from the leading edge, whereas a real wing at this size (Re about 280 000) keeps some laminar
flow, so profile drag should come out high, not low.
"""
import argparse
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "runs" / "airframe_cfd"
IMAGE = "opencfd/openfoam-default:2412"
RHO, NU = 1.225, 1.5e-5
# domain (m), background cell, surface levels, refinement boxes (min, max, level), half model
MESH = {
    "heron": dict(lo=(-5, 0, -5), hi=(10, 6, 5), cell=0.25, surf=(6, 7), half=True, layers=3, first=0.0007,
                  boxes=[((0.15, 0, -0.1), (1.1, 1.75, 0.35), 4), ((-0.4, 0, -0.5), (3.0, 1.9, 0.7), 3), ((-1, 0, -1), (5, 2.6, 1.2), 2)]),
    "wren": dict(lo=(-1.6, -1.6, -1.6), hi=(1.6, 1.6, 1.6), cell=0.1, surf=(5, 6), half=False, layers=0, first=0,
                 boxes=[((-0.2, -0.2, -0.1), (0.25, 0.2, 0.12), 3), ((-0.35, -0.35, -0.3), (0.7, 0.6, 0.3), 2)]),
    "atlas": dict(lo=(-5, -5, -5), hi=(5, 5, 5), cell=0.3125, surf=(6, 7), half=False, layers=0, first=0,
                  boxes=[((-0.65, -0.65, -0.3), (0.7, 0.65, 0.2), 3), ((-1, -1, -1), (2.2, 2, 0.7), 2)]),
}
r = math.radians
CASES = {"heron": {f"a{a}": (math.cos(r(a)), 0, math.sin(r(a))) for a in (0, 4, 8)}}
for n in ("wren", "atlas"):      # air velocity relative to the body; nose-down tilt means air from ahead and above
    CASES[n] = {"front": (1, 0, 0), "tilt30": (math.cos(r(30)), 0, -math.sin(r(30))), "side": (0, 1, 0)}


def w(p, cls, body):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("FoamFile\n{\n version 2.0; format ascii; class %s; object %s;\n}\n%s\n" % (cls, p.name, body))


def v3(t):
    return "(%.8g %.8g %.8g)" % tuple(t)


def write_mesh(d, m, bounds, procs):
    (x0, y0, z0), (x1, y1, z1) = m["lo"], m["hi"]
    n = [max(1, round((b - a) / m["cell"])) for a, b in zip(m["lo"], m["hi"])]
    yp = "midplane { type symmetryPlane; faces ((0 1 5 4)); }" if m["half"] else ""
    far = "(0 3 2 1) (4 5 6 7) (0 4 7 3) (1 2 6 5) (3 7 6 2)" + ("" if m["half"] else " (0 1 5 4)")
    w(d / "system/blockMeshDict", "dictionary", f"""scale 1;
vertices (({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0}) ({x0} {y1} {z0}) ({x0} {y0} {z1}) ({x1} {y0} {z1}) ({x1} {y1} {z1}) ({x0} {y1} {z1}));
blocks (hex (0 1 2 3 4 5 6 7) ({n[0]} {n[1]} {n[2]}) simpleGrading (1 1 1));
boundary (far {{ type patch; faces ({far}); }} {yp});""")
    geo = "".join(f"box{i} {{ type box; min {v3(a)}; max {v3(b)}; }}\n" for i, (a, b, _) in enumerate(m["boxes"]))
    reg = "".join(f"box{i} {{ mode inside; levels ((1e15 {lv})); }}\n" for i, (_, _, lv) in enumerate(m["boxes"]))
    lay = f"body {{ nSurfaceLayers {m['layers']}; }}" if m["layers"] else ""
    w(d / "system/surfaceFeatureExtractDict", "dictionary", "body.stl { extractionMethod extractFromSurface; includedAngle 140; }")
    w(d / "system/snappyHexMeshDict", "dictionary", f"""castellatedMesh true; snap true; addLayers {'true' if m['layers'] else 'false'};
geometry {{ body.stl {{ type triSurfaceMesh; name body; }} {geo} }}
castellatedMeshControls {{ maxLocalCells 3000000; maxGlobalCells 5000000; minRefinementCells 10; maxLoadUnbalance 0.1; nCellsBetweenLevels 3;
 features ({{ file "body.eMesh"; level {m['surf'][1]}; }});
 refinementSurfaces {{ body {{ level ({m['surf'][0]} {m['surf'][1]}); patchInfo {{ type wall; }} }} }}
 resolveFeatureAngle 25; refinementRegions {{ {reg} }}
 locationInMesh ({x0 + 0.313 * m['cell']} {y0 + 0.317 * m['cell']} {z0 + 0.311 * m['cell']}); allowFreeStandingZoneFaces true; }}
snapControls {{ nSmoothPatch 3; tolerance 2; nSolveIter 60; nRelaxIter 5; nFeatureSnapIter 10; implicitFeatureSnap false; explicitFeatureSnap true; multiRegionFeatureSnap false; }}
addLayersControls {{ relativeSizes false; layers {{ {lay} }} expansionRatio 1.3; firstLayerThickness {m['first'] or 0.001}; minThickness 0.0002;
 nGrow 0; featureAngle 130; slipFeatureAngle 30; nRelaxIter 5; nSmoothSurfaceNormals 1; nSmoothNormals 3; nSmoothThickness 10; maxFaceThicknessRatio 0.5;
 maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter 40; nRelaxedIter 20; }}
meshQualityControls {{ #includeEtc "caseDicts/meshQualityDict"
 maxNonOrtho 65; relaxed {{ maxNonOrtho 75; }} nSmoothScale 4; errorReduction 0.75; }}
mergeTolerance 1e-6;""")
    w(d / "system/decomposeParDict", "dictionary", f"numberOfSubdomains {procs}; method scotch;")


def write_case(d, ref, m, u, iters):
    V, S, c = ref["V"], ref["S"] * (0.5 if m["half"] else 1), ref["c"]
    U = v3([V * x for x in u])
    lift = v3((-u[2], 0, u[0]) if u[1] == 0 else (0, 0, 1))
    cg = v3((ref["cg"][0], 0 if m["half"] else ref["cg"][1], ref["cg"][2]))
    w(d / "system/controlDict", "dictionary", f"""application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {iters}; deltaT 1;
writeControl timeStep; writeInterval {iters}; purgeWrite 1; writeFormat binary; writePrecision 8; runTimeModifiable false;
functions {{
 fc {{ type forceCoeffs; libs (forces); writeControl timeStep; writeInterval 1; patches (body); rho rhoInf; rhoInf {RHO};
   liftDir {lift}; dragDir {v3(u)}; CofR {cg}; pitchAxis (0 1 0); magUInf {V}; lRef {c}; Aref {S}; }}
 yPlus {{ type yPlus; libs (fieldFunctionObjects); writeControl writeTime; }}
 surf {{ type surfaces; libs (sampling); writeControl writeTime; surfaceFormat vtk; fields (p); interpolationScheme cell;
   surfaces {{ body {{ type patch; patches (body); }} }} }}
}}""")
    w(d / "system/fvSchemes", "dictionary", """ddtSchemes { default steadyState; }
gradSchemes { default cellLimited Gauss linear 1; grad(p) Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); div(phi,k) bounded Gauss upwind; div(phi,omega) bounded Gauss upwind;
 div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear limited 0.5; } interpolationSchemes { default linear; } snGradSchemes { default limited 0.5; }
wallDist { method meshWave; }""")
    w(d / "system/fvSolution", "dictionary", """solvers {
 "(p|Phi)" { solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0.05; }
 "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0.1; } }
potentialFlow { nNonOrthogonalCorrectors 5; }
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; }
relaxationFactors { equations { U 0.8; k 0.7; omega 0.7; } fields { p 1; } }""")
    w(d / "constant/transportProperties", "dictionary", f"transportModel Newtonian; nu {NU};")
    w(d / "constant/turbulenceProperties", "dictionary", "simulationType RAS; RAS { RASModel kOmegaSST; turbulence on; printCoeffs off; }")
    k = 1.5 * (0.005 * V) ** 2
    om = k / (5 * NU)
    inc = '#includeEtc "caseDicts/setConstraintTypes"\n'

    def fld(name, cls, dim, val, far, wall):
        w(d / "0" / name, cls, f"dimensions {dim}; internalField uniform {val};\nboundaryField {{ {inc} far {{ {far} }} body {{ {wall} }} }}")
    fld("U", "volVectorField", "[0 1 -1 0 0 0 0]", U, f"type freestreamVelocity; freestreamValue uniform {U};", "type noSlip;")
    fld("p", "volScalarField", "[0 2 -2 0 0 0 0]", 0, "type freestreamPressure; freestreamValue uniform 0;", "type zeroGradient;")
    fld("k", "volScalarField", "[0 2 -2 0 0 0 0]", k, f"type inletOutlet; inletValue uniform {k}; value uniform {k};", f"type kqRWallFunction; value uniform {k};")
    fld("omega", "volScalarField", "[0 0 -1 0 0 0 0]", om, f"type inletOutlet; inletValue uniform {om}; value uniform {om};", f"type omegaWallFunction; value uniform {om};")
    fld("nut", "volScalarField", "[0 2 -1 0 0 0 0]", k / om, "type calculated; value uniform 0;", "type nutUSpaldingWallFunction; value uniform 0;")


def docker(d, script, name):
    subprocess.run(["docker", "run", "--rm", "--name", name, "-v", f"{d.resolve()}:/case", "-w", "/case", "--entrypoint", "/bin/bash", IMAGE, "-c",
                    f"source /usr/lib/openfoam/openfoam2412/etc/bashrc >/dev/null 2>&1; set -e; {script}"], check=True)


def coeffs(d, last=100):
    f = sorted(d.glob("postProcessing/fc/*/coefficient*.dat"))[-1]
    cols, rows = None, []
    for ln in f.read_text().splitlines():
        if ln.startswith("#"):
            if ln[1:].split()[:1] == ["Time"]:
                cols = ln[1:].split()
        elif ln.strip():
            rows.append([float(x) for x in ln.split()])
    rows = rows[-last:]
    out = {}
    for k in ("Cd", "Cl", "CmPitch", "Cs"):
        x = [q[cols.index(k)] for q in rows]
        out[k] = sum(x) / len(x)
        out[k + "_spread"] = max(x) - min(x)
    out["iterations"] = int(rows[-1][0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(MESH))
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--coarsen", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--reuse-mesh", action="store_true", help="same --procs as when it was made")
    a = ap.parse_args()
    base, m = ROOT / a.name, dict(MESH[a.name])
    m["cell"] *= a.coarsen
    ref = json.loads((base / "ref.json").read_text())
    md = base / f"mesh{a.tag}"
    mpi = f"mpirun --allow-run-as-root --oversubscribe --bind-to none -np {a.procs}"
    t = time.time()
    if not a.reuse_mesh:
        shutil.rmtree(md, ignore_errors=True)
        write_mesh(md, m, ref["bounds"], a.procs)
        write_case(md, ref, m, (1, 0, 0), a.iters)
        (md / "constant/triSurface").mkdir(parents=True)
        shutil.copy(base / "body.stl", md / "constant/triSurface/body.stl")
        docker(md, f"surfaceFeatureExtract > log.features; blockMesh > log.block; decomposePar > log.decompose; {mpi} snappyHexMesh -parallel -overwrite > log.snappy; "
                   f"{mpi} checkMesh -parallel -constant > log.check", f"cfd_{a.name}{a.tag}_mesh")
    chk = (md / "log.check").read_text()
    cells = int(re.search(r"cells:\s+(\d+)", chk).group(1))
    print(f"{a.name}{a.tag}: {cells} cells in {time.time() - t:.0f} s,", "mesh OK" if "Mesh OK" in chk else re.findall(r"\*\*\*?.*", chk)[:4], flush=True)
    res = {"aircraft": a.name, "cells": cells, "mesh_ok": "Mesh OK" in chk, "ref": ref, "half_model": m["half"], "cases": {}}
    for case, u in CASES[a.name].items():
        if a.cases and case not in a.cases:
            continue
        d = base / f"{case}{a.tag}"
        shutil.rmtree(d, ignore_errors=True)
        write_case(d, ref, m, u, a.iters)
        shutil.copytree(md / "system", d / "system", dirs_exist_ok=True, ignore=lambda *_: ["controlDict"])
        for p in sorted(md.glob("processor*")):
            shutil.copytree(p / "constant", d / p.name / "constant")
            shutil.copytree(d / "0", d / p.name / "0")
        t = time.time()
        docker(d, f"{mpi} potentialFoam -parallel > log.potential; {mpi} simpleFoam -parallel > log.simple", f"cfd_{a.name}{a.tag}_{case}")
        c = coeffs(d)
        c["direction"] = u
        yp = re.findall(r"patch body y\+ : min = ([\d.e+-]+), max = ([\d.e+-]+), average = ([\d.e+-]+)", (d / "log.simple").read_text())
        c["yplus_avg"] = float(yp[-1][2]) if yp else None
        c["wall_s"] = round(time.time() - t)
        res["cases"][case] = c
        print(f"{a.name}{a.tag} {case}: " + ", ".join(f"{k} {c[k]:.4f} (+-{c[k + '_spread'] / 2:.4f})" for k in ("Cl", "Cd", "CmPitch")) +
              f", y+ {c['yplus_avg']}, {c['wall_s']} s", flush=True)
        f = base / f"results{a.tag}.json"            # runs that split the cases share one file
        old = json.loads(f.read_text())["cases"] if a.cases and f.exists() else {}
        f.write_text(json.dumps({**res, "cases": {**old, **res["cases"]}}, indent=1))


if __name__ == "__main__":
    main()
