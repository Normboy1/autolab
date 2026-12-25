"""OpenFOAM adapter: write a 2D airfoil RANS case, run it (Docker or a native install), read the results.

Physics (what OpenFOAM solves here): steady incompressible RANS, `simpleFoam` (SIMPLEC), with the
Spalart-Allmaras model (wall-resolved: y+ ~ 1, nut = 0 at the wall, nuTilda_inf = 3 nu as the NASA TMR
specifies) or k-omega SST. Second-order upwind convection (linearUpwind) with gradient limiting.
Incompressible is appropriate for the TMR NACA 0012 case (M = 0.15, "essentially incompressible");
the TMR reference results come from compressible codes, so a small compressibility difference
(~ Prandtl-Glauert 1.1 % in lift slope) is expected and is part of the comparison.

Units: chord 1 m, U_inf 1 m/s, nu = 1/Re. Forces from the `forceCoeffs` function object; surface Cp and
skin friction from patch sampling. Runs in Docker image `opencfd/openfoam-default` unless `simpleFoam`
is on PATH.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

IMAGE = os.environ.get("AEROSTUDIO_OPENFOAM_IMAGE", "opencfd/openfoam-default:2412")
BASHRC = "/usr/lib/openfoam/openfoam2412/etc/bashrc"


def _hdr(cls, obj, loc=None):
    return ("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class %s;\n%s    object %s;\n}\n\n"
            % (cls, f'    location "{loc}";\n' if loc else "", obj))


def write_case(case_dir, alpha_deg, re=6e6, model="SpalartAllmaras", iterations=6000, span=0.1, write_every=None,
               procs=1):
    d = Path(case_dir)
    for sub in ("0", "system", "constant"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    a = math.radians(alpha_deg)
    ux, uy = math.cos(a), math.sin(a)
    nu = 1.0 / re
    vec = f"({ux:.12g} {uy:.12g} 0)"
    bf = lambda wall, far, extra="": (  # noqa: E731
        "boundaryField\n{\n    airfoil\n    {\n%s    }\n    farfield\n    {\n%s    }\n    frontAndBack\n    {\n        type empty;\n    }\n%s}\n"
        % (wall, far, extra))
    (d / "0" / "U").write_text(_hdr("volVectorField", "U", "0") + f"dimensions [0 1 -1 0 0 0 0];\ninternalField uniform {vec};\n" +
                               bf("        type noSlip;\n", f"        type freestreamVelocity;\n        freestreamValue uniform {vec};\n"))
    (d / "0" / "p").write_text(_hdr("volScalarField", "p", "0") + "dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\n" +
                               bf("        type zeroGradient;\n", "        type freestreamPressure;\n        freestreamValue uniform 0;\n"))
    if model == "SpalartAllmaras":
        nt = 3.0 * nu
        (d / "0" / "nuTilda").write_text(_hdr("volScalarField", "nuTilda", "0") + f"dimensions [0 2 -1 0 0 0 0];\ninternalField uniform {nt:.8g};\n" +
                                         bf("        type fixedValue;\n        value uniform 0;\n",
                                            f"        type freestream;\n        freestreamValue uniform {nt:.8g};\n"))
        chi = 3.0
        nut_inf = nt * chi ** 3 / (chi ** 3 + 7.1 ** 3)
        turb_fields = ["nuTilda"]
    else:   # kOmegaSST (experimental here): TMR-style freestream, Tu = 0.08 %, mu_t/mu = 0.009
        k = 1.5 * (0.0008 * 1.0) ** 2
        omega = k / (0.009 * nu)
        (d / "0" / "k").write_text(_hdr("volScalarField", "k", "0") + f"dimensions [0 2 -2 0 0 0 0];\ninternalField uniform {k:.8g};\n" +
                                   bf("        type fixedValue;\n        value uniform 1e-14;\n", f"        type inletOutlet;\n        inletValue uniform {k:.8g};\n        value uniform {k:.8g};\n"))
        (d / "0" / "omega").write_text(_hdr("volScalarField", "omega", "0") + f"dimensions [0 0 -1 0 0 0 0];\ninternalField uniform {omega:.8g};\n" +
                                       bf("        type omegaWallFunction;\n        value uniform 1e6;\n", f"        type inletOutlet;\n        inletValue uniform {omega:.8g};\n        value uniform {omega:.8g};\n"))
        nut_inf = k / omega
        turb_fields = ["k", "omega"]
    (d / "0" / "nut").write_text(_hdr("volScalarField", "nut", "0") + f"dimensions [0 2 -1 0 0 0 0];\ninternalField uniform {nut_inf:.8g};\n" +
                                 bf("        type nutLowReWallFunction;\n        value uniform 0;\n",
                                    f"        type calculated;\n        value uniform {nut_inf:.8g};\n"))
    (d / "constant" / "transportProperties").write_text(_hdr("dictionary", "transportProperties", "constant") +
                                                        f"transportModel Newtonian;\nnu {nu:.10g};\n")
    (d / "constant" / "turbulenceProperties").write_text(_hdr("dictionary", "turbulenceProperties", "constant") +
                                                         f"simulationType RAS;\nRAS\n{{\n    RASModel {model};\n    turbulence on;\n    printCoeffs on;\n}}\n")
    lift = f"({-uy:.12g} {ux:.12g} 0)"
    write_every = write_every or iterations
    (d / "system" / "controlDict").write_text(_hdr("dictionary", "controlDict", "system") + f"""application simpleFoam;
startFrom latestTime;
startTime 0;
stopAt endTime;
endTime {iterations};
deltaT 1;
writeControl timeStep;
writeInterval {write_every};
purgeWrite 1;
writeFormat ascii;
writePrecision 10;
timePrecision 6;
runTimeModifiable true;

functions
{{
    forceCoeffs
    {{
        type forceCoeffs;
        libs (forces);
        writeControl timeStep;
        writeInterval 1;
        patches (airfoil);
        rho rhoInf;
        rhoInf 1;
        liftDir {lift};
        dragDir {vec};
        CofR (0.25 0 0);
        pitchAxis (0 0 1);
        magUInf 1;
        lRef 1;
        Aref {span};
    }}
    yPlus
    {{
        type yPlus;
        libs (fieldFunctionObjects);
        writeControl writeTime;
    }}
    wallShearStress
    {{
        type wallShearStress;
        libs (fieldFunctionObjects);
        patches (airfoil);
        writeControl writeTime;
    }}
    surfaces
    {{
        type surfaces;
        libs (sampling);
        writeControl writeTime;
        surfaceFormat raw;
        fields (p wallShearStress yPlus);
        interpolationScheme cell;
        surfaces
        {{
            airfoil
            {{
                type patch;
                patches (airfoil);
                interpolate false;
            }}
        }}
    }}
    residuals
    {{
        type solverInfo;
        libs (utilityFunctionObjects);
        fields (U p {' '.join(turb_fields)});
    }}
}}
""")
    lim = " ".join(f"grad({f}) cellLimited Gauss linear 1;" for f in turb_fields)
    divs = "\n    ".join(f"div(phi,{f}) bounded Gauss linearUpwind grad({f});" for f in turb_fields)
    (d / "system" / "fvSchemes").write_text(_hdr("dictionary", "fvSchemes", "system") + f"""ddtSchemes {{ default steadyState; }}
gradSchemes {{ default Gauss linear; grad(U) cellLimited Gauss linear 1; {lim} }}
divSchemes
{{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    {divs}
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
    div(div(phi,U)) Gauss linear;
}}
laplacianSchemes {{ default Gauss linear corrected; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default corrected; }}
wallDist {{ method meshWave; }}
""")
    tf = "|".join(turb_fields)
    (d / "system" / "fvSolution").write_text(_hdr("dictionary", "fvSolution", "system") + f"""solvers
{{
    p
    {{
        solver GAMG;
        smoother GaussSeidel;
        tolerance 1e-12;
        relTol 0.05;
    }}
    "(U|{tf})"
    {{
        solver smoothSolver;
        smoother symGaussSeidel;
        tolerance 1e-14;
        relTol 0.1;
    }}
    Phi
    {{
        solver GAMG;
        smoother GaussSeidel;
        tolerance 1e-10;
        relTol 0.01;
    }}
}}
potentialFlow
{{
    nNonOrthogonalCorrectors 3;
}}
SIMPLE
{{
    nNonOrthogonalCorrectors 1;
    consistent no;
    residualControl {{ p 1e-8; U 1e-9; "({tf})" 1e-9; }}
}}
relaxationFactors
{{
    fields {{ p 0.3; }}
    equations {{ U 0.7; "({tf})" 0.7; }}
}}
""")
    if procs > 1:
        (d / "system" / "decomposeParDict").write_text(_hdr("dictionary", "decomposeParDict", "system") +
                                                       f"numberOfSubdomains {procs};\nmethod scotch;\n")
    return d


def runner_available():
    if shutil.which("simpleFoam"):
        return "native"
    if shutil.which("docker"):
        try:
            out = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=20)
            return "docker" if out.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            return None
    return None


def run(case_dir, procs=1, timeout=7200, log_name="log.run", potential_init=False):
    """Run checkMesh + simpleFoam in the case. Returns (returncode, wall seconds, mode)."""
    d = Path(case_dir).resolve()
    mode = runner_available()
    if mode is None:
        raise RuntimeError(f"OpenFOAM not found: install it natively or `docker pull {IMAGE}`")
    if procs > 1:
        solve = (f"decomposePar -force > log.decomposePar 2>&1 && mpirun --allow-run-as-root --oversubscribe -np {procs} "
                 f"simpleFoam -parallel > log.simpleFoam 2>&1; rc=$?; reconstructPar -latestTime > log.reconstruct 2>&1; exit $rc")
    else:
        solve = "simpleFoam > log.simpleFoam 2>&1"
    # Default start: uniform freestream (as the TMR codes do). potentialFoam is optional: on wall-resolved
    # grids (aspect ratio ~3e7) its GAMG Phi solve stalls and leaves a junk initial field that SIMPLE then
    # needs thousands of iterations to flush out of a 500 c domain.
    pot = "potentialFoam -writep > log.potentialFoam 2>&1; " if potential_init else ""
    script = f"checkMesh > log.checkMesh 2>&1; {pot}{solve}"
    t0 = time.time()
    if mode == "native":
        cmd = ["bash", "-c", script]
        p = subprocess.run(cmd, cwd=d, timeout=timeout)
    else:
        cmd = ["docker", "run", "--rm", "-v", f"{d}:/case", "-w", "/case", "--entrypoint", "/bin/bash", IMAGE,
               "-c", f"source {BASHRC} >/dev/null 2>&1; {script}"]
        p = subprocess.run(cmd, timeout=timeout)
    return p.returncode, time.time() - t0, mode


def openfoam_version():
    mode = runner_available()
    if mode == "docker":
        return {"openfoam": IMAGE}
    if mode == "native":
        return {"openfoam": os.environ.get("WM_PROJECT_VERSION", "native")}
    return {}


# ------------------------------------------------------------------------------------------- results
def read_coefficients(case_dir):
    """forceCoeffs history -> dict of numpy arrays keyed by column name (Time, Cd, Cl, CmPitch, ...)."""
    files = sorted(Path(case_dir).glob("postProcessing/forceCoeffs/*/coefficient*.dat"))
    if not files:
        raise FileNotFoundError("no forceCoeffs output")
    cols, rows = None, []
    for f in files:
        for line in f.read_text().splitlines():
            if line.startswith("#"):
                parts = line[1:].split()
                if parts and parts[0] == "Time":
                    cols = parts
                continue
            if line.strip():
                rows.append([float(x) for x in line.split()])
    data = np.array(rows)
    return {c: data[:, i] for i, c in enumerate(cols)}


def read_check_mesh(case_dir):
    txt = (Path(case_dir) / "log.checkMesh").read_text(errors="ignore")
    failed = re.search(r"Failed (\d+) mesh checks", txt)
    out = {"ok": "Mesh OK." in txt, "aspect_ratio_only": bool(failed) and failed.group(1) == "1" and "High aspect ratio" in txt}
    m = re.search(r"Max aspect ratio: ([\d.eE+-]+)", txt) or re.search(r"Max aspect ratio = ([\d.eE+-]+)", txt)
    out["max_aspect"] = float(m.group(1)) if m else None
    m = re.search(r"non-orthogonality Max: ([\d.eE+-]+)", txt)
    out["max_nonortho"] = float(m.group(1)) if m else None
    m = re.search(r"Max skewness = ([\d.eE+-]+)", txt)
    out["max_skewness"] = float(m.group(1)) if m else None
    m = re.search(r"cells:\s+(\d+)", txt)
    out["cells"] = int(m.group(1)) if m else None
    return out


def read_surface(case_dir, alpha_deg):
    """Surface Cp, Cf (signed, along the chord direction) and y+ at the airfoil face centres."""
    d = Path(case_dir) / "postProcessing" / "surfaces"
    times = sorted((p for p in d.iterdir() if p.is_dir()), key=lambda p: float(p.name))
    last = times[-1]

    def load(name):
        f = next(last.glob(f"{name}_airfoil.raw"))
        return np.loadtxt(f, comments="#")
    p = load("p")
    out = {"x": p[:, 0], "y": p[:, 1], "cp": p[:, 3] / 0.5}
    try:
        tau = load("wallShearStress")
        a = math.radians(alpha_deg)
        out["cf"] = -(tau[:, 3] * math.cos(a) + tau[:, 4] * math.sin(a)) / 0.5
        out["yplus"] = load("yPlus")[:, 3]
    except StopIteration:
        pass
    return out


def residual_history(case_dir):
    files = sorted(Path(case_dir).glob("postProcessing/residuals/*/solverInfo*.dat"))
    if not files:
        return {}
    cols, rows = None, []
    for line in files[-1].read_text().splitlines():
        if line.startswith("#"):
            parts = line[1:].split("\t") if "\t" in line else line[1:].split()
            parts = [p.strip() for p in parts if p.strip()]
            if parts and parts[0] == "Time":
                cols = parts
            continue
        vals = line.split()
        try:
            rows.append([float(v) if re.match(r"^[-+\d.eE]+$", v) else np.nan for v in vals])
        except ValueError:
            pass
    if not rows or cols is None:
        return {}
    n = min(len(cols), min(len(r) for r in rows))
    data = np.array([r[:n] for r in rows])
    return {cols[i]: data[:, i] for i in range(n)}
