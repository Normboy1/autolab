"""Milestone 1 validation: every case runs through the catalog and is scored against VALIDATION.md.

    python -m aerostudio validate m1 [--skip-cfd] [--procs 6]

Writes aerostudio/validation/status.json and plots in runs/aerostudio/plots/.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..aero import openfoam
from ..aero.panel2d import PanelSolver
from ..atmosphere import isa
from ..catalog import Catalog
from ..geometry.airfoils import KarmanTrefftz, naca4
from ..mesh.cgrid2d import CGrid
from ..mesh import reference_grids

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

TMR_SA = {"cl10": 1.0909, "cd10": 0.01231, "cd0": 0.00819}            # CFL3D, TMR NACA 0012 SA page
MCCROSKEY_SLOPE = 0.1074902                                            # per degree, Re 6e6, M 0.15


@dataclass
class Check:
    id: str
    capability: str
    measured: str
    criterion: str
    passed: bool
    detail: dict


def tmr_upper(x):
    return 0.594689181 * (0.298222773 * np.sqrt(x) - 0.127125232 * x - 0.357907906 * x ** 2
                          + 0.291984971 * x ** 3 - 0.105174606 * x ** 4)


def zones(path):
    """Tecplot-ish .dat with `zone, t="..."` blocks -> {title: array}."""
    out, cur, rows = {}, None, []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if s.lower().startswith("zone"):
            if cur is not None:
                out[cur] = np.array(rows)
            cur = s.split('"')[1] if '"' in s else s
            rows = []
        elif s and not s.startswith("#") and not s.lower().startswith("variables"):
            try:
                rows.append([float(v) for v in s.split()])
            except ValueError:
                pass
    if cur is not None:
        out[cur] = np.array(rows)
    return out


# --------------------------------------------------------------------------------------------- ISA
def check_isa():
    table = [(0, 288.15, 101325.0, 1.225), (5000, 255.65, 54019.9, 0.736116), (11000, 216.65, 22632.1, 0.363918),
             (15000, 216.65, 12044.6, 0.193674), (20000, 216.65, 5474.89, 0.0880349)]
    worst = 0.0
    for h, T, p, rho in table:
        a = isa(h)
        worst = max(worst, abs(a.T / T - 1), abs(a.p / p - 1), abs(a.rho / rho - 1))
    return Check("V-ISA-1", "atmosphere", f"max rel. error {worst * 100:.4f} %", "< 0.05 %", worst < 5e-4, {"max_rel": worst})


# ------------------------------------------------------------------------------------------- panels
def check_panels(cat):
    kt = KarmanTrefftz()
    thf = -kt.beta - 2 * math.pi * np.linspace(0, 1, 200001)
    zf = kt.map(kt.mu + kt.R * np.exp(1j * thf))
    xf, yf = (zf.real - kt.x_le) / kt.chord, zf.imag / kt.chord
    sf = np.concatenate([[0], np.cumsum(np.hypot(np.diff(xf), np.diff(yf)))])
    rows = {}
    for n in (150, 300, 600, 1200):
        case = cat.case("panel2d", {"geometry": "karman-trefftz mu=(-0.08,0.06) te=10deg", "panels": n}, f"KT n={n}")
        res = cat.result(case)
        if res is None:
            with cat.run(case) as run:
                xy, _ = kt.surface(n)
                ps = PanelSolver(xy)
                res = {}
                for a in (0, 5, 10):
                    r = ps.solve(a)
                    cpf = kt.cp_at(thf, a)
                    ok = np.isfinite(cpf)
                    cpe = np.interp(r.s, sf[ok], cpf[ok])
                    m = (r.x > 0.01) & (r.x < 0.97)
                    ex = kt.cl(a)
                    res[str(a)] = {"cl_p_err": r.cl / ex - 1, "cl_kj_err": r.cl_kj / ex - 1,
                                   "cp_max": float(np.max(np.abs(r.cp - cpe)[m])), "cp_rms": float(np.sqrt(np.mean((r.cp - cpe)[m] ** 2)))}
                run.finish(res)
        rows[n] = res
    r300 = rows[300]
    kj = max(abs(v["cl_kj_err"]) for v in r300.values())
    clp = max(abs(v["cl_p_err"]) for v in r300.values())
    rms = max(v["cp_rms"] for v in r300.values())
    cpmax1200 = max(v["cp_max"] for v in rows[1200].values())
    c1 = Check("V-PAN-1", "aero.panel2d",
               f"n=300: CL(KJ) {kj * 100:.3f} %, CL(p) {clp * 100:.3f} %, RMS dCp {rms:.4f}; n=1200: max dCp {cpmax1200:.4f}",
               "< 0.1 %, < 0.5 %, < 0.01; < 0.02", kj < 1e-3 and clp < 5e-3 and rms < 0.01 and cpmax1200 < 0.02,
               {str(k): v for k, v in rows.items()})
    ns = np.array([150, 300, 600, 1200], float)
    e_cl = np.array([abs(rows[int(n)]["10"]["cl_p_err"]) for n in ns])
    e_rms = np.array([rows[int(n)]["10"]["cp_rms"] for n in ns])
    o_cl = -np.polyfit(np.log(ns), np.log(e_cl), 1)[0]
    o_rms = -np.polyfit(np.log(ns), np.log(e_rms), 1)[0]
    c2 = Check("V-PAN-2", "aero.panel2d", f"order CL(p) {o_cl:.2f}, RMS dCp {o_rms:.2f}", ">= 0.9", o_cl >= 0.9 and o_rms >= 0.9,
               {"order_cl": o_cl, "order_cp_rms": o_rms})
    ps = PanelSolver(naca4("0012", 300, tmr=True))
    r = ps.solve(0.0)
    sym = float(np.max(np.abs(r.cp - r.cp[::-1])))
    c3 = Check("V-PAN-3", "aero.panel2d", f"|CL| {abs(r.cl):.1e}, Cp asym {sym:.1e}", "< 1e-6", abs(r.cl) < 1e-6 and sym < 1e-6,
               {"cl": r.cl, "asym": sym})
    return [c1, c2, c3]


# --------------------------------------------------------------------------------------------- RANS
# Validation grid: NASA TMR NACA 0012 Family I level 5 (449 x 129, ~500 c farfield) - the grid family the
# TMR reference results come from. Our own generator (mesh.cgrid2d, experimental) is run at 10 deg on a grid
# of the same size and compared with it.
TMR_LEVEL = 5
OWN_MESH = {"n_surface": 256, "n_wake": 96, "n_normal": 128, "first_cell": 2e-6, "farfield": 500.0}
ITERATIONS = 8000


def _grid(kind):
    if kind == "tmr":
        p = reference_grids.tmr_naca0012(TMR_LEVEL)
        return CGrid.from_plot3d(p), {"grid": f"TMR NACA0012 Family I level {TMR_LEVEL}", "sha256": reference_grids.sha256(p)}
    return CGrid(tmr_upper, **OWN_MESH), {"grid": "aerostudio cgrid2d", **OWN_MESH}


def rans_case(cat, alpha, procs, grid="tmr", iterations=ITERATIONS, model="SpalartAllmaras"):
    g, gspec = _grid(grid)
    spec = {"airfoil": "naca0012-tmr-sharp", "mesh": gspec, "alpha": alpha, "re": 6e6, "model": model,
            "iterations": iterations, "solver": "simpleFoam/SIMPLE/linearUpwind", "init": "uniform"}
    case = cat.case("openfoam.simpleFoam", spec, f"NACA0012 a={alpha} {model} [{grid}]")
    res = cat.result(case)
    if res is not None:
        return case, res
    d = Path(case["dir"]) / "case"
    with cat.run(case, backend=openfoam.runner_available() or "none", extra_versions=openfoam.openfoam_version()) as run:
        g.write_openfoam(d)
        openfoam.write_case(d, alpha, re=6e6, model=model, iterations=iterations, procs=procs)
        rc, wall, mode = openfoam.run(d, procs=procs, timeout=4 * 3600)
        if rc != 0:
            run.finish(status="failed", log=(d / "log.simpleFoam").read_text(errors="ignore")[-3000:])
            raise RuntimeError(f"simpleFoam failed (rc={rc}); see {d}/log.simpleFoam")
        co = openfoam.read_coefficients(d)
        n = len(co["Cl"])
        tail = slice(max(0, n - 200), n)
        prev = slice(max(0, n - 1200), max(1, n - 1000))
        cm = co.get("CmPitch", co.get("Cm", np.zeros(n)))
        res = {"cl": float(np.mean(co["Cl"][tail])), "cd": float(np.mean(co["Cd"][tail])), "cm": float(np.mean(cm[tail])),
               "cl_osc": float(np.ptp(co["Cl"][tail])), "cd_osc": float(np.ptp(co["Cd"][tail])),
               # change over the last 1000 iterations: an iterative-convergence indicator
               "cl_drift_1000": float(np.mean(co["Cl"][tail]) - np.mean(co["Cl"][prev])),
               "cd_drift_1000": float(np.mean(co["Cd"][tail]) - np.mean(co["Cd"][prev])),
               "iterations": int(co["Time"][-1]), "wall_s": wall, "mesh": openfoam.read_check_mesh(d), "quality": g.quality()}
        try:
            surf = openfoam.read_surface(d, alpha)
            np.savez(Path(case["dir"]) / "surface.npz", **surf)
            res["yplus_max"] = float(np.max(surf.get("yplus", [np.nan])))
        except (FileNotFoundError, StopIteration, ValueError) as e:
            res["surface_error"] = str(e)
        run.finish(res)
    return case, res


def check_rans(cat, procs):
    checks, runs = [], {}
    for a in (0.0, 10.0, 5.0):
        runs[a] = rans_case(cat, a, procs)
    r0, r10, r5 = runs[0.0][1], runs[10.0][1], runs[5.0][1]
    own_case, own = rans_case(cat, 10.0, procs, grid="own")
    runs["own10"] = (own_case, own)
    m = own["mesh"]
    tm = r10["mesh"]
    mesh_ok = (m["ok"] or m["aspect_ratio_only"]) and (m["max_nonortho"] or 99) < 70 and (m["max_skewness"] or 99) < 4
    checks.append(Check("V-MESH-1", "mesh.cgrid2d",
                        f"checkMesh {'OK' if m['ok'] else 'aspect-ratio only' if m['aspect_ratio_only'] else 'FAILED'} "
                        f"(max AR {m['max_aspect']:.2g}; TMR grid {tm['max_aspect']:.2g}), non-ortho {m['max_nonortho']:.1f}, skew {m['max_skewness']:.2f}",
                        "no failures but aspect ratio; non-ortho < 70; skew < 4", bool(mesh_ok), {"own": m, "tmr": tm}))
    d_cl = own["cl"] / r10["cl"] - 1
    d_cd = own["cd"] / r10["cd"] - 1
    checks.append(Check("V-MESH-2", "mesh.cgrid2d", f"a=10: CL {own['cl']:.4f} ({d_cl * 100:+.2f} %), CD {own['cd']:.5f} ({d_cd * 100:+.1f} %) vs same solver on TMR grid",
                        "CL within 1 %, CD within 5 %", abs(d_cl) < 0.01 and abs(d_cd) < 0.05, own))
    e_cl = r10["cl"] / TMR_SA["cl10"] - 1
    e_cd = r10["cd"] / TMR_SA["cd10"] - 1
    checks.append(Check("V-N12-1", "aero.openfoam (2D RANS SA)", f"CL {r10['cl']:.4f} ({e_cl * 100:+.2f} %), CD {r10['cd']:.5f} ({e_cd * 100:+.1f} %)",
                        "CL within 2 % of 1.0909, CD within 8 % of 0.01231", abs(e_cl) < 0.02 and abs(e_cd) < 0.08, r10))
    e_cd0 = r0["cd"] / TMR_SA["cd0"] - 1
    checks.append(Check("V-N12-2", "aero.openfoam (2D RANS SA)", f"CL {r0['cl']:.5f}, CD {r0['cd']:.5f} ({e_cd0 * 100:+.1f} %)",
                        "|CL| < 0.005, CD within 8 % of 0.00819", abs(r0["cl"]) < 0.005 and abs(e_cd0) < 0.08, r0))
    slope = np.polyfit([0, 5, 10], [r0["cl"], r5["cl"], r10["cl"]], 1)[0]
    e_s = slope / MCCROSKEY_SLOPE - 1
    checks.append(Check("V-N12-3", "aero.openfoam (2D RANS SA)", f"dCL/da {slope:.4f}/deg ({e_s * 100:+.1f} % vs McCroskey)",
                        "within 3 %", abs(e_s) < 0.03, {"slope": slope}))
    surf = np.load(Path(runs[10.0][0]["dir"]) / "surface.npz")
    greg = zones(DATA / "CP_Gregory_expdata.dat")
    g10 = next(v for k, v in greg.items() if "10" in k)
    upper = surf["y"] > 0
    xs, cps = surf["x"][upper], surf["cp"][upper]
    o = np.argsort(xs)
    sel = (g10[:, 0] > 0.02) & (g10[:, 0] < 0.98)
    cp_cfd = np.interp(g10[sel, 0], xs[o], cps[o])
    rms = float(np.sqrt(np.mean((cp_cfd - g10[sel, 1]) ** 2)))
    checks.append(Check("V-N12-4", "aero.openfoam (2D RANS SA)", f"RMS dCp {rms:.3f} vs Gregory & O'Reilly (upper, a=10)", "< 0.05",
                        rms < 0.05, {"rms": rms, "n": int(sel.sum())}))
    return checks, runs


def plots(cat, runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    lad = zones(DATA / "CLCD_Ladson_expdata.dat")
    for k, v in lad.items():
        ax[0].plot(v[:, 0], v[:, 1], ".", ms=5, label=f"Ladson {k}")
        ax[1].plot(v[:, 2], v[:, 1], ".", ms=5, label=f"Ladson {k}")
    al = sorted(a for a in runs if isinstance(a, float))
    ax[0].plot(al, [runs[a][1]["cl"] for a in al], "ks-", label="AeroStudio RANS SA (OpenFOAM)")
    ax[0].plot([10], [TMR_SA["cl10"]], "r*", ms=12, label="NASA TMR CFL3D SA")
    ps = PanelSolver(naca4("0012", 300, tmr=True))
    aa = np.linspace(0, 12, 13)
    ax[0].plot(aa, [ps.solve(a).cl for a in aa], "b--", lw=1, label="AeroStudio panel (inviscid)")
    ax[0].set_xlim(-1, 13); ax[0].set_ylim(-0.1, 1.4); ax[0].set_xlabel("alpha [deg]"); ax[0].set_ylabel("CL"); ax[0].grid(alpha=.3)
    ax[0].legend(fontsize=7)
    ax[1].plot([runs[a][1]["cd"] for a in al], [runs[a][1]["cl"] for a in al], "ks-", label="AeroStudio RANS SA")
    ax[1].plot([TMR_SA["cd0"], TMR_SA["cd10"]], [0, TMR_SA["cl10"]], "r*", ms=12, label="NASA TMR CFL3D SA")
    ax[1].set_xlim(0.006, 0.016); ax[1].set_ylim(-0.1, 1.4); ax[1].set_xlabel("CD"); ax[1].set_ylabel("CL"); ax[1].grid(alpha=.3)
    ax[1].legend(fontsize=7)
    surf = np.load(Path(runs[10.0][0]["dir"]) / "surface.npz")
    o = np.argsort(surf["x"])
    for sgn, lab in ((1, "upper"), (-1, "lower")):
        m = np.sign(surf["y"][o]) == sgn
        ax[2].plot(surf["x"][o][m], surf["cp"][o][m], "k-", lw=1.2, label=f"RANS SA {lab}")
    g10 = next(v for k, v in zones(DATA / "CP_Gregory_expdata.dat").items() if "10" in k)
    ax[2].plot(g10[:, 0], g10[:, 1], "o", mfc="none", label="Gregory & O'Reilly (Re 2.9e6)")
    r = ps.solve(10)
    ax[2].plot(r.x, r.cp, "b--", lw=0.8, label="panel (inviscid)")
    ax[2].invert_yaxis(); ax[2].set_xlabel("x/c"); ax[2].set_ylabel("Cp"); ax[2].set_title("alpha = 10 deg"); ax[2].grid(alpha=.3)
    ax[2].legend(fontsize=7)
    fig.suptitle("NACA 0012, Re = 6e6: AeroStudio vs NASA TMR and experiment")
    fig.tight_layout()
    fig.savefig(out / "naca0012_validation.png", dpi=110)
    plt.close(fig)


def run_m1(skip_cfd=False, procs=6):
    cat = Catalog()
    checks = [check_isa(), *check_panels(cat)]
    runs = {}
    if not skip_cfd:
        if openfoam.runner_available() is None:
            print("OpenFOAM unavailable: CFD checks skipped")
        else:
            c, runs = check_rans(cat, procs)
            checks += c
    status = {"milestone": "M1", "checks": [asdict(c) for c in checks]}
    (HERE / "status.json").write_text(json.dumps(status, indent=2, default=float))
    if runs:
        plots(cat, runs, cat.dir / "plots")
    w = max(len(c.measured) for c in checks)
    print(f"{'ID':9} {'PASS':5} {'measured':{w}}  criterion")
    for c in checks:
        print(f"{c.id:9} {'yes' if c.passed else 'NO':5} {c.measured:{w}}  {c.criterion}")
    return checks
