"""Flightory Stork (and Stork VTOL) from the owner's STL/STEP pack to aerosim vehicles.

    STORK_DIR=~/Desktop/Drone .venv-cad/bin/python tools/cad/stork_uav.py           # -> data/vehicles/stork.json
    STORK_DIR=~/Desktop/Drone .venv-cad/bin/python tools/cad/stork_uav.py --vtol    # -> stork_vtol*.json

Pipeline (the same as tools/cad/kestrel_uav.py, but the geometry is measured, not designed):

  1. Assemble the printed parts (stork_assembly.py) in the pack's assembly frame.
  2. Measure: wing stations (leading/trailing edge, chord, twist, height) and the real
     airfoil, cut from the assembled wing; V-tail stations and ruddervator hinge line;
     fuselage cross-sections.
  3. Mass: every printed part from its skin area and volume (Bambu PLA Aero, one 0.45 mm wall
     plus internal ribs/infill), PLA for small hard parts; electronics from the wiring
     diagram at typical masses (assumptions listed in EQUIP). Inertia by parallel axis.
  4. Balance: slide the battery along the battery pad for the target static margin.
  5. Aerodynamics: AeroSandbox about the CG, same split as the Kestrel (vortex lattice
     for stability/rate derivatives, buildup + NeuralFoil for polars and controls). The
     V-tail's ruddervators are deflected together (pitch) and opposite (yaw).
  6. Propulsion, trim, vehicle file, render mesh with live surfaces.

The STL pack itself is not copied into the repo: only derived numbers and a decimated
render mesh are written (under data/vehicles/stork_cad/).
"""
import json
import os
import math
import sys
from pathlib import Path

import aerosandbox as asb
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stork_assembly import assemble  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RHO, G = 1.225, 9.81
Z_NOSE = -336.3                       # assembly Z of the spinner-less nose tip (mm)

# ----------------------------------------------------------------------------- assumptions
# Airframe filament: Bambu Lab PLA Aero (foaming). Filament 1.21 g/cm3; printed 0.55-1.05 g/cm3 depending on
# nozzle temperature and flow (Bambu product page / TDS). 0.60 is single-wall aircraft parts printed hot
# (~250 C) with reduced flow; weigh a printed part and set STORK_PRINT_RHO to match your printer.
PRINT = {"material": "Bambu PLA Aero",
         "lwpla_rho": float(os.environ.get("STORK_PRINT_RHO", 0.60)),   # g/cm3 as printed (foamed)
         "skin_mm": 0.45,             # one perimeter
         "infill": 0.05,              # internal ribs/modifiers as a fraction of the solid volume
         "pla_rho": 1.24, "pla_fill": 0.6}
PLA_PARTS = ("motor_mount", "battery_pad", "boom_mount")
WING_PARTS = ("wing", "aileron", "vtail", "ruddervator", "fin_tip")
WING_INFILL = 0.03                   # manual: wings 2-4 % lateral lattice; fuselage 3-6 % gyroid
BALLAST = {"g": 0.0, "z": -300.0}    # nose ballast, set by the balance if the battery alone cannot reach the CG

# electronics after the pack's wiring diagram; (mass g, centre in the assembly frame mm, box size mm)
# Recommended electronics from Flightory's Stork manual; masses are typical catalogue values.
EQUIP = {
    "battery":    (870, None, (75, 45, 190)),          # 4S3P Li-ion 21700, 13.5 Ah (X wide, Y high, Z long: the long
                                                        # nose pack of the wiring scheme); position set by balance
    "motor":      (106, (0, -24, 682), (35, 35, 32)),  # BrotherHobby Avenger 2812 V5 910 kV (manual)
    "prop":       (15, (0, -24, 708), (254, 8, 18)),   # 10x6 two-blade on 4S (manual)
    "esc":        (32, (0, -45, 330), (50, 25, 10)),    # 35-40 A, 4S (manual); in the tail per the wiring scheme    # 35-40 A, 4S (manual)
    "flight_controller": (25, (0, -45, 175), (36, 36, 15)),   # SpeedyBee F405 Wing (manual); behind the wing per the scheme
    "gps":        (20, (0, 25, 150), (25, 25, 8)),
    "receiver":   (8, (0, -40, 200), (30, 20, 8)),
    "servo_aileron_L": (10, (-514, 0, 98), (23, 12, 22)),
    "servo_aileron_R": (10, (514, 0, 98), (23, 12, 22)),
    "servo_vtail_L": (10, (-20, -20, 560), (23, 12, 22)),
    "servo_vtail_R": (10, (20, -20, 560), (23, 12, 22)),
    "fpv_camera_vtx": (25, (0, -30, -300), (25, 25, 30)),
    "airspeed_sensor": (10, (0, -40, -250), (30, 20, 12)),
    "carbon_tubes": (130, (0, 0, 70), (1000, 10, 10)),  # 2x 10x1000, 8x1000, 2x 6x500, tail/hinge tubes (manual)
    "wiring":     (45, (0, -40, 50), (40, 20, 300)),
    "screws_glue": (25, (0, -10, 115), (60, 30, 60)),
}
VTOL_EQUIP = {
    "booms":      (2 * 50, None, None),                 # 2 x 10x10x500 mm square carbon tubes (manual)
    "lift_motor": (4 * 37, None, None),                 # 4 x T-Motor F90 1300 kV (manual)
    "lift_prop":  (4 * 8, None, None),                  # 4 x 7 inch two-blade (manual)
    "esc_4in1":   (22, (0, -45, 365), (40, 40, 10)),     # tail, beside the pusher ESC (scheme)
    "battery_upgrade": (0, None, None),                 # same 4S2P pack
}
BOOM_X = 260.0                       # boom centre line, assembly X (mm) from the boom mount guide
BOOM_Z = (-225.0, 339.0)             # front / rear lift motor Z (mm), measured off SCHEME STORK VTOL.pdf (1.31 mm/px)
BOOM_X_SCHEME = 265.0                # same drawing: boom centre lines at +-265 mm (BOOM_X from the boom mount guide)
# lift rotor numbering and spin from the scheme: M1 front-right CCW, M2 rear-left CCW, M3 front-left CW, M4 rear-right CW
MANUAL_CG_FROM_LE_MM = 47.0          # manual: CG 47 mm from the leading edge at the wing root
BOOM_Y = -12.0


def to_cad(p):
    """Assembly (mm, X right, Y up, Z aft) -> AeroSandbox CAD (m, x aft from nose, y right, z up)."""
    p = np.asarray(p, float)
    return np.array([(p[..., 2] - Z_NOSE) / 1000.0, p[..., 0] / 1000.0, p[..., 1] / 1000.0]).T if p.ndim > 1 else \
        np.array([(p[2] - Z_NOSE) / 1000.0, p[0] / 1000.0, p[1] / 1000.0])


def mesh_to_cad(m):
    m = m.copy()
    v = m.vertices
    m.vertices = np.c_[(v[:, 2] - Z_NOSE) / 1000.0, v[:, 0] / 1000.0, v[:, 1] / 1000.0]
    # (X,Y,Z)->(Z,X,Y) is a cyclic permutation: orientation preserved
    return m


# ----------------------------------------------------------------------------- measurement
def outer_loop(section):
    """Largest closed loop of a section, as 3-D points."""
    best, area = None, -1
    for ent in section.entities:
        pts = section.vertices[ent.points]
        if len(pts) < 8:
            continue
        a = np.ptp(pts, axis=0)
        s = sorted(a)[-1] * sorted(a)[-2]
        if s > area:
            best, area = pts, s
    return best


def wing_station(wing, X):
    s = wing.section(plane_origin=[X, 0, 0], plane_normal=[1, 0, 0])
    V = outer_loop(s)
    le, te = V[V[:, 2].argmin()], V[V[:, 2].argmax()]
    chord = te[2] - le[2]
    twist = math.degrees(math.atan2(le[1] - te[1], chord))
    return {"X": X, "le": le, "te": te, "chord": chord, "twist": twist, "pts": V}


def airfoil_from_section(st, name="stork_wing"):
    """Normalised airfoil (upper TE -> LE -> lower TE) from a wing section loop."""
    V = st["pts"]
    le, te, c = st["le"], st["te"], st["chord"]
    ang = math.atan2(le[1] - te[1], c)
    zc = (V[:, 2] - le[2]) / c
    yc = (V[:, 1] - le[1]) / c
    x = zc * math.cos(ang) - yc * math.sin(ang)          # rotate the chord line level
    y = zc * math.sin(ang) + yc * math.cos(ang)
    x = (x - x.min()) / (x.max() - x.min())
    # camber line split: upper/lower by sign relative to the straight LE-TE line
    up = y >= np.interp(x, [0, 1], [y[x.argmin()], y[x.argmax()]])
    xs = np.linspace(0, 1, 81) ** 1.6
    def side(mask, s):
        xx, yy = x[mask], y[mask]
        o = np.argsort(xx)
        xx, yy = xx[o], yy[o]
        # keep the envelope (max for upper, min for lower) in bins: drops internal ribs/spar holes
        b = np.clip(np.searchsorted(xs, xx), 0, len(xs) - 1)
        env = np.full(len(xs), np.nan)
        for i in range(len(xs)):
            sel = yy[b == i]
            if len(sel):
                env[i] = sel.max() if s > 0 else sel.min()
        ok = ~np.isnan(env)
        return np.interp(xs, xs[ok], env[ok])
    yu, yl = side(up, 1), side(~up, -1)
    yu[0] = yl[0] = 0.0
    coords = np.r_[np.c_[xs[::-1], yu[::-1]], np.c_[xs[1:], yl[1:]]]
    return asb.Airfoil(name=name, coordinates=coords), float(np.max(yu - yl))


def measure(P):
    wing = trimesh.util.concatenate([P[k] for k in P if k.endswith("_R") and k.split("_")[0] in
                                     ("wing1", "wing2", "wing3", "wingtip", "aileron1", "aileron2")])
    stations = [wing_station(wing, X) for X in (95, 300, 452, 620, 727, 765, 790, 806)]
    af, tc = airfoil_from_section(wing_station(wing, 200))
    ail = trimesh.util.concatenate([P["aileron1_R"], P["aileron2_R"]])
    ail_z = float(ail.bounds[0][2])                       # hinge line (front of the ailerons)
    ail_x = (float(ail.bounds[0][0]), float(ail.bounds[1][0]))
    vt = trimesh.util.concatenate([P[k] for k in ("vtail1_R", "vtail2_R", "vtail3_R", "ruddervator1_R", "ruddervator2_R")])
    rv = trimesh.util.concatenate([P["ruddervator1_R"], P["ruddervator2_R"]])
    vst = []
    for Y in (8, 60, 118, 150):
        s = vt.section(plane_origin=[0, Y, 0], plane_normal=[0, 1, 0])
        V = s.vertices
        r = rv.section(plane_origin=[0, Y, 0], plane_normal=[0, 1, 0])
        le = V[V[:, 2].argmin()]
        te_z = V[:, 2].max()
        hinge = (r.vertices[:, 2].min() - le[2]) / (te_z - le[2]) if r is not None else 0.7
        vst.append({"Y": Y, "le": le, "chord": te_z - le[2], "hinge": float(np.clip(hinge, 0.5, 0.85))})
    fus = trimesh.util.concatenate([P[k] for k in P if k.startswith(("nose", "fus", "hatch"))])
    fst = []
    for Z in np.r_[np.arange(-330, 650, 30), 656]:
        s = fus.section(plane_origin=[0, 0, Z], plane_normal=[0, 0, 1])
        if s is None:
            continue
        V = outer_loop(s) if len(s.entities) > 1 else s.vertices
        fst.append({"Z": float(Z), "w": float(np.ptp(V[:, 0])), "h": float(np.ptp(V[:, 1])),
                    "yc": float((V[:, 1].max() + V[:, 1].min()) / 2)})
    return {"wing": stations, "airfoil": af, "tc": tc, "aileron_z": ail_z, "aileron_x": ail_x, "vtail": vst,
            "fuselage": fst}


# ----------------------------------------------------------------------------- mass
def part_mass(name, m):
    A = m.area / 100.0                                    # cm2
    V = abs(m.volume) / 1000.0                            # cm3
    if name.startswith(PLA_PARTS):
        return PRINT["pla_rho"] * V * PRINT["pla_fill"]
    fill = WING_INFILL if name.startswith(WING_PARTS) else PRINT["infill"]
    return PRINT["lwpla_rho"] * (A * PRINT["skin_mm"] / 10.0 + V * fill)


def box_mesh(center, size):
    b = trimesh.creation.box(extents=size)
    b.apply_translation(center)
    return b


def equipment(battery_z, vtol):
    eq = {}
    for k, (g, c, size) in EQUIP.items():
        if k == "battery":
            c = (0.0, -52.0, battery_z)
        eq[k] = (g / 1000.0, box_mesh(c, size))
    if BALLAST["g"] > 0:
        eq["nose_ballast"] = (BALLAST["g"] / 1000.0, box_mesh((0.0, -40.0, BALLAST["z"]), (30, 20, 20)))
    if vtol:
        eq["battery"] = ((EQUIP["battery"][0] + VTOL_EQUIP["battery_upgrade"][0]) / 1000.0,
                         box_mesh((0.0, -52.0, battery_z), EQUIP["battery"][2]))
        zm = 0.5 * (BOOM_Z[0] + BOOM_Z[1])                    # 500 mm tube; motor mounts overhang its ends
        for sx in (-1, 1):
            tube = trimesh.creation.cylinder(radius=8, height=500.0,
                                             segment=[[sx * BOOM_X, BOOM_Y, zm - 250], [sx * BOOM_X, BOOM_Y, zm + 250]])
            eq[f"boom_{'R' if sx > 0 else 'L'}"] = (VTOL_EQUIP["booms"][0] / 2000.0, tube)
            for zi, z in enumerate(BOOM_Z):
                mot = trimesh.creation.cylinder(radius=17, height=30,
                                                segment=[[sx * BOOM_X, BOOM_Y + 8, z], [sx * BOOM_X, BOOM_Y + 38, z]])
                eq[f"lift_motor_{'R' if sx > 0 else 'L'}{zi}"] = (VTOL_EQUIP["lift_motor"][0] / 4000.0, mot)
                prop = trimesh.creation.cylinder(radius=114, height=2,
                                                 segment=[[sx * BOOM_X, BOOM_Y + 44, z], [sx * BOOM_X, BOOM_Y + 46, z]])
                eq[f"lift_prop_{'R' if sx > 0 else 'L'}{zi}"] = (VTOL_EQUIP["lift_prop"][0] / 4000.0, prop)
        eq["esc_4in1"] = (VTOL_EQUIP["esc_4in1"][0] / 1000.0, box_mesh(VTOL_EQUIP["esc_4in1"][1], VTOL_EQUIP["esc_4in1"][2]))
    return eq


def mass_properties(P, battery_z, vtol):
    rows, items = [], []
    for k, m in P.items():
        mk = part_mass(k, m) / 1000.0
        items.append((k, "printed", mk, m))
    for k, (mk, m) in equipment(battery_z, vtol).items():
        items.append((k, "equipment", mk, m))
    total = sum(i[2] for i in items)
    cg = sum(i[2] * mesh_com(i[3]) for i in items) / total
    I = np.zeros((3, 3))
    for k, kind, mk, m in items:
        mc = mesh_to_cad(m)
        c = mesh_com(m)
        Ic = unit_inertia(mc) * mk
        r = c - cg
        I += Ic + mk * (r @ r * np.eye(3) - np.outer(r, r))
        rows.append({"part": k, "kind": kind, "mass_g": round(mk * 1000, 1), "centroid_cad_m": np.round(c, 4).tolist()})
    T = np.diag([-1.0, 1.0, -1.0])                         # CAD (x aft, y right, z up) -> FRD
    return total, cg, T @ I @ T, rows


def mesh_com(m):
    mc = mesh_to_cad(m)
    if mc.is_watertight and abs(mc.volume) > 1e-9:
        return np.asarray(mc.center_mass)
    return mc.vertices.mean(0) if len(mc.vertices) < 50 else np.asarray(mc.bounding_box.centroid)


def unit_inertia(mc):
    """Inertia per kg about the part's centroid: solid if closed, else its bounding box."""
    if mc.is_watertight and abs(mc.volume) > 1e-9:
        return np.asarray(mc.moment_inertia) / abs(mc.volume) * (1 if mc.volume > 0 else -1) * 1.0
    e = np.ptp(mc.vertices, axis=0)
    return np.diag([e[1] ** 2 + e[2] ** 2, e[0] ** 2 + e[2] ** 2, e[0] ** 2 + e[1] ** 2]) / 12.0


# ----------------------------------------------------------------------------- aerodynamics
def airplane(M, cg, da=0.0, de=0.0, dr=0.0, booms=False):
    af = M["airfoil"]
    xs = []
    st = M["wing"]
    root = st[0]
    xs.append(asb.WingXSec(xyz_le=[to_cad(root["le"])[0], 0.0, to_cad(root["le"])[2]], chord=root["chord"] / 1000,
                           twist=root["twist"], airfoil=af))
    a0, a1 = M["aileron_x"]
    for s in st:
        cs = None
        if a0 - 5 <= s["X"] < a1 - 5:
            hinge = float(np.clip((M["aileron_z"] - s["le"][2]) / s["chord"], 0.55, 0.9))
            cs = [asb.ControlSurface("aileron", symmetric=False, deflection=da, hinge_point=hinge)]
        le = to_cad(s["le"])
        xs.append(asb.WingXSec(xyz_le=list(le), chord=s["chord"] / 1000, twist=s["twist"], airfoil=af,
                               control_surfaces=cs))
    wing = asb.Wing(name="wing", symmetric=True, xsecs=xs)
    taf = asb.Airfoil("naca0009")
    vx = []
    for i, s in enumerate(M["vtail"]):
        cs = None
        if i < len(M["vtail"]) - 1:
            if dr:
                cs = [asb.ControlSurface("ruddervator", symmetric=False, deflection=dr, hinge_point=s["hinge"])]
            else:
                cs = [asb.ControlSurface("ruddervator", symmetric=True, deflection=de, hinge_point=s["hinge"])]
        vx.append(asb.WingXSec(xyz_le=list(to_cad(s["le"])), chord=s["chord"] / 1000, airfoil=taf, control_surfaces=cs))
    vtail = asb.Wing(name="vtail", symmetric=True, xsecs=vx)
    fx = [asb.FuselageXSec(xyz_c=[(f["Z"] - Z_NOSE) / 1000, 0, f["yc"] / 1000], width=f["w"] / 1000,
                           height=f["h"] / 1000, shape=2.5) for f in M["fuselage"]]
    fus = [asb.Fuselage(name="fuselage", xsecs=fx)]
    if booms:
        for sx in (-1, 1):
            fus.append(asb.Fuselage(name="boom", xsecs=[
                asb.FuselageXSec(xyz_c=[(z - Z_NOSE) / 1000, sx * BOOM_X / 1000, BOOM_Y / 1000], radius=r)
                for z, r in ((BOOM_Z[0] - 60, 0.0), (BOOM_Z[0] - 40, 0.009), (BOOM_Z[1] + 40, 0.009), (BOOM_Z[1] + 60, 0.0))]))
    return asb.Airplane(name="stork", xyz_ref=list(cg), wings=[wing, vtail], fuselages=fus,
                        s_ref=wing.area(), c_ref=wing.mean_aerodynamic_chord(), b_ref=wing.span())


def _f(x):
    return float(np.ravel(x)[0])


def vlm(plane, alpha, V, deriv=False):
    r = asb.VortexLatticeMethod(plane, op_point=asb.OperatingPoint(velocity=V, alpha=alpha),
                                spanwise_resolution=10, chordwise_resolution=8)
    return r.run_with_stability_derivatives() if deriv else r.run()


def buildup(plane, alpha, V, deriv=False):
    r = asb.AeroBuildup(plane, op_point=asb.OperatingPoint(velocity=V, alpha=alpha))
    return r.run_with_stability_derivatives(alpha=True, beta=True, p=False, q=False, r=False) if deriv else r.run()


def fuselage_delta(M, cg, alpha, V, booms):
    full, bare = airplane(M, cg, booms=booms), airplane(M, cg, booms=booms)
    bare.fuselages = []
    a, b = buildup(full, alpha, V, deriv=True), buildup(bare, alpha, V, deriv=True)
    return {k: _f(a[k]) - _f(b[k]) for k in ("CLa", "Cma", "CYb", "Clb", "Cnb", "Cm")}


def neutral_point(M, cg, V, booms):
    ap = airplane(M, cg, booms=booms)
    v = vlm(ap, 2.0, V, deriv=True)
    fd = fuselage_delta(M, cg, 2.0, V, booms)
    CLa, Cma = _f(v["CLa"]) + fd["CLa"], _f(v["Cma"]) + fd["Cma"]
    return float(cg[0] - ap.c_ref * Cma / CLa), ap.c_ref


def aero(M, cg, V, excrescence_m2, booms):
    ap = airplane(M, cg, booms=booms)
    S = ap.s_ref
    alphas = np.linspace(-4, 8, 13)
    rs = [buildup(ap, a, V) for a in alphas]
    CL = np.array([_f(r["CL"]) for r in rs])
    CD = np.array([_f(r["CD"]) for r in rs]) + excrescence_m2 / S
    ar = np.radians(alphas)
    AR = ap.b_ref ** 2 / S
    (CDp, k_ind), *_ = np.linalg.lstsq(np.c_[np.ones_like(CL), CL ** 2], CD, rcond=None)
    e = 1.0 / (math.pi * AR * k_ind)
    hi = np.arange(6, 22, 1.0)
    CLh = np.array([_f(buildup(ap, a, V)["CL"]) for a in hi])
    a_stall = float(hi[int(np.argmax(CLh))])
    a_c = float(np.interp(0.45, CL, alphas))
    v = vlm(ap, a_c, V, deriv=True)
    fd = fuselage_delta(M, cg, a_c, V, booms)
    der = {k: _f(v[k]) for k in ("CLa", "Cma", "CYb", "Clb", "Cnb", "CYp", "Clp", "Cnp", "CYr", "Clr", "Cnr", "CLq", "Cmq")}
    for k in ("CLa", "Cma", "CYb", "Clb", "Cnb"):
        der[k] += fd[k]
    CLa = der["CLa"]
    sel = (alphas >= -2) & (alphas <= 4)
    CL0 = float(np.mean(CL[sel] - CLa * ar[sel]))
    Cm0 = _f(vlm(ap, 0.0, V)["Cm"]) + fuselage_delta(M, cg, 0.0, V, booms)["Cm"]

    def ctrl(key):
        p = buildup(airplane(M, cg, booms=booms, **{key: 5.0}), a_c, V)
        m = buildup(airplane(M, cg, booms=booms, **{key: -5.0}), a_c, V)
        return {c: (_f(p[c]) - _f(m[c])) / math.radians(10.0) for c in ("CL", "CD", "CY", "Cl", "Cm", "Cn")}
    dA, dE, dR = ctrl("da"), ctrl("de"), ctrl("dr")
    sa = 1.0 if dA["Cl"] > 0 else -1.0
    se = 1.0 if dE["Cm"] < 0 else -1.0
    sr = 1.0 if dR["Cn"] < 0 else -1.0
    coeffs = {
        "CL0": CL0, "CLa": CLa, "CLq": der["CLq"], "CLde": se * dE["CL"],
        "CD0": CDp, "CDa": 0.0, "CDq": 0.0, "CDde": 0.0, "CDp": CDp,
        "Cm0": Cm0, "Cma": der["Cma"], "Cmq": der["Cmq"], "Cmde": se * dE["Cm"],
        "CY0": 0.0, "CYb": der["CYb"], "CYp": der["CYp"], "CYr": der["CYr"], "CYda": sa * dA["CY"], "CYdr": sr * dR["CY"],
        "Cl0": 0.0, "Clb": der["Clb"], "Clp": der["Clp"], "Clr": der["Clr"], "Clda": sa * dA["Cl"], "Cldr": sr * dR["Cl"],
        "Cn0": 0.0, "Cnb": der["Cnb"], "Cnp": der["Cnp"], "Cnr": der["Cnr"], "Cnda": sa * dA["Cn"], "Cndr": sr * dR["Cn"],
        "stall_M": 50.0, "stall_alpha0": math.radians(a_stall),
    }
    info = {"S": S, "b": ap.b_ref, "c": ap.c_ref, "AR": AR, "e": e, "CL_max": float(CLh.max()), "alpha_stall_deg": a_stall,
            "polar_alpha_deg": alphas.tolist(), "polar_CL": CL.tolist(), "polar_CD": CD.tolist(),
            "LD_max": float(np.max(CL / CD)), "signs": {"aileron": sa, "elevator": se, "rudder": sr}}
    return coeffs, info


def propulsion(static_N=19.0, pitch_in=6.0, rpm=10500, D_in=10.0):
    """2812 910 kV + 10x6 on 4S: ~1.9 kgf static, ~10.5k rpm loaded (catalogue class figures)."""
    S = math.pi * (D_in * 0.0254) ** 2 / 4
    vp = pitch_in * 0.0254 * rpm / 60
    return {"S_prop": round(S, 5), "C_prop": round(2 * static_N / (RHO * S * vp ** 2), 4), "k_motor": round(vp, 3),
            "motor": {"max_speed": round(rpm * 2 * math.pi / 60, 1), "tau_up": 0.05}}


def trim(mass, c, info, prop, V, maxdef):
    q = 0.5 * RHO * V ** 2
    CLreq = mass * G / (q * info["S"])
    a, de = np.linalg.solve([[c["CLa"], c["CLde"]], [c["Cma"], c["Cmde"]]], [CLreq - c["CL0"], -c["Cm0"]])
    lin = c["CL0"] + c["CLa"] * a
    CD = c["CDp"] + lin ** 2 / (math.pi * info["e"] * info["AR"])
    Dn = q * info["S"] * CD
    u = math.sqrt(V ** 2 + 2 * Dn / (RHO * prop["S_prop"] * prop["C_prop"])) / prop["k_motor"]
    return {"V": V, "CL": CLreq, "alpha_deg": math.degrees(a), "elevator_deg": math.degrees(de),
            "elevator_cmd": de / maxdef, "drag_N": Dn, "LD": mass * G / Dn, "throttle": u / 0.92}


# ----------------------------------------------------------------------------- export
COLORS = {"printed": (0.86, 0.86, 0.84), "hatch": (0.22, 0.40, 0.78), "surface": (0.95, 0.47, 0.12),
          "equipment": (0.16, 0.16, 0.18), "boom": (0.10, 0.10, 0.11)}


def export_render(P, eq, cg, out, name, hinges_asm):
    def frd(p):
        c = to_cad(p)
        return np.array([-(c[0] - cg[0]), c[1] - cg[1], -(c[2] - cg[2])])
    V, F, C, Pt, names, off = [], [], [], [], [], 0
    parts = dict(P)
    for k, (mk, m) in eq.items():
        if k.startswith(("prop", "lift_prop", "lift_motor", "motor", "boom", "camera")) or k in ("fpv_camera_vtx",):
            parts[k] = m
    for i, (k, m) in enumerate(parts.items()):
        mm = m.copy()
        if len(mm.faces) > 900:
            mm = mm.simplify_quadric_decimation(face_count=max(240, min(1800, len(mm.faces) // 30)))
        c = to_cad(mm.vertices)
        v = np.c_[-(c[:, 0] - cg[0]), c[:, 1] - cg[1], -(c[:, 2] - cg[2])]
        f = mm.faces                     # (X,Y,Z)->(Z,X,Y) is cyclic and CAD->FRD flips two axes: winding preserved
        kind = ("surface" if k.startswith(("aileron", "ruddervator")) else "hatch" if k.startswith("hatch") else
                "boom" if k.startswith("boom_") else "equipment" if k in eq else "printed")
        if k.startswith(("prop", "lift_prop")):
            kind = "equipment"
        V.append(v); F.append(f + off); C.append(np.tile(np.array(COLORS[kind]) * 255, (len(f), 1)))
        Pt.append(np.full(len(f), i)); names.append(k); off += len(v)
    hinges = {k: [frd(a).tolist(), frd(b).tolist()] for k, (a, b) in hinges_asm.items()}
    np.savez_compressed(out / f"{name}_render.npz", vertices=np.vstack(V).astype(np.float32),
                        faces=np.vstack(F).astype(np.int32), colors=np.vstack(C).astype(np.uint8),
                        part=np.concatenate(Pt).astype(np.int16), part_names=np.array(names), hinges=json.dumps(hinges))
    return sum(len(f) for f in F)


def hinge_lines(P):
    h = {}
    for side in ("R", "L"):
        a = trimesh.util.concatenate([P[f"aileron1_{side}"], P[f"aileron2_{side}"]])
        v = a.vertices
        front = v[v[:, 2] < v[:, 2].min() + 3]
        i0, i1 = front[:, 0].argmin(), front[:, 0].argmax()
        h[f"aileron_{side}"] = (front[i0], front[i1])
        r = trimesh.util.concatenate([P[f"ruddervator1_{side}"], P[f"ruddervator2_{side}"]])
        v = r.vertices
        # hinge = the leading edge of the ruddervator: lowest-Z points near the root and the tip
        lo = v[v[:, 1] < v[:, 1].min() + 6]
        hi_ = v[v[:, 1] > v[:, 1].max() - 6]
        h[f"ruddervator_{side}"] = (lo[lo[:, 2].argmin()], hi_[hi_[:, 2].argmin()])
    return h


def build(vtol=False):
    name = "stork_vtol" if vtol else "stork"
    out = ROOT / "data" / "vehicles" / f"{name}_cad"
    out.mkdir(parents=True, exist_ok=True)
    P = assemble(vtol)
    M = measure(P)
    V = 16.0                                                  # manual: optimal cruise 50-70 km/h
    pad = P["battery_pad"].bounds
    # the battery slides on the pad and forward into the front hatch bay (front hatch starts at Z -225)
    BALLAST["g"] = 0.0
    half = EQUIP["battery"][2][2] / 2
    zmin, zmax = -255.0 + half, pad[1][2] - half              # front of the bay: fus1 is 94 x 86 mm at Z -270
    root_le = M["wing"][0]["le"][2]
    cg_target = (root_le + MANUAL_CG_FROM_LE_MM - Z_NOSE) / 1000.0     # cad x of Flightory's CG
    bz = 0.5 * (zmin + zmax)
    for it in range(8):
        mass, cg, I, rows = mass_properties(P, bz, vtol)
        x_np, cbar = neutral_point(M, cg, V, vtol)
        sm = (x_np - cg[0]) / cbar
        print(f"balance {it}: battery Z {bz:7.1f} mm  mass {mass * 1000:6.0f} g  CG {(cg[0] * 1000 + Z_NOSE - root_le):5.1f} mm "
              f"behind the root LE (manual {MANUAL_CG_FROM_LE_MM:.0f})  NP {x_np * 1000:6.1f} mm  SM {sm * 100:5.1f}%")
        if abs(cg[0] - cg_target) < 0.0008:
            break
        m_b = (EQUIP["battery"][0] + (VTOL_EQUIP["battery_upgrade"][0] if vtol else 0)) / 1000
        bz_new = float(np.clip(bz + (cg_target - cg[0]) * 1000 * mass / m_b, zmin, zmax))
        if abs(bz_new - bz) < 0.5:
            break
        bz = bz_new
    mass, cg, I, rows = mass_properties(P, bz, vtol)
    if cg[0] - cg_target > 0.0008:                            # battery at the front stop: add nose ballast
        xb = (BALLAST["z"] - Z_NOSE) / 1000.0
        BALLAST["g"] = 5.0 * math.ceil(mass * (cg[0] - cg_target) / (cg_target - xb) * 1000 / 5.0)
        mass, cg, I, rows = mass_properties(P, bz, vtol)
        print(f"battery at the front stop (Z {bz:.0f} mm): {BALLAST['g']:.0f} g nose ballast at Z {BALLAST['z']:.0f} mm")
    x_np, cbar = neutral_point(M, cg, V, vtol)
    sm = (x_np - cg[0]) / cbar
    exc = 0.0012 + (0.0 if not vtol else 4 * (0.034 * 0.03 * 0.8) + 4 * 0.0006 + 0.004)   # hatches/servo horns; motors, stopped props, skids
    coeffs, info = aero(M, cg, V, exc, vtol)
    prop = propulsion()
    maxdef = 20.0
    tr = trim(mass, coeffs, info, prop, V, math.radians(maxdef))
    Vs = math.sqrt(2 * mass * G / (RHO * info["S"] * info["CL_max"]))
    I = 0.5 * (I + I.T)
    I[0, 1] = I[1, 0] = I[1, 2] = I[2, 1] = 0.0
    eq = equipment(bz, vtol)
    hl = hinge_lines(P)
    n_faces = export_render(P, eq, cg, out, name, hl)
    # belly / skid contact: lowest point under the CG
    allv = np.vstack([to_cad(m.vertices) for m in P.values()])
    belly = cg[2] - allv[:, 2].min()
    v = {
        "type": "fixed_wing", "name": name,
        "description": (f"Flightory Stork{' VTOL (forward-flight model)' if vtol else ''}: assembled from the owner's "
                        "STL/STEP pack (tools/cad/stork_uav.py). Geometry and airfoil measured from the parts, "
                        "printed-part masses from area/volume (Bambu PLA Aero, foamed), electronics after the wiring diagram, "
                        "aero from AeroSandbox about the CG."),
        "mass": round(mass, 4), "inertia": [[round(float(x), 5) for x in r] for r in I],
        "geometry": {"S": round(info["S"], 5), "b": round(info["b"], 4), "c": round(info["c"], 5), "e": round(info["e"], 4)},
        "aero": {k: round(float(x), 5) for k, x in coeffs.items()},
        "max_deflection_deg": maxdef,
        "propulsion": prop,
        "battery": {"cells": 4, "capacity_mah": 13500, "internal_resistance": 0.03, "avionics_power": 4.0},
        "contact": {"radius": round(float(belly), 3), "crash_vertical_speed": 2.0, "crash_tilt_deg": 35,
                    "ground_friction": 0.45, "max_ground_pitch_deg": 15},
        "gains": {"trim_throttle": round(min(0.95, tr["throttle"]), 3), "trim_elevator": round(tr["elevator_cmd"], 4)},
        "visual": {"render": f"{name}_cad/{name}_render.npz", "tail": "v-tail", "launch": "skids" if vtol else "hand"},
        "design": {"cruise_speed": V, "stall_speed": round(Vs, 2), "static_margin": round(sm, 4),
                   "cg_from_nose_m": round(float(cg[0]), 4), "neutral_point_from_nose_m": round(x_np, 4),
                   "battery_z_assembly_mm": round(bz, 1),
                   "nose_ballast_g": BALLAST["g"],
                   "cg_behind_root_le_mm": round(float(cg[0] * 1000 + Z_NOSE - root_le), 1),
                   "manual_cg_behind_root_le_mm": MANUAL_CG_FROM_LE_MM, "trim": {k: round(float(x), 4) for k, x in tr.items()},
                   "LD_max": round(info["LD_max"], 2), "CL_max": round(info["CL_max"], 3),
                   "airfoil_thickness": round(M["tc"], 4), "measured_span_m": round(info["b"], 3)},
    }
    (ROOT / "data" / "vehicles" / f"{name}.json").write_text(json.dumps(v, indent=2) + "\n")
    rep = {"mass_kg": mass, "cg_cad_m": cg.tolist(), "parts": rows, "print": PRINT, "equipment": EQUIP,
           "vtol_equipment": VTOL_EQUIP if vtol else None, "aero_info": info, "trim": tr, "static_margin": sm,
           "stall_speed": Vs, "wing_stations": [{"X_mm": s["X"], "chord_mm": round(s["chord"], 1),
                                                 "twist_deg": round(s["twist"], 2), "le_mm": np.round(s["le"], 1).tolist()}
                                                for s in M["wing"]],
           "vtail_stations": [{"Y_mm": s["Y"], "chord_mm": round(s["chord"], 1), "hinge": round(s["hinge"], 3),
                               "le_mm": np.round(s["le"], 1).tolist()} for s in M["vtail"]],
           "airfoil_coordinates": np.asarray(M["airfoil"].coordinates).round(5).tolist(), "render_faces": n_faces}
    (out / "design_report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    printed = sum(r["mass_g"] for r in rows if r["kind"] == "printed")
    print(f"\n{name}: {mass * 1000:.0f} g ({printed:.0f} g printed), span {info['b']:.2f} m, S {info['S']:.3f} m2, "
          f"MAC {info['c'] * 1000:.0f} mm, AR {info['AR']:.1f}, airfoil t/c {M['tc'] * 100:.1f}%")
    print(f"  CG {cg[0] * 1000:.0f} mm from the nose, SM {sm * 100:.1f}%, battery at Z {bz:.0f} mm on the pad")
    print(f"  stall {Vs:.1f} m/s, CLmax {info['CL_max']:.2f}, L/Dmax {info['LD_max']:.1f}; trim @ {V} m/s: alpha "
          f"{tr['alpha_deg']:.2f}, elevator {tr['elevator_deg']:.2f} deg, throttle {tr['throttle']:.2f}, L/D {tr['LD']:.1f}")
    print("  aero:", {k: round(float(x), 3) for k, x in coeffs.items()})
    print("  inertia:", np.round(I, 4).tolist())
    return v


def hover_model():
    """Hover half of the 4+1 quadplane: the same airframe as a quad-X on its lift rotors, for the
    vertical phases (the engine has no hybrid type; tools/fly_stork_vtol.py hands the state over to
    stork_vtol.json for wing-borne flight). Mass and inertia come from the VTOL build."""
    sys.path.insert(0, str(ROOT / "python"))
    from aerosim.vehicles.builder import build as build_multirotor, save
    fw = json.loads((ROOT / "data" / "vehicles" / "stork_vtol.json").read_text())
    rep = json.loads((ROOT / "data" / "vehicles" / "stork_vtol_cad" / "design_report.json").read_text())
    cg = np.asarray(rep["cg_cad_m"])
    def frd(z_asm, x_asm):                                # assembly (mm) -> FRD about the CG (m)
        c = np.array([(z_asm - Z_NOSE) / 1000, x_asm / 1000, (BOOM_Y + 45) / 1000])
        d = c - cg
        return [round(-d[0], 4), round(d[1], 4), round(-d[2], 4)]
    front, rear = BOOM_Z
    # PX4 quad-X order (FR, RL, FL, RR) = scheme M1 CCW, M2 CCW, M3 CW, M4 CW
    rotors = [{"position": frd(front, BOOM_X), "spin": 1}, {"position": frd(rear, -BOOM_X), "spin": 1},
              {"position": frd(front, -BOOM_X), "spin": -1}, {"position": frd(rear, BOOM_X), "spin": -1}]
    q_wing = 0.5 * RHO * fw["geometry"]["S"]
    spec = {"name": "stork_vtol_hover", "mass_kg": fw["mass"], "rotors": rotors,
            "inertia": [fw["inertia"][i][i] for i in range(3)],      # the multirotor model takes principal moments
            "description": "Flightory Stork VTOL on its four lift rotors (hover/transition model); wing-borne flight is stork_vtol.json",
            "motor": {"kv": 1300, "mass_g": 37, "max_thrust_g": 1200},   # T-Motor F90 1300 kV (manual); ~1.2 kgf on 4S/7 in
                                                                          # (catalogue class; replace with your stand data)
            "prop": {"diameter_in": 7, "pitch_in": 3.5},         # 7 inch two-blade (manual)
            "battery": dict(fw["battery"]),
            "max_tilt_deg": 25, "max_speed": 14,
            "overrides": {
                # the wing as a flat plate in heave, profile drag fore-aft (CD0 of the wing-borne model)
                # the engine's quadratic drag is isotropic: fore-aft profile drag (CD0 of the wing-borne model);
                # the wing's heave damping goes in the linear term (flat plate, ~0.2 N/(m/s)^2 at 1-2 m/s sink)
                "drag_linear": [0.05, 0.1, 0.35],
                "drag_quadratic": round(q_wing * fw["aero"]["CD0"], 4),
                "contact": {**fw["contact"], "crash_vertical_speed": 2.5, "crash_tilt_deg": 40}}}
    v = build_multirotor(spec)
    path = save(v, str(ROOT / "data" / "vehicles" / "stork_vtol_hover.json"))
    tw = 4 * v["prop"]["max_thrust"] / (v["mass"] * G)
    print(f"stork_vtol_hover: {v['mass'] * 1000:.0f} g, rotors {[r['position'] for r in rotors]}, "
          f"{v['prop']['max_thrust'] / G * 1000:.0f} g per rotor, T/W {tw:.2f} -> {path}")
    for e in v["estimated"]:
        print("  estimated:", e)


def aero_tables(vtol=False):
    """Full-envelope static aero tables (AeroBuildup with NeuralFoil's 360-degree post-stall model) for the
    flight-dynamics model: CL, CD, Cm (about the CG) vs alpha at three airspeeds, plus control derivatives vs
    alpha (their loss of effectiveness through stall). -> data/vehicles/<name>_cad/aero_tables.json"""
    name = "stork_vtol" if vtol else "stork"
    v = json.load(open(ROOT / "data" / "vehicles" / f"{name}.json"))
    P = assemble(vtol)
    M = measure(P)
    mass, cg, I, rows = mass_properties(P, v["design"]["battery_z_assembly_mm"], vtol)
    exc = 0.0012 + (0.0 if not vtol else 4 * (0.034 * 0.03 * 0.8) + 4 * 0.0006 + 0.004)
    ap = airplane(M, cg, booms=vtol)
    S = ap.s_ref
    alphas = sorted(set(np.r_[np.arange(-180, -30, 10), np.arange(-30, -12, 2), np.arange(-12, 20, 1),
                              np.arange(20, 32, 2), np.arange(30, 181, 10)].round(1).tolist()))
    out = {"alpha_deg": alphas, "speeds": [10.0, 16.0, 24.0], "S": S, "b": ap.b_ref, "c": ap.c_ref,
           "cg_cad_m": [float(x) for x in cg], "mass": mass, "excrescence_m2": exc, "CL": [], "CD": [], "Cm": []}
    for V in out["speeds"]:
        rs = [buildup(ap, a, V) for a in alphas]
        out["CL"].append([_f(r["CL"]) for r in rs])
        out["CD"].append([_f(r["CD"]) + exc / S for r in rs])
        out["Cm"].append([_f(r["Cm"]) for r in rs])
        print(f"V {V}: CLmax {max(out['CL'][-1]):.3f} at {alphas[int(np.argmax(out['CL'][-1]))]} deg, "
              f"CD(90) {out['CD'][-1][alphas.index(90.0)]:.2f}", flush=True)
    ac = [a for a in alphas if -20 <= a <= 30]
    ctrl = {"alpha_deg": ac}
    for key, cs in (("da", ("Cl", "Cn", "CY")), ("de", ("CL", "Cm", "CD")), ("dr", ("Cn", "CY", "Cl"))):
        pl, mi = airplane(M, cg, booms=vtol, **{key: 5.0}), airplane(M, cg, booms=vtol, **{key: -5.0})
        res = {c: [] for c in cs}
        for a in ac:
            p_, m_ = buildup(pl, a, 16.0), buildup(mi, a, 16.0)
            for c in cs:
                res[c].append((_f(p_[c]) - _f(m_[c])) / math.radians(10.0))
        ctrl[key] = res
        print(key, {c: round(res[c][ac.index(2.0)], 4) for c in cs}, flush=True)
    out["control"] = ctrl
    dst = ROOT / "data" / "vehicles" / f"{name}_cad" / "aero_tables.json"
    json.dump(out, open(dst, "w"))
    print("wrote", dst)


if __name__ == "__main__":
    if "--tables" in sys.argv:
        aero_tables("--vtol" in sys.argv)
    elif "--hover" in sys.argv:
        hover_model()
    else:
        build("--vtol" in sys.argv)
