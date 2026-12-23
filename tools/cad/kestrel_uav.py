"""Kestrel 2.2: a parametric fixed-wing survey UAV, from CAD to a flyable aerosim vehicle.

    .venv-cad/bin/python tools/cad/kestrel_uav.py          # writes data/vehicles/kestrel.json + kestrel_cad/

One file does the whole design loop:

  1. CAD (CadQuery / OpenCascade): fuselage pod, tapered dihedral wing with ailerons,
     carbon tail boom, horizontal tail with elevator, fin with rudder, motor, prop,
     spinner, landing gear and the equipment inside (battery, autopilot, GPS, servos,
     camera gimbal). Exported as one STEP assembly and one STL per part.
  2. Mass properties from the solids: each structural part gets a mass from its
     material (foam core + glass skin, fibreglass shell, carbon tube ...), each
     equipment part its catalogue mass; the parts' volumes, centroids and inertia
     tensors are summed (parallel-axis) into mass, CG and inertia.
  3. Balance: the battery slides fore/aft until the static margin is the target.
  4. Aerodynamics (AeroSandbox AeroBuildup with NeuralFoil section data) about the
     CG: lift curve, drag polar, pitching moment, stability and rate derivatives,
     and control derivatives by deflecting the ailerons, elevator and rudder.
  5. Propulsion: a 13x8 prop on a 4S motor, fitted to the engine's momentum model.
  6. Trim at cruise -> autopilot trim elevator and throttle.

Coordinates. CAD frame: X aft from the spinner tip, Y right, Z up (the frame
AeroSandbox uses too). The aerosim body frame is FRD about the CG:
x = -(X - Xcg), y = Y, z = -(Z - Zcg).
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import aerosandbox as asb
import cadquery as cq
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "vehicles" / "kestrel_cad"
VEHICLE = ROOT / "data" / "vehicles" / "kestrel.json"
RHO = 1.225
G = 9.81


# ----------------------------------------------------------------------------- design
@dataclass
class Design:
    name: str = "kestrel"
    # wing
    span: float = 2.20
    root_chord: float = 0.28
    tip_chord: float = 0.17
    dihedral_deg: float = 3.0
    washout_deg: float = -2.0            # tip twist (negative = nose down)
    wing_incidence_deg: float = 0.0
    wing_le_x: float = 0.20              # root leading edge, aft of the spinner tip (set by balance)
    wing_z: float = 0.075                # high wing: root chord line on top of the pod
    wing_airfoil: str = "sd7062"
    aileron_span: tuple = (0.50, 0.95)   # fraction of the half span
    aileron_hinge: float = 0.75          # fraction of the chord
    # fuselage pod and boom
    pod_length: float = 0.66
    pod_width: float = 0.13
    pod_height: float = 0.14
    boom_diameter: float = 0.022
    boom_end_x: float = 1.36
    # horizontal tail
    htail_le_x: float = 1.13
    htail_span: float = 0.62
    htail_root_chord: float = 0.135
    htail_tip_chord: float = 0.10
    elevator_hinge: float = 0.62
    # vertical tail
    vtail_le_x: float = 1.10
    vtail_height: float = 0.28
    vtail_root_chord: float = 0.20
    vtail_tip_chord: float = 0.11
    rudder_hinge: float = 0.62
    tail_airfoil: str = "naca0009"
    # propulsion: 13x8 prop, 4S, ~530 kV class motor
    prop_diameter_in: float = 13.0
    prop_pitch_in: float = 8.0
    max_rpm_loaded: float = 8200.0
    static_thrust_N: float = 19.0        # bench figure, 13x8 on a ~530 kV motor, 4S (T/W ~0.8)
    battery_cells: int = 4
    battery_mah: float = 6000.0
    battery_x: float = 0.20              # battery centre, aft of the spinner tip
    # flight
    cruise_speed: float = 16.0
    target_static_margin: float = 0.12
    max_deflection_deg: float = 22.0


D = Design()

# Materials: structural parts get mass from volume x core density + area x skin areal density.
MATERIALS = {
    "wing":      {"core": 28.0, "skin": 0.16, "note": "EPP foam core, 2x48 g/m2 glass + epoxy skin"},
    "surface":   {"core": 28.0, "skin": 0.12, "note": "foam core, single glass skin"},
    "tail":      {"core": 0.0, "skin": 0.0, "planform": 0.55, "note": "3 mm balsa sheet, doped"},
    "pod":       {"shell": 0.55, "note": "fibreglass shell, 160 g/m2 x2 + epoxy"},
    "boom":      {"per_m": 0.055, "note": "pultruded carbon tube 22x20 mm"},
}

# Catalogue masses (kg) of the equipment, placed in the CAD below.
EQUIP = {
    "motor": 0.185, "prop": 0.035, "spinner": 0.015, "esc": 0.070, "battery": 0.640,
    "autopilot": 0.045, "gps": 0.040, "telemetry": 0.030, "receiver": 0.012,
    "servo_aileron_L": 0.022, "servo_aileron_R": 0.022, "servo_elevator": 0.022, "servo_rudder": 0.022,
    "camera_gimbal": 0.210, "airspeed_sensor": 0.012, "wiring": 0.080,
    "main_gear": 0.090, "nose_gear": 0.045, "wing_spar": 0.060,
}


# Drag of parts the buildup does not see: frontal area (m2) x drag coefficient.
EXCRESCENCE = {
    "main wheels + legs": 2 * 0.080 * 0.020 * 0.45 + 2 * 0.13 * 0.008 * 0.6,     # round wire legs
    "nose wheel + leg":   0.060 * 0.018 * 0.45 + 0.10 * 0.010 * 0.6,
    "camera gimbal ball": math.pi * 0.042 ** 2 * 0.30,                              # half recessed sphere
    "gps mast + puck":    0.044 * 0.050 * 0.6,
    "hinge gaps, servo horns, antennas": 0.0008,
}


# ----------------------------------------------------------------------------- CAD helpers
def airfoil_xy(name, n=70):
    af = asb.Airfoil(name).repanel(n_points_per_side=n)
    return np.asarray(af.coordinates)          # upper TE -> LE -> lower TE, chord 1


def section_points(xy, chord, le, twist_deg, plane="XZ", mirror=False):
    """Airfoil (chord units) to 3-D points. XZ plane: wing/stab section at span Y=le[1].
    XY plane: fin section at height Z=le[2] (airfoil thickness along Y)."""
    t = math.radians(twist_deg)
    u, v = xy[:, 0], xy[:, 1]
    xa = chord * (u * math.cos(t) + v * math.sin(t))
    za = chord * (v * math.cos(t) - u * math.sin(t))
    if plane == "XZ":
        pts = np.c_[le[0] + xa, np.full_like(u, le[1]), le[2] + za]
    else:
        pts = np.c_[le[0] + chord * u, le[1] + chord * v, np.full_like(u, le[2])]
    if mirror:
        pts[:, 1] *= -1
    return pts


def wire_from(pts):
    vs = [cq.Vector(*p) for p in pts]
    edges = [cq.Edge.makeSpline(vs)]
    if (vs[0] - vs[-1]).Length > 1e-6:
        edges.append(cq.Edge.makeLine(vs[-1], vs[0]))
    return cq.Wire.assembleEdges(edges)


def loft(sections):
    return cq.Solid.makeLoft([wire_from(p) for p in sections], ruled=False)


def prism_xy(poly, z0=-1.0, z1=1.0):
    """Vertical prism over an XY polygon (used to cut hinge lines)."""
    return cq.Workplane("XY").workplane(offset=z0).polyline(poly).close().extrude(z1 - z0).val()


def prism_xz(poly, y0=-1.0, y1=1.0):
    wp = cq.Workplane("XZ", origin=(0, y1, 0)).polyline(poly).close().extrude(y1 - y0)
    return wp.val()


def box(c, size):
    return cq.Workplane("XY").box(*size).translate(c).val()


def cyl(p0, axis, r, h):
    return cq.Solid.makeCylinder(r, h, cq.Vector(*p0), cq.Vector(*axis))


# ----------------------------------------------------------------------------- geometry
def wing_stations(d=D):
    """(eta, chord, le xyz, twist) for root, aileron start, aileron end, tip."""
    half = d.span / 2
    out = []
    for eta in (0.0, d.aileron_span[0], d.aileron_span[1], 1.0):
        c = d.root_chord + (d.tip_chord - d.root_chord) * eta
        y = eta * half
        x = d.wing_le_x + 0.25 * (d.root_chord - c)                # straight quarter-chord line
        z = d.wing_z + y * math.tan(math.radians(d.dihedral_deg))
        tw = d.wing_incidence_deg + d.washout_deg * eta
        out.append((eta, c, (x, y, z), tw))
    return out


def tail_stations(d=D):
    h = [(c, (d.htail_le_x + 0.25 * (d.htail_root_chord - c), y, 0.0)) for c, y in
         ((d.htail_root_chord, 0.0), (d.htail_tip_chord, d.htail_span / 2))]
    sweep = math.radians(25)
    v = [(d.vtail_root_chord, (d.vtail_le_x, 0.0, 0.0)),
         (d.vtail_tip_chord, (d.vtail_le_x + d.vtail_height * math.tan(sweep), 0.0, d.vtail_height))]
    return h, v


def pod_sections(d=D):
    """(x, width, height, z_center) along the pod; it tapers into the boom."""
    L, W, H = d.pod_length, d.pod_width, d.pod_height
    return [(0.035, 0.040, 0.040, 0.000), (0.08, 0.80 * W, 0.78 * H, 0.000), (0.16, W, H, 0.005),
            (0.40, W, H, 0.008), (0.56, 0.62 * W, 0.62 * H, 0.012), (L, 0.034, 0.034, 0.0)]


def build_cad(d=D):
    """Returns {part: (solid, kind)}; kind = structure material key or 'equip'."""
    parts = {}
    af = airfoil_xy(d.wing_airfoil)
    taf = airfoil_xy(d.tail_airfoil, 40)

    # pod: lofted elliptical sections, nose cone to the boom fairing
    secs = pod_sections(d)
    wp = cq.Workplane("YZ").workplane(offset=secs[0][0]).ellipse(secs[0][1] / 2, secs[0][2] / 2)
    for (x0, *_), (x, w, h, zc) in zip(secs, secs[1:]):
        wp = wp.workplane(offset=x - x0).ellipse(w / 2, h / 2)
    pod = wp.loft(ruled=False).val()
    parts["pod"] = (pod, "pod")

    # wing: right and left lofts, ailerons split off at the hinge line
    st = wing_stations(d)
    for side, mirror in (("R", False), ("L", True)):
        secs3 = [section_points(af, c, le, tw, mirror=mirror) for _, c, le, tw in st]
        wing = loft(secs3)
        (_, c0, le0, _), (_, c1, le1, _) = st[1], st[2]
        sgn = -1 if mirror else 1
        hinge = [(le0[0] + d.aileron_hinge * c0, sgn * (le0[1] + 0.002)),
                 (le1[0] + d.aileron_hinge * c1, sgn * (le1[1] - 0.002)),
                 (le1[0] + 1.5 * c1, sgn * (le1[1] - 0.002)), (le0[0] + 1.5 * c0, sgn * (le0[1] + 0.002))]
        cutter = prism_xy(hinge, -0.5, 0.8)
        aileron = wing.intersect(cutter)
        gap = prism_xy([(hinge[0][0] - 0.003, hinge[0][1]), (hinge[1][0] - 0.003, hinge[1][1]),
                        hinge[2], hinge[3]], -0.5, 0.8)
        parts[f"wing_{side}"] = (wing.cut(gap), "wing")
        parts[f"aileron_{side}"] = (aileron, "surface")

    # boom
    x0 = d.pod_length - 0.11
    parts["boom"] = (cyl((x0, 0, 0.0), (1, 0, 0), d.boom_diameter / 2, d.boom_end_x - x0), "boom")

    # horizontal tail + elevator (one piece across the boom)
    hst, vst = tail_stations(d)
    for side, mirror in (("R", False), ("L", True)):
        (cr, ler), (ct, let) = hst
        stab = loft([section_points(taf, cr, ler, 0, mirror=mirror), section_points(taf, ct, let, 0, mirror=mirror)])
        sgn = -1 if mirror else 1
        hinge = [(ler[0] + d.elevator_hinge * cr, 0.0), (let[0] + d.elevator_hinge * ct, sgn * let[1]),
                 (let[0] + 2 * ct, sgn * let[1]), (ler[0] + 2 * cr, 0.0)]
        cutter = prism_xy(hinge, -0.3, 0.3)
        parts[f"elevator_{side}"] = (stab.intersect(cutter), "tail")
        parts[f"stab_{side}"] = (stab.cut(prism_xy([(hinge[0][0] - 0.003, 0), (hinge[1][0] - 0.003, hinge[1][1]),
                                                    hinge[2], hinge[3]], -0.3, 0.3)), "tail")

    # fin + rudder
    (cr, ler), (ct, let) = vst
    fin = loft([section_points(taf, cr, ler, 0, plane="XY"), section_points(taf, ct, let, 0, plane="XY")])
    hinge = [(ler[0] + d.rudder_hinge * cr, -0.01), (let[0] + d.rudder_hinge * ct, let[2] + 0.01),
             (let[0] + 2 * ct, let[2] + 0.01), (ler[0] + 2 * cr, -0.01)]
    rud_cut = prism_xz(hinge, -0.2, 0.2)
    parts["rudder"] = (fin.intersect(rud_cut), "tail")
    parts["fin"] = (fin.cut(prism_xz([(hinge[0][0] - 0.003, hinge[0][1]), (hinge[1][0] - 0.003, hinge[1][1]),
                                      hinge[2], hinge[3]], -0.2, 0.2)), "tail")

    # propulsion at the nose (tractor)
    parts["motor"] = (cyl((0.010, 0, 0), (1, 0, 0), 0.025, 0.045), "equip")
    sp = cq.Solid.makeCone(0.022, 0.0, 0.045, cq.Vector(0.010, 0, 0), cq.Vector(-1, 0, 0))
    parts["spinner"] = (sp, "equip")
    R = d.prop_diameter_in * 0.0254 / 2
    blade = (cq.Workplane("YZ").workplane(offset=-0.004).ellipse(R, 0.016).extrude(0.006).val())
    parts["prop"] = (blade.rotate(cq.Vector(0, 0, 0), cq.Vector(1, 0, 0), 20), "equip")

    # equipment inside the pod
    parts["battery"] = (box((d.battery_x, 0, -0.012), (0.155, 0.048, 0.045)), "equip")
    parts["esc"] = (box((0.090, 0, 0.020), (0.065, 0.032, 0.014)), "equip")
    parts["autopilot"] = (box((0.40, 0, 0.022), (0.060, 0.045, 0.018)), "equip")
    parts["receiver"] = (box((0.46, 0, 0.010), (0.040, 0.025, 0.012)), "equip")
    parts["telemetry"] = (box((0.46, 0, -0.025), (0.050, 0.030, 0.012)), "equip")
    parts["airspeed_sensor"] = (box((0.13, 0.03, -0.035), (0.030, 0.018, 0.012)), "equip")
    parts["wiring"] = (box((0.30, 0, -0.040), (0.30, 0.04, 0.008)), "equip")
    parts["gps"] = (cyl((0.46, 0, 0.068), (0, 0, 1), 0.022, 0.050), "equip")     # mast + puck on the pod top
    gimbal = cq.Workplane("XY").sphere(0.042).translate((0.17, 0, -0.072)).val()
    parts["camera_gimbal"] = (gimbal, "equip")
    parts["wing_spar"] = (cyl((d.wing_le_x + 0.07, -0.8, d.wing_z + 0.012), (0, 1, 0), 0.006, 1.6), "equip")
    for nm, (x, y, z) in {"servo_aileron_L": (d.wing_le_x + 0.15, -0.62, d.wing_z + 0.04),
                          "servo_aileron_R": (d.wing_le_x + 0.15, 0.62, d.wing_z + 0.04),
                          "servo_elevator": (0.50, 0.0, -0.025), "servo_rudder": (0.52, 0.0, 0.025)}.items():
        parts[nm] = (box((x, y, z), (0.023, 0.012, 0.024)), "equip")

    # landing gear: splayed main legs with wheels just behind the CG, nose leg with wheel
    main = None
    for sgn in (1, -1):
        gx = d.wing_le_x + 0.19                                   # wheels ~15 deg behind the CG (tip-back)
        top, foot = cq.Vector(gx, sgn * 0.035, -0.065), cq.Vector(gx, sgn * 0.115, -0.185)
        leg = cq.Solid.makeCylinder(0.004, (foot - top).Length, top, foot - top)
        wheel = cyl((gx, sgn * 0.115 - 0.010, -0.185), (0, 1, 0), 0.040, 0.020)
        main = leg.fuse(wheel) if main is None else main.fuse(leg).fuse(wheel)
    parts["main_gear"] = (main, "equip")
    nose = cyl((0.07, 0, -0.06), (0, 0, -1), 0.005, 0.10).fuse(cyl((0.07, -0.009, -0.185), (0, 1, 0), 0.030, 0.018))
    parts["nose_gear"] = (nose, "equip")
    return parts


# ----------------------------------------------------------------------------- mass properties
def solid_props(solid):
    """Volume, area, centroid and volume inertia about the centroid (per unit density) via trimesh."""
    verts, tris = solid.tessellate(0.0008, 0.3)
    m = trimesh.Trimesh(np.array([v.toTuple() for v in verts]), np.array(tris), process=True)
    if m.volume < 0:
        m.invert()
    return {"volume": float(m.volume), "area": float(m.area), "com": m.center_mass.copy(),
            "inertia_unit": m.moment_inertia.copy() / max(m.volume, 1e-12), "mesh": m}


def part_mass(name, kind, pr, d=D):
    if kind == "equip":
        return EQUIP[name]
    mat = MATERIALS[kind]
    if kind == "pod":
        return mat["shell"] * pr["area"] + 0.08                      # + bulkheads, hatch, wing mount
    if kind == "boom":
        return mat["per_m"] * (d.boom_end_x - (d.pod_length - 0.11))
    if kind == "tail":
        return mat["planform"] * pr["area"] / 2.0
    return mat["core"] * pr["volume"] + mat["skin"] * pr["area"]


def mass_properties(parts):
    rows, total, mom = [], 0.0, np.zeros(3)
    props = {}
    for name, (solid, kind) in parts.items():
        pr = solid_props(solid)
        m = part_mass(name, kind, pr)
        props[name] = (pr, m, kind)
        total += m
        mom += m * pr["com"]
    cg = mom / total
    I = np.zeros((3, 3))
    for name, (pr, m, kind) in props.items():
        r = pr["com"] - cg
        I += m * pr["inertia_unit"] + m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
        rows.append({"part": name, "kind": kind, "mass_kg": round(m, 4),
                     "centroid_cad_m": [round(float(v), 4) for v in pr["com"]],
                     "volume_cm3": round(pr["volume"] * 1e6, 1), "area_cm2": round(pr["area"] * 1e4, 1)})
    # CAD (X aft, Y right, Z up) -> FRD: diag(-1, 1, -1); inertia transforms as T I T^T
    T = np.diag([-1.0, 1.0, -1.0])
    I_frd = T @ I @ T
    return total, cg, I_frd, rows, props


# ----------------------------------------------------------------------------- aerodynamics
def airplane(cg, da=0.0, de=0.0, dr=0.0, d=D):
    af = asb.Airfoil(d.wing_airfoil)
    taf = asb.Airfoil(d.tail_airfoil)
    st = wing_stations(d)
    xs = []
    for i, (eta, c, le, tw) in enumerate(st):
        cs = [asb.ControlSurface("aileron", symmetric=False, deflection=da, hinge_point=d.aileron_hinge)] if i == 1 else None
        xs.append(asb.WingXSec(xyz_le=list(le), chord=c, twist=tw, airfoil=af, control_surfaces=cs))
    wing = asb.Wing(name="wing", symmetric=True, xsecs=xs)
    hst, vst = tail_stations(d)
    htail = asb.Wing(name="htail", symmetric=True, xsecs=[
        asb.WingXSec(xyz_le=list(hst[0][1]), chord=hst[0][0], airfoil=taf,
                     control_surfaces=[asb.ControlSurface("elevator", symmetric=True, deflection=de,
                                                          hinge_point=d.elevator_hinge)]),
        asb.WingXSec(xyz_le=list(hst[1][1]), chord=hst[1][0], airfoil=taf)])
    vtail = asb.Wing(name="vtail", symmetric=False, xsecs=[
        asb.WingXSec(xyz_le=list(vst[0][1]), chord=vst[0][0], airfoil=taf,
                     control_surfaces=[asb.ControlSurface("rudder", symmetric=True, deflection=dr,
                                                          hinge_point=d.rudder_hinge)]),
        asb.WingXSec(xyz_le=list(vst[1][1]), chord=vst[1][0], airfoil=taf)])
    fus_x = [(0.0, 0.0, 0.0, 0.0)] + pod_sections(d) + [(d.boom_end_x, d.boom_diameter, d.boom_diameter, 0.0)]
    fus = asb.Fuselage(name="pod", xsecs=[asb.FuselageXSec(xyz_c=[x, 0, zc], width=w, height=h, shape=2.5)
                                          for x, w, h, zc in fus_x])
    return asb.Airplane(name=d.name, xyz_ref=list(cg), wings=[wing, htail, vtail], fuselages=[fus],
                        s_ref=wing.area(), c_ref=wing.mean_aerodynamic_chord(), b_ref=wing.span())


def _f(x):
    return float(np.ravel(x)[0])


def vlm(plane, alpha, V, deriv=False):
    r = asb.VortexLatticeMethod(plane, op_point=asb.OperatingPoint(velocity=V, alpha=alpha),
                                spanwise_resolution=10, chordwise_resolution=8)
    return r.run_with_stability_derivatives() if deriv else r.run()


def buildup(plane, alpha, V, beta=0.0, deriv=False):
    r = asb.AeroBuildup(plane, op_point=asb.OperatingPoint(velocity=V, alpha=alpha, beta=beta))
    return r.run_with_stability_derivatives(alpha=True, beta=True, p=False, q=False, r=False) if deriv else r.run()


def fuselage_delta(cg, alpha, V):
    """Fuselage contribution to the static derivatives (buildup with minus without the pod)."""
    full, bare = airplane(cg), airplane(cg)
    bare.fuselages = []
    a, b = buildup(full, alpha, V, deriv=True), buildup(bare, alpha, V, deriv=True)
    return {k: _f(a[k]) - _f(b[k]) for k in ("CLa", "Cma", "CYb", "Clb", "Cnb", "Cm")}


def neutral_point(cg, d=D):
    """Stick-fixed neutral point: vortex lattice (wing-tail downwash) + fuselage from the buildup."""
    ap = airplane(cg)
    v = vlm(ap, 2.0, d.cruise_speed, deriv=True)
    fd = fuselage_delta(cg, 2.0, d.cruise_speed)
    CLa, Cma = _f(v["CLa"]) + fd["CLa"], _f(v["Cma"]) + fd["Cma"]
    return float(cg[0] - ap.c_ref * Cma / CLa), ap.c_ref, ap.s_ref


def aero(cg, d=D):
    V = d.cruise_speed
    ap = airplane(cg)
    S = ap.s_ref
    # lift curve and drag polar from the buildup (NeuralFoil section data, viscous drag)
    alphas = np.linspace(-4, 8, 13)
    rs = [buildup(ap, a, V) for a in alphas]
    CL = np.array([_f(r["CL"]) for r in rs])
    CD = np.array([_f(r["CD"]) for r in rs]) + sum(EXCRESCENCE.values()) / S
    ar = np.radians(alphas)
    AR = d.span ** 2 / S
    A = np.c_[np.ones_like(CL), CL ** 2]                        # engine polar: CD = CDp + CL^2 / (pi e AR)
    (CDp, k_ind), *_ = np.linalg.lstsq(A, CD, rcond=None)
    e = 1.0 / (math.pi * AR * k_ind)
    hi = np.arange(6, 22, 1.0)                                  # stall: CL max of the buildup
    CLh = np.array([_f(buildup(ap, a, V)["CL"]) for a in hi])
    a_stall = float(hi[int(np.argmax(CLh))])

    # static and rate derivatives: vortex lattice + fuselage increments, at the cruise lift
    a_c = float(np.interp(0.4, CL, alphas))
    v = vlm(ap, a_c, V, deriv=True)
    fd = fuselage_delta(cg, a_c, V)
    der = {k: _f(v[k]) for k in ("CLa", "Cma", "CYb", "Clb", "Cnb", "CYp", "Clp", "Cnp",
                                   "CYr", "Clr", "Cnr", "CLq", "Cmq")}
    for k in ("CLa", "Cma", "CYb", "Clb", "Cnb"):
        der[k] += fd[k]
    CLa = der["CLa"]
    CL0 = float(np.mean(CL[(alphas >= -2) & (alphas <= 4)] - CLa * ar[(alphas >= -2) & (alphas <= 4)]))
    v0 = vlm(ap, 0.0, V)
    Cm0 = _f(v0["Cm"]) + fuselage_delta(cg, 0.0, V)["Cm"]

    # control derivatives by central differences (+/- 5 deg) with the buildup
    def ctrl(key):
        p = buildup(airplane(cg, **{key: 5.0}), a_c, V)
        m = buildup(airplane(cg, **{key: -5.0}), a_c, V)
        return {c: (_f(p[c]) - _f(m[c])) / math.radians(10.0) for c in ("CL", "CD", "CY", "Cl", "Cm", "Cn")}
    dA, dE, dR = ctrl("da"), ctrl("de"), ctrl("dr")
    # engine sign conventions (Beard & McLain, and the autopilot): +aileron rolls right (Clda > 0),
    # +elevator pitches down (Cmde < 0), +rudder yaws left (Cndr < 0). Flip each surface to match.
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
    info = {"S": S, "b": ap.b_ref, "c": ap.c_ref, "AR": AR, "e": e, "x_np": float(cg[0] - ap.c_ref * der["Cma"] / CLa),
            "CL_max": float(CLh.max()), "alpha_stall_deg": a_stall, "polar_alpha_deg": alphas.tolist(),
            "polar_CL": CL.tolist(), "polar_CD": CD.tolist(), "LD_max": float(np.max(CL / CD)),
            "excrescence_CD": sum(EXCRESCENCE.values()) / S,
            "sources": {"lift curve, drag polar, stall, control derivatives": "AeroSandbox AeroBuildup (NeuralFoil)",
                        "static + rate derivatives, Cm0": "AeroSandbox vortex lattice + buildup fuselage increments"}}
    return coeffs, info


# ----------------------------------------------------------------------------- propulsion and trim
def propulsion(d=D):
    Dm = d.prop_diameter_in * 0.0254
    S = math.pi * Dm ** 2 / 4
    v_pitch = d.prop_pitch_in * 0.0254 * d.max_rpm_loaded / 60.0          # thrust ~ 0 near pitch speed
    C = 2 * d.static_thrust_N / (RHO * S * v_pitch ** 2)
    return {"S_prop": S, "C_prop": C, "k_motor": v_pitch,
            "motor": {"max_speed": d.max_rpm_loaded * 2 * math.pi / 60, "tau_up": 0.06}}


def trim(mass, coeffs, info, prop, V, d=D):
    q = 0.5 * RHO * V ** 2
    CLreq = mass * G / (q * info["S"])
    A = np.array([[coeffs["CLa"], coeffs["CLde"]], [coeffs["Cma"], coeffs["Cmde"]]])
    a, de = np.linalg.solve(A, [CLreq - coeffs["CL0"], -coeffs["Cm0"]])
    lin = coeffs["CL0"] + coeffs["CLa"] * a
    CD = coeffs["CDp"] + lin ** 2 / (math.pi * info["e"] * info["AR"])
    Dn = q * info["S"] * CD
    u = math.sqrt(V ** 2 + 2 * Dn / (RHO * prop["S_prop"] * prop["C_prop"])) / prop["k_motor"]
    return {"V": V, "CL": CLreq, "alpha_deg": math.degrees(a), "elevator_deg": math.degrees(de),
            "elevator_cmd": de / math.radians(d.max_deflection_deg), "drag_N": Dn, "LD": mass * G / Dn,
            "throttle": u / 0.92}   # ~8% voltage sag + ESC losses at cruise current


# ----------------------------------------------------------------------------- main
def export(parts, cg):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stl").mkdir(exist_ok=True)
    colors = {"pod": (0.92, 0.92, 0.90), "wing": (0.95, 0.95, 0.93), "surface": (0.95, 0.45, 0.10),
              "tail": (0.95, 0.95, 0.93), "boom": (0.12, 0.12, 0.13), "equip": (0.25, 0.25, 0.27)}
    asm = cq.Assembly(name=D.name)
    meshes = []
    for name, (solid, kind) in parts.items():
        cq.exporters.export(cq.Workplane().add(solid), str(OUT / "stl" / f"{name}.stl"), tolerance=0.0006, angularTolerance=0.2)
        asm.add(solid, name=name, color=cq.Color(*colors[kind]))
        pr = solid_props(solid)
        m = pr["mesh"].copy()
        # body-frame mesh about the CG (FRD) for renderers
        v = m.vertices - cg
        m.vertices = np.c_[-v[:, 0], v[:, 1], -v[:, 2]]
        m.invert()                                     # mirror flips winding; restore outward normals
        rgb = colors[kind] if not (name.startswith("prop") or name.startswith("spinner")) else (0.1, 0.1, 0.1)
        if name.startswith(("aileron", "elevator", "rudder")):
            rgb = colors["surface"]
        if name == "camera_gimbal":
            rgb = (0.15, 0.15, 0.17)
        m.visual.face_colors = np.tile((np.array(rgb) * 255).astype(np.uint8).tolist() + [255], (len(m.faces), 1))
        meshes.append(m)
    asm.save(str(OUT / f"{D.name}.step"))
    # renderer mesh: body FRD about the CG, with a part id per face and the control-surface hinges,
    # so a viewer can deflect the surfaces. Hinge = two FRD points; + rotation follows the engine's
    # sign convention (computed in the viewer from the surface's side).
    names = list(parts)
    frd = lambda X: np.array([-(X[0] - cg[0]), X[1] - cg[1], -(X[2] - cg[2])])
    st = wing_stations()
    hst, vst = tail_stations()
    hinges = {}
    for side, sg in (("R", 1), ("L", -1)):
        (_, c0, le0, _), (_, c1, le1, _) = st[1], st[2]
        hinges[f"aileron_{side}"] = [frd((le0[0] + D.aileron_hinge * c0, sg * le0[1], le0[2])).tolist(),
                                     frd((le1[0] + D.aileron_hinge * c1, sg * le1[1], le1[2])).tolist()]
        (cr, ler), (ct, let) = hst
        hinges[f"elevator_{side}"] = [frd((ler[0] + D.elevator_hinge * cr, 0, 0)).tolist(),
                                      frd((let[0] + D.elevator_hinge * ct, sg * let[1], 0)).tolist()]
    (cr, ler), (ct, let) = vst
    hinges["rudder"] = [frd((ler[0] + D.rudder_hinge * cr, 0, 0)).tolist(),
                        frd((let[0] + D.rudder_hinge * ct, 0, let[2])).tolist()]
    hidden = {"battery", "esc", "autopilot", "receiver", "telemetry", "airspeed_sensor", "wiring",
              "wing_spar", "servo_aileron_L", "servo_aileron_R", "servo_elevator", "servo_rudder"}
    V, F, C, P, off = [], [], [], [], 0
    for i, (name, (solid, kind)) in enumerate(parts.items()):
        if name in hidden:
            continue
        m = meshes[i]
        if len(m.faces) > 1200:                                  # decimate the big lofts for drawing
            m = m.simplify_quadric_decimation(face_count=max(600, len(m.faces) // 14))
        V.append(m.vertices)
        F.append(m.faces + off)
        C.append(np.tile(meshes[i].visual.face_colors[0, :3], (len(m.faces), 1)))
        P.append(np.full(len(m.faces), i)); off += len(m.vertices)
    np.savez_compressed(OUT / f"{D.name}_render.npz", vertices=np.vstack(V).astype(np.float32),
                        faces=np.vstack(F).astype(np.int32), colors=np.vstack(C).astype(np.uint8),
                        part=np.concatenate(P).astype(np.int16), part_names=np.array(names),
                        hinges=json.dumps(hinges))
    whole = trimesh.util.concatenate(meshes)
    whole.export(OUT / f"{D.name}_body_frd.ply")
    whole.export(OUT / f"{D.name}_body_frd.stl")
    return whole


def main():
    # 1-3: build, weigh, balance: slide the wing along the pod until the static margin is on target
    for it in range(8):
        parts = build_cad()
        mass, cg, I, rows, props = mass_properties(parts)
        x_np, cbar, S = neutral_point(cg)
        sm = (x_np - cg[0]) / cbar
        print(f"balance {it}: wing LE {D.wing_le_x:.4f}  mass {mass:.3f} kg  CG {cg[0]:.4f}  NP {x_np:.4f}  SM {sm*100:.1f}%")
        if abs(sm - D.target_static_margin) < 0.004:
            break
        # moving the wing by dx moves the NP by ~0.85 dx and the CG by ~m_wing/M dx
        D.wing_le_x = round(D.wing_le_x - (sm - D.target_static_margin) * cbar / 0.6, 4)
    # 4-6
    coeffs, info = aero(cg)
    prop = propulsion()
    tr = trim(mass, coeffs, info, prop, D.cruise_speed)
    Vs = math.sqrt(2 * mass * G / (RHO * info["S"] * info["CL_max"]))

    whole = export(parts, cg)
    I = 0.5 * (I + I.T)
    I[np.abs(I) < 1e-6] = 0.0
    I[0, 1] = I[1, 0] = I[1, 2] = I[2, 1] = 0.0        # symmetric airframe: Ixy = Iyz = 0
    gear_h = float(whole.bounds[1][2])                 # FRD: +z is down, lowest point = wheels
    vehicle = {
        "type": "fixed_wing",
        "name": D.name,
        "description": (f"Kestrel 2.2: {D.span:.1f} m pod-and-boom survey UAV designed in CadQuery "
                        "(tools/cad/kestrel_uav.py). Mass, CG and inertia from the CAD solids and materials; "
                        "aerodynamic, stability and control derivatives from AeroSandbox AeroBuildup/NeuralFoil "
                        f"about the CG; 13x8 prop on 4S fitted to the momentum model. Static margin {sm*100:.0f}%."),
        "mass": round(mass, 4),
        "inertia": [[round(float(v), 5) for v in row] for row in I],
        "geometry": {"S": round(info["S"], 5), "b": round(info["b"], 4), "c": round(info["c"], 5), "e": round(info["e"], 4)},
        "aero": {k: round(float(v), 5) for k, v in coeffs.items()},
        "max_deflection_deg": D.max_deflection_deg,
        "propulsion": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in prop.items()},
        "battery": {"cells": D.battery_cells, "capacity_mah": D.battery_mah, "internal_resistance": 0.02, "avionics_power": 6.0},
        "contact": {"radius": round(gear_h, 3), "crash_vertical_speed": 2.0, "crash_tilt_deg": 30,
                    "ground_friction": 0.04, "max_ground_pitch_deg": 12},
        "gains": {"trim_throttle": round(min(0.95, tr["throttle"]), 3), "trim_elevator": round(tr["elevator_cmd"], 4)},
        "sensors": {"camera": {"width": 320, "height": 240, "hfov_deg": 80, "uptilt_deg": -35,
                               "mount_position": [round(float(cg[0] - 0.17), 3), 0, 0.07]}},
        "visual": {"mesh": "kestrel_cad/kestrel_body_frd.ply", "step": "kestrel_cad/kestrel.step"},
        "design": {"cruise_speed": D.cruise_speed, "stall_speed": round(Vs, 2), "static_margin": round(sm, 4),
                   "cg_from_nose_m": round(float(cg[0]), 4), "neutral_point_from_nose_m": round(x_np, 4),
                   "battery_x_m": D.battery_x, "wing_le_x_m": D.wing_le_x, "trim": {k: round(float(v), 4) for k, v in tr.items()},
                   "LD_max": round(info["LD_max"], 2), "CL_max": round(info["CL_max"], 3)},
    }
    VEHICLE.write_text(json.dumps(vehicle, indent=2) + "\n")
    report = {"mass_kg": mass, "cg_cad_m": cg.tolist(), "inertia_frd": I.tolist(), "parts": rows,
              "materials": MATERIALS, "aero_info": info, "trim": tr, "static_margin": sm, "stall_speed": Vs,
              "design": D.__dict__}
    (OUT / "design_report.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    print(f"\nKestrel: mass {mass:.3f} kg, CG {cg[0]*1000:.0f} mm from the spinner, SM {sm*100:.1f}%")
    print(f"  S {info['S']:.4f} m2  b {info['b']:.2f} m  MAC {info['c']:.3f} m  AR {info['AR']:.1f}  e {info['e']:.2f}")
    print(f"  CLmax {info['CL_max']:.2f} at {info['alpha_stall_deg']:.0f} deg, stall {Vs:.1f} m/s, L/Dmax {info['LD_max']:.1f}")
    print(f"  trim @ {D.cruise_speed} m/s: alpha {tr['alpha_deg']:.2f} deg, elevator {tr['elevator_deg']:.2f} deg, "
          f"drag {tr['drag_N']:.2f} N, L/D {tr['LD']:.1f}, throttle {tr['throttle']:.2f}")
    print("  inertia (FRD):", np.round(I, 4).tolist())
    print("  aero:", {k: round(v, 4) for k, v in coeffs.items()})
    print("wrote", VEHICLE.relative_to(ROOT), "and", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
