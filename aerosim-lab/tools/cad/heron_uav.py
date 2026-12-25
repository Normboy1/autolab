"""Heron: a 3.2 m twin-boom pusher for long endurance, from build123d CAD to a flyable vehicle.

    .venv-design/bin/python tools/cad/heron_uav.py          # -> data/vehicles/heron.json + heron_cad/

Built cheaply: the wing is one constant section, hot-wired as four identical 800 mm panels from 2 in
insulation board; the whole tail is chopped from a second constant section; spars and booms are uncut or
halved 1 m stock tubes; the pod is a 3D print in four pieces that fit a 220 mm bed. bom.py prices it.

Layout: the nose is clear for the camera, the pusher prop turns between two carbon booms, and an
H-tail (stabiliser between two fins) sits outside the pod's wake. The battery slides along the pod until
the static margin is on target; the script stops if anything pokes out of the pod, if equipment overlaps,
if the airframe is not statically stable, or if the spar is overloaded at the design load factor.
"""
import json
import math
from dataclasses import asdict, dataclass

import aerosandbox as asb
import build123d as bd
import numpy as np

import bom
import uavkit as uk
from uavkit import MM, Part


@dataclass
class Design:                          # millimetres, degrees
    span: float = 3200
    root_chord: float = 240
    tip_chord: float = 240
    dihedral: float = 2.5
    incidence: float = 0.5
    washout: float = 0.0
    airfoil: str = "sd7062"
    wing_x: float = 400                # root leading edge
    wing_z: float = 85
    aileron: tuple = (0.50, 1.00)      # of the half span
    aileron_hinge: float = 0.75
    boom_y: float = 300
    boom_x0: float = 500
    boom_x1: float = 1500
    boom_od: float = 20
    tail_x: float = 1330
    stab_chord: float = 170
    elevator_hinge: float = 0.65
    fin_height: float = 250
    fin_root: float = 170
    fin_tip: float = 170
    fin_sweep: float = 0               # leading-edge offset at the tip
    rudder_hinge: float = 0.65
    tail_airfoil: str = "naca0009"
    spar_od: float = 20
    spar_id: float = 18
    spar_len: float = 2000
    prop_in: tuple = (16.0, 10.0)
    prop_rpm: float = 8000             # loaded, full throttle, 6S
    static_thrust: float = 34.0        # N, assumed bench figure for 16x10 on 6S
    battery_cells: int = 6
    battery_mah: float = 16000
    cruise: float = 17.0
    static_margin: float = 0.12
    load_factor: float = 4.0
    max_deflection: float = 22.0


D = Design()
POD = [(0, 40, 40, -8), (60, 120, 112, -4), (180, 160, 160, 0), (520, 160, 160, 0), (700, 120, 120, 8), (800, 70, 70, 20)]
WHITE, ORANGE, BLACK, GREY = (0.93, 0.94, 0.95), (0.95, 0.42, 0.10), (0.13, 0.13, 0.15), (0.45, 0.47, 0.50)
# drag area (m^2) of what the buildup does not see
EXTRA_CDA = {"wheels and legs": 0.0022, "camera window": 0.0003, "GPS mast, antennas": 0.0005, "gaps, horns, cooling": 0.0014}


def wing_stations(d=D):
    out = []
    for eta in (0.0, *d.aileron):
        c, y = d.root_chord + (d.tip_chord - d.root_chord) * eta, eta * d.span / 2
        out.append((c, (d.wing_x + 0.25 * (d.root_chord - c), y, d.wing_z + y * math.tan(math.radians(d.dihedral))),
                    d.incidence + d.washout * eta))
    return out


def boom_z(d=D):
    return d.wing_z + d.boom_y * math.tan(math.radians(d.dihedral)) - 6


def fin_stations(d=D):
    z = boom_z(d)
    return [(d.fin_root, (d.tail_x, d.boom_y, z), 0.0), (d.fin_tip, (d.tail_x + d.fin_sweep, d.boom_y, z + d.fin_height), 0.0)]


def build(d=D, battery_x=300.0):
    P, hinges = {}, {}
    af, taf = uk.airfoil_xy(d.airfoil), uk.airfoil_xy(d.tail_airfoil, 30)
    mir = lambda s: s.mirror(bd.Plane.XZ)

    def skin(s, core, areal):                    # foam core + skin
        v, a = uk.shape_stats(s)
        return core * v + areal * a

    pod = uk.body(POD)
    P["pod"] = Part(pod, 1.27 * uk.shape_stats(pod)[1] + 0.09, WHITE, "PETG, 1 mm wall, four pieces, + 90 g ribs, hatch, wing saddle",
                    make=("print", "pod, 4 pieces"))

    st = wing_stations(d)
    wing = uk.surface(af, st)
    (c0, l0, _), (c1, l1, _) = st[1], st[2]
    ha, hb = (l0[0] + d.aileron_hinge * c0, l0[1]), (l1[0] + d.aileron_hinge * c1, l1[1])
    fixed, ail = uk.split_surface(wing, ha, hb)
    for side, f in (("R", lambda s: s), ("L", mir)):
        P[f"wing_{side}"] = Part(f(fixed), skin(fixed, 30, 0.09), WHITE, "XPS 30 kg/m3, laminating film 0.09 kg/m2", make=("foam", "wing panel"))
        P[f"aileron_{side}"] = Part(f(ail), skin(ail, 30, 0.09), ORANGE, "cut from the outer wing panel", make=("foam", "aileron"))
        sg = 1 if side == "R" else -1
        hinges[f"aileron_{side}"] = [(ha[0], sg * ha[1], l0[2]), (hb[0], sg * hb[1], l1[2])]

    zb = boom_z(d)
    L = d.boom_x1 - d.boom_x0
    stab = uk.surface(taf, [(d.stab_chord, (d.tail_x, -d.boom_y + 12, zb), 0.0), (d.stab_chord, (d.tail_x, d.boom_y - 12, zb), 0.0)])
    xh = d.tail_x + d.elevator_hinge * d.stab_chord
    fixed, elev = uk.split_surface(stab, (xh, -d.boom_y), (xh, d.boom_y))
    P["stab"] = Part(fixed, skin(fixed, 30, 0.09), WHITE, "XPS, film", make=("foam", "stabiliser"))
    P["elevator"] = Part(elev, skin(elev, 30, 0.09), ORANGE, "XPS, film", make=("foam", "elevator"))
    hinges["elevator"] = [(xh, -d.boom_y, zb), (xh, d.boom_y, zb)]
    (cr, lr, _), (ct, lt, _) = fin_stations(d)
    fin = uk.surface(taf, fin_stations(d), vertical=True)
    ra, rb = (lr[0] + d.rudder_hinge * cr, lr[2] + 12), (lt[0] + d.rudder_hinge * ct, lt[2] + 5)
    fixed, rud = uk.split_surface(fin, ra, rb, plane="XZ")
    for side, f in (("R", lambda s: s), ("L", mir)):
        sg = 1 if side == "R" else -1
        P[f"boom_{side}"] = Part(uk.tube((d.boom_x0, sg * d.boom_y, zb), (1, 0, 0), d.boom_od / 2, d.boom_od / 2 - 1, L),
                                 0.0955 * L / MM + 0.03, BLACK, "carbon tube 20 x 18 mm + 30 g printed saddle", make=("tube", "tube 20x18", L))
        P[f"fin_{side}"] = Part(f(fixed), skin(fixed, 30, 0.09), WHITE, "XPS, film", make=("foam", "fin"))
        P[f"rudder_{side}"] = Part(f(rud), skin(rud, 30, 0.09), ORANGE, "XPS, film", make=("foam", "rudder"))
        hinges[f"rudder_{side}"] = [(ra[0], sg * d.boom_y, ra[1]), (rb[0], sg * d.boom_y, rb[1])]
    # spar: straight carbon tubes following the dihedral, joined in the middle, at 30 % root chord
    half, dih = d.spar_len / 2, math.radians(d.dihedral)
    A = math.pi / 4 * (d.spar_od ** 2 - d.spar_id ** 2) * 1e-6
    for side, sg in (("R", 1), ("L", -1)):
        P[f"spar_{side}"] = Part(uk.tube((d.wing_x + 72, 0, d.wing_z + 8), (0, sg * math.cos(dih), math.sin(dih)),
                                         d.spar_od / 2, d.spar_id / 2, half), 1600 * A * half / MM, BLACK, "carbon tube", hidden=True, make=("tube", "tube 20x18", half))
        y0 = 900.0                                # outer spar, sleeved 100 mm into the main one
        P[f"spar_tip_{side}"] = Part(uk.tube((d.wing_x + 72, sg * y0 * math.cos(dih), d.wing_z + 8 + y0 * math.sin(dih)), (0, sg * math.cos(dih), math.sin(dih)),
                                             6, 5, 499), 0.028, BLACK, "carbon tube 12 x 10", hidden=True, make=("tube", "tube 12x10", 499))
    P["joiner"] = Part(uk.cyl((d.wing_x + 72, -100, d.wing_z + 8), (0, 1, 0), 9, 200), 0.138, GREY, "18 mm aluminium rod, bent to the dihedral", hidden=True,
                       make=("buy", "aluminium rod 18 mm"))

    # propulsion: motor on the rear bulkhead, prop between the booms
    P["motor"] = Part(uk.cyl((800, 0, 20), (1, 0, 0), 25, 45), 0.290, BLACK, "50 mm outrunner, 6S", make=("buy", "motor 5055 400KV"))
    P["prop"] = Part(uk.blade_prop((856, 0, 20), (1, 0, 0), d.prop_in[0] * 25.4, 32), 0.050, BLACK, "16x10", make=("buy", "prop 16x10"))
    P["spinner"] = Part(uk.body([(850, 44, 44, 20), (875, 34, 34, 20), (895, 6, 6, 20)]), 0.020, ORANGE, "print", make=("print", "spinner"))
    # equipment
    eq = {"battery": ((battery_x, 0, -22), (195, 75, 68), 1.95), "autopilot": ((270, 0, 28), (60, 45, 20), 0.055),
          "esc": ((680, 0, 10), (75, 36, 18), 0.095), "telemetry": ((250, 0, -30), (55, 35, 15), 0.040),
          "receiver": ((190, 0, -28), (40, 25, 12), 0.015), "airspeed": ((270, 40, -28), (30, 18, 12), 0.012),
          "wiring": ((400, 0, 45), (300, 40, 10), 0.150)}
    shop = {"battery": "LiPo 6S 16 Ah", "autopilot": "Matek H743-WING V3", "esc": "ESC 60A", "telemetry": "telemetry radio",
            "receiver": "ELRS receiver", "airspeed": "airspeed sensor"}
    for n, (c, s, m) in eq.items():
        P[n] = Part(uk.box(c, s), m, ORANGE if n == "battery" else GREY, "catalogue mass", inside="pod", hidden=True, make=("buy", shop[n]) if n in shop else None)
    P["camera"] = Part(uk.box((100, 0, -66), (45, 40, 22)), 0.090, BLACK, "fixed camera, looking down and ahead", make=("buy", "fixed camera"))
    P["gps"] = Part(uk.cyl((330, 0, 78), (0, 0, 1), 28, 16), 0.045, GREY, make=("buy", "GPS + compass"))
    for n, y in (("servo_ail_R", 1130), ("servo_ail_L", -1130)):
        P[n] = Part(uk.box((d.wing_x + 150, y, d.wing_z + abs(y) * math.tan(dih) + 8), (23, 12, 20)), 0.024, GREY, hidden=True, make=("buy", "servo 17 g metal gear"))
    for n, x, y in (("servo_rud_R", 60, d.boom_y), ("servo_rud_L", 60, -d.boom_y), ("servo_elev", 100, d.boom_y)):
        P[n] = Part(uk.box((d.tail_x - x, y, zb - 16), (23, 12, 14)), 0.024, GREY, make=("buy", "servo 17 g metal gear"))
    # tricycle gear, main wheels behind the CG
    for n, x, y, r in (("wheel_nose", 200, 0, 35), ("wheel_R", 600, 190, 42), ("wheel_L", 600, -190, 42)):
        zc = -235 + r
        P[n] = Part(uk.cyl((x, y - 10, zc), (0, 1, 0), r, 20), 0.045, BLACK)
        top = bd.Vector(x, y * 0.25, -52)
        ax = bd.Vector(x, y, zc) - top
        P[n.replace("wheel", "leg")] = Part(uk.cyl(tuple(top), tuple(ax), 4, ax.length), 0.055, GREY, "spring steel wire", make=("buy", "steel wire 4 mm"))
    return P, hinges


def airplane(cg, da=0.0, de=0.0, dr=0.0, d=D):
    """The same geometry for AeroSandbox (metres)."""
    m = lambda p: [x / MM for x in p]
    af, taf = asb.Airfoil(d.airfoil), asb.Airfoil(d.tail_airfoil)
    cs = lambda n, defl, hinge, sym: [asb.ControlSurface(n, symmetric=sym, deflection=defl, hinge_point=hinge)]
    wing = asb.Wing("wing", symmetric=True, xsecs=[
        asb.WingXSec(m(le), c / MM, tw, af, control_surfaces=cs("aileron", da, d.aileron_hinge, False) if i == 1 else None)
        for i, (c, le, tw) in enumerate(wing_stations(d))])
    zb = boom_z(d)
    stab = asb.Wing("stab", symmetric=True, xsecs=[
        asb.WingXSec(m((d.tail_x, 0, zb)), d.stab_chord / MM, 0, taf, control_surfaces=cs("elevator", de, d.elevator_hinge, True)),
        asb.WingXSec(m((d.tail_x, d.boom_y, zb)), d.stab_chord / MM, 0, taf)])
    fins = []
    for sg in (1, -1):
        (cr, lr, _), (ct, lt, _) = fin_stations(d)
        fins.append(asb.Wing(f"fin{sg}", symmetric=False, xsecs=[
            asb.WingXSec(m((lr[0], sg * lr[1], lr[2])), cr / MM, 0, taf, control_surfaces=cs("rudder", dr, d.rudder_hinge, True)),
            asb.WingXSec(m((lt[0], sg * lt[1], lt[2])), ct / MM, 0, taf)]))
    bodies = [asb.Fuselage("pod", xsecs=[asb.FuselageXSec(xyz_c=m((x, 0, z)), width=w / MM, height=h / MM) for x, w, h, z in POD])]
    for sg in (1, -1):
        bodies.append(asb.Fuselage(f"boom{sg}", xsecs=[asb.FuselageXSec(xyz_c=m((x, sg * d.boom_y, zb)), radius=d.boom_od / 2 / MM)
                                                         for x in (d.boom_x0, d.boom_x1)]))
    return asb.Airplane("heron", xyz_ref=list(cg), wings=[wing, stab] + fins, fuselages=bodies,
                        s_ref=wing.area(), c_ref=wing.mean_aerodynamic_chord(), b_ref=wing.span())


def spar_check(mass, d=D):
    """Root bending stress at the design load factor, elliptic lift, the tube carrying all of it.
    Allowable 450 MPa for roll-wrapped tube, 240 MPa yield for the 6061 joiner: textbook values."""
    M = d.load_factor * mass * uk.G * d.span / MM / (3 * math.pi)
    I = math.pi / 64 * (d.spar_od ** 4 - d.spar_id ** 4) * 1e-12
    s = M * d.spar_od / 2 / MM / I / 1e6
    return {"root_moment_Nm": round(M, 1), "stress_MPa": round(s), "allowable_MPa": 450, "safety_factor": round(450 / s, 2),
            "joiner_stress_MPa": round(M / (math.pi * 0.018 ** 3 / 32) / 1e6), "joiner_yield_MPa": 240}


def buried(P):
    """The spars must run inside the foam (outside the pod, where the wing is one piece)."""
    out = []
    for sp in ("spar_R", "spar_tip_R"):
        s = P[sp].solid
        common = s & (P["wing_R"].solid + P["aileron_R"].solid)
        frac = common.volume / s.volume
        if frac < 0.98:
            out.append(f"{sp}: {100 * (1 - frac):.0f} % outside the wing")
    return out


def apply_cfd(co, info):
    """Lift, drag and pitching moment from tools/cfd/airframe_cfd.py, when heron_cad/cfd.json exists.
    Lift and moment slopes come from 0 and 4 deg, the drag polar from 0, 4 and 8 deg; the CFD CG must be
    this design's CG. Side forces, damping and control derivatives stay with the estimate."""
    f = uk.VEHICLES / "heron_cad" / "cfd.json"
    if not f.exists():
        return
    c = [json.loads(f.read_text())["cases"][k] for k in ("a0", "a4", "a8")]
    CL, CD, Cm = (np.array([x[k] for x in c]) for k in ("Cl", "Cd", "CmPitch"))
    k, cdp = np.polyfit(CL ** 2, CD, 1)
    a4 = math.radians(4)
    est = {q: co[q] for q in ("CLa", "CL0", "CDp", "Cma", "Cm0")}
    co.update({"CLa": (CL[1] - CL[0]) / a4, "CL0": CL[0], "CDp": cdp, "CD0": cdp, "Cma": (Cm[1] - Cm[0]) / a4, "Cm0": Cm[0]})
    co.update({q: round(float(co[q]), 5) for q in ("CLa", "CL0", "CDp", "CD0", "Cma", "Cm0")})
    info.update(e=float(1 / (math.pi * info["AR"] * k)), LD_max=float(1 / (2 * math.sqrt(cdp * k))), estimate_before_cfd=est,
                cfd_static_margin=float(-co["Cma"] / co["CLa"]))
    print(f"CFD applied: static margin {100 * info['cfd_static_margin']:.1f} %")


EXTRA = [("wheel set", 1), ("laminating film and tape", 1), ("power module + regulator", 1)]


def main():
    bx = 300.0
    for it in range(8):                          # slide the battery to the target static margin
        P, hinges = build(battery_x=bx)
        M, cg, I, rows = uk.mass_properties(P)
        x_np, cbar = uk.neutral_point(airplane, cg, D.cruise)
        sm = (x_np - cg[0]) / cbar
        print(f"balance {it}: battery x {bx:.0f} mm  mass {M:.3f} kg  CG {cg[0] * MM:.0f}  NP {x_np * MM:.0f}  margin {100 * sm:.1f} %", flush=True)
        if abs(sm - D.static_margin) < 0.004:
            break
        bx = round(bx + (sm - D.static_margin) * cbar * M / P["battery"].mass * MM, 1)
    co, info = uk.aero(airplane, cg, D.cruise, sum(EXTRA_CDA.values()))
    apply_cfd(co, info)
    prop = uk.propulsion(*D.prop_in, D.prop_rpm, D.static_thrust)
    tr = uk.trim(M, co, info, prop, D.cruise)
    spar = spar_check(M)
    problems = uk.fit_problems(P) + uk.static_stability(co)
    if spar["joiner_stress_MPa"] * 1.5 > spar["joiner_yield_MPa"]:
        problems.append("wing joiner overloaded")
    problems += buried(P)
    if abs(sm - D.static_margin) >= 0.004:
        problems.append("could not balance")
    if spar["safety_factor"] < 1.5:
        problems.append(f"spar safety factor {spar['safety_factor']}")
    if abs(tr["elevator_deg"]) > 6 or tr["throttle"] > 0.8:
        problems.append(f"poor trim: elevator {tr['elevator_deg']:.1f} deg, throttle {tr['throttle']:.2f}")
    print(f"mass {M:.2f} kg, S {info['S']:.3f} m2, AR {info['AR']:.1f}, L/D max {info['LD_max']:.1f}, spar {spar}")
    print("trim", {k: round(v, 3) for k, v in tr.items()})
    print("aero", co)
    print("PROBLEMS:", problems or "none")
    (uk.VEHICLES / "heron_cad").mkdir(exist_ok=True)
    uk.render("heron", P, uk.VEHICLES / "heron_cad" / "heron.png",
              f"Heron: 3.2 m twin-boom endurance UAV, {M:.1f} kg")
    if problems:
        raise SystemExit(1)
    cost = bom.report("heron", P, EXTRA, uk.VEHICLES / "heron_cad" / "cost.json")
    out, mesh = uk.export("heron", P, cg, {k: (((np.array(v) / MM) - cg) @ uk.T_FRD).tolist() for k, v in hinges.items()})
    I = 0.5 * (I + I.T)
    I[0, 1] = I[1, 0] = I[1, 2] = I[2, 1] = 0.0
    Vs = math.sqrt(2 * M * uk.G / (uk.RHO * info["S"] * info["CL_max"]))
    v = {"type": "fixed_wing", "name": "heron",
         "description": "Heron: 3.2 m twin-boom pusher endurance UAV designed in build123d (tools/cad/heron_uav.py). Mass, CG and inertia "
                        "from the CAD solids; aerodynamics from AeroSandbox; motor and prop figures assumed, not measured.",
         "mass": round(M, 4), "inertia": np.round(I, 5).tolist(),
         "geometry": {k: round(info[k], 5) for k in ("S", "b", "c", "e")}, "aero": co, "max_deflection_deg": D.max_deflection,
         "propulsion": prop,
         "battery": {"cells": D.battery_cells, "capacity_mah": D.battery_mah, "internal_resistance": 0.015, "avionics_power": 15.0},
         "contact": {"radius": round(float(mesh.bounds[1][2]), 3), "crash_vertical_speed": 2.0, "crash_tilt_deg": 30,
                     "ground_friction": 0.04, "max_ground_pitch_deg": 12},
         "gains": {"trim_throttle": round(tr["throttle"], 3), "trim_elevator": round(tr["elevator_deg"] / D.max_deflection, 4)},
         "sensors": {"camera": {"width": 640, "height": 480, "hfov_deg": 60, "uptilt_deg": -45,
                                "mount_position": [round(float(cg[0] - 0.12), 3), 0, round(float(cg[2] + 0.062), 3)]}},
         "visual": {"mesh": "heron_cad/heron_body_frd.ply", "step": "heron_cad/heron.step"},
         "design": {"cruise_speed": D.cruise, "stall_speed": round(Vs, 2), "static_margin": round(sm, 4), "battery_x_m": bx / MM,
                    "cg_from_nose_m": round(float(cg[0]), 4), "neutral_point_from_nose_m": round(x_np, 4), "spar": spar, "cost_usd": cost["total_usd"],
                    "LD_max": round(info["LD_max"], 2), "CL_max": round(info["CL_max"], 3), "trim": {k: round(x, 4) for k, x in tr.items()}}}
    (uk.VEHICLES / "heron.json").write_text(json.dumps(v, indent=2) + "\n")
    (out / "design_report.json").write_text(json.dumps({"design": asdict(D), "mass_kg": M, "cg_cad_m": cg.tolist(), "parts": rows,
                                                        "aero_info": info, "extra_drag_area_m2": EXTRA_CDA}, indent=1, default=float) + "\n")
    print("wrote", uk.VEHICLES / "heron.json")


if __name__ == "__main__":
    main()
