"""Wren and Atlas: a 7-inch quad and a heavy-lift hex from one parametric multirotor, in build123d.

    .venv-design/bin/python tools/cad/multirotors.py wren     # -> data/vehicles/wren.json  + wren_cad/
    .venv-design/bin/python tools/cad/multirotors.py atlas    # -> data/vehicles/atlas.json + atlas_cad/

Built cheaply: Wren's arms are sawn from one 1 m pultruded square tube and its body is two identical 3D
prints; Atlas uses identical arms from 1 m stock tube, legs and skids from the same stock, and laser-cut
birch plates. bom.py prices both.

Mass, CG, inertia and rotor positions come from the solids; aerosim.vehicles.builder turns them, with
the motor and prop figures, into the vehicle file. The battery slides until the CG is under the rotor
centre. The script stops if prop discs come too close to each other or to the frame, or if parts collide.
"""
import importlib.util
import json
import math
import sys
from dataclasses import asdict, dataclass

import build123d as bd
import numpy as np

import bom
import uavkit as uk
from uavkit import MM, Part


@dataclass
class Design:                          # millimetres, kilograms
    name: str
    title: str
    frame: str
    arm: float                         # centre to motor
    plate: float                       # body plate, corner to corner
    plate_t: float
    gap: float                         # between the plates
    arm_od: float                      # tube diameter, or bar width when arm_bar is set
    arm_bar: float                     # square tube side (0: round tube)
    motor: tuple                       # diameter, height, kg
    prop_in: tuple                     # diameter, pitch
    prop_kg: float
    max_thrust_g: float                # per motor, assumed maker's figure
    kv: float
    cells: int
    mah: float
    battery: tuple                     # l, w, h, kg
    battery_top: bool
    esc_kg: float                      # per motor
    electronics: tuple                 # l, w, h, kg
    camera: tuple                      # radius, kg
    legs: float                        # ground clearance under the lower plate
    payload: tuple = None              # l, w, h, kg
    max_speed: float = 15.0
    plate_kind: str = "print"          # or "ply"
    stack: bool = False                # autopilot + 4-in-1 ESC between the plates
    shop: dict = None                  # CAD part -> bom.py item
    extra: tuple = ()


WREN = Design("wren", "Wren: 7 in long-range quad", "quad_x", arm=160, plate=130, plate_t=3, gap=26, arm_od=10, arm_bar=10,
              motor=(34, 20, 0.047), prop_in=(7.0, 4.0), prop_kg=0.007, max_thrust_g=1500, kv=1300, cells=6, mah=3300,
              battery=(120, 44, 40, 0.500), battery_top=True, esc_kg=0.010, electronics=(42, 42, 18, 0.060), camera=(12, 0.030),
              legs=20, max_speed=20, stack=True,
              shop={"motor": "motor 2806.5 1300KV", "prop": "prop 7x4", "battery": "LiPo 6S 3.3 Ah", "camera": "fixed camera",
                    "electronics": "SpeedyBee F405 V4 stack (autopilot + 4 ESCs)"}, extra=(("GPS + compass", 1), ("ELRS receiver", 1)))
ATLAS = Design("atlas", "Atlas: heavy-lift hexacopter", "hex_x", arm=520, plate=300, plate_t=4, gap=40, arm_od=25, arm_bar=0,
               motor=(60, 34, 0.230), prop_in=(18.0, 6.1), prop_kg=0.030, max_thrust_g=4000, kv=330, cells=6, mah=16000,
               battery=(185, 76, 68, 1.95), battery_top=True, esc_kg=0.060, electronics=(110, 80, 30, 0.260), camera=(20, 0.090),
               legs=185, payload=(220, 160, 120, 2.5), max_speed=14, plate_kind="ply",
               shop={"motor": "motor MAD 5010 330KV", "prop": "prop 18x6.1", "battery": "LiPo 6S 16 Ah", "camera": "fixed camera",
                     "electronics": "Matek H743-WING V3", "esc": "ESC 40A"},
               extra=(("GPS + compass", 1), ("ELRS receiver", 1), ("telemetry radio", 1), ("power module + regulator", 1)))
DESIGNS = {d.name: d for d in (WREN, ATLAS)}
CARBON, GREY, ORANGE = (0.14, 0.14, 0.16), (0.50, 0.52, 0.55), (0.95, 0.42, 0.10)
RHO_CF = 1600.0


def load_builder():
    """aerosim.vehicles.builder without importing aerosim (its engine lives in the other environment)."""
    s = importlib.util.spec_from_file_location("builder", uk.ROOT / "python" / "aerosim" / "vehicles" / "builder.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def layout(d):
    """Motor centres in the CAD frame (x aft, y right, mm) and spins, in the engine's rotor order."""
    return [((-r["position"][0] * MM, r["position"][1] * MM), r["spin"]) for r in load_builder().frame_rotors(d.frame, d.arm / MM)]


def build(d, battery_x=0.0):
    P = {}
    cf = lambda s: RHO_CF * uk.shape_stats(s)[0]
    buy = lambda k: ("buy", d.shop[k])
    rho_plate = {"print": 1270.0, "ply": 680.0}[d.plate_kind]
    rot = layout(d)
    n = len(rot)
    zt = d.gap / 2                                                   # arms lie between the plates
    plate = bd.extrude(bd.RegularPolygon(d.plate / 2, max(n, 8)), amount=d.plate_t)
    for nm, z in (("plate_top", zt), ("plate_bottom", -zt - d.plate_t)):
        s = bd.Pos(0, 0, z) * plate
        P[nm] = Part(s, rho_plate * uk.shape_stats(s)[0], CARBON if d.plate_kind == "print" else (0.80, 0.65, 0.45),
                     {"print": "PETG print", "ply": "4 mm birch ply"}[d.plate_kind], make=(d.plate_kind, "body plate"))
    a_z = -zt + (d.arm_bar or d.arm_od) / 2
    a0 = 0.30 * d.plate                                             # arms start inside the plates
    top = a_z + (d.arm_bar or d.arm_od) / 2                         # motor seat
    for i, ((x, y), spin) in enumerate(rot):
        u = np.array([x, y]) / math.hypot(x, y)
        L = d.arm - a0 + (d.motor[0] / 2 if d.arm_bar else 14)
        if d.arm_bar:
            c = u * (a0 + L / 2)
            s = bd.Pos(c[0], c[1], a_z) * (bd.Rot(0, 0, math.degrees(math.atan2(u[1], u[0]))) * (bd.Box(L, d.arm_od, d.arm_bar) - bd.Box(L, d.arm_od - 2, d.arm_bar - 2)))
        else:
            s = uk.tube((u[0] * a0, u[1] * a0, a_z), (u[0], u[1], 0), d.arm_od / 2, d.arm_od / 2 - 1.5, L)
        P[f"arm_{i}"] = Part(s, cf(s), CARBON, "carbon tube", make=("tube", "square tube 10x8" if d.arm_bar else "tube 25x23", round(L, 1)))
        m_c = 0.010 if d.arm_bar else 0.045        # motor mount at the tip, clamp at the body
        P[f"mount_{i}"] = Part(uk.cyl((x, y, top - 0.6 * d.arm_od), (0, 0, 1), d.motor[0] / 2 + 1, 0.6 * d.arm_od), m_c, CARBON,
                               "PETG motor mount and body clamp", make=("print", "motor mount + clamp"))
        P[f"motor_{i}"] = Part(uk.cyl((x, y, top), (0, 0, 1), d.motor[0] / 2, d.motor[1]), d.motor[2], GREY, "motor", make=buy("motor"))
        if not d.stack:
            P[f"esc_{i}"] = Part(uk.box((*(u * (0.62 * d.arm)), top + 4), (min(0.12 * d.arm, 50), d.arm_od * 0.8, 7)), d.esc_kg, GREY, "ESC on the arm", make=buy("esc"))
        z = top + d.motor[1] + 4
        s = bd.Pos(x, y, z) * (bd.Rot(0, 0, 35 * i) * (bd.extrude(bd.Ellipse(d.prop_in[0] * 12.7, 0.045 * d.prop_in[0] * 25.4), amount=2.5)))
        P[f"prop_{i}"] = Part(s, d.prop_kg, ORANGE if u[0] < -0.1 else CARBON, f"{d.prop_in[0]:g}x{d.prop_in[1]:g}, spin {spin:+d}", make=buy("prop"))
    l, w, h, m = d.battery
    zb = zt + d.plate_t + h / 2 + 2
    P["battery"] = Part(uk.box((battery_x, 0, zb), (l, w, h)), m, ORANGE, "LiPo pack", make=buy("battery"))
    l, w, h, m = d.electronics
    ze = 0.0 if d.stack else -zt - d.plate_t - h / 2 - 2
    P["electronics"] = Part(uk.box((0 if d.stack else 0.10 * d.plate, 0, ze), (l, w, h)), m, GREY, "autopilot, radio, GPS, regulator", make=buy("electronics"))
    r, m = d.camera
    c = (-0.5 * d.plate, -zt - d.plate_t - r - 4) if d.payload else (-0.5 * d.plate - r - 1, 0)   # slung / on the nose
    P["camera"] = Part(bd.Pos(c[0], 0, c[1]) * bd.Sphere(r), m, CARBON, "fixed camera", make=buy("camera"))
    zf = -zt - d.plate_t
    if d.payload:
        l, w, h, m = d.payload
        P["payload"] = Part(uk.box((0, 0, ze - d.electronics[2] / 2 - h / 2 - 6), (l, w, h)), m, (0.80, 0.72, 0.52), "payload box")
        for sg in (1, -1):
            top_, foot = bd.Vector(0, sg * 100, zf - 6), bd.Vector(0, sg * 190, zf - d.legs)
            ax = foot - top_
            leg = uk.tube(tuple(top_), tuple(ax), 12.5, 11.5, ax.length)
            skid = uk.tube((-145, foot.Y, foot.Z), (1, 0, 0), 12.5, 11.5, 290)
            tag = "R" if sg > 0 else "L"
            P[f"leg_{tag}"] = Part(leg, cf(leg) + 0.03, CARBON, "carbon tube + 30 g printed bracket", make=("tube", "tube 25x23", round(ax.length, 1)))
            P[f"skid_{tag}"] = Part(skid, cf(skid) + 0.015, CARBON, "carbon tube + foam", make=("tube", "tube 25x23", 290.0))
    else:
        for i, ((x, y), _) in enumerate(rot):
            P[f"foot_{i}"] = Part(uk.cyl((x * 0.92, y * 0.92, a_z - d.arm_bar / 2), (0, 0, -1), 5, d.legs), 0.004, CARBON, "printed foot", make=("print", "foot"))
    k = 0.40 * d.plate
    for i, (sx, sy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        P[f"standoff_{i}"] = Part(uk.cyl((sx * k, sy * k, -zt), (0, 0, 1), 2.5, d.gap), 0.003, GREY, "aluminium standoff")
    P["wiring"] = Part(uk.box((0, 0, 0), (0.4 * d.plate, 0.12 * d.plate, 6)), 0.03 * (d.battery[3] + n * d.motor[2]), GREY, "wires, fasteners: 3 % allowance", hidden=True)
    return P


def clearances(d, P):
    """Prop-to-prop gap and prop-to-anything gap (mm), measured on the swept discs."""
    rot = layout(d)
    R = d.prop_in[0] * 12.7
    pts = [np.array(p) for p, _ in rot]
    pp = min(np.linalg.norm(a - b) for i, a in enumerate(pts) for b in pts[i + 1:]) - 2 * R
    z = P["prop_0"].props()["com"][2] * MM
    disc = [uk.cyl((*p, z - 1.5), (0, 0, 1), R, 3) for p in pts]
    skip = ("prop_", "motor_", "mount_")
    pf = min(min(x.distance_to(p.solid) for n, p in P.items() if not n.startswith(skip)) for x in disc)
    return round(float(pp), 1), round(float(pf), 1)


def main():
    d = DESIGNS[sys.argv[1]]
    bx = 0.0
    for _ in range(4):                          # centre the CG under the rotors
        P = build(d, bx)
        M, cg, I, rows = uk.mass_properties(P)
        if abs(cg[0]) < 2e-4:
            break
        bx -= cg[0] * M / P["battery"].mass * MM
    gap_pp, gap_pf = clearances(d, P)
    problems = []
    if gap_pp < 0.08 * d.prop_in[0] * 25.4:
        problems.append(f"props only {gap_pp} mm apart")
    if gap_pf < 5:
        problems.append(f"prop disc {gap_pf} mm from the frame")
    feet = min(p.props()["mesh"].bounds[0][2] for n, p in P.items() if n.startswith(("foot", "skid")))
    low = min(p.props()["mesh"].bounds[0][2] for n, p in P.items() if not n.startswith(("foot", "skid", "leg")))
    if (low - feet) * MM < 8:
        problems.append(f"only {(low - feet) * MM:.0f} mm ground clearance")
    if abs(bx) > 0.35 * d.plate:
        problems.append(f"battery {bx:.0f} mm off centre")
    solid = [k for k in P if k in ("battery", "electronics", "camera", "payload", "plate_top", "plate_bottom") or k.startswith(("skid", "leg", "arm"))]
    for i, a in enumerate(solid):
        for b in solid[i + 1:]:
            if a[:3] == b[:3] == "arm" or {a[:3], b[:3]} == {"leg", "ski"}:
                continue
            c = P[a].solid & P[b].solid
            if c is not None and c.volume > 50:
                problems.append(f"{a} overlaps {b} by {c.volume / 1000:.2f} cm3")
    print(f"{d.name}: {M:.3f} kg, CG {np.round(cg * MM, 1)} mm, battery x {bx:.1f} mm, prop gap {gap_pp} mm, disc-to-frame {gap_pf} mm")
    print("PROBLEMS:", problems or "none")
    out = uk.VEHICLES / f"{d.name}_cad"
    out.mkdir(exist_ok=True)
    uk.render(d.name, P, out / f"{d.name}.png", f"{d.title}, {M:.2f} kg")
    if problems:
        raise SystemExit(1)
    uk.export(d.name, P, cg)
    z_disc = P["prop_0"].props()["com"][2]
    rotors = [{"position": [round(float(-(x / MM - cg[0])), 4), round(float(y / MM - cg[1]), 4), round(float(-(z_disc - cg[2])), 4)],
               "spin": s} for (x, y), s in layout(d)]
    spec = {"name": d.name, "frame": d.frame, "rotors": rotors, "mass_kg": M, "inertia": np.round(0.5 * (I + I.T), 7).tolist(),
            "description": f"{d.title}, designed in build123d (tools/cad/multirotors.py). Mass, CG, inertia and rotor positions "
                           "from the CAD solids; motor thrust and drag assumed, not measured.",
            "motor": {"max_thrust_g": d.max_thrust_g, "mass_g": d.motor[2] * 1000},
            "prop": {"diameter_in": d.prop_in[0], "pitch_in": d.prop_in[1]},
            "battery": {"cells": d.cells, "capacity_mah": d.mah, "mass_g": d.battery[3] * 1000}, "max_speed": d.max_speed,
            "visual": {"mesh": f"{d.name}_cad/{d.name}_body_frd.ply", "step": f"{d.name}_cad/{d.name}.step"}}
    cfd = uk.VEHICLES / f"{d.name}_cad" / "cfd.json"
    if cfd.exists():                            # airframe drag from tools/cfd/airframe_cfd.py, 30 deg nose-down
        spec["drag_quadratic"] = round(0.5 * uk.RHO * json.loads(cfd.read_text())["cases"]["tilt30"]["Cd"], 5)
    b = load_builder()
    v = b.build(spec)
    rpm = v["motor"]["max_speed"] * 60 / (2 * math.pi)
    cost = bom.report(d.name, P, d.extra, out / "cost.json")
    v["design"] = {"cost_usd": cost["total_usd"], "payload_kg": d.payload[3] if d.payload else 0.0, "prop_gap_mm": gap_pp, "disc_to_frame_mm": gap_pf,
                   "full_thrust_rpm": round(rpm), "no_load_rpm": round(d.kv * 3.7 * d.cells)}
    if rpm > 0.88 * d.kv * 3.7 * d.cells:
        raise SystemExit(f"PROBLEM: the assumed thrust needs {rpm:.0f} rpm; a {d.kv:g} KV motor cannot reach it on {d.cells}S")
    b.save(v, uk.VEHICLES / f"{d.name}.json")
    (out / "design_report.json").write_text(json.dumps({"design": asdict(d), "mass_kg": M, "cg_cad_m": cg.tolist(), "parts": rows}, indent=1, default=float) + "\n")
    print("wrote", uk.VEHICLES / f"{d.name}.json", v["design"])


if __name__ == "__main__":
    main()
