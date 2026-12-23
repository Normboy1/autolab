"""Spec sheet (+ thrust-stand data, + URDF) -> vehicle dict in the data/vehicles/*.json format.

A spec sheet holds what you know from the parts list. Everything else is estimated, and the
estimates are listed in the result's "estimated" field so you know what to measure:

    name: my_hex
    frame: hex_x                 # quad_x quad_plus hex_x hex_plus octo_x octo_plus y6 x8 (or rotors: [...])
    wheelbase_mm: 550            # motor-to-motor diagonal (or arm_length_mm: centre to motor)
    mass_g: 2400                 # all-up weight, battery included
    motor: {kv: 920, mass_g: 60}               # or max_thrust_g (per motor, from the maker's table)
    prop: {diameter_in: 10, pitch_in: 4.5}
    battery: {cells: 4, capacity_mah: 5200}
    thrust_test: motor_test.csv  # optional: thrust-stand data, see thrust_test.py
    urdf: my_hex.urdf            # optional: mass, inertia, rotor positions from the robot model
    camera: {width: 640, height: 480, hfov_deg: 100, uptilt_deg: 15}
    overrides: {...}             # any vehicle-file field, applied last (measured values win)

Precedence for each quantity: overrides > URDF > thrust test > spec sheet > estimate.
"""
import copy
import json
import math
import os

import numpy as np

RHO = 1.225
G = 9.81

# rotor layouts: (angle of the first rotor from the nose, deg; count; coaxial)
# spin +1 = counter-clockwise seen from above (the vehicle's yaw reaction torque is then +z, FRD)
FRAMES = {
    "quad_x": (45.0, 4, False), "quad_plus": (0.0, 4, False),
    "hex_x": (30.0, 6, False), "hex_plus": (0.0, 6, False),
    "octo_x": (22.5, 8, False), "octo_plus": (0.0, 8, False),
    "y6": (60.0, 3, True), "x8": (45.0, 4, True),
}


def frame_rotors(frame, arm_length, rotor_z=0.0, coax_gap=0.06):
    """Rotor positions (FRD, m, from the centre of mass) and spins for a named frame.
    Order: clockwise from the front-right seen from above, quad_x as PX4 / the engine
    (FR, RL, FL, RR); coaxial frames list the top rotor then the bottom one of each arm."""
    if frame == "quad_x":                      # the engine's own order (PX4 quad-X)
        d = arm_length / math.sqrt(2)
        X, Y, S = (1, -1, 1, -1), (1, -1, -1, 1), (1, 1, -1, -1)
        return [{"position": [X[i] * d, Y[i] * d, rotor_z], "spin": S[i]} for i in range(4)]
    if frame not in FRAMES:
        raise ValueError(f"unknown frame '{frame}': one of {', '.join(FRAMES)} or give 'rotors'")
    a0, n, coax = FRAMES[frame]
    out = []
    for i in range(n):
        a = math.radians(a0 + i * 360.0 / n)
        x, y = arm_length * math.cos(a), arm_length * math.sin(a)
        if coax:
            out.append({"position": [x, y, rotor_z - coax_gap / 2], "spin": 1 if i % 2 == 0 else -1})
            out.append({"position": [x, y, rotor_z + coax_gap / 2], "spin": -1 if i % 2 == 0 else 1})
        else:
            out.append({"position": [x, y, rotor_z], "spin": 1 if i % 2 == 0 else -1})
    return out


def load_spec(path_or_dict):
    if isinstance(path_or_dict, dict):
        return copy.deepcopy(path_or_dict), os.getcwd()
    with open(path_or_dict) as f:
        if str(path_or_dict).endswith((".yaml", ".yml")):
            import yaml
            spec = yaml.safe_load(f) or {}
        else:
            spec = json.load(f)
    return spec, os.path.dirname(os.path.abspath(path_or_dict))


def _num(d, *keys, scale=1.0):
    """First of keys present in d, times scale (unit conversion): _num(s, 'mass_kg', 'mass_g', ...)."""
    for k in keys:
        if d.get(k) is not None:
            return float(d[k]) * (scale if not isinstance(scale, dict) else scale.get(k, 1.0))
    return None


def prop_coeffs(diameter_m, pitch_m):
    """Static thrust and power coefficients of a typical 2-blade prop from its pitch / diameter
    (fit to UIUC static data: APC 13x6.5 gives CT 0.10, CP 0.031)."""
    pd = pitch_m / diameter_m if pitch_m else 0.45
    ct = float(np.clip(0.05 + 0.10 * pd, 0.06, 0.16))
    cp = float(np.clip(0.010 + 0.042 * pd, 0.015, 0.08))
    return ct, cp


def build(spec, base_dir=None):
    """Spec sheet (dict or path) -> vehicle dict. See the module docstring."""
    spec, sdir = load_spec(spec)
    base_dir = base_dir or sdir
    est, src = [], {}
    name = spec.get("name", "my_drone")
    if spec.get("type", "multirotor") != "multirotor":
        raise ValueError("the builder makes multirotors; write a fixed-wing vehicle file directly "
                         "(see data/vehicles/aerosonde.json)")

    # ---------------------------------------------------------------- geometry
    urdf = None
    if spec.get("urdf"):
        from .urdf import load_urdf
        urdf = load_urdf(os.path.join(base_dir, spec["urdf"]), **spec.get("urdf_options", {}))
    arm = _num(spec, "arm_length_m", "arm_length_mm", scale={"arm_length_mm": 1e-3})
    wb = _num(spec, "wheelbase_m", "wheelbase_mm", scale={"wheelbase_mm": 1e-3})
    if arm is None and wb is not None:
        arm = wb / 2
    rotor_z = _num(spec, "rotor_z_m", "rotor_z_mm", scale={"rotor_z_mm": 1e-3}) or 0.0
    if urdf and urdf["rotors"]:
        rotors = urdf["rotors"]
        src["rotors"] = "urdf"
    elif spec.get("rotors"):
        rotors = [{"position": [float(x) for x in r["position"]], "spin": int(r.get("spin", 1))} for r in spec["rotors"]]
        src["rotors"] = "spec"
    else:
        if arm is None:
            raise ValueError("give the frame size: wheelbase_mm, arm_length_mm, explicit rotors or a urdf")
        rotors = frame_rotors(spec.get("frame", "quad_x"), arm, rotor_z)
        src["rotors"] = f"frame {spec.get('frame', 'quad_x')}"
    n = len(rotors)
    arm_eff = float(np.mean([math.hypot(r["position"][0], r["position"][1]) for r in rotors]))

    # ---------------------------------------------------------------- mass and inertia
    mass = _num(spec, "mass_kg", "mass_g", scale={"mass_g": 1e-3})
    if urdf and urdf.get("mass"):
        mass = urdf["mass"] if mass is None or spec.get("urdf_mass", True) else mass
        src["mass"] = "urdf" if spec.get("urdf_mass", True) else "spec"
    if mass is None:
        raise ValueError("give the all-up mass: mass_g or mass_kg (or a urdf with inertials)")

    # ---------------------------------------------------------------- prop and motor
    prop, motor, batt = spec.get("prop", {}), spec.get("motor", {}), spec.get("battery", {})
    D = _num(prop, "diameter_m", "diameter_in", "diameter_mm", scale={"diameter_in": 0.0254, "diameter_mm": 1e-3})
    if D is None:
        D = float(np.clip(0.9 * arm_eff * math.sin(math.pi / max(n if not _coax(spec) else n // 2, 3)) * 2, 0.076, 0.8))
        est.append(f"prop diameter {D / 0.0254:.1f} in (from the frame size)")
    P = _num(prop, "pitch_m", "pitch_in", "pitch_mm", scale={"pitch_in": 0.0254, "pitch_mm": 1e-3})
    ct, cp = prop_coeffs(D, P)
    if prop.get("ct"):
        ct = float(prop["ct"])
    if prop.get("cp"):
        cp = float(prop["cp"])
    cells = int(batt.get("cells", 4 if mass > 1.0 else 3))
    v_nom = 3.7 * cells

    prop_block = {"model": "ideal", "diameter": round(D, 4)}
    tt = None
    if spec.get("thrust_test"):
        from .thrust_test import fit_thrust_test
        tt = fit_thrust_test(os.path.join(base_dir, spec["thrust_test"]) if isinstance(spec["thrust_test"], str)
                             else spec["thrust_test"], diameter_m=D, name=f"{name}_prop",
                             out_dir=spec.get("thrust_test_out") or os.path.join(base_dir, f"{name}_props"))
        max_thrust, max_speed, torque_ratio = tt["max_thrust"], tt["max_speed"], tt["torque_ratio"]
        if tt.get("table"):
            prop_block.update(model="table", table=tt["table"])
        src["thrust"] = "thrust test"
    elif urdf and urdf.get("propulsion", {}).get("max_thrust") and not motor.get("kv") and not _num(
            motor, "max_thrust_n", "max_thrust_g", "max_thrust_kg"):
        up = urdf["propulsion"]
        max_thrust, max_speed = up["max_thrust"], up["max_speed"]
        torque_ratio = up.get("torque_ratio", cp / (2 * math.pi * ct) * D)
        motor = {**motor, **({"tau_up_s": up["tau_up"], "tau_down_s": up["tau_down"]} if "tau_up" in up else {})}
        src["thrust"] = "urdf motor plugins"
    else:
        max_thrust = _num(motor, "max_thrust_n", "max_thrust_g", "max_thrust_kg",
                          scale={"max_thrust_g": G / 1000, "max_thrust_kg": G})
        kv = motor.get("kv")
        if max_thrust is not None:
            n_rev = math.sqrt(max_thrust / (ct * RHO * D ** 4))
            src["thrust"] = "spec (max thrust)"
        elif kv:
            # loaded full-throttle speed: ~80 % of no-load KV x volts, limited by the motor's power
            n_rev = 0.80 * float(kv) * v_nom / 60.0
            p_max = _num(motor, "max_power_w")
            if p_max:
                n_rev = min(n_rev, (0.8 * p_max / (cp * RHO * D ** 5)) ** (1 / 3))
            max_thrust = ct * RHO * n_rev ** 2 * D ** 4
            src["thrust"] = "estimated from KV, cells, prop"
            est.append(f"max thrust {max_thrust / G * 1000:.0f} g per motor (KV {kv}, {cells}S, {D / 0.0254:.1f} in prop)")
        else:
            tw = float(spec.get("thrust_to_weight", 2.5))
            max_thrust = tw * mass * G / n
            n_rev = math.sqrt(max_thrust / (ct * RHO * D ** 4))
            est.append(f"max thrust {max_thrust / G * 1000:.0f} g per motor (thrust-to-weight {tw}; give motor.kv or max_thrust_g)")
        max_speed = 2 * math.pi * n_rev
        torque_ratio = cp / (2 * math.pi * ct) * D
    prop_block.update(max_thrust=round(max_thrust, 4), torque_ratio=round(torque_ratio, 5))

    # motor time constant: grows with the prop's inertia (5 in racing ~20 ms, 13 in ~45 ms measured
    # on stands; PX4's SITL models use faster values)
    tau_up = motor.get("tau_up_s") or float(np.clip(0.008 + 0.0028 * D / 0.0254, 0.01, 0.12))
    tau_dn = motor.get("tau_down_s") or 1.4 * tau_up
    if not motor.get("tau_up_s"):
        est.append(f"motor time constant {tau_up * 1000:.0f} ms up / {tau_dn * 1000:.0f} ms down")

    # inertia: URDF, given, or point masses (motors + props on the arms, battery and body at the centre)
    if urdf and urdf.get("inertia") is not None and spec.get("urdf_inertia", True):
        J = np.asarray(urdf["inertia"], float)
        src["inertia"] = "urdf"
    elif spec.get("inertia") is not None:
        J = np.asarray(spec["inertia"], float)
        J = np.diag(J) if J.ndim == 1 else J
        src["inertia"] = "spec"
    else:
        m_motor = _num(motor, "mass_kg", "mass_g", scale={"mass_g": 1e-3})
        if m_motor is None:
            m_motor = float(np.clip(0.009 * max_thrust, 0.012, 0.4))      # ~ 90 g per kg of max thrust
        m_batt = _num(batt, "mass_kg", "mass_g", scale={"mass_g": 1e-3}) or \
            float(np.clip(cells * float(batt.get("capacity_mah", 1500 * mass)) * 3.7 / 1000 / 160, 0.05, 0.6 * mass))
        m_rot = n * (m_motor + 0.01 + 0.06 * D)          # motor + prop + arm share
        m_rot = min(m_rot, 0.6 * mass)
        m_body = max(mass - m_rot - m_batt, 0.1 * mass)
        a = max(arm_eff, 0.03)
        J = np.zeros((3, 3))
        for r in rotors:
            p = np.asarray(r["position"], float)
            J += (m_rot / n) * (np.dot(p, p) * np.eye(3) - np.outer(p, p))
        bx, by, bz = 0.9 * a, 0.55 * a, 0.35 * a       # body box (hull, avionics, battery)
        mb = m_body + m_batt
        J += np.diag([mb * (by ** 2 + bz ** 2), mb * (bx ** 2 + bz ** 2), mb * (bx ** 2 + by ** 2)]) / 12.0
        src["inertia"] = "estimated (point masses)"
        est.append(f"inertia [{J[0, 0]:.4g}, {J[1, 1]:.4g}, {J[2, 2]:.4g}] kg m^2 (motors on the arms, battery and body at the centre)")

    # drag: scale with the frame's size (the lab's two calibrated quads in between)
    span = 2 * arm_eff + D
    drag_lin = spec.get("drag_linear") or [round(0.32 * span, 4)] * 2 + [round(0.45 * span, 4)]
    drag_quad = spec.get("drag_quadratic") or round(0.5 * RHO * 1.0 * 0.12 * span ** 2, 4)
    if not spec.get("drag_linear"):
        est.append(f"drag {drag_lin[0]:.3f} N/(m/s) linear, {drag_quad:.4f} N/(m/s)^2 quadratic (from the span)")

    cap = float(batt.get("capacity_mah", round(1000 * max(0.5, 2.2 * mass) / 100) * 100))
    if "capacity_mah" not in batt:
        est.append(f"battery {cells}S {cap:.0f} mAh")
    batt_block = {"cells": cells, "capacity_mah": cap,
                  "internal_resistance": float(batt.get("internal_resistance_ohm", round(cells * 0.012 * 5000 / cap, 4)))}
    for k in ("avionics_power", "electrical_efficiency", "initial_soc", "cutoff_cell_voltage"):
        if k in batt:
            batt_block[k] = batt[k]

    v = {"type": "multirotor", "name": name,
         "description": spec.get("description", f"custom {n}-rotor drone built by aerosim.vehicles from a spec sheet"),
         "mass": round(mass, 4), "inertia": np.round(J, 6).tolist() if np.abs(J - np.diag(np.diag(J))).max() > 1e-7 * np.abs(J).max() else
         [round(float(x), 6) for x in np.diag(J)],
         "arm_length": round(arm_eff, 4), "rotors": rotors,
         "motor": {"max_speed": round(max_speed, 2), "tau_up": round(tau_up, 4), "tau_down": round(tau_dn, 4)},
         "prop": prop_block, "drag_linear": drag_lin, "drag_quadratic": drag_quad,
         "angular_damping": spec.get("angular_damping", round(0.002 * (mass / 2.0) * (arm_eff / 0.2) ** 2, 5)),
         "ground_effect": {"enabled": True, "model": "cheeseman_bennett",
                           "gear_height": float(spec.get("gear_height_m", 0.05 + 0.25 * arm_eff))},
         "battery": batt_block,
         "contact": {"radius": round(arm_eff + D / 2, 3), "crash_vertical_speed": 3.0, "crash_tilt_deg": 60}}
    sensors = {}
    if spec.get("camera"):
        sensors["camera"] = dict(spec["camera"])
    for k in ("imu", "gps", "baro"):
        if k in spec:
            sensors[k] = spec[k]
    if sensors:
        v["sensors"] = sensors
    tw = n * max_thrust / (mass * G)
    # tilt limit: what the thrust allows with 20 % kept for control, capped by the class of drone
    tilt_cap = 55.0 if tw >= 4 else 40.0
    v["gains"] = {"max_tilt_deg": float(spec.get("max_tilt_deg", np.clip(math.degrees(math.acos(min(1.0, 1.0 / max(tw * 0.8, 1.01)))), 15, tilt_cap))),
                  "max_speed": float(spec.get("max_speed", 20 if tw > 3 else 12)),
                  **spec.get("gains", {})}
    if urdf and urdf.get("visual"):
        v["visual"] = urdf["visual"]
    elif spec.get("visual"):
        v["visual"] = spec["visual"]
    v["source"] = src
    v["estimated"] = est
    if urdf and urdf.get("propulsion", {}).get("rotor_drag_coeff") is not None:
        v["rotor_drag_coeff"] = urdf["propulsion"]["rotor_drag_coeff"]
    if tt:
        v["thrust_test_fit"] = {k: tt[k] for k in ("points", "fit_rms_pct", "current_curve") if k in tt}
    for k, val in (spec.get("overrides") or {}).items():
        v[k] = val
    return v


def _coax(spec):
    return spec.get("frame") in ("y6", "x8")


def save(v, path):
    """Write the vehicle file (the engine ignores the builder's extra keys)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(v, f, indent=1)
    return path


TEMPLATE = """# Your drone for aerosim-lab. Build it:  python tools/my_drone.py build {name}.yaml
# Units are in the key names. Leave out what you do not know: it is estimated (and listed).
name: {name}
description: my {frame} drone
frame: {frame}              # quad_x quad_plus hex_x hex_plus octo_x octo_plus y6 x8
wheelbase_mm: 450           # motor-to-motor diagonal
mass_g: 1600                # all-up weight with battery
motor:
  kv: 920
  mass_g: 55
  # max_thrust_g: 1100      # per motor, from the maker's thrust table (better than kv)
  # tau_up_s: 0.03          # measured spin-up time constant
prop:
  diameter_in: 10
  pitch_in: 4.5
battery:
  cells: 4
  capacity_mah: 5000
  # mass_g: 520
# thrust_test: motor_test.csv   # thrust-stand data: throttle, thrust_g, rpm, current_a, voltage_v
# urdf: {name}.urdf             # mass, inertia and rotor positions from your robot model
camera: {{width: 640, height: 480, hfov_deg: 100, uptilt_deg: 10}}
# inertia: [0.015, 0.015, 0.028]   # kg m^2, if you have it from CAD
# overrides: {{drag_linear: [0.2, 0.2, 0.3]}}   # any vehicle-file field, measured values win
"""


def template(name="my_drone", frame="quad_x"):
    return TEMPLATE.format(name=name, frame=frame)
