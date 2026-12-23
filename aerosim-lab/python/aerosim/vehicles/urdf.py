"""URDF -> mass, centre of mass, inertia, rotor positions / spins, propulsion and visuals (FRD).

    info = load_urdf("my_hex.urdf")

- Mass and inertia: every link's <inertial>, moved to the root frame (joints at zero) and
  combined about the composite centre of mass.
- Rotors: joints (continuous / revolute) whose joint or child link name contains prop,
  rotor or propeller; override with rotor_pattern="..." (a regex). Positions are relative
  to the centre of mass.
- Spin: from RotorS / PX4 Gazebo motor plugins (<turningDirection>), else "ccw" / "cw" in the
  name, else the joint axis (+z up = ccw), else alternating around the frame.
- Propulsion (when the Gazebo motor plugins are there): motorConstant, maxRotVelocity,
  momentConstant, timeConstantUp / Down -> max thrust, rotor speed, torque ratio, motor lag.
- Visuals: mesh / box / cylinder / sphere of each link, posed in the body frame (FRD, from
  the centre of mass), for the viewers.

URDF is x forward, y left, z up (REP-103); the lab is x forward, y right, z down (FRD), so
y and z flip. Run xacro first if your model is a .xacro.
"""
import math
import os
import re
import xml.etree.ElementTree as ET

import numpy as np

FLIP = np.diag([1.0, -1.0, -1.0])        # FLU <-> FRD


def _vec(s, n=3, default=0.0):
    if s is None:
        return np.full(n, default, float)
    v = [float(x) for x in s.split()]
    return np.array(v + [default] * (n - len(v)), float)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(el):
    o = el.find("origin") if el is not None else None
    if o is None:
        return np.eye(3), np.zeros(3)
    return _rpy(*_vec(o.get("rpy"))), _vec(o.get("xyz"))


def _resolve_mesh(uri, base):
    if uri.startswith("package://"):
        rest = uri[len("package://"):]
        pkg, _, rel = rest.partition("/")
        d = base
        for _ in range(6):                      # look for the package folder up the tree
            for cand in (os.path.join(d, pkg, rel), os.path.join(d, rel)):
                if os.path.exists(cand):
                    return os.path.abspath(cand)
            d = os.path.dirname(d)
        return uri
    if uri.startswith("file://"):
        uri = uri[len("file://"):]
    return os.path.abspath(os.path.join(base, uri)) if not os.path.isabs(uri) else uri


def load_urdf(path, rotor_pattern=r"prop|rotor|propeller", spins=None):
    if path.endswith(".xacro"):
        raise ValueError("expand the xacro first: xacro model.urdf.xacro > model.urdf")
    base = os.path.dirname(os.path.abspath(path))
    root = ET.parse(path).getroot()
    links = {l.get("name"): l for l in root.findall("link")}
    joints = root.findall("joint")
    children = {j.find("child").get("link") for j in joints}
    roots = [n for n in links if n not in children]
    if len(roots) != 1:
        raise ValueError(f"URDF needs one root link, found {roots}")
    # link poses in the root frame (all joints at zero)
    pose = {roots[0]: (np.eye(3), np.zeros(3))}
    by_parent = {}
    for j in joints:
        by_parent.setdefault(j.find("parent").get("link"), []).append(j)
    stack = [roots[0]]
    while stack:
        p = stack.pop()
        Rp, tp = pose[p]
        for j in by_parent.get(p, []):
            Rj, tj = _origin(j)
            c = j.find("child").get("link")
            pose[c] = (Rp @ Rj, tp + Rp @ tj)
            stack.append(c)

    # mass, centre of mass, inertia
    M, mc, parts = 0.0, np.zeros(3), []
    for name, l in links.items():
        ine = l.find("inertial")
        if ine is None or ine.find("mass") is None:
            continue
        m = float(ine.find("mass").get("value"))
        Ri, ti = _origin(ine)
        Rl, tl = pose[name]
        I = ine.find("inertia")
        Il = np.zeros((3, 3))
        if I is not None:
            g = {k: float(I.get(k, 0.0)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")}
            Il = np.array([[g["ixx"], g["ixy"], g["ixz"]], [g["ixy"], g["iyy"], g["iyz"]], [g["ixz"], g["iyz"], g["izz"]]])
        R = Rl @ Ri
        c = tl + Rl @ ti
        parts.append((m, c, R @ Il @ R.T))
        M += m
        mc += m * c
    cg = mc / M if M > 0 else np.zeros(3)
    J = np.zeros((3, 3))
    for m, c, Ic in parts:
        d = c - cg
        J += Ic + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))

    # Gazebo motor plugins (RotorS / PX4 sitl_gazebo)
    plugins = {}
    for gz in root.iter("plugin"):
        jn = gz.find("jointName")
        if jn is None:
            continue
        p = {}
        for tag in ("turningDirection", "motorConstant", "maxRotVelocity", "momentConstant", "timeConstantUp",
                    "timeConstantDown", "rotorDragCoefficient", "motorNumber"):
            e = gz.find(tag)
            if e is not None and e.text is not None:
                p[tag] = e.text.strip()
        plugins[jn.text.strip()] = p

    # rotors
    pat = re.compile(rotor_pattern, re.I)
    rotors = []
    for j in joints:
        c = j.find("child").get("link")
        if j.get("type") not in ("continuous", "revolute") or not (pat.search(j.get("name", "")) or pat.search(c)):
            continue
        Rl, tl = pose[c]
        pos = FLIP @ (tl - cg)
        axis = Rl @ _vec(j.find("axis").get("xyz") if j.find("axis") is not None else "0 0 1")
        name = j.get("name")
        pl = plugins.get(name, {})
        spin = None
        lname = (name + " " + c).lower()
        if "turningDirection" in pl:
            spin = 1 if pl["turningDirection"].lower() == "ccw" else -1
        elif "ccw" in lname:
            spin = 1
        elif re.search(r"(^|[^a-z])cw([^a-z]|$)", lname):
            spin = -1
        rotors.append({"position": [round(float(x), 5) for x in pos], "spin": spin, "joint": name,
                       "axis_up": float(axis[2]), "order": int(pl.get("motorNumber", len(rotors))), "plugin": pl})
    rotors.sort(key=lambda r: r["order"])
    if spins is not None:
        for r, s in zip(rotors, spins):
            r["spin"] = int(s)
    if rotors and any(r["spin"] is None for r in rotors):
        if all(r["spin"] is None for r in rotors) and len({round(abs(r["axis_up"]), 3) for r in rotors}) == 1 \
                and len({math.copysign(1, r["axis_up"]) for r in rotors}) == 2:
            for r in rotors:                      # axis signs distinguish the two directions
                r["spin"] = 1 if r["axis_up"] > 0 else -1
        else:                                     # alternate around the frame
            order = sorted(range(len(rotors)), key=lambda i: math.atan2(rotors[i]["position"][1], rotors[i]["position"][0]))
            for k, i in enumerate(order):
                if rotors[i]["spin"] is None:
                    rotors[i]["spin"] = 1 if k % 2 == 0 else -1

    prop = {}
    pls = [r["plugin"] for r in rotors if r["plugin"]]
    if pls and all("motorConstant" in p and "maxRotVelocity" in p for p in pls):
        k = float(np.mean([float(p["motorConstant"]) for p in pls]))
        w = float(np.mean([float(p["maxRotVelocity"]) for p in pls]))
        prop = {"max_thrust": k * w * w, "max_speed": w}
        if all("momentConstant" in p for p in pls):
            prop["torque_ratio"] = float(np.mean([float(p["momentConstant"]) for p in pls]))
        if all("timeConstantUp" in p for p in pls):
            prop["tau_up"] = float(np.mean([float(p["timeConstantUp"]) for p in pls]))
            prop["tau_down"] = float(np.mean([float(p.get("timeConstantDown", p["timeConstantUp"])) for p in pls]))
        if all("rotorDragCoefficient" in p for p in pls):
            prop["rotor_drag_coeff"] = float(np.mean([float(p["rotorDragCoefficient"]) for p in pls]))

    # visuals, in the body frame (FRD, from the centre of mass)
    visual = []
    for name, l in links.items():
        Rl, tl = pose[name]
        for vis in l.findall("visual"):
            g = vis.find("geometry")
            if g is None or len(g) == 0:
                continue
            Rv, tv = _origin(vis)
            R = FLIP @ (Rl @ Rv) @ FLIP
            t = FLIP @ (tl + Rl @ tv - cg)
            shape = g[0]
            item = {"link": name, "position": [round(float(x), 5) for x in t],
                    "rotation": np.round(R, 6).tolist(), "kind": shape.tag}
            if shape.tag == "mesh":
                item["mesh"] = _resolve_mesh(shape.get("filename", ""), base)
                item["scale"] = _vec(shape.get("scale"), 3, 1.0).tolist()
            elif shape.tag == "box":
                item["size"] = _vec(shape.get("size")).tolist()
            elif shape.tag == "cylinder":
                item["radius"], item["length"] = float(shape.get("radius")), float(shape.get("length"))
            elif shape.tag == "sphere":
                item["radius"] = float(shape.get("radius"))
            mat = vis.find("material")
            if mat is not None and mat.find("color") is not None:
                item["color"] = _vec(mat.find("color").get("rgba"), 4, 1.0).tolist()
            visual.append(item)

    return {"name": root.get("name"), "mass": M if M > 0 else None, "cg_urdf": cg.tolist(),
            "inertia": (FLIP @ J @ FLIP).tolist() if M > 0 else None,
            "rotors": [{"position": r["position"], "spin": int(r["spin"])} for r in rotors],
            "rotor_joints": [r["joint"] for r in rotors], "propulsion": prop, "visual": visual}
