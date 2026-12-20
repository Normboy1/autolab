"""URDF loading for the live world: visuals for the 3D viewer, physics for vehicles.

Standard-library only. Handles links, joints (fixed / revolute / continuous / prismatic),
visual geometry (box, cylinder, sphere, mesh), named and inline materials, inertials,
``package://`` / ``file://`` / relative mesh paths, and ``.xacro`` files (when the ``xacro``
command is installed).

URDF frames follow ROS REP-103: x forward, y left, z up (FLU). flightsim's body frame is
FRD, so a model's mass properties are converted when it becomes a vehicle.

Drone URDFs
-----------
A vehicle URDF gives the airframe's mass, centre of mass and inertia (summed over all links
with the parallel-axis theorem) and the rotor layout. Rotors come from an optional
``<flightsim>`` extension element (ignored by every other URDF tool)::

    <robot name="my_quad">
      ...
      <flightsim>
        <preset>x500</preset>                    <!-- optional base parameter set -->
        <rotor joint="rotor_0_joint" direction="ccw"/>
        <rotor joint="rotor_1_joint" direction="ccw"/>
        <rotor joint="rotor_2_joint" direction="cw"/>
        <rotor joint="rotor_3_joint" direction="cw"/>
        <param name="max_thrust_per_motor" value="8.55"/>
      </flightsim>
    </robot>

Without it, ``continuous`` joints whose name or child link contains ``rotor`` or ``prop``
are used, with quad-X spin directions assigned from their positions.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET

MESH_FORMATS = {".stl": "stl", ".dae": "dae", ".obj": "obj", ".glb": "gltf", ".gltf": "gltf", ".ply": "ply"}


class URDFError(ValueError):
    pass


# ----------------------------------------------------------------------------- small 3x3 / pose math

def rpy_matrix(r, p, y):
    """URDF rpy (fixed-axis X then Y then Z) -> 3x3 rotation R = Rz(y) Ry(p) Rx(r)."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def mat_vec(a, v):
    return [a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2] for i in range(3)]


def mat_t(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def compose(parent, child):
    """Pose composition; poses are (R, t)."""
    R1, t1 = parent
    R2, t2 = child
    return mat_mul(R1, R2), [t1[i] + v for i, v in enumerate(mat_vec(R1, t2))]


IDENTITY = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0])


# ----------------------------------------------------------------------------- parsing helpers

def _floats(text, n, default):
    if text is None:
        return list(default)
    vals = [float(v) for v in text.split()]
    if len(vals) != n:
        raise URDFError(f"expected {n} numbers, got '{text}'")
    return vals


def _origin(el):
    o = el.find("origin") if el is not None else None
    if o is None:
        return {"xyz": [0.0, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0]}
    return {"xyz": _floats(o.get("xyz"), 3, (0, 0, 0)), "rpy": _floats(o.get("rpy"), 3, (0, 0, 0))}


def _pose(origin):
    return rpy_matrix(*origin["rpy"]), list(origin["xyz"])


def find_package(name: str, search_paths) -> str | None:
    """Locate a ROS package directory by name: <root>/<name>, <root>/share/<name>, or a package.xml match."""
    env_roots = []
    for var in ("ROS_PACKAGE_PATH", "AMENT_PREFIX_PATH", "COLCON_PREFIX_PATH"):
        env_roots += [p for p in os.environ.get(var, "").split(os.pathsep) if p]
    for root in list(search_paths) + env_roots:
        for cand in (os.path.join(root, name), os.path.join(root, "share", name)):
            if os.path.isdir(cand):
                return os.path.abspath(cand)
        pkg_xml = os.path.join(root, "package.xml")
        if os.path.isfile(pkg_xml):
            try:
                if ET.parse(pkg_xml).getroot().findtext("name", "").strip() == name:
                    return os.path.abspath(root)
            except ET.ParseError:
                pass
    return None


def _enclosing_package_roots(path):
    """Parent directories of the URDF (so package://<own_pkg>/... resolves without config)."""
    d = os.path.dirname(os.path.abspath(path))
    roots = []
    for _ in range(6):
        roots.append(d)
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    return roots


def resolve_uri(uri: str, base_dir: str, package_paths) -> str:
    if uri.startswith("package://"):
        pkg, _, rest = uri[len("package://"):].partition("/")
        root = find_package(pkg, package_paths)
        if root is None:
            raise URDFError(f"cannot find ROS package '{pkg}' for '{uri}' "
                            "(add its parent directory to package_paths or ROS_PACKAGE_PATH)")
        return os.path.normpath(os.path.join(root, rest))
    if uri.startswith("file://"):
        return os.path.normpath(uri[len("file://"):])
    if uri.startswith("model://"):
        # Gazebo-style model URI: resolve against package paths like a package
        return resolve_uri("package://" + uri[len("model://"):], base_dir, package_paths)
    return os.path.normpath(os.path.join(base_dir, uri))


def read_urdf_text(path: str) -> str:
    if path.endswith(".xacro"):
        exe = shutil.which("xacro")
        if not exe:
            raise URDFError(f"{path} is a xacro file: install xacro (ROS) or run `xacro {path} > model.urdf`")
        out = subprocess.run([exe, path], capture_output=True, text=True, timeout=60)
        if out.returncode != 0:
            raise URDFError(f"xacro failed: {out.stderr.strip()[:500]}")
        return out.stdout
    with open(path, encoding="utf-8") as f:
        return f.read()


# ----------------------------------------------------------------------------- the model

class URDFModel:
    """Parsed URDF. ``describe(register_asset)`` gives the JSON the viewer renders."""

    def __init__(self, path: str, package_paths=()):
        self.path = os.path.abspath(path)
        self.base_dir = os.path.dirname(self.path)
        self.package_paths = list(package_paths) + _enclosing_package_roots(self.path)
        try:
            root = ET.fromstring(read_urdf_text(self.path))
        except ET.ParseError as e:
            raise URDFError(f"{path}: invalid XML: {e}") from e
        if root.tag != "robot":
            raise URDFError(f"{path}: root element is <{root.tag}>, expected <robot> (SDF is not supported yet)")
        self.name = root.get("name", os.path.splitext(os.path.basename(path))[0])
        self.materials = {}
        for m in root.findall("material"):
            self.materials[m.get("name")] = self._material(m)
        self.links = {}
        for link in root.findall("link"):
            self.links[link.get("name")] = self._link(link)
        self.joints = []
        for j in root.findall("joint"):
            self.joints.append(self._joint(j))
        children = {j["child"] for j in self.joints}
        roots = [n for n in self.links if n not in children]
        if len(roots) != 1:
            raise URDFError(f"{path}: expected exactly one root link, found {roots or 'none (cycle?)'}")
        self.root = roots[0]
        for j in self.joints:
            for end in ("parent", "child"):
                if j[end] not in self.links:
                    raise URDFError(f"{path}: joint '{j['name']}' refers to unknown link '{j[end]}'")
        self.ext = root.find("flightsim")
        self.link_poses = self._link_poses()

    # -------------------------------------------------------------- elements
    def _material(self, m):
        out = {}
        c = m.find("color")
        if c is not None:
            out["color"] = _floats(c.get("rgba"), 4, (0.7, 0.7, 0.7, 1))
        t = m.find("texture")
        if t is not None and t.get("filename"):
            out["texture"] = t.get("filename")
        return out

    def _geometry(self, g):
        if g is None or len(g) == 0:
            raise URDFError("visual without geometry")
        el = g[0]
        if el.tag == "box":
            return {"type": "box", "size": _floats(el.get("size"), 3, (1, 1, 1))}
        if el.tag == "cylinder":
            return {"type": "cylinder", "radius": float(el.get("radius", 0.5)), "length": float(el.get("length", 1))}
        if el.tag == "sphere":
            return {"type": "sphere", "radius": float(el.get("radius", 0.5))}
        if el.tag == "mesh":
            fn = el.get("filename")
            if not fn:
                raise URDFError("mesh without filename")
            path = resolve_uri(fn, self.base_dir, self.package_paths)
            ext = os.path.splitext(path)[1].lower()
            if ext not in MESH_FORMATS:
                raise URDFError(f"unsupported mesh format '{ext}' ({fn}); use one of {', '.join(MESH_FORMATS)}")
            if not os.path.isfile(path):
                raise URDFError(f"mesh file not found: {fn} -> {path}")
            return {"type": "mesh", "path": path, "format": MESH_FORMATS[ext],
                    "scale": _floats(el.get("scale"), 3, (1, 1, 1))}
        raise URDFError(f"unsupported geometry <{el.tag}>")

    def _link(self, link):
        visuals = []
        for v in link.findall("visual"):
            mat = {}
            m = v.find("material")
            if m is not None:
                mat = dict(self.materials.get(m.get("name"), {}))
                mat.update(self._material(m))
            visuals.append({"name": v.get("name"), "origin": _origin(v), "geometry": self._geometry(v.find("geometry")),
                            "color": mat.get("color")})
        inertial = None
        i = link.find("inertial")
        if i is not None:
            mass_el, it = i.find("mass"), i.find("inertia")
            mass = float(mass_el.get("value", 0)) if mass_el is not None else 0.0
            I = {k: float(it.get(k, 0)) if it is not None else 0.0 for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
            inertial = {"origin": _origin(i), "mass": mass, "inertia": I}
        return {"visuals": visuals, "inertial": inertial}

    def _joint(self, j):
        jt = j.get("type", "fixed")
        if jt not in ("fixed", "revolute", "continuous", "prismatic", "floating", "planar"):
            raise URDFError(f"joint '{j.get('name')}': unknown type '{jt}'")
        p, c = j.find("parent"), j.find("child")
        if p is None or c is None:
            raise URDFError(f"joint '{j.get('name')}' needs <parent> and <child>")
        ax = j.find("axis")
        lim = j.find("limit")
        return {"name": j.get("name"), "type": jt, "parent": p.get("link"), "child": c.get("link"),
                "origin": _origin(j), "axis": _floats(ax.get("xyz") if ax is not None else None, 3, (1, 0, 0)),
                "limit": None if lim is None else {k: float(lim.get(k)) for k in ("lower", "upper") if lim.get(k)}}

    def _link_poses(self):
        """Pose of every link in the root link frame with all joints at zero."""
        poses = {self.root: IDENTITY}
        by_parent: dict = {}
        for j in self.joints:
            by_parent.setdefault(j["parent"], []).append(j)
        stack = [self.root]
        while stack:
            parent = stack.pop()
            for j in by_parent.get(parent, []):
                poses[j["child"]] = compose(poses[parent], _pose(j["origin"]))
                stack.append(j["child"])
        return poses

    # -------------------------------------------------------------- mass properties
    def mass_properties(self):
        """Total mass, centre of mass and inertia about it, in the root link frame (FLU)."""
        items = []
        for name, link in self.links.items():
            inr = link["inertial"]
            if not inr or inr["mass"] <= 0:
                continue
            R, t = compose(self.link_poses[name], _pose(inr["origin"]))
            I = inr["inertia"]
            Il = [[I["ixx"], I["ixy"], I["ixz"]], [I["ixy"], I["iyy"], I["iyz"]], [I["ixz"], I["iyz"], I["izz"]]]
            items.append((inr["mass"], t, mat_mul(mat_mul(R, Il), mat_t(R))))
        if not items:
            return None
        m = sum(i[0] for i in items)
        com = [sum(i[0] * i[1][k] for i in items) / m for k in range(3)]
        J = [[0.0] * 3 for _ in range(3)]
        for mi, ci, Ii in items:
            d = [ci[k] - com[k] for k in range(3)]
            dd = sum(x * x for x in d)
            for a in range(3):
                for b in range(3):
                    J[a][b] += Ii[a][b] + mi * ((dd if a == b else 0.0) - d[a] * d[b])
        return {"mass": m, "com": com, "inertia": J}

    # -------------------------------------------------------------- rotors
    def rotors(self):
        """Rotor joints with direction, position (root frame, FLU) and spin axis."""
        joints = {j["name"]: j for j in self.joints}
        found = []
        if self.ext is not None and self.ext.findall("rotor"):
            for r in self.ext.findall("rotor"):
                jn = r.get("joint")
                if jn not in joints:
                    raise URDFError(f"<flightsim><rotor joint='{jn}'>: no such joint")
                d = (r.get("direction") or "").lower()
                if d and d not in ("cw", "ccw"):
                    raise URDFError(f"rotor '{jn}': direction must be cw or ccw")
                found.append((joints[jn], d or None))
        else:
            for j in self.joints:
                key = (j["name"] + " " + j["child"]).lower()
                if j["type"] == "continuous" and ("rotor" in key or "prop" in key):
                    found.append((j, None))
        out = []
        for j, d in found:
            R, t = self.link_poses[j["child"]]
            out.append({"joint": j["name"], "link": j["child"], "direction": d, "pos": t,
                        "axis": mat_vec(R, j["axis"])})
        return out

    def ext_params(self):
        out = {}
        if self.ext is None:
            return out
        preset = self.ext.findtext("preset")
        if preset:
            out["preset"] = preset.strip()
        for p in self.ext.findall("param"):
            v = p.get("value")
            try:
                v = float(v)
            except (TypeError, ValueError):
                pass
            out[p.get("name")] = v
        return out

    def vehicle_params(self):
        """flightsim [vehicle] values derived from the URDF (FLU -> FRD), plus the rotor -> motor map.

        Motor order is flightsim's quad X: 0 FR, 1 RL, 2 FL, 3 RR (body FRD).
        """
        mp = self.mass_properties()
        rotors = self.rotors()
        params = self.ext_params()
        info: dict = {"rotors": [], "warnings": []}
        if mp:
            J = mp["inertia"]
            params.update({"mass": round(mp["mass"], 6), "ixx": round(J[0][0], 8),
                           "iyy": round(J[1][1], 8), "izz": round(J[2][2], 8)})
            off = max(abs(J[0][1]), abs(J[0][2]), abs(J[1][2]))
            if off > 0.05 * max(J[0][0], J[1][1], J[2][2]):
                info["warnings"].append(f"inertia has products of inertia up to {off:.4g} kg m^2; "
                                        "flightsim uses the diagonal only")
        com = mp["com"] if mp else [0.0, 0.0, 0.0]
        info["com"] = com
        if rotors:
            if len(rotors) != 4:
                raise URDFError(f"{self.name}: found {len(rotors)} rotors; flightsim flies quad-X (4 rotors)")
            slots = {}
            arms, zs = [], []
            for r in rotors:
                x, y_left, z_up = (r["pos"][k] - com[k] for k in range(3))
                y, z = -y_left, -z_up      # FLU -> FRD
                idx = {(True, True): 0, (False, False): 1, (True, False): 2, (False, True): 3}[(x > 0, y > 0)]
                if idx in slots:
                    raise URDFError(f"{self.name}: rotors '{slots[idx]['joint']}' and '{r['joint']}' are in the same "
                                    "quadrant; flightsim needs a quad-X layout")
                default_dir = "ccw" if idx in (0, 1) else "cw"
                if r["direction"] and r["direction"] != default_dir:
                    info["warnings"].append(f"rotor '{r['joint']}' spins {r['direction']} but quad-X slot {idx} "
                                            f"expects {default_dir}; flightsim uses {default_dir}")
                slots[idx] = {**r, "motor": idx, "direction": default_dir}
                arms.append(math.hypot(x, y))
                zs.append(z)
            info["rotors"] = [slots[i] for i in range(4)]
            params["arm_length"] = round(sum(arms) / 4, 5)
            params["rotor_z"] = round(sum(zs) / 4, 5)
            if max(arms) - min(arms) > 0.02 * max(arms):
                info["warnings"].append(f"rotor arm lengths differ ({min(arms):.3f}-{max(arms):.3f} m); "
                                        "flightsim uses their mean")
        return params, info

    # -------------------------------------------------------------- viewer description
    def describe(self, register_asset) -> dict:
        """JSON for the viewer. ``register_asset(path) -> url`` publishes mesh files."""
        links = {}
        for name, link in self.links.items():
            vis = []
            for v in link["visuals"]:
                g = dict(v["geometry"])
                if g["type"] == "mesh":
                    g["url"] = register_asset(g.pop("path"))
                vis.append({"origin": v["origin"], "geometry": g, "color": v["color"]})
            links[name] = {"visuals": vis}
        joints = [{k: j[k] for k in ("name", "type", "parent", "child", "origin", "axis", "limit")}
                  for j in self.joints]
        return {"name": self.name, "root": self.root, "links": links, "joints": joints}


def mesh_model_description(path: str, register_asset, scale=(1, 1, 1), color=None) -> dict:
    """A bare mesh file (.stl/.obj/.dae/.glb/...) as a one-link model, z up."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in MESH_FORMATS:
        raise URDFError(f"unsupported mesh format '{ext}'")
    if not os.path.isfile(path):
        raise URDFError(f"file not found: {path}")
    name = os.path.splitext(os.path.basename(path))[0]
    return {"name": name, "root": "base", "joints": [],
            "links": {"base": {"visuals": [{"origin": {"xyz": [0, 0, 0], "rpy": [0, 0, 0]},
                                            "geometry": {"type": "mesh", "url": register_asset(path),
                                                         "format": MESH_FORMATS[ext], "scale": list(scale)},
                                            "color": color}]}}}
