"""Assemble the Flightory Stork STL parts into one airframe (assembly frame, mm).

The pack's STEP files share one assembly frame: X span (right +), Y up, Z aft (nose at -336 mm).
The STL files are the same parts, same orientation, translated for printing. Each STL is
placed by (a) the translation that maps it onto its STEP twin, or (b) matching the joint
face with an already placed neighbour (fuselage sections along Z, wing panels along X).
Left parts are mirrored from the right side where the right side is the placed one.
"""
import glob
import json
import os
import sys
from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh

PACK = Path(os.environ.get("STORK_DIR", str(Path.home() / "Desktop" / "Drone")))
BASE = PACK / "STORK FILES PACK" / "STORK FILES PACK"
VTOL = PACK / "STORK VTOL PACK FILES"


def stl(rel, root=BASE / "STL"):
    m = trimesh.load(str(root / rel), force="mesh")
    m.merge_vertices()
    return m


def step_bbox(path):
    bb = cq.importers.importStep(str(path)).val().BoundingBox()
    return np.array([bb.xmin, bb.ymin, bb.zmin]), np.array([bb.xmax, bb.ymax, bb.zmax])


def place_by_step(m, step_path, check=2.0):
    lo, hi = step_bbox(step_path)
    ext_s, ext_m = hi - lo, m.bounds[1] - m.bounds[0]
    if np.max(np.abs(ext_s - ext_m)) > check:
        print(f"  warning: {Path(step_path).name} extents {np.round(ext_s,1)} vs stl {np.round(ext_m,1)}", file=sys.stderr)
    m = m.copy()
    m.apply_translation(lo - m.bounds[0])
    return m


def section_center(m, axis, c, side):
    """Bounding-box centre (other two axes) of the part's cross-section just inside the plane axis=c."""
    off = 0.8 if side > 0 else -0.8
    n = np.zeros(3); n[axis] = 1
    o = np.zeros(3); o[axis] = c + off
    s = m.section(plane_origin=o, plane_normal=n)
    if s is None:
        return None
    pts = s.vertices
    oth = [k for k in range(3) if k != axis]
    return np.array([(pts[:, k].min() + pts[:, k].max()) / 2 for k in oth]), np.array(
        [pts[:, k].max() - pts[:, k].min() for k in oth])


def place_by_joint(new, placed, axis, keep_axis_pos=True, fix=None):
    """Translate `new` (its own coordinate along `axis` already correct) so its section at the shared
    plane lines up with the placed neighbour's. fix: indices among the other two axes not to move."""
    a_lo, a_hi = placed.bounds[0][axis], placed.bounds[1][axis]
    b_lo, b_hi = new.bounds[0][axis], new.bounds[1][axis]
    if abs(b_lo - a_hi) < abs(b_hi - a_lo):
        c, sa, sb = a_hi, -1, +1
    else:
        c, sa, sb = a_lo, +1, -1
    ca = section_center(placed, axis, c, sa)
    cb = section_center(new, axis, c, sb)
    oth = [k for k in range(3) if k != axis]
    t = np.zeros(3)
    if ca is not None and cb is not None:
        d = ca[0] - cb[0]
        for j, k in enumerate(oth):
            if fix and j in fix:
                continue
            t[k] = d[j]
    new = new.copy()
    new.apply_translation(t)
    return new


def mirror_x(m):
    m = m.copy()
    m.apply_transform(np.diag([-1.0, 1, 1, 1]))
    m.invert()
    return m


def assemble(vtol=False):
    P = {}
    S = BASE / "STEP"
    # fuselage: STEP-twinned sections first
    P["nose"] = place_by_step(stl("FUSELAGE/NOSE.STL"), S / "NOSE .STEP")
    P["fus1"] = place_by_step(stl("FUSELAGE/FUS 1.STL"), VTOL / "STEP" / "FUS 1 VTOL.STEP")
    P["fus2"] = place_by_step(stl("FUSELAGE/FUS 2.STL"), VTOL / "STEP" / "FUS 2 VTOL MODIFIER.STEP")
    P["fus3"] = place_by_step(stl("FUSELAGE/FUS 3.STL"), S / "FUS3.STEP")
    for prev, name in (("fus3", "FUS 4"), ("fus4", "FUS 5"), ("fus5", "FUS 6")):
        P[name.lower().replace(" ", "")] = place_by_joint(stl(f"FUSELAGE/{name}.STL"), P[prev], axis=2)
    for k in ("fus4", "fus5", "fus6"):              # sections are symmetric about X = 0
        m = P[k]; m.apply_translation([-(m.bounds[0][0] + m.bounds[1][0]) / 2, 0, 0])
    P["motor_mount"] = place_by_step(stl("FUSELAGE/MOTOR MOUNT 19x19.STL"), S / "MOTOR MOUNT 19x19.STEP")
    P["hatch_front"] = place_by_step(stl("FUSELAGE/HATCH FRONT 1.STL"), S / "HATCH FRONT.STEP", check=200)
    lo, hi = step_bbox(S / "HATCH FRONT.STEP")                               # two hatches: front 1 + front 2
    h2 = stl("FUSELAGE/HATCH FRONT 2.STL")
    h2.apply_translation([-(h2.bounds[0][0] + h2.bounds[1][0]) / 2, hi[1] - h2.bounds[1][1], hi[2] - h2.bounds[1][2]])
    P["hatch_front_2"] = h2
    P["hatch_middle_1"] = stl("FUSELAGE/HATCH MIDDLE 1.STL")
    P["hatch_middle_2"] = stl("FUSELAGE/HATCH MIDDLE 2.STL")
    lo, hi = step_bbox(S / "HATCH MIDDLE.STEP")
    for k in ("hatch_middle_1", "hatch_middle_2"):   # Z already in assembly; centre X, top on the STEP top
        m = P[k]; m.apply_translation([-(m.bounds[0][0] + m.bounds[1][0]) / 2, hi[1] - m.bounds[1][1], 0])
    P["battery_pad"] = place_by_step(stl("FUSELAGE/BATTERY PAD.STL"), S / "BATTERY PAD.STEP")
    # left wing from its STEP twins, then the outer panels by their joints; right wing = mirror
    W = {}
    W["wing_root"] = place_by_step(stl("WING/WING ROOT L.STL"), S / "WING ROOT L.STEP")
    W["wing1"] = place_by_step(stl("WING/WING 1 L.STL"), S / "WING 1 L.STEP")
    # outer panels: the R files sit at their assembly X/Z (right side); place them in Y by joint, mirror to L
    r1 = mirror_x(W["wing1"])
    r2 = place_by_joint(stl("WING/WING 2 R.STL"), r1, axis=0, fix=[1])        # keep Z (chord)
    r3 = place_by_joint(stl("WING/WING 3 R.STL"), r2, axis=0, fix=[1])
    rt = place_by_joint(stl("WING/WINGTIP 3 R.STL"), r3, axis=0, fix=[1])
    a1 = stl("WING/AIILERON 1 R.STL"); a2 = stl("WING/AILERON 2 R.STL")
    lo, hi = step_bbox(S / "AILERON L.STEP")                                 # both ailerons, left side
    for a in (a1, a2):
        a.apply_translation([0, (lo[1] + hi[1]) / 2 - (a.bounds[0][1] + a.bounds[1][1]) / 2, lo[2] - a1.bounds[0][2]])
    right = {"wing_root": mirror_x(W["wing_root"]), "wing1": r1, "wing2": r2, "wing3": r3, "wingtip": rt,
             "aileron1": a1, "aileron2": a2}
    for k, m in right.items():
        P[f"{k}_R"] = m
        P[f"{k}_L"] = mirror_x(m)
    # V-tail: the R parts are at their assembly position
    for k, f in (("vtail1", "V TAIL 1 R"), ("vtail2", "V TAIL 2 R"), ("vtail3", "V TAIL 3 R"),
                 ("ruddervator1", "RUDEER 1 R"), ("ruddervator2", "RUDDER 2 R")):
        m = stl(f"TAIL/{f}.STL")
        P[f"{k}_R"] = m
        P[f"{k}_L"] = mirror_x(m)
    if vtol:
        V = VTOL / "STEP"
        P["skids"] = place_by_step(stl("MAIN SKIDS VTOL.STL", VTOL / "STL"), V / "MAIN SKIDS VTOL.STEP")
        P["fin_tip"] = place_by_step(stl("FIN TIP VTOL.STL", VTOL / "STL"), V / "FIN TIP VTOL.STEP")
        P["fus5"] = place_by_step(stl("FUS 5 VTOL.STL", VTOL / "STL"), V / "FUS 5 VTOL.STEP")
        P["fus6"] = place_by_step(stl("FUS 6 VTOL.STL", VTOL / "STL"), V / "FUS 6 VTOL MODIFIER.STEP", check=200)
        P["battery_pad"] = place_by_step(stl("BATTERY PAD VTOL.STL", VTOL / "STL"), V / "BATTERY PAD VTOL.STEP")
        P["boom_mount_R"] = place_by_step(stl("BOOM MOUNT GUIDE.STL", VTOL / "STL"), V / "BOOM MOUNT GUIDE.STEP")
        P["boom_mount_L"] = mirror_x(P["boom_mount_R"])
    return P


if __name__ == "__main__":
    vt = "--vtol" in sys.argv
    P = assemble(vt)
    for k, m in P.items():
        b = m.bounds
        print(f"{k:16s} min {np.round(b[0], 1)} max {np.round(b[1], 1)}")
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "names.npy", np.array(list(P)))
        trimesh.util.concatenate(list(P.values())).export(out / ("stork_vtol_raw.stl" if vt else "stork_raw.stl"))
        for k, m in P.items():
            m.export(out / f"{k}.stl")
