"""The Stork's CAD mesh, packed for the browser with moving control surfaces and two levels of detail.

The mesh comes from aerosim's tools/cad/stork_uav.py (body axes: x forward, y right, z down, metres).
It is derived from a purchased model pack, so it is read from its git-ignored location, never copied
into the web folder, and the server only hands it out behind the token check.

Layout, little endian: header length u32, JSON header (padded to 4 bytes), then for each level of detail
(full, light) and each group in the header: vertices f32[nv][3], faces u32[nf][3], sRGB colour u8[nf][3],
accent u8[nf] (1 = control surfaces and hatches, which carry the team colour). Moving groups have a pivot
and an axis; a positive turn is trailing edge down, the sign of the simulator's surface angles.
"""
import json
import os
import re
import struct

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORK = os.path.join(ROOT, "aerosim-lab", "data", "vehicles", "stork_cad", "stork_render.npz")
ACCENTS = ("aileron", "ruddervator", "hatch")
SURFACES = ("aileron_L", "aileron_R", "ruddervator_L", "ruddervator_R")     # order of Drone.state()["surfaces"]
LIGHT_CELL = 0.014             # m: vertices closer than this merge in the light version


def _lighten(v, f, attr, cell):
    """Merge the vertices in each grid cell; drop faces that collapse or repeat."""
    _, inv = np.unique(np.round(v / cell).astype(int), axis=0, return_inverse=True)
    inv = inv.ravel()
    n = np.bincount(inv)
    v = np.stack([np.bincount(inv, v[:, k]) / n for k in range(3)], 1)
    f = inv[f]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f, attr = f[ok], attr[ok]
    _, first = np.unique(np.sort(f, 1), axis=0, return_index=True)
    return v, f[first], attr[first]


def pack(path=STORK):
    """The packed mesh, or None when the CAD render has not been built on this machine."""
    if not os.path.isfile(path):
        return None
    with np.load(path) as d:
        V, F, C, part = d["vertices"].astype(float), d["faces"], d["colors"], d["part"]
        names, hinges = [str(n) for n in d["part_names"]], json.loads(str(d["hinges"]))
    accent = np.array([n.startswith(ACCENTS) for n in names], np.uint8)[part]
    C = np.c_[C, accent].astype(np.uint8)
    base = [re.sub(r"\d", "", n) for n in names]                                   # aileron2_R -> aileron_R
    group = np.array([b if b in SURFACES or b == "prop" else "body" for b in base])[part]
    lods, blob = [], b""
    for cell in (None, LIGHT_CELL):
        head = []
        for g in ("body", *SURFACES, "prop"):
            used, inv = np.unique(F[group == g], return_inverse=True)
            v, f, c = V[used], inv.reshape(-1, 3), C[group == g]
            info = {"name": g}
            if g in SURFACES:
                a, b = np.array(hinges[g], float)
                axis = (b - a) / np.linalg.norm(b - a)
                if np.cross(axis, v.mean(0) - a)[2] < 0:
                    axis = -axis
                info.update(pivot=a.tolist(), axis=axis.tolist())
            elif g == "prop":
                info.update(pivot=((v.min(0) + v.max(0)) / 2).tolist(), axis=[1.0, 0.0, 0.0],
                            radius=float(np.ptp(v[:, 1:], axis=0).max() / 2))
            if cell:
                v, f, c = _lighten(v, f, c, cell)
            blob += v.astype("<f4").tobytes() + f.astype("<u4").tobytes() + c[:, :3].tobytes() + c[:, 3].tobytes()
            head.append({**info, "nv": len(v), "nf": len(f)})
        lods.append(head)
    h = json.dumps({"lods": lods}).encode()
    h += b" " * (-len(h) % 4)
    return struct.pack("<I", len(h)) + h + blob
