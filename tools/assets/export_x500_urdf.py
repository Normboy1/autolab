#!/usr/bin/env python3
"""Export the X500 visual meshes to binary STL (URDF/ROS FLU frame) for models/x500.

Reads ``flightsim/assets/x500/x500_visual.json`` (quantised meshes derived from PX4's
BSD-3-Clause x500 Gazebo model) and writes ``models/x500/meshes/{airframe,prop_cw,prop_ccw}.stl``.
Standard library only. The generated files are committed; rerun only if the source changes.
"""

import base64
import json
import os
import struct
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
SRC = os.path.join(ROOT, "flightsim", "assets", "x500", "x500_visual.json")
OUT = os.path.join(ROOT, "models", "x500", "meshes")


def decode(m):
    q = struct.unpack(f"<{len(base64.b64decode(m['positions'])) // 2}h", base64.b64decode(m["positions"]))
    lo, span = m["lo"], m["span"]
    pts = [tuple(lo[k] + (q[i + k] + 32768.0) / 65535.0 * span[k] for k in range(3)) for i in range(0, len(q), 3)]
    raw = base64.b64decode(m["indices"])
    fmt = "I" if m.get("index_type") == "uint32" else "H"
    idx = struct.unpack(f"<{len(raw) // struct.calcsize(fmt)}{fmt}", raw)
    if max(idx) >= len(pts):
        sys.exit("index out of range: unexpected index encoding")
    return pts, idx


def frd_to_flu(p):
    return (p[0], -p[1], -p[2])


def write_stl(path, pts, idx, origin=(0.0, 0.0, 0.0)):
    tris = len(idx) // 3
    with open(path, "wb") as f:
        f.write(b"flightsim x500 visual (PX4 x500, BSD-3-Clause)".ljust(80, b" "))
        f.write(struct.pack("<I", tris))
        for t in range(tris):
            # FRD -> FLU mirrors two axes (a proper rotation), so winding is preserved
            a, b, c = (frd_to_flu(pts[idx[3 * t + j]]) for j in range(3))
            a, b, c = (tuple(v[k] - origin[k] for k in range(3)) for v in (a, b, c))
            u = [b[k] - a[k] for k in range(3)]
            v = [c[k] - a[k] for k in range(3)]
            n = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            ln = sum(x * x for x in n) ** 0.5 or 1.0
            f.write(struct.pack("<12fH", *(x / ln for x in n), *a, *b, *c, 0))


def main():
    with open(SRC) as f:
        d = json.load(f)
    os.makedirs(OUT, exist_ok=True)
    for name in ("airframe", "prop_cw", "prop_ccw"):
        pts, idx = decode(d["meshes"][name])
        write_stl(os.path.join(OUT, f"{name}.stl"), pts, idx)
        print(f"{name}: {len(idx) // 3} triangles")
    print("gear_height", d["gear_height"], "hubs (FRD)", d["hubs"], "spin", d["spin"])


if __name__ == "__main__":
    main()
