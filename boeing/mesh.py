"""Convert the downloaded 767 model for the viewer.

    .venv/bin/python -m boeing.mesh 76682_max.zip

The model's licence is unknown, so neither the archive nor the result (runs/boeing/b767.bin) goes into git.
Output: u32 header length, JSON header (padded to 4 bytes), then per part: vertices f32[nv][3], faces u32[nf][3],
sRGB colour u8[nf][3], padding to 4 bytes. Body axes: x forward, y right, z down, metres about the centre of gravity.
Moving parts have a pivot and an axis; a positive turn is trailing edge down (rudder: trailing edge right).
"""
from __future__ import annotations

import json
import os
import struct
import sys
import zipfile

import numpy as np

from .maxfile import read

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "boeing", "b767.bin")
CG = (1.2, 0.0, 2.9)                             # in the model's frame turned to body axes: quarter chord of the wing (read off the mesh)
MOVING = {"NULL_B711": "aileron_L", "NULL_B768": "aileron_R", "NULL_B712": "flap_outer_L", "NULL_B769": "flap_outer_R",
          "NULL_B713": "flap_inner_L", "NULL_B710": "flap_inner_R", "NULL_B766": "stabilizer_L", "NULL_B765": "stabilizer_R",
          "NULL_B719": "elevator_L", "NULL_B716": "elevator_R", "NULL_B764": "rudder", "B767_Eng1": "fan_L", "B767_Eng2": "fan_R"}
WHITE, GREY, LIGHT, DARK, GLASS = (236, 238, 240), (150, 153, 158), (190, 194, 200), (55, 57, 62), (24, 32, 46)
COLOURS = {"NULL_B767": (WHITE, GREY, LIGHT, GLASS, GREY), "B767_Engi": (DARK, WHITE, DARK, LIGHT, (205, 208, 212)),
           "NULL_B764": ((38, 74, 140),), "B767_Eng1": (DARK,), "B767_Eng2": (DARK,)}


def _hinge(v, name):
    """The front edge of a control surface, as a point and a direction."""
    if name.startswith("stabilizer"):                            # turns as a whole about a line across the aeroplane
        x = v[:, 0].min() + 0.45 * np.ptp(v[:, 0])
        a = np.array([x, 0.0, v[:, 2].mean()])
        b = a + [0, 1, 0]
    else:
        s = v[:, 2] if name == "rudder" else v[:, 1]
        ends = []
        for end in (v[s <= s.min() + 0.15 * np.ptp(s)], v[s >= s.max() - 0.15 * np.ptp(s)]):
            ends.append(end[end[:, 0] > end[:, 0].max() - 0.08].mean(0))
        a, b = ends
    axis = (b - a) / np.linalg.norm(b - a)
    turned = np.cross(axis, v.mean(0) - a)
    if name.startswith("stabilizer"):
        axis = np.array([0.0, 1.0, 0.0])                         # positive = leading edge up, as in aircraft.py
    elif turned[1 if name == "rudder" else 2] < 0:
        axis = -axis
    return a, axis


def convert(archive, out=OUT):
    with zipfile.ZipFile(archive) as z:
        scene = next((n for n in z.namelist() if n.lower().endswith(".max")), None)
        if scene is None:
            raise SystemExit("no .max scene in this archive")
        parts = read(z.read(scene))
    if missing := set(MOVING) - {p.name for p in parts}:
        raise SystemExit(f"this is not the expected 767 model: no {', '.join(sorted(missing))}")
    head, blob = [], b""
    for p in parts:
        v = np.c_[p.vertices[:, 2], -p.vertices[:, 0], -p.vertices[:, 1]] - CG
        colours = np.array(COLOURS.get(p.name, (LIGHT, GREY)), np.uint8)
        c = colours[np.minimum(p.material, len(colours) - 1)].tobytes()
        name = MOVING.get(p.name, "body")
        info = {"name": name, "nv": len(v), "nf": len(p.faces)}
        if name.startswith("fan"):
            info.update(pivot=((v.min(0) + v.max(0)) / 2).tolist(), axis=[1.0, 0.0, 0.0])
        elif name != "body":
            a, axis = _hinge(v, name)
            info.update(pivot=a.tolist(), axis=axis.tolist())
        head.append(info)
        blob += v.astype("<f4").tobytes() + p.faces.astype("<u4").tobytes() + c + b"\0" * (-len(c) % 4)
    h = json.dumps({"parts": head}).encode()
    h += b" " * (-len(h) % 4)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        f.write(struct.pack("<I", len(h)) + h + blob)
    return head


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    hd = convert(sys.argv[1])
    print(f"{OUT}: {len(hd)} parts, {sum(p['nf'] for p in hd)} faces, {os.path.getsize(OUT) / 1e6:.1f} MB")
