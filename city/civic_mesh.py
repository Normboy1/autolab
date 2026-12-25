"""Build the 3D Civic for the viewer from the downloaded "Honda Civic Ferio EK 2000" archive.

    .venv/bin/python -m city.civic_mesh honda-civic-ferio-ek-2000.zip

Source: https://sketchfab.com/3d-models/honda-civic-ferio-ek-2000-b0c754a1aff24e31bcf8a8df7c92d721
uploaded by Merc_TV, listed as CC Attribution. The archive is a BeamNG.drive mod whose metadata names
BeamNG as author, so its real licence is uncertain: the output stays in runs/ (git-ignored).

Keeps the stock body and interior; drops the tuning parts, engine and suspension. The game supplies the
tyres and some textures, so tyres are generated (185/60R15) and materials are plain colours.
The model is scaled uniformly so its wheelbase is the simulated car's.
Output axes (glTF): x forward, y up, z right; origin on the ground below the centre of mass.
Wheels are separate nodes (wheel_FL, FR, RL, RR) centred on their hubs, so they can roll and steer.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import struct
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from .civic import CIVIC_EK

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "city", "civic.glb")
FRONT_Y, REAR_Y, HUB_Z, TRACK_X = -1.31325, 1.2167, 0.295, 0.705     # hub centres in the mod's files
TYRE_R, TYRE_W, RIM_R = 0.3015, 0.185, 0.1905                         # 185/60R15 [m]
AXES = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float)           # mod (front -y, left +x, up z) -> glTF

SIDES = ("FL", "FR", "RL", "RR")
PARTS = ["civ_body", "civ_body_2", "civ_int", "civ_dash", "civ_steer", "civ_seats_FL", "civ_seats_FR", "civ_seats_R",
         "civ_tubs", "civ_hood", "civ_trunk", "civ_bumper_F", "civ_bumper_R", "civ_fender_L", "civ_fender_R",
         "civ_windshield", "civ_backlight", "civ_wipers", "civ_chmsl", "civ_chmsl_frame", "civ_emb", "civ_logo_trunk",
         "civ_lettering_trunk", "civ_radiator"]
PARTS += [f"civ_{p}_{s}" for p in ("door", "doorglass") for s in SIDES]
PARTS += [f"civ_{p}_{s}" for p in ("headlight", "headlightglass", "taillight", "taillightglass") for s in "LR"]

# material -> (r, g, b, alpha), metallic, roughness (linear colour)
DARK = ((0.012, 0.012, 0.013, 1), 0.0, 0.6)
LOOK = {
    "civ": ((0.60, 0.62, 0.64, 1), 0.35, 0.32),
    "civ_brushedchrome": ((0.85, 0.85, 0.85, 1), 1.0, 0.25),
    "civ_headlightchrome": ((0.9, 0.9, 0.9, 1), 1.0, 0.15),
    "civ_whitereverseframe": ((0.8, 0.8, 0.8, 1), 0.2, 0.4),
    "civ_wh": ((0.62, 0.63, 0.65, 1), 0.7, 0.35),
    "midsize_lowbeam": ((0.9, 0.9, 0.85, 1), 0.3, 0.2),
    "midsize_signal": ((0.8, 0.3, 0.03, 1), 0.0, 0.3),
    "civ_signal": ((0.8, 0.25, 0.02, 1), 0.0, 0.3),
    "civ_brake": ((0.45, 0.01, 0.01, 1), 0.0, 0.3),
    "civ_taillightframe": ((0.35, 0.0, 0.0, 1), 0.0, 0.4),
    "civ_taillightframe2": DARK,
    "civ_red": ((0.39, 0.0, 0.0, 1), 0.0, 0.5),
    "civ_taillightglass": ((0.55, 0.0, 0.0, 0.6), 0.0, 0.08),
    "civ_orangeglass": ((0.9, 0.35, 0.0, 0.6), 0.0, 0.08),
    "civ_glass": ((0.02, 0.025, 0.03, 0.45), 0.0, 0.04),
    "headlamp_glass": ((0.8, 0.85, 0.9, 0.15), 0.0, 0.03),
    "civ_leather": ((0.03, 0.03, 0.032, 1), 0.0, 0.8),
    "civ_cloth": ((0.05, 0.05, 0.055, 1), 0.0, 0.95),
    "civ_carpet": ((0.03, 0.03, 0.03, 1), 0.0, 1.0),
    "civ_paletteint": ((0.06, 0.06, 0.065, 1), 0.0, 0.8),
    "sunburst": ((0.03, 0.03, 0.03, 1), 0.2, 0.8),
    "brake_disc": ((0.35, 0.35, 0.36, 1), 0.8, 0.4),
    "tyre": ((0.018, 0.018, 0.018, 1), 0.0, 0.92),
}


def look(part, mat):
    """Name of the LOOK entry for a source material: longest matching prefix, else plain dark."""
    if part.startswith("civ_headlightglass"):
        return "headlamp_glass"
    if mat.startswith("civ_") or mat.startswith(("midsize", "sunburst")) or mat == "civ":
        hits = [k for k in LOOK if mat == k or (k != "civ" and mat.startswith(k))]
        if hits:
            return max(hits, key=len)
    return "dark"


def read_dae(path):
    """{part: {look: (vertices, normals)}} as unindexed triangles, in the mod's axes and metres."""
    with zipfile.ZipFile(path) as z:
        inner = next(n for n in z.namelist() if n.startswith("source/") and n.endswith(".zip"))
        with zipfile.ZipFile(io.BytesIO(z.read(inner))) as y:
            root = ET.fromstring(y.read(next(n for n in y.namelist() if n.endswith(".dae"))))
    ns = {"c": root.tag[1:].split("}")[0]}
    geoms = {g.get("id"): g for g in root.findall(".//c:geometry", ns)}
    want, out = set(PARTS) | {"_wheel_lf_"}, {}
    for node in root.find(".//c:visual_scene", ns):
        name = node.get("name")
        if name not in want:
            continue
        g = geoms[node.find("c:instance_geometry", ns).get("url")[1:]]
        M = np.array(node.find("c:matrix", ns).text.split(), float).reshape(4, 4)
        src = {s.get("id"): s for s in g.findall(".//c:source", ns)}

        def arr(url):
            return np.array(src[url[1:]].find("c:float_array", ns).text.split(), float).reshape(-1, 3)
        pos = arr(g.find(".//c:vertices/c:input", ns).get("source"))
        groups = {}
        for t in g.findall(".//c:triangles", ns):
            idx = t.find("c:p", ns)
            if idx is None or not idx.text:
                continue
            inp = {i.get("semantic"): (int(i.get("offset")), i.get("source")) for i in t.findall("c:input", ns)}
            I = np.array(idx.text.split(), int).reshape(-1, 1 + max(o for o, _ in inp.values()))
            V = pos[I[:, inp["VERTEX"][0]]] @ M[:3, :3].T + M[:3, 3]
            N = arr(inp["NORMAL"][1])[I[:, inp["NORMAL"][0]]] @ np.linalg.inv(M[:3, :3])
            groups.setdefault(look(name, t.get("material").removesuffix("-material")), []).append((V, N))
        out[name] = {k: tuple(np.vstack(a) for a in zip(*v)) for k, v in groups.items()}
    missing = want - set(out)
    if missing:
        raise SystemExit(f"parts missing from the archive: {sorted(missing)}")
    return out


def tyre(scale, n=48):
    """A lathed tyre about the x axis, in the mod's units."""
    w, r0, r1 = TYRE_W / 2 / scale, RIM_R * 0.97 / scale, TYRE_R / scale
    prof = np.array([[-0.80 * w, r0], [-w, r0 + 0.35 * (r1 - r0)], [-w, r0 + 0.7 * (r1 - r0)], [-0.82 * w, r1 * 0.985],
                     [-0.6 * w, r1], [0.6 * w, r1], [0.82 * w, r1 * 0.985], [w, r0 + 0.7 * (r1 - r0)],
                     [w, r0 + 0.35 * (r1 - r0)], [0.80 * w, r0]])
    d = np.gradient(prof, axis=0)
    pn = np.c_[-d[:, 1], d[:, 0]]
    pn /= np.linalg.norm(pn, axis=1, keepdims=True)
    a = np.linspace(0, 2 * np.pi, n + 1)

    def ring(q):
        return np.stack([np.repeat(q[:, :1], n + 1, 1), q[:, 1:] * np.cos(a), q[:, 1:] * np.sin(a)], -1)
    P, N = ring(prof), ring(pn)
    quad = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]
    k, n1 = len(prof) - 1, n
    pick = [(slice(i, i + k), slice(j, j + n1)) for i, j in quad]
    V = np.stack([P[p] for p in pick], 2).reshape(-1, 3)
    NN = np.stack([N[p] for p in pick], 2).reshape(-1, 3)
    return V, NN


def brake_disc(scale, r=0.13, x=0.0, n=40):
    """A plain disc facing outward, behind the spokes (the game supplies the real brakes)."""
    a = np.linspace(0, 2 * np.pi, n + 1)
    rim = np.c_[np.full(n + 1, x), r * np.cos(a), r * np.sin(a)] / scale
    V = np.stack([np.tile([x / scale, 0, 0], (n, 1)), rim[:-1], rim[1:]], 1).reshape(-1, 3)
    return V, np.tile([1.0, 0, 0], (len(V), 1))


def orient(V, N):
    """Wind every triangle to agree with its normals."""
    V, N = V.reshape(-1, 3, 3).copy(), N.reshape(-1, 3, 3).copy()
    bad = np.einsum("ij,ij->i", np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), N.sum(1)) < 0
    V[bad], N[bad] = V[bad][:, ::-1], N[bad][:, ::-1]
    return V.reshape(-1, 3), N.reshape(-1, 3)


def write_glb(path, nodes):
    """nodes: [(name, translation, {look: (V, N)})], already in output axes."""
    names = sorted({m for _, _, g in nodes for m in g})
    blob, views, acc = bytearray(), [], []

    def add(a, target, ctype, kind, **kw):
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=a.nbytes, target=target))
        blob.extend(a.tobytes())
        acc.append(dict(bufferView=len(views) - 1, componentType=ctype, count=len(a), type=kind, **kw))
        return len(acc) - 1
    J = dict(asset=dict(version="2.0", generator="autolab city.civic_mesh",
                        copyright="Honda Civic Ferio EK 2000 by Merc_TV (Sketchfab), listed CC BY 4.0; modified"),
             scene=0, scenes=[dict(nodes=list(range(len(nodes))))], nodes=[], meshes=[], materials=[])
    for m in names:
        col, metal, rough = LOOK.get(m, DARK)
        d = dict(name=m, doubleSided=True, pbrMetallicRoughness=dict(
            baseColorFactor=col, metallicFactor=metal, roughnessFactor=rough))
        if col[3] < 1:
            d["alphaMode"] = "BLEND"
        J["materials"].append(d)
    tris = 0
    for name, T, groups in nodes:
        prims = []
        for m, (V, N) in groups.items():
            V, N = orient(V, N)
            N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
            tris += len(V) // 3
            u, inv = np.unique(np.c_[V.round(5), N.round(3)].astype("<f4"), axis=0, return_inverse=True)
            p, q = np.ascontiguousarray(u[:, :3]), np.ascontiguousarray(u[:, 3:])
            prims.append(dict(material=names.index(m), attributes=dict(
                POSITION=add(p, 34962, 5126, "VEC3", min=p.min(0).tolist(), max=p.max(0).tolist()),
                NORMAL=add(q, 34962, 5126, "VEC3")),
                indices=add(inv.ravel().astype("<u4"), 34963, 5125, "SCALAR")))
        J["meshes"].append(dict(name=name, primitives=prims))
        J["nodes"].append(dict(name=name, mesh=len(J["meshes"]) - 1, translation=[float(t) for t in T]))
    J.update(bufferViews=views, accessors=acc, buffers=[dict(byteLength=len(blob))])
    js = json.dumps(J).encode()
    js += b" " * (-len(js) % 4)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(blob)))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    return tris


def build(archive, out=OUT):
    parts = read_dae(archive)
    scale = CIVIC_EK.wheelbase / (REAR_Y - FRONT_Y)
    ground = HUB_Z - TYRE_R / scale
    cog = np.array([0.0, FRONT_Y + CIVIC_EK.a / scale, ground])

    def conv(V, N, origin):
        return (V - origin) @ AXES.T * scale, N @ AXES.T
    wheel = parts.pop("_wheel_lf_")
    body = {}
    for g in parts.values():
        for m, vn in g.items():
            body.setdefault(m, []).append(vn)
    body = {m: conv(*(np.vstack(a) for a in zip(*v)), cog) for m, v in body.items()}
    allw = np.vstack([v for v, _ in wheel.values()])
    mid = (allw.min(0) + allw.max(0)) / 2
    # The wheel mesh faces outward on the left (+x); the right side is the same wheel turned half round.
    face = {m: (v - mid, n) for m, (v, n) in wheel.items()}
    face["tyre"] = tyre(scale)
    face["brake_disc"] = brake_disc(scale)
    face["dark"] = brake_disc(scale, r=RIM_R * 0.98, x=-0.05)
    nodes = [("body", (0, 0, 0), body)]
    for s in SIDES:
        hub = np.array([TRACK_X if s[1] == "L" else -TRACK_X, FRONT_Y if s[0] == "F" else REAR_Y, HUB_Z])
        turn = np.diag([1.0, 1, 1]) if s[1] == "L" else np.diag([-1.0, -1, 1])
        nodes.append((f"wheel_{s}", (hub - cog) @ AXES.T * scale,
                      {m: conv(v @ turn, n @ turn, 0.0) for m, (v, n) in face.items()}))
    tris = write_glb(out, nodes)
    P = np.vstack([v for v, _ in body.values()])
    size = P.max(0) - P.min(0)
    return dict(triangles=tris, scale=round(scale, 4), length=round(float(size[0]), 3), width=round(float(size[2]), 3),
                height=round(float(P[:, 1].max()), 3), wheel_mesh=(allw.max(0) - allw.min(0)).round(3).tolist(),
                mb=round(os.path.getsize(out) / 1e6, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archive")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    print(a.out, build(a.archive, a.out))
