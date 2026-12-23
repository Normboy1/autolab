#!/usr/bin/env python3
"""Make YOLO training data for gate detection from the simulator: detect, segment and pose labels.

    PYTHONPATH=python .venv/bin/python tools/make_gate_dataset.py --out datasets/gates --n 3000

Renders the onboard camera (640x360, the AIGP camera's intrinsics and 20 deg uptilt) from
poses sampled around the gates of the race tracks: mostly in front of a gate, looking
roughly at it, with the roll, pitch and yaw a racing drone has, plus some random poses.
Every gate in view is labelled from geometry, and a gate counts as visible only where the
depth image agrees with its frame (so gates hidden behind others are not labelled):

  detect/   class 0 "gate", box = outer frame
  pose/     the same box + 4 keypoints = corners of the opening, TL TR BR BL (kpt_shape [4, 3],
            flip_idx [1, 0, 3, 2]); off-image corners get visibility 0
  segment/  polygon = the outer frame (filled quad, clipped to the image)

Each folder is an Ultralytics dataset (data.yaml, images/ and labels/ with train/ and val/;
the images are shared through hard links). Train with e.g.

    yolo pose train data=datasets/gates/pose/data.yaml model=yolo11n-pose.pt imgsz=640 epochs=40
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
os.environ.setdefault("AEROSIM_DATA", os.path.join(ROOT, "data"))

from aerosim.aigp import spec  # noqa: E402
from aerosim.aigp.env import AigpRaceEnv  # noqa: E402
from aerosim.aigp.vision import _order  # noqa: E402

TRACKS = {"vq2": ("tracks/aigp_vq2_style.json", "scenarios/racing_aigp_vq.json"),
          "pq": ("tracks/aigp_pq_hall.json", "scenarios/racing_aigp_pq.json"),
          "circuit": ("tracks/aigp_circuit.json", "scenarios/racing_aigp.json"),
          "oval": ("tracks/training_oval.json", "scenarios/racing_aigp.json")}
W, H = spec.WIDTH, spec.HEIGHT
HFOV = math.degrees(2 * math.atan(W / 2 / spec.FX))


def project(P_world, p, R_wb):
    cam = (P_world - p) @ R_wb @ spec.camera_to_body()
    z = cam[:, 2]
    uv = np.column_stack([spec.FX * cam[:, 0] / np.maximum(z, 1e-6) + spec.CX,
                          spec.FY * cam[:, 1] / np.maximum(z, 1e-6) + spec.CY])
    return uv, z


def frame_points(g, n=10):
    """Points on the middle of the four frame bars (world)."""
    a, b = g.corners(False), g.corners(True)
    mid = (a + b) / 2
    pts = []
    for i in range(4):
        p0, p1 = mid[i], mid[(i + 1) % 4]
        pts += [p0 + (p1 - p0) * t for t in np.linspace(0, 1, n, endpoint=False)]
    return np.array(pts)


def visible_fraction(g, p, R, depth):
    uv, z = project(frame_points(g), p, R)
    ok = (z > 0.3) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    if ok.sum() < 4:
        return 0.0, int(ok.sum())
    u, v = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
    seen = (z[ok] - depth[v, u]) < 0.4
    return float(seen.mean()), int(seen.sum())


def clip_poly(poly):
    rect = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    area, inter = cv2.intersectConvexConvex(poly.astype(np.float32), rect)
    return (inter.reshape(-1, 2) if inter is not None and area > 0 else None), float(area)


def sample_pose(rng, gates):
    g = gates[rng.integers(len(gates))]
    c, n = np.asarray(g.center, float), np.asarray(g.normal, float)
    if rng.random() < 0.08:                                      # anywhere near the course
        p = c + np.array([rng.normal(0, 12), rng.normal(0, 12), 0.0])
        yaw = rng.uniform(-math.pi, math.pi)
    else:                                                        # approaching a gate
        d = rng.uniform(1.2, 22.0)
        side = np.array([-n[1], n[0], 0.0])
        p = c - n * d + side * rng.normal(0, 0.10 * d + 0.4)
        to = c - p
        yaw = math.atan2(to[1], to[0]) + rng.normal(0, math.radians(15))
    p[2] = -float(np.clip(-c[2] + rng.normal(0, 1.0), 0.3, 9.0))     # NED: altitude up
    roll = rng.normal(0, math.radians(18))
    pitch = rng.normal(math.radians(-12), math.radians(14))         # nose down while flying
    R = spec.euler_to_R(roll, pitch, yaw) if hasattr(spec, "euler_to_R") else None
    q = spec.R_to_quat(R)
    return p, R, q


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "datasets", "gates"))
    ap.add_argument("--n", type=int, default=3000, help="images")
    ap.add_argument("--tracks", default="vq2,pq,circuit,oval")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-visible", type=float, default=0.35, help="share of the frame the depth must confirm")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    tracks = a.tracks.split(",")
    tasks = ("detect", "pose", "segment")
    for t in tasks:
        for split in ("train", "val"):
            os.makedirs(os.path.join(a.out, t, "labels", split), exist_ok=True)
            os.makedirs(os.path.join(a.out, t, "images", split), exist_ok=True)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)

    envs = {}
    stats = {"images": 0, "labels": 0, "empty": 0}
    per = a.n // len(tracks)
    idx = 0
    for tname in tracks:
        tr, sc = TRACKS[tname]
        env = AigpRaceEnv(track=os.path.join(ROOT, "data", tr), scenario=sc, image_mode="none", randomize=False, seed=a.seed)
        env.reset(seed=a.seed)
        envs[tname] = env
        gates = spec.load_gates(env.track)
        for _ in range(per if tname != tracks[-1] else a.n - idx):
            p, R, q = sample_pose(rng, gates)
            cam = env.sim.render_view(p.tolist(), q.tolist(), W, H, HFOV, spec.UPTILT_DEG, 100.0)
            rgb, depth = np.asarray(cam["rgb"], np.uint8), np.asarray(cam["depth"], float)
            rows = {t: [] for t in tasks}
            for g in gates:
                outer, zo = project(g.corners(True), p, R)
                inner, zi = project(g.corners(False), p, R)
                if np.any(zo <= 0.3) or np.any(zi <= 0.3):
                    continue
                view = np.asarray(g.center) - p
                if abs(float(view @ g.normal)) < 0.3 * np.linalg.norm(view):    # edge-on: no opening to see
                    continue
                frac, nvis = visible_fraction(g, p, R, depth)
                if frac < a.min_visible or nvis < 4:
                    continue
                clipped, carea = clip_poly(outer)
                full = abs(cv2.contourArea(outer.astype(np.float32)))
                if clipped is None or full <= 0 or carea / full < 0.3:
                    continue
                x1, y1 = clipped.min(0)
                x2, y2 = clipped.max(0)
                if x2 - x1 < 6 or y2 - y1 < 6:
                    continue
                box = f"{(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
                rows["detect"].append(f"0 {box}")
                kp = _order(inner)
                kps = []
                for u, v in kp:
                    vis = 2 if (0 <= u < W and 0 <= v < H) else 0
                    kps.append(f"{u / W:.6f} {v / H:.6f} {vis}" if vis else "0 0 0")
                rows["pose"].append(f"0 {box} " + " ".join(kps))
                rows["segment"].append("0 " + " ".join(f"{u / W:.6f} {v / H:.6f}" for u, v in clipped))
            split = "val" if rng.random() < a.val else "train"
            name = f"{tname}_{idx:05d}"
            img_path = os.path.join(a.out, "images", name + ".jpg")
            cv2.imwrite(img_path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            for t in tasks:
                link = os.path.join(a.out, t, "images", split, name + ".jpg")
                if os.path.exists(link):
                    os.remove(link)
                os.link(img_path, link)
                with open(os.path.join(a.out, t, "labels", split, name + ".txt"), "w") as f:
                    f.write("\n".join(rows[t]) + ("\n" if rows[t] else ""))
            stats["images"] += 1
            stats["labels"] += len(rows["detect"])
            stats["empty"] += not rows["detect"]
            idx += 1
            if idx % 250 == 0:
                print(f"{idx}/{a.n} images, {stats['labels']} gates", flush=True)

    for t in tasks:
        y = {"path": os.path.abspath(os.path.join(a.out, t)), "train": "images/train", "val": "images/val",
             "names": {0: "gate"}}
        if t == "pose":
            y["kpt_shape"] = [4, 3]
            y["flip_idx"] = [1, 0, 3, 2]
        with open(os.path.join(a.out, t, "data.yaml"), "w") as f:
            for k, v in y.items():
                f.write(f"{k}: {json.dumps(v)}\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
