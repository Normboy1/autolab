"""Camera-only autonomous surveillance: data, training, missions.

    PYTHONPATH=python .venv/bin/python tools/surveil.py dataset --n 6000          # onboard frames + YOLO labels
    PYTHONPATH=python .venv/bin/python tools/surveil.py train-detector            # YOLO11n on them
    PYTHONPATH=python .venv/bin/python tools/surveil.py train-policy              # DAgger: camera-only tracker
    PYTHONPATH=python .venv/bin/python tools/surveil.py fly --airframe stork --mission patrol
    PYTHONPATH=python .venv/bin/python tools/surveil.py fly --airframe stork_vtol --mission follow
    PYTHONPATH=python .venv/bin/python tools/surveil.py fly --airframe stork --mission track

Missions (both airframes): patrol = search pattern, log and map every detection;
follow = patrol until a person or vehicle is found, then keep it in view;
track = find a moving car on the road and stay with it.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import aerosim  # noqa: E402
from aerosim.surveillance.camera import Camera, euler_quat, labels_from_seg  # noqa: E402
from aerosim.surveillance.targets import CLASSES, TargetWorld  # noqa: E402

SECTOR = ((-1000.0, 50.0), (-1150.0, -250.0))      # (n range, e range) of the surveillance sector
WEATHERS = ("calm", "calm", "breezy", "windy", "dusk")


def world_sim(weather="calm", seed=1, vehicle="vehicles/stork.json", pos=(-560.0, -860.0)):
    sim = aerosim.Simulation()
    sim.load_scenario_json(json.dumps({
        "name": "surveillance", "mode": "general", "physics_rate": 500, "log_rate": 20, "seed": seed,
        "environment": "arenas/open_world.json", "weather": {"preset": weather},
        "vehicles": [{"config": vehicle, "name": "uav", "position": [pos[0], pos[1], 0.0], "yaw_deg": 0.0,
                      "mode": "manual", "airborne": True, "altitude_agl": 80, "velocity": [15, 0, 0]}]}))
    return sim


# ----------------------------------------------------------------------------- dataset
_D = {}


def _ds_init(seed, weather):
    _D["sim"] = world_sim(weather, seed)
    _D["world"] = TargetWorld(_D["sim"], seed=seed, cars_per_road=4, people_scale=1.4)
    _D["cam"] = Camera()
    _D["rng"] = np.random.default_rng(seed + 1000)


def sample_pose(rng, world, cam):
    """A body pose a surveillance UAV could have, mostly with a target somewhere in the frame."""
    m = cam.m
    if rng.random() < 0.7:                    # gimbal: any pan, tilt 15-85 deg, zoom 18-50 deg
        m.azimuth_deg = float(rng.uniform(-180, 180))
        m.depression_deg = float(rng.uniform(15, 85))
        m.hfov_deg = float(rng.uniform(18, 50))
    else:                                     # the fixed side camera of the first frames
        m.azimuth_deg, m.depression_deg, m.hfov_deg = -90.0, 35.0, 40.0
    phi = math.radians(rng.uniform(-35, 12))
    th = math.radians(rng.uniform(-8, 12))
    psi = rng.uniform(-math.pi, math.pi)
    q = euler_quat(phi, th, psi)
    if rng.random() < 0.82:
        k = int(rng.integers(len(world.targets)))
        tgt = world.centroid3(k)
        u0, v0 = rng.uniform(0.04, 0.96) * m.width, rng.uniform(0.04, 0.96) * m.height
        _, d = cam.ray(u0, v0, np.zeros(3), q)
        if d[2] < 0.12:
            return None
        h_rel = rng.uniform(25, 130)
        pos = tgt - d * (h_rel / d[2])
    else:
        n = rng.uniform(*SECTOR[0]); e = rng.uniform(*SECTOR[1])
        pos = np.array([n, e, -(world.ground(n, e) + rng.uniform(25, 130))])
    agl = -pos[2] - world.ground(pos[0], pos[1])
    if agl < 15 or agl > 160:
        return None
    return pos, q


def _ds_job(job):
    import cv2
    i, split, out = job
    sim, world, cam, rng = _D["sim"], _D["world"], _D["cam"], _D["rng"]
    world.update(float(rng.uniform(0.5, 4.0)))
    pose = None
    while pose is None:
        pose = sample_pose(rng, world, cam)
    r = cam.render(sim, *pose)
    labs = labels_from_seg(r["seg"], world, min_pixels=6)
    W, H = cam.m.width, cam.m.height
    lines = []
    for k, kind, x0, y0, x1, y1, n in labs:
        if (x1 - x0) < 3 or (y1 - y0) < 4:
            continue
        lines.append(f"{CLASSES.index(kind)} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    name = f"{i:06d}"
    cv2.imwrite(os.path.join(out, "images", split, name + ".jpg"), r["rgb"][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    open(os.path.join(out, "labels", split, name + ".txt"), "w").write("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def dataset(args):
    out = os.path.abspath(args.out)
    for s in ("train", "val"):
        os.makedirs(os.path.join(out, "images", s), exist_ok=True)
        os.makedirs(os.path.join(out, "labels", s), exist_ok=True)
    n_val = max(50, args.n // 10)
    rng = np.random.default_rng(0)
    order = rng.permutation(args.n)                      # val frames spread over every shard
    jobs = [(int(i) + args.start, "val" if i < n_val else "train", out) for i in order]
    per = (len(jobs) + args.workers - 1) // args.workers
    t0 = time.time()
    total = 0
    # one pool per weather/seed shard so every worker has its own world
    shards = [jobs[w * per:(w + 1) * per] for w in range(args.workers)]
    procs = []
    q = mp.get_context("spawn").Queue()
    for w, sh in enumerate(shards):
        p = mp.get_context("spawn").Process(target=_shard, args=(sh, 100 + w + args.start, WEATHERS[w % len(WEATHERS)], q))
        p.start()
        procs.append(p)
    done = 0
    while done < len(procs):
        msg = q.get()
        if msg == "done":
            done += 1
        else:
            total += msg
    for p in procs:
        p.join()
    yaml = (f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n" +
            "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    open(os.path.join(out, "data.yaml"), "w").write(yaml)
    print(f"{args.n} frames, {total} boxes in {time.time() - t0:.0f} s -> {out}")


def _shard(jobs, seed, weather, q):
    _ds_init(seed, weather)
    n = 0
    for j in jobs:
        n += _ds_job(j)
    q.put(n)
    q.put("done")


def train_detector(args):
    from ultralytics import YOLO
    m = YOLO(args.model)
    m.train(data=os.path.join(os.path.abspath(args.data), "data.yaml"), imgsz=640, epochs=args.epochs, batch=16,
            device="mps", project=os.path.join(ROOT, "runs", "surveil"), name="detector", exist_ok=True,
            mosaic=1.0, fliplr=0.5, hsv_v=0.5, degrees=10, scale=0.4, close_mosaic=5, patience=15, plots=True,
            workers=4, verbose=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dataset")
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--out", default=os.path.join(ROOT, "datasets", "surveil"))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    p.add_argument("--start", type=int, default=0, help="first frame index (append to an existing set)")
    p = sub.add_parser("train-detector")
    p.add_argument("--data", default=os.path.join(ROOT, "datasets", "surveil"))
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    {"dataset": dataset, "train-detector": train_detector}[a.cmd](a)


if __name__ == "__main__":
    main()
