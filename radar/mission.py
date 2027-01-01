"""Fly the radar over the valley, track the traffic, score it against the truth and save the replay.

    .venv/bin/python -m radar.mission          # about three minutes on four cores
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")             # the parallelism is across dwells
import argparse
import base64
import gzip
import json
from multiprocessing import get_context

import numpy as np

from .gmti.process import Stap, bin_speed, conventional, detect, measure, pulse_compress
from .track import Geometry, Tracker, wrap
from .valley import ARENA, BEAMS, RADAR, Valley, clutter_scene, fly, raw_echo, receive_array

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PFA = 1e-5
MIN_GROUND_SPEED = 1.5        # m/s; slower returns are treated as buildings or terrain
_W = {}


def _init(poses, seed):
    _W.update(valley=Valley(), poses=poses, seed=seed)
    _W["array"], _W["T"] = receive_array()


def merge(dets):
    """A strong car also appears in other beams, at the wrong angle. Keep its strongest return only."""
    keep = []
    for d in sorted(dets, key=lambda d: -d.snr):
        if all(abs(d.r - k.r) > 30 or abs(d.v_close - k.v_close) > 1.2 for k in keep):
            keep.append(d)
    return keep


def scan(i):
    """One sweep of all beams from the aircraft's position at second i."""
    V, pose, array, T = _W["valley"], dict(_W["poses"][i]), _W["array"], _W["T"]
    pose["clutter"] = clutter_scene(V, pose)
    geo, dets, maps = Geometry(V, pose), [], {}
    cells = dict(conventional=[], stap=[])
    for b, u0 in enumerate(BEAMS):
        cube = pulse_compress(RADAR, raw_echo(V, pose, i, u0, array, np.random.default_rng([_W["seed"], i, b])))
        stap = Stap(RADAR, T, array.alive)
        p = stap.run(cube, u0)
        dets += measure(RADAR, stap, p, detect(RADAR, p, PFA), u0)
        maps[b] = (conventional(RADAR, cube, T, array.alive, u0), p)
        for name, m in zip(cells, maps[b]):
            cells[name] += [(RADAR.ranges[l], float(bin_speed(RADAR, k))) for l, k in detect(RADAR, m, PFA)]
    strong = merge(dets)
    movers = [d for d in strong if abs(geo.ground_speed(d.r, d.u, d.v_close)) > MIN_GROUND_SPEED]
    cars = truth(V, pose, i)
    near = lambda c, r, v: abs(r - c[3]) < 30 and abs(wrap(v - (pose["v"] @ (c[0] - pose["p"]) / c[3] - c[5]))) < 1.5
    found = {k: [sum(any(near(c, *q) for q in x) for c in cars if c[2]), sum(not any(near(c, *q) for c in cars) for q in x)]
             for k, x in cells.items()}
    return dict(raw=len(dets), merged=len(strong), dets=movers, truth=cars, found=found, **show_map(maps, pose, V, i))


def truth(V, pose, t):
    """Every car, and whether the radar could reasonably see it: in the swath, in line of sight and moving radially."""
    out, nose = [], pose["R"][:, 0]
    for q, v in V.cars_at(t):
        d = q - pose["p"]
        r = np.linalg.norm(d)
        x = d / r
        u, radial = x @ nose, v @ x
        ok = (RADAR.ranges[0] + 50 < r < RADAR.ranges[-1] - 50 and abs(u) < BEAMS[-1] + 0.05 and x @ pose["R"][:, 1] > 0
              and abs(radial) > 3 and V.visible(pose["p"], q))
        out.append((q, v, bool(ok), float(r), float(u), float(radial)))
    return out


def show_map(maps, pose, V, t):
    """Range-speed maps of the beam with the most visible cars, as 8-bit dB for the viewer."""
    cars = [c for c in truth(V, pose, t) if c[2]]
    b = int(np.argmax([sum(abs(c[4] - u0) < 0.05 for c in cars) for u0 in BEAMS]))
    pics = []
    for p in maps[b]:
        db = np.fft.fftshift(10 * np.log10(p / np.median(p)), 1)
        db = db.reshape(RADAR.n_gate // 2, 2, -1).max(1)
        pics.append(np.clip((db - 6) * 8, 0, 255).astype(np.uint8))
    return dict(beam=b, maps=pics)


def score(scans, tracks):
    """Match confirmed tracks to cars within 120 m, one to one by distance."""
    err, seen, could, false, total = [], 0, 0, 0, 0
    for s, tr in zip(scans, tracks):
        cars = s["truth"]
        pairs = sorted((np.hypot(*(t["x"][:2] - c[0][:2])), i, j) for i, t in enumerate(tr) for j, c in enumerate(cars))
        ti, cj = set(), set()
        for d, i, j in pairs:
            if d < 120 and i not in ti and j not in cj:
                ti.add(i), cj.add(j), err.append(d)
        could += sum(c[2] for c in cars)
        seen += sum(c[2] and j in cj for j, c in enumerate(cars))
        total += len(tr)
        false += len(tr) - len(ti)
    first = {k: [sum(s["found"][k][j] for s in scans) for j in (0, 1)] for k in ("conventional", "stap")}
    return dict(seconds=len(scans), cars=len(scans[0]["truth"]), car_seconds_visible=could,
                tracked_when_visible=seen / max(could, 1), position_rmse_m=float(np.sqrt(np.mean(np.square(err)))) if err else None,
                position_median_m=float(np.median(err)) if err else None, tracks_matching_no_car=false / max(total, 1),
                detected_per_look={k: v[0] / max(could, 1) for k, v in first.items()},
                other_detections_per_scan={k: v[1] / len(scans) for k, v in first.items()},
                detections_all_beams=sum(s["raw"] for s in scans) / len(scans),
                after_beam_merge=sum(s["merged"] for s in scans) / len(scans),
                moving=sum(len(s["dets"]) for s in scans) / len(scans))


def run(seconds=100, seed=1, workers=None):
    """Fly and process. Returns (valley, poses, scans, tracks)."""
    poses = fly(seconds)
    with get_context("spawn").Pool(workers or min(4, os.cpu_count() or 1), _init, (poses, seed)) as pool:
        scans = pool.map(scan, range(seconds), chunksize=2)
    V, tracker, tracks = Valley(), Tracker(), []
    for s, pose in zip(scans, poses):
        tracks.append([dict(id=t.id, x=t.x.copy(), sigma=float(np.sqrt(np.linalg.eigvalsh(t.P[:2, :2])[-1])), coast=t.misses)
                       for t in tracker.step(s["dets"], Geometry(V, pose))])
    return V, poses, scans, tracks


def roads():
    with open(ARENA) as f:
        return [dict(points=r["points"], width=r["width"]) for r in json.load(f)["terrain"]["roads"]]


def pack(V, poses, scans, tracks, result):
    """Everything the viewer needs, in one file."""
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    k = 2
    rnd = lambda x, n=1: [round(float(v), n) for v in x]
    frames = []
    for pose, s, tr in zip(poses, scans, tracks):
        geo = Geometry(V, pose)
        where = [geo.locate(d.r, d.u) for d in s["dets"]]
        frames.append(dict(
            p=rnd(pose["p"]), nose=rnd(pose["R"][:, 0], 4), right=rnd(pose["R"][:, 1], 4), beam=s["beam"],
            dets=[[*rnd(q), round(float(V.height(*q)), 1)] for q in where],
            cars=[[*rnd(c[0][:2]), round(-c[0][2], 1), int(c[2])] for c in s["truth"]],
            tracks=[[t["id"], *rnd(t["x"]), round(float(V.height(*t["x"][:2])), 1), round(t["sigma"], 1), t["coast"]] for t in tr],
            maps=[b64(m) for m in s["maps"]]))
    return dict(result=result, beams=rnd(BEAMS, 3), ranges=[RADAR.ranges[0], RADAR.ranges[-1]], speed=RADAR.v_platform,
                map_shape=list(scans[0]["maps"][0].shape), frames=frames,
                terrain=dict(n=len(V.ground[::k]), half=V.half, names=V.names, ground=b64((V.ground[::k, ::k] * 10).astype(np.int16)),
                             canopy=b64((V.canopy[::k, ::k] * 10).clip(0, 255).astype(np.uint8)), surface=b64(V.surface[::k, ::k].astype(np.uint8)),
                             variant=b64(V.variant[::k, ::k].astype(np.uint8))),
                roads=roads(),
                buildings=[[*rnd(b[:2]), round(-b[2], 1), *rnd(s)] for b, s in zip(V.buildings, V.building_size)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    out = run(a.seconds, a.seed)
    result = dict(score(out[2], out[3]), seed=a.seed)
    print(json.dumps(result, indent=1))
    if not a.no_save:
        os.makedirs(DATA, exist_ok=True)
        with gzip.GzipFile(os.path.join(DATA, "mission.json.gz"), "wb", mtime=0) as f:
            f.write(json.dumps(pack(*out, result), separators=(",", ":")).encode())
        with open(os.path.join(DATA, "result.json"), "w") as f:
            f.write(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
