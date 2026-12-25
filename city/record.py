"""Record a drive to MP4: top-down lidar view + both forward cameras + the driver's state.

    .venv/bin/python -m city.record --route 1 --seed 0 --out runs/city/drive.mp4
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402

from .camera import CameraRig  # noqa: E402
from .driver import ModularDriver  # noqa: E402
from .lidar import BUILDING, GROUND  # noqa: E402
from .referee import Referee  # noqa: E402
from .roadmap import RoadMap  # noqa: E402
from .scenarios import random_route  # noqa: E402
from .world import World, signal_state  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIGHT = {"G": "#2ecc71", "Y": "#f1c40f", "R": "#e74c3c"}


def _rect(pos, h, L, W):
    c, s = math.cos(h), math.sin(h)
    loc = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
    return pos + loc @ np.array([[c, s], [-s, c]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cars", type=int, default=45)
    ap.add_argument("--speedup", type=float, default=2.0)
    ap.add_argument("--max-time", type=float, default=240.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "city", "drive.mp4"))
    a = ap.parse_args()

    rmap = RoadMap.load()
    rng = np.random.default_rng(a.seed)
    for _ in range(a.route + 1):
        start, goal = random_route(rmap, rng)
    world = World(rmap, n_cars=a.cars, seed=a.seed * 1000 + a.route)
    dt = 0.05
    for _ in range(int(20 / dt)):
        world.step(dt)
    world.spawn_ego(start, 5.0)
    drv = ModularDriver(world, goal)
    ref = Referee(world, drv.path)
    rig = CameraRig(rmap)
    t0 = world.t

    fig = plt.figure(figsize=(16, 9), dpi=80, facecolor="#111")
    ax = fig.add_axes([0.01, 0.02, 0.55, 0.96])
    axw = fig.add_axes([0.575, 0.52, 0.415, 0.44])
    axn = fig.add_axes([0.575, 0.16, 0.415, 0.33])
    axt = fig.add_axes([0.575, 0.01, 0.415, 0.14])
    for x in (ax, axw, axn, axt):
        x.set_facecolor("#111")
        x.set_xticks([]), x.set_yticks([])
        for sp in x.spines.values():
            sp.set_color("#333")
    bpolys = [b.poly for b in rmap.buildings]
    lanes = [ln.pts for ln in rmap.lanes]

    tmp = tempfile.mkdtemp(prefix="cityrec_")
    frame = 0
    every = int(round(0.1 / dt))                    # a frame every 0.1 s of sim time
    step = 0
    while world.t - t0 < a.max_time:
        steer, acc = drv.act(dt)
        world.step(dt, steer, acc)
        ref.step(dt)
        step += 1
        if step % every == 0:
            e = world.ego
            c = e.pos
            R = 45.0
            ax.clear()
            ax.set_facecolor("#16181c")
            ax.add_collection(PolyCollection([p for p in bpolys if np.min(np.abs(p - c)) < R + 60],
                                             facecolor="#2b2f36", edgecolor="#3a3f48", lw=0.5))
            ax.add_collection(LineCollection(lanes, colors="#3d4450", lw=7, capstyle="butt", zorder=1))
            ax.plot(*drv.path.pts.T, color="#3fa7ff", lw=2, alpha=0.6, zorder=2)
            for st in drv.path.stops:
                ln = rmap.lanes[st.lane]
                if st.control == "signal":
                    p = drv.path.at(st.s)
                    if np.hypot(*(p - c)) < R + 10:
                        ax.plot(*p, "s", ms=9, color=LIGHT[signal_state(rmap, st.lane, world.t)], zorder=6)
                elif np.hypot(*(drv.path.at(st.s) - c)) < R + 10:
                    ax.plot(*drv.path.at(st.s), "8", ms=9, color="#c0392b", zorder=6)
            sc = drv.scan
            if sc is not None:
                P, lab = sc["world"], sc["label"]
                g = lab == GROUND
                ax.scatter(P[g, 0], P[g, 1], s=0.3, c="#4b5563", zorder=3, lw=0)
                ng = ~g
                ax.scatter(P[ng, 0], P[ng, 1], s=1.2, c=np.clip(P[ng, 2], 0, 6), cmap="turbo", vmin=0, vmax=6,
                           zorder=4, lw=0)
            for act in world.actors():
                if np.hypot(*(act["pos"] - c)) > R + 10:
                    continue
                if act["kind"] == "car":
                    ax.add_patch(plt.Polygon(_rect(act["pos"], act["heading"], 4.6, 1.85), fc="none",
                                             ec="#9aa3ad", lw=0.8, ls="--", zorder=5))
                else:
                    ax.add_patch(plt.Circle(act["pos"], 0.35, fc="none", ec="#9aa3ad", lw=0.8, zorder=5))
            for tr in drv.tracks:
                col = "#ff9f43" if tr.cls == "car" else ("#ff4dd2" if tr.cls == "ped" else "#feca57")
                ax.add_patch(plt.Polygon(_rect(tr.pos, tr.heading, max(tr.length, 0.6), max(tr.width, 0.6)),
                                         fc=col, alpha=0.35, ec=col, lw=1.2, zorder=7))
                if np.hypot(*tr.vel) > 0.5:
                    ax.arrow(*tr.pos, *(tr.vel * 1.0), color=col, width=0.08, head_width=0.6, zorder=8)
            ax.add_patch(plt.Polygon(e.corners(), fc="#3fa7ff", ec="white", lw=1.5, zorder=9))
            ax.set_xlim(c[0] - R, c[0] + R)
            ax.set_ylim(c[1] - R * 0.96 / 0.55 * 9 / 16 * 0.55 / 0.96 * 1.0, c[1] + R)
            ax.set_aspect("equal", adjustable="datalim")
            ax.set_xticks([]), ax.set_yticks([])
            ax.text(0.015, 0.985, "LIDAR VIEW  (VLP-16, tracked objects filled, ground truth dashed)",
                    transform=ax.transAxes, color="#ddd", fontsize=11, va="top", family="monospace")
            ax.text(0.015, 0.02, "Downtown Ann Arbor, MI  -  map (c) OpenStreetMap contributors",
                    transform=ax.transAxes, color="#888", fontsize=9, family="monospace")
            wide, narrow = rig.render((e.x[0], e.x[1], e.heading), world.actors(), world.t)
            axw.clear(), axw.imshow(wide, interpolation="nearest"), axw.set_xticks([]), axw.set_yticks([])
            axw.set_title("WIDE CAMERA 100°", color="#ddd", fontsize=10, family="monospace", loc="left")
            axn.clear(), axn.imshow(narrow, interpolation="nearest"), axn.set_xticks([]), axn.set_yticks([])
            axn.set_title("NARROW CAMERA 30°", color="#ddd", fontsize=10, family="monospace", loc="left")
            axt.clear()
            axt.set_facecolor("#111"), axt.set_xticks([]), axt.set_yticks([])
            lim = drv.path.limit[min(drv.idx or 0, len(drv.path.limit) - 1)]
            prog = 100 * min(1.0, drv.s / drv.path.length)
            txt = (f"t {world.t - t0:6.1f} s   speed {e.speed * 2.237:5.1f} mph  (limit {lim * 2.237:4.0f})   "
                   f"steer {math.degrees(e.steer):+5.1f}°\n"
                   f"decision: {drv.reason:<26s} route {prog:5.1f}% of {drv.path.length:.0f} m\n"
                   f"tracked: {sum(t.cls == 'car' for t in drv.tracks)} cars, "
                   f"{sum(t.cls == 'ped' for t in drv.tracks)} pedestrians   "
                   f"infractions: {len(ref.events)}")
            axt.text(0.01, 0.5, txt, color="#e8e8e8", fontsize=10.5, va="center", family="monospace")
            fig.savefig(os.path.join(tmp, f"f{frame:05d}.png"), facecolor=fig.get_facecolor())
            frame += 1
        if drv.done:
            break
    fps = 10 * a.speedup
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                    os.path.join(tmp, "f%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                    "-vf", "scale=1280:-2", a.out], check=True)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    print(a.out, frame, "frames", ref.result())


if __name__ == "__main__":
    main()
