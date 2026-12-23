"""Preview pictures for the driving environments, drawn from a real lab run (no Unreal needed).

    PYTHONPATH=python python3 tools/render_driving_previews.py --out previews/

Camera frames come from the core's CPU renderer; the map and lidar plots are matplotlib drawings
of simulation output. None of them is an Unreal Engine screenshot.
"""
import argparse
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon as MPoly  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python", "tests"))
from aerosim.driving import LidarVisionDrivingEnv, VisionDrivingEnv  # noqa: E402
from aerosim.driving.city import PAINT  # noqa: E402

BG, PANEL, FG, DIM = "#0b0d12", "#12151c", "#d6dbe3", "#7d8696"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": "#2a303b",
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM, "text.color": FG,
                     "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold", "axes.titlecolor": FG})
FOOT = "Preview drawn from AeroSim Lab output (matplotlib + core CPU camera), not an Unreal Engine screenshot"
SIG = {"red": "#ff3b30", "yellow": "#ffcc00", "green": "#34c759"}


def follow(env, v_set=9.0):
    from test_driving import follow as f
    return f(env, v_set)


def drive_to_busy_moment(env, seed, min_s=30.0, max_steps=2500):
    """Drive with the reference driver until the car is near an intersection with traffic around."""
    env.reset(seed=seed)
    best = None
    for k in range(max_steps):
        _, _, term, trunc, info = env.step(follow(env))
        s, _ = env._progress()
        nxt = env._next_stop(s)
        c = env.car
        ahead = 0
        for a in env.traffic.cars:
            dn, de = a.n - c.n, a.e - c.e
            x = math.cos(c.yaw) * dn + math.sin(c.yaw) * de
            y = -math.sin(c.yaw) * dn + math.cos(c.yaw) * de
            ahead += 8 < x < 40 and abs(y) < 6.0
        if s > min_s and nxt is not None and 10 < nxt[0] - s < 40 and ahead >= 1 and c.speed > 1:
            return True
        if term or trunc:
            break
    return False


def city_map(env, ax, title):
    city = env.city
    for p in city.paint:
        k = p["kind"]
        if k in (PAINT["crosswalk"],):
            col = "#cfcfc8"
        else:
            col = np.clip(np.array(p["color"]) ** (1 / 2.2), 0, 1)
        poly = np.array(p["polygon"])
        ax.add_patch(MPoly(poly[:, ::-1], closed=True, fc=col, ec="none", zorder=1 + p["layer"] * 0.1))
    for o in city.objects:
        if not o["name"].startswith("building"):
            if o["name"] == "tree_crown":
                ax.add_patch(plt.Circle((o["position"][1], o["position"][0]), o["size"][0] / 2, color="#2f6b2a", zorder=3, alpha=0.8))
            continue
        n, e = o["position"][0], o["position"][1]
        ln, le = o["size"][0] / 2, o["size"][1] / 2
        h = o["size"][2]
        col = plt.cm.bone(0.25 + 0.6 * min(h, 60) / 60)
        ax.add_patch(MPoly([[e - le, n - ln], [e + le, n - ln], [e + le, n + ln], [e - le, n + ln]], fc=col, ec="#20242c", lw=0.4, zorder=3))
    R = env.route.p
    ax.plot(R[:, 1], R[:, 0], color="#19b3ff", lw=2.2, zorder=5, label="route")
    for a in env.traffic.cars:
        ax.add_patch(MPoly(_car_poly(a.n, a.e, a.yaw, a.length, a.width), fc="#ff9f0a", ec="black", lw=0.4, zorder=6))
    for a in env.traffic.peds:
        ax.plot(a.e, a.n, "o", color="#ff375f", ms=3.2, zorder=6)
    c = env.car
    ax.add_patch(MPoly(_car_poly(c.n, c.e, c.yaw, env.car_spec.length, env.car_spec.width), fc="#ffffff", ec="#19b3ff", lw=1.2, zorder=7))
    for sh, _, _, st in env.traffic.signal_objs:
        if st:
            ax.plot(sh["head"][1], sh["head"][0], "s", color=SIG[st], ms=3.5, zorder=6)
    b = city.bounds()
    ax.set_xlim(b[2], b[3])
    ax.set_ylim(b[0], b[1])
    ax.set_aspect("equal")
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.set_title(title, fontsize=11)


def _car_poly(n, e, yaw, L, W):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for x, y in ((L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2), (-L / 2, -W / 2)):
        pts.append([e + s * x + c * y, n + c * x - s * y])
    return pts


def lidar_figure(out, seed):
    env = LidarVisionDrivingEnv(task="route", seed=seed, randomize=False, n_cars=30, n_pedestrians=30)
    drive_to_busy_moment(env, seed)
    scan = env.car.lidar(env.lidar_spec, env.intensity)
    front = np.asarray(env.car.camera("front", 640, 360)["rgb"])
    chase = env.render(640, 360)
    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.18, wspace=0.12)
    a1 = fig.add_subplot(gs[0, 0])
    a1.imshow(front)
    a1.set_title("Front camera (what the policy sees), 90 deg", fontsize=10.5)
    a1.axis("off")
    a2 = fig.add_subplot(gs[0, 1])
    a2.imshow(chase)
    a2.set_title("Chase view (for people, not in the observation)", fontsize=10.5)
    a2.axis("off")
    a3 = fig.add_subplot(gs[0, 2])
    city_map(env, a3, "The city this episode (new layout every reset)")
    c = env.car
    a3.set_xlim(c.e - 70, c.e + 70)
    a3.set_ylim(c.n - 55, c.n + 75)
    a4 = fig.add_subplot(gs[1, :2])
    P = scan["points"]
    keep = (np.abs(P[:, 0]) < 45) & (np.abs(P[:, 1]) < 45)
    ids = scan["ids"][keep]
    P = P[keep]
    cls = env.traffic.class_of
    col = np.full((len(P), 3), 0.35)
    ground = P[:, 2] > 1.75
    col[ground] = np.stack([P[ground, 3]] * 3, 1) * 0.8 + 0.18
    for oid, name in cls.items():
        m = ids == oid
        if m.any():
            col[m] = {"car": (1.0, 0.62, 0.04), "pedestrian": (1.0, 0.22, 0.37), "signal": (0.2, 0.8, 1.0),
                      "signal_lamp": (0.2, 0.8, 1.0)}.get(name, (0.5, 0.5, 0.5))
    tall = (~ground) & (ids >= 0) & ~np.isin(ids, list(cls.keys()))
    col[tall] = np.array([0.45, 0.55, 0.75])
    a4.scatter(P[:, 1], P[:, 0], s=0.6, c=col, linewidths=0)
    a4.add_patch(MPoly(_car_poly(0, 0, 0, env.car_spec.length, env.car_spec.width), fc="white", ec="#19b3ff"))
    a4.set_aspect("equal")
    a4.set_xlim(-45, 45)
    a4.set_ylim(-28, 45)
    a4.set_xlabel("right of the car (m)")
    a4.set_ylabel("ahead (m)")
    a4.set_title(f"One lidar turn from above, car frame, {len(scan['points'])} points\nground shaded by intensity (lane paint "
                 "is bright); orange = cars, pink = people, blue-grey = buildings and trees", fontsize=10)
    a5 = fig.add_subplot(gs[1, 2])
    a5.imshow(scan["range_image"], aspect="auto", cmap="magma_r", vmin=0, vmax=60, interpolation="nearest")
    a5.set_title(f"Range image\n{env.lidar_spec.beams} beams x {env.lidar_spec.columns} columns, 0 to 60 m", fontsize=10)
    a5.set_xlabel("azimuth (column), behind - left - ahead - right - behind")
    a5.set_ylabel("beam (-25 to +15 deg)")
    fig.suptitle("Lidar + vision driving env: front camera and a 32-beam roof lidar in a generated city with traffic",
                 fontsize=13.5, weight="bold")
    fig.text(0.5, 0.02, FOOT, ha="center", color=DIM, fontsize=9)
    fig.savefig(out, dpi=95, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def vision_figure(out, seed):
    env = VisionDrivingEnv(task="route", seed=seed, randomize=False, n_cars=30, n_pedestrians=30)
    drive_to_busy_moment(env, seed)
    names = ("front_left", "front", "front_right")
    imgs = [np.asarray(env.car.camera(n, 480, 360)["rgb"]) for n in names]
    env2 = VisionDrivingEnv(task="route", seed=seed, randomize=False, n_cars=30, n_pedestrians=30, camera_effects=True,
                            image_size=(480, 360))
    env2.reset(seed=seed, options={"weather": "rain"})
    for _ in range(140):
        obs, *_ = env2.step(follow(env2))
    rain = obs["camera_front"]
    env3 = VisionDrivingEnv(task="route", seed=seed, randomize=False, n_cars=30, n_pedestrians=30)
    env3.reset(seed=seed, options={"weather": "dusk"})
    for _ in range(140):
        env3.step(follow(env3))
    dusk = np.asarray(env3.car.camera("front", 480, 360)["rgb"])
    fig = plt.figure(figsize=(17, 9.6))
    gs = fig.add_gridspec(2, 3, hspace=0.16, wspace=0.05)
    for k, (n, im) in enumerate(zip(names, imgs)):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(im)
        yaw = env.car_spec.sensors[n][1]
        ax.set_title(f"{n.replace('_', ' ')} camera ({yaw:+.0f} deg)", fontsize=10.5)
        ax.axis("off")
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(rain if rain is not None else dusk)
    ax.set_title("Front camera, rain, through the camera model (blur, noise, lens, JPEG)", fontsize=10)
    ax.axis("off")
    ax = fig.add_subplot(gs[1, 1])
    ax.imshow(dusk)
    ax.set_title("Front camera at dusk", fontsize=10.5)
    ax.axis("off")
    ax = fig.add_subplot(gs[1, 2])
    seg = np.asarray(env.car.camera("front", 480, 360)["segmentation"])
    lab = np.zeros(seg.shape + (3,))
    lab[seg == -2] = (0.45, 0.65, 0.9)
    lab[seg == -10 - PAINT["road"]] = (0.25, 0.25, 0.28)
    for k in ("line_white", "line_yellow", "crosswalk", "stop_line"):
        lab[seg == -10 - PAINT[k]] = (1.0, 1.0, 0.6)
    lab[seg == -10 - PAINT["sidewalk"]] = (0.55, 0.45, 0.55)
    lab[(seg >= 0)] = (0.4, 0.45, 0.6)
    for oid, name in env.traffic.class_of.items():
        m = seg == oid
        lab[m] = {"car": (1.0, 0.6, 0.0), "pedestrian": (1.0, 0.2, 0.4), "signal": (0.2, 0.9, 0.9),
                  "signal_lamp": (0.2, 0.9, 0.9), "ego": (1, 1, 1)}.get(name, (0.4, 0.45, 0.6))
    ax.imshow(lab)
    ax.set_title("Training label (priv_segmentation): road, lane paint, cars, people", fontsize=10)
    ax.axis("off")
    fig.suptitle("Vision-only driving env: three front cameras, no lidar; weather and the camera model change each episode",
                 fontsize=13.5, weight="bold")
    fig.text(0.5, 0.02, FOOT, ha="center", color=DIM, fontsize=9)
    fig.savefig(out, dpi=95, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="previews")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lidar_figure(os.path.join(a.out, "21_driving_lidar_vision.png"), a.seed)
    vision_figure(os.path.join(a.out, "22_driving_vision_only.png"), a.seed)


if __name__ == "__main__":
    main()
