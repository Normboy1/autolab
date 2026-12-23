"""Preview pictures of the open world, rendered from the simulation core (not Unreal).

    PYTHONPATH=python python tools/render_open_world.py --out previews

Writes open_world_map.png (top-down map with mission tracks), open_world_vista.png
(the core's CPU camera from a high vantage point) and open_world_onboard.png
(onboard RGB and segmentation frames from the three vehicles). Needs matplotlib.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

import aerosim  # noqa: E402

NOTE = "Rendered from the AeroSim Lab simulation core (CPU), not an Unreal Engine screenshot"
BG, FG, DIM = "#0f1216", "#e6e8eb", "#8b939c"


def srgb(c):
    return np.clip(np.asarray(c), 0, 1) ** (1 / 2.2)


def run_missions(sim, seconds, snaps):
    pilots = [aerosim.WaypointPilot.from_mission(sim, i) for i in range(sim.num_vehicles)]
    frames = {}
    for k in range(int(seconds * 50)):
        for i, p in enumerate(pilots):
            p.update(sim, i)
        sim.step(10)
        t = round(sim.time, 2)
        for (v, ts) in snaps:
            if abs(t - ts) < 1e-6:
                frames[(v, ts)] = sim.camera(v, width=320, height=200)
    return pilots, frames


def map_figure(sim, tracks, path):
    g = sim.terrain_grid(step=1)
    n, e = g["north"], g["east"]
    ground, canopy, surf, var = g["ground"], g["canopy"], g["surface"], g["variant"]
    wl = g["water_level"]
    top = np.maximum(ground, wl) + canopy
    rgb = np.zeros(ground.shape + (3,))
    for s in np.unique(surf):
        for v in np.unique(var[surf == s]):
            m = (surf == s) & (var == v)
            rgb[m] = aerosim.surface_color(int(s), int(v))
    # hillshade, light from the north-west
    dn, de = np.gradient(top, n, e)
    nrm = np.dstack([-dn, -de, np.ones_like(top)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    light = np.array([0.55, -0.45, 0.70])
    light /= np.linalg.norm(light)
    shade = np.clip(nrm @ light, 0, 1)
    img = srgb(rgb * (0.45 + 0.75 * shade[..., None]))
    fig, ax = plt.subplots(figsize=(11, 11), facecolor=BG)
    ax.set_facecolor(BG)
    # image: rows = north (up), columns = east (right)
    ax.imshow(img, origin="lower", extent=[e[0], e[-1], n[0], n[-1]], interpolation="bilinear")
    ax.contour(e, n, ground, levels=np.arange(20, 500, 40), colors="k", linewidths=0.3, alpha=0.25)
    for o in sim.scene_objects():
        grp = o["group"]
        if not (grp.startswith("town/") or grp.startswith("countryside/") or grp.startswith("airfield/buildings")
                or grp.startswith("landmarks/")):
            continue
        c = np.asarray(o["center"])
        h = np.asarray(o["size"]) / 2
        w, x, y, z = o["quaternion"]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        cy, sy = np.cos(yaw), np.sin(yaw)
        pts = []
        for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            dn_, de_ = a * h[0], b * h[1]
            pts.append((c[1] + sy * dn_ + cy * de_, c[0] + cy * dn_ - sy * de_))
        col = srgb(o["color"]) * 0.85
        ax.add_patch(Polygon(pts, closed=True, facecolor=col, edgecolor="#222", linewidth=0.2))
    colors = ["#ff7a1a", "#3fd0ff", "#c77dff"]
    for i, (name, tr) in enumerate(tracks):
        ax.plot(tr[:, 1], tr[:, 0], color=colors[i], lw=1.8, label=name)
        ax.plot(tr[0, 1], tr[0, 0], "o", color=colors[i], ms=6)
        wps = np.array(sim.mission(i)["waypoints"])
        ax.plot(wps[:, 1], wps[:, 0], "x", color=colors[i], ms=6, mew=1.5)
    labels = {"Airfield": (-600, -900), "Town": (900, 900), "Ridgeview Lake": (-1300, 1500), "South Peak": (-2350, -2300),
              "Wind farm": (1800, 2480), "Radio tower": (-1700, -1510), "Quarry": (-1200, -2000), "Mill pond": (2000, -1500)}
    for txt, (nn, ee) in labels.items():
        ax.annotate(txt, (ee, nn), color="white", fontsize=10, weight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#000000aa", ec="none"))
    ax.plot([-2800, -1800], [-2850, -2850], color="white", lw=3)
    ax.text(-2300, -2790, "1 km", color="white", ha="center", fontsize=9)
    ax.annotate("N", xy=(2750, 2850), xytext=(2750, 2550), color="white", ha="center",
                arrowprops=dict(arrowstyle="-|>", color="white"), fontsize=12, weight="bold")
    ax.set_xlim(e[0], e[-1])
    ax.set_ylim(n[0], n[-1])
    ax.set_xlabel("east (m)", color=DIM)
    ax.set_ylabel("north (m)", color=DIM)
    ax.tick_params(colors=DIM)
    leg = ax.legend(loc="upper left", facecolor="#1b2027", edgecolor="#333", labelcolor=FG, fontsize=9,
                    title="10 minutes of missions (x = waypoints)", title_fontsize=9)
    leg.get_title().set_color(FG)
    ax.set_title("AeroSim Lab open world: Ridgeview valley, 6 x 6 km", color=FG, fontsize=15, pad=12)
    fig.text(0.5, 0.015, NOTE, color=DIM, ha="center", fontsize=9)
    fig.savefig(path, dpi=110, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def vista_figure(sim, path):
    # park vehicle 1 high above the south-west and look across the valley with a wide camera
    sim.reset()
    import math
    sim.set_weather("clear", visibility_m=30000, time_of_day_h=16.5)
    pos = [-2200.0, -2600.0]
    alt = sim.terrain_height(*pos) + 420
    sim.set_mode(1, "position")
    sim.set_setpoint(1, position=[pos[0], pos[1], -alt])
    sim.teleport(1, [pos[0], pos[1], -alt], yaw=math.radians(45))
    cam = sim.camera(1, width=1280, height=640, hfov_deg=75, max_depth=9000, uptilt_deg=-14, cinematic=True)
    fig = plt.figure(figsize=(12.8, 6.9), facecolor=BG)
    ax = fig.add_axes([0, 0.06, 1, 0.88])
    ax.imshow(cam["rgb"])
    ax.axis("off")
    fig.text(0.5, 0.965, "Across the valley from 420 m over South Peak: airfield, town, lake and the wind-farm ridge",
             color=FG, ha="center", fontsize=13)
    fig.text(0.5, 0.02, NOTE + "; the Unreal app renders the same world with real lighting", color=DIM, ha="center", fontsize=9)
    fig.savefig(path, dpi=100, facecolor=BG)
    plt.close(fig)


def seg_colors(seg):
    out = np.zeros(seg.shape + (3,))
    out[seg == -2] = (0.55, 0.75, 0.95)
    out[seg == -1] = (0.55, 0.45, 0.30)
    out[seg == -3] = (0.10, 0.50, 0.15)
    out[seg == -4] = (0.10, 0.30, 0.80)
    obj = seg >= 0
    rng = np.random.default_rng(1)
    pal = rng.uniform(0.3, 1.0, size=(4096, 3))
    out[obj] = pal[seg[obj] % 4096]
    return out


def onboard_figure(frames, titles, path):
    fig, axes = plt.subplots(len(frames), 3, figsize=(13, 3.0 * len(frames)), facecolor=BG)
    for r, (cam, title) in enumerate(zip(frames, titles)):
        a0, a1, a2 = axes[r]
        a0.imshow(cam["rgb"])
        d = np.clip(cam["depth"], 0, 1500)
        a1.imshow(d, cmap="magma_r")
        a2.imshow(seg_colors(cam["segmentation"]))
        for a in (a0, a1, a2):
            a.axis("off")
        a0.set_title(title, color=FG, fontsize=10, loc="left")
        a1.set_title("depth (to 1.5 km)", color=DIM, fontsize=9, loc="left")
        a2.set_title("segmentation: ground, trees, water, sky, objects", color=DIM, fontsize=9, loc="left")
    fig.text(0.5, 0.005, NOTE, color=DIM, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=100, facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="previews")
    ap.add_argument("--seconds", type=float, default=600)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/general_open_world.json")
    sim.set_weather("breezy", visibility_m=20000)
    snaps = [(0, 70.0), (1, 150.0), (2, 100.0)]
    pilots, frames = run_missions(sim, a.seconds, snaps)
    tracks = []
    for i in range(sim.num_vehicles):
        tel = sim.telemetry_arrays(i)
        tracks.append((sim.vehicle_name(i), tel["position"]))
    map_figure(sim, tracks, os.path.join(a.out, "open_world_map.png"))
    onboard_figure([frames[s] for s in snaps],
                   ["Patrol aircraft, 70 s: over the farmland toward town",
                    "Delivery drone, 150 s: on the road to town at 40 m",
                    "Survey drone, 100 s: along the lake shore at 30 m"],
                   os.path.join(a.out, "open_world_onboard.png"))
    vista_figure(sim, os.path.join(a.out, "open_world_vista.png"))
    for i in range(sim.num_vehicles):
        st = sim.state(i)
        print(sim.vehicle_name(i), "crashed" if st["crashed"] else "ok")


if __name__ == "__main__":
    main()
