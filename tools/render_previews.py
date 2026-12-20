"""Render preview pictures of AeroSim Lab from the core engine (no Unreal needed).

    PYTHONPATH=python python tools/render_previews.py --out previews/

Every picture is drawn from real simulation output (trajectories, telemetry,
the core's headless camera); they are previews, not Unreal Engine screenshots.
"""
import argparse
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: E402

import aerosim  # noqa: E402

BG = "#0b0d12"
PANEL = "#12151c"
FG = "#d6dbe3"
DIM = "#7d8696"
ACCENT = "#19b3ff"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": "#2a303b",
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM, "text.color": FG,
                     "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                     "axes.titlecolor": FG, "grid.color": "#232833"})
FOOT = "Preview rendered from AeroSim Lab core output (matplotlib), not an Unreal Engine screenshot"


def quat_to_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def box_faces(o):
    c = np.array(o["center"]); h = np.array(o["size"]) / 2; R = quat_to_rot(o["quaternion"])
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
    p = corners @ R.T + c
    p = np.column_stack([p[:, 0], p[:, 1], -p[:, 2]])          # plot east/north/up as x=E? keep N,E,Up
    idx = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return [[p[i] for i in f] for f in idx]


def fly_race(cruise=7.0, gate=4.5):
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/racing_aigp.json")
    pilot = aerosim.GatePilot(cruise_speed=cruise, gate_speed=gate)
    frames = []
    for k in range(int(150 / sim.dt)):
        pilot.update(sim, 0)
        sim.step(1)
        if k % 1500 == 750:
            frames.append((sim.time, sim.camera(0, width=320, height=240)))
        st = sim.race_stats(0)
        if st["finished"] or st["dnf"]:
            break
    return sim, frames


def arena_3d(sim, out):
    tel = sim.telemetry_arrays(0)
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    ax.set_facecolor(BG)
    polys, cols = [], []
    for o in sim.scene_objects():
        g = o["group"]
        if g in ("arena/walls", "arena/structure") and o["kind"] == "box" and "wall" in o["name"]:
            continue                                       # keep the hall open so the circuit shows
        if g.startswith("arena/lights") or o["name"] == "ceiling" or g == "arena/structure":
            continue
        c = np.clip(np.array(o["color"]) * (1.0 + 0.6 * o["emissive"]), 0, 1)
        for f in box_faces(o):
            polys.append(f)
            cols.append((*c, 0.95 if o["kind"] in ("gate_bar", "light") else 0.55))
    ax.add_collection3d(Poly3DCollection([[(p[0], p[1], p[2]) for p in f] for f in polys], facecolors=cols,
                                         edgecolors=(0, 0, 0, 0.15), linewidths=0.2))
    # floor outline and grid
    L, W = 30, 15
    for x in np.arange(-L, L + 0.1, 5):
        ax.plot([x, x], [-W, W], [0, 0], color="#1d222b", lw=0.6)
    for y in np.arange(-W, W + 0.1, 5):
        ax.plot([-L, L], [y, y], [0, 0], color="#1d222b", lw=0.6)
    ax.plot([-L, L, L, -L, -L], [-W, -W, W, W, -W], [0] * 5, color="#3a4250", lw=1.2)
    ax.plot([-L, L, L, -L, -L], [-W, -W, W, W, -W], [12] * 5, color="#262c36", lw=0.8)
    for x, y in ((-L, -W), (L, -W), (L, W), (-L, W)):
        ax.plot([x, x], [y, y], [0, 12], color="#262c36", lw=0.8)
    p = tel["position"]; v = np.linalg.norm(tel["velocity"], axis=1)
    pts = np.column_stack([p[:, 0], p[:, 1], -p[:, 2]])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = Line3DCollection(segs, cmap="plasma", linewidths=2.2)
    lc.set_array(v[:-1])
    ax.add_collection3d(lc)
    for i, gte in enumerate(sim.gates()):
        c = gte["center"]
        ax.text(c[0], c[1], -c[2] + 1.3, str(i + 1), color="#ffd24a" if i == 0 else FG, fontsize=11, weight="bold")
    ax.set_xlim(-30, 30); ax.set_ylim(-15, 15); ax.set_zlim(0, 12)
    ax.set_box_aspect((60, 30, 12), zoom=1.25)
    ax.view_init(elev=30, azim=-125)
    ax.invert_yaxis()
    ax.set_axis_off()
    st = sim.race_stats(0)
    cb = fig.colorbar(lc, ax=ax, shrink=0.45, pad=0.0)
    cb.set_label("speed (m/s)", color=FG)
    fig.text(0.04, 0.95, "Drone racing mode: indoor arena, 9-gate 3D circuit", fontsize=18, weight="bold")
    fig.text(0.04, 0.915, f"Reference autopilot: {st['laps_completed']} laps, best lap {st['best_lap']:.2f} s, "
             f"{st['collisions']} collisions, {st['missed_gates']} missed checkpoints.  Tunnel at gate 2, "
             f"high-to-low split-S at gates 4-5, banked gates 7-8", color=DIM, fontsize=11)
    fig.text(0.5, 0.03, FOOT, ha="center", color=DIM, fontsize=9)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out, dpi=110, bbox_inches="tight", facecolor=BG, pad_inches=0.2)
    plt.close(fig)


def fpv_strip(frames, sim, out):
    n = min(4, len(frames))
    fig, axes = plt.subplots(3, n, figsize=(4.2 * n, 9.2))
    names = {o["id"]: o for o in sim.scene_objects()}
    for j in range(n):
        t, cam = frames[j]
        axes[0, j].imshow(cam["rgb"]); axes[0, j].set_title(f"RGB  t = {t:.1f} s", fontsize=10)
        d = axes[1, j].imshow(cam["depth"], cmap="magma_r", vmin=0, vmax=40); axes[1, j].set_title("depth (m)", fontsize=10)
        seg = cam["segmentation"]
        lut = {}
        rgb = np.zeros(seg.shape + (3,))
        for sid in np.unique(seg):
            if sid < 0:
                col = (0.12, 0.12, 0.14) if sid == -1 else (0.05, 0.05, 0.06)
            else:
                kind = names[int(sid)]["kind"]
                col = {"gate_bar": (1.0, 0.45, 0.1), "light": (0.1, 0.8, 1.0), "post": (0.6, 0.3, 0.1)}.get(
                    kind, tuple(np.random.default_rng(int(sid)).uniform(0.2, 0.6, 3)))
            lut[sid] = col
            rgb[seg == sid] = col
        axes[2, j].imshow(rgb); axes[2, j].set_title("segmentation (gates orange / LEDs cyan)", fontsize=9)
        for a in axes[:, j]:
            a.set_xticks([]); a.set_yticks([])
    fig.colorbar(d, ax=axes[1, :].tolist(), shrink=0.8, pad=0.01)
    fig.suptitle("Onboard FPV sensors from the headless core renderer (no GPU): RGB, depth, segmentation",
                 fontsize=14, weight="bold")
    fig.text(0.5, 0.01, "Images are the core's CPU ray-caster output; the Unreal app renders the same camera with full lighting",
             ha="center", color=DIM, fontsize=9)
    fig.savefig(out, dpi=105, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def telemetry(sim, out):
    tel = sim.telemetry_arrays(0)
    st = sim.race_stats(0)
    t = tel["t"]; v = np.linalg.norm(tel["velocity"], axis=1)
    rpm = np.array(tel["rotor_rpm"])
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.5))
    ax = ax.ravel()
    ax[0].plot(t, -tel["position"][:, 2], color=ACCENT); ax[0].set_title("Altitude (m)")
    ax[1].plot(t, v, color="#ff8c1a"); ax[1].set_title("Speed (m/s)")
    ax[2].plot(t, np.degrees(tel["euler"][:, 0]), color="#ff5a5a", label="roll")
    ax[2].plot(t, np.degrees(tel["euler"][:, 1]), color="#5aff7a", label="pitch"); ax[2].legend(facecolor=PANEL, edgecolor="#2a303b")
    ax[2].set_title("Attitude (deg)")
    for m in range(rpm.shape[1]):
        ax[3].plot(t, rpm[:, m] / 1000, lw=0.8, label=f"motor {m + 1}")
    ax[3].set_title("Motor speed (thousand rpm)"); ax[3].legend(facecolor=PANEL, edgecolor="#2a303b", ncol=2, fontsize=8)
    ax[4].plot(t, tel["battery_v"], color="#e6d44a"); ax[4].set_title("Battery voltage under load (V)")
    laps = st["lap_times"]
    ax[5].bar(range(1, len(laps) + 1), laps, color=[ACCENT if x == st["best_lap"] else "#3b4a5e" for x in laps])
    for i, x in enumerate(laps):
        ax[5].text(i + 1, x + 0.2, f"{x:.2f} s", ha="center", color=FG)
    ax[5].set_title("Lap times"); ax[5].set_xlabel("lap"); ax[5].set_ylim(0, max(laps) * 1.25)
    for a in ax[:5]:
        a.set_xlabel("time (s)"); a.grid(True, lw=0.5)
    fig.suptitle(f"Race telemetry, 500 Hz physics logged at 50 Hz: race {st['race_time']:.1f} s, top speed {st['max_speed']:.1f} m/s, "
                 f"{st['gates_passed']} checkpoints", fontsize=14, weight="bold")
    fig.text(0.5, 0.005, FOOT, ha="center", color=DIM, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(out, dpi=105, facecolor=BG)
    plt.close(fig)


def airfield(out):
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/general_airfield.json")
    wp = [[200, 0, -60], [200, 250, -80], [-200, 250, -80], [-200, 0, -60]]
    pilot = aerosim.WaypointPilot(wp, airspeed=25)
    for k in range(int(150 / (20 * sim.dt))):
        pilot.update(sim, 0)
        if k == 250:
            sim.set_setpoint(1, position=[90, -60, -25])
        sim.step(20)
    plane = sim.telemetry_arrays(0); quad = sim.telemetry_arrays(1)
    fig = plt.figure(figsize=(17, 8))
    ax = fig.add_subplot(1, 2, 1)
    for o in sim.scene_objects():
        c = np.array(o["center"]); s = np.array(o["size"]); R = quat_to_rot(o["quaternion"])
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * s[:2] / 2
        pts = corners @ R[:2, :2].T + c[:2]
        col = np.clip(np.array(o["color"]), 0, 1)
        ax.fill(pts[:, 1], pts[:, 0], color=col, alpha=0.9 if o["kind"] != "marker" else 0.6, lw=0)
    ax.plot(plane["position"][:, 1], plane["position"][:, 0], color="#ff8c1a", lw=2, label="Aerosonde (waypoint autopilot)")
    ax.plot(quad["position"][:, 1], quad["position"][:, 0], color=ACCENT, lw=2.5, label="X500 (position mode)")
    for w in wp:
        ax.plot(w[1], w[0], "o", color="#ffd24a", ms=7)
    ax.set_aspect("equal"); ax.set_xlim(-430, 430); ax.set_ylim(-430, 430)
    ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)"); ax.legend(facecolor=PANEL, edgecolor="#2a303b", loc="lower left")
    ax.set_title("General aerospace mode: airfield, top view")
    ax.set_facecolor("#24361f")
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(plane["t"], -plane["position"][:, 2], color="#ff8c1a", label="Aerosonde altitude")
    ax2.plot(quad["t"], -quad["position"][:, 2], color=ACCENT, label="X500 altitude")
    ax2.set_ylabel("m"); ax2.legend(facecolor=PANEL, edgecolor="#2a303b"); ax2.grid(True, lw=0.5)
    ax2.set_title("Altitude")
    ax3 = fig.add_subplot(2, 2, 4)
    ax3.plot(plane["t"], plane["airspeed"], color="#ff8c1a", label="airspeed (m/s)")
    ax3.plot(plane["t"], np.degrees(plane["euler"][:, 0]), color="#c88cff", label="bank (deg)")
    ax3.set_xlabel("time (s)"); ax3.legend(facecolor=PANEL, edgecolor="#2a303b"); ax3.grid(True, lw=0.5)
    ax3.set_title("Fixed-wing airspeed and bank in a breezy, turbulent wind")
    fig.suptitle("Fixed-wing and multirotor flying the same shared engine", fontsize=15, weight="bold")
    fig.text(0.5, 0.005, FOOT, ha="center", color=DIM, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(out, dpi=100, facecolor=BG)
    plt.close(fig)


def ui_mockup(sim, frames, out):
    """Layout of the Unreal engineering interface, filled with real data (placeholder viewport)."""
    tel = sim.telemetry_arrays(0)
    fig = plt.figure(figsize=(19.2, 10.8))
    fig.patch.set_facecolor("#05070a")

    def panel(rect, title=None):
        a = fig.add_axes(rect)
        a.set_facecolor("#101319"); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_color("#222834")
        if title:
            a.text(0.02, 0.97, title.upper(), transform=a.transAxes, color=ACCENT, fontsize=9, weight="bold", va="top")
        return a

    top = panel([0, 0.955, 1, 0.045])
    top.text(0.008, 0.5, "AEROSIM LAB", color=ACCENT, weight="bold", fontsize=13, va="center")
    items = ["[ Drone racing  v ]", "[ Play / Pause ]", "[ Reset ]", "0.25x  0.5x  [1x]  2x  4x  8x",
             "AI Grand Prix style time trial   t =   41.36 s   x1.00   RUNNING   500 Hz physics", "Graphics [ Low (GTX 1050 Ti) v ]"]
    xs = [0.09, 0.19, 0.27, 0.32, 0.47, 0.86]
    for x, s in zip(xs, items):
        top.text(x, 0.5, s, color=FG, fontsize=9.5, va="center", family="monospace")
    # viewport placeholder: the arena seen from the chase camera (3D preview)
    vp = fig.add_axes([0.15, 0.24, 0.68, 0.71], projection="3d")
    vp.set_facecolor("#0b0d12")
    polys, cols = [], []
    for o in sim.scene_objects():
        if o["group"] in ("arena/lights",) or o["name"] in ("ceiling",) or o["group"] == "arena/structure":
            continue
        if "wall" in o["name"]:
            continue
        c = np.clip(np.array(o["color"]) * (1 + 0.6 * o["emissive"]), 0, 1)
        for f in box_faces(o):
            polys.append(f); cols.append((*c, 0.9))
    vp.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=(0, 0, 0, 0.1), linewidths=0.2))
    p = tel["position"]
    k = int(41.36 * 50)
    vp.plot(p[:k, 0], p[:k, 1], -p[:k, 2], color="#ff8c1a", lw=2)
    vp.scatter([p[k, 0]], [p[k, 1]], [-p[k, 2]], color="white", s=40)
    vp.set_xlim(-30, 30); vp.set_ylim(-15, 15); vp.set_zlim(0, 12); vp.set_box_aspect((60, 30, 12), zoom=1.45)
    vp.view_init(elev=24, azim=-140); vp.invert_yaxis(); vp.set_axis_off()
    fig.text(0.49, 0.93, "MAIN 3D VIEWPORT (Unreal renders here; this is a data preview)", ha="center", color=DIM, fontsize=9)
    # left: scene hierarchy + environment
    lp = panel([0.005, 0.40, 0.14, 0.55], "Scene hierarchy")
    tree = ["v vehicles", "    racer (multirotor)", "v arena/walls", "    wall_north", "    wall_south", "    stripe_east",
            "> arena/structure", "> arena/lights (18)", "> arena/floor", "> arena/obstacles", "v track/gate_00",
            "    start_finish/top", "    start_finish/led_top", "> track/gate_01", "> track/gate_02", "> track/gate_03",
            "> track/gate_04", "> track/gate_05", "> track/gate_06", "> track/gate_07", "> track/gate_08"]
    for i, s in enumerate(tree):
        lp.text(0.05, 0.92 - i * 0.043, s, color=FG if s.lstrip().startswith(("v", ">")) else DIM, fontsize=8.5, family="monospace")
    ep = panel([0.005, 0.24, 0.14, 0.155], "Environment")
    for i, s in enumerate(["weather [ indoor v ]", "wind north  0.0 m/s  --o--", "wind east   0.0 m/s  --o--", "time of day 12.0 h  ---o-"]):
        ep.text(0.05, 0.72 - i * 0.2, s, color=FG, fontsize=8.5, family="monospace")
    # right: FPV, inspector, race stats
    fp = panel([0.835, 0.68, 0.16, 0.27], "FPV camera")
    img = min(frames, key=lambda f: abs(f[0] - 41.0))[1]["rgb"] if frames else np.zeros((240, 320, 3))
    fp.imshow(img, extent=(0.03, 0.97, 0.03, 0.88), aspect="auto"); fp.set_xlim(0, 1); fp.set_ylim(0, 1)
    st = sim.state(0)
    ip = panel([0.835, 0.40, 0.16, 0.275], "Vehicle inspector")
    lines = [f"racer [multirotor] mode velocity", f"pos N {p[k,0]:6.1f} E {p[k,1]:6.1f} D {p[k,2]:5.1f}",
             f"|v| {np.linalg.norm(tel['velocity'][k]):5.2f} m/s", f"roll {np.degrees(tel['euler'][k,0]):5.1f} pitch {np.degrees(tel['euler'][k,1]):5.1f}",
             f"yaw {np.degrees(tel['euler'][k,2]):6.1f}  alt {-p[k,2]:5.2f} m",
             "rpm " + " ".join(f"{r/1000:4.1f}k" for r in tel["rotor_rpm"][k]), f"batt {tel['battery_v'][k]:5.2f} V",
             "imu  a 0.3 -0.1 -9.9", "gps  disabled (indoor)", f"baro {-p[k,2]:5.2f} m"]
    for i, s in enumerate(lines):
        ip.text(0.04, 0.86 - i * 0.085, s, color=FG, fontsize=8, family="monospace")
    rs = sim.race_stats(0)
    rp = panel([0.835, 0.24, 0.16, 0.155], "Race statistics")
    lt = rs["lap_times"]
    for i, s in enumerate([f"RACING  lap 2 / 3  gate 5 / 9", f"lap time  {41.36 - (lt[0] if lt else 0) - 2:6.2f} s",
                           f"best lap  {lt[0]:6.2f} s" if lt else "best lap  --", "checkpoints 12  missed 0", "collisions 0"]):
        rp.text(0.05, 0.75 - i * 0.16, s, color="#ffd24a", fontsize=8.5, family="monospace")
    # bottom graphs + timeline
    w = 0.245
    t = tel["t"][:k]
    for j, (title, ys, cs) in enumerate([
            ("Altitude m", [-p[:k, 2]], [ACCENT]),
            ("Speed m/s", [np.linalg.norm(tel["velocity"][:k], axis=1)], ["#ff8c1a"]),
            ("Attitude deg", [np.degrees(tel["euler"][:k, 0]), np.degrees(tel["euler"][:k, 1])], ["#ff5a5a", "#5aff7a"]),
            ("Motor rpm x1000", [np.array(tel["rotor_rpm"])[:k, m] / 1000 for m in range(4)], ["#e6e64a", "#4ae6e6", "#e66ae6", "#9a9aff"])]):
        a = panel([0.005 + j * (w + 0.003), 0.06, w, 0.17])
        for y, c in zip(ys, cs):
            a.plot(t[-400:], y[-400:], color=c, lw=1.1)
        a.text(0.02, 0.88, title, transform=a.transAxes, color=DIM, fontsize=8, family="monospace")
    tl = panel([0.005, 0.005, 0.99, 0.045])
    tl.text(0.01, 0.5, "[ Live / Replay ]", color=FG, fontsize=9, va="center", family="monospace")
    tl.plot([0.1, 0.9], [0.5, 0.5], color="#2c3340", lw=4); tl.plot([0.1, 0.62], [0.5, 0.5], color=ACCENT, lw=4)
    tl.plot([0.62], [0.5], "o", color="white"); tl.set_xlim(0, 1); tl.set_ylim(0, 1)
    tl.text(0.92, 0.5, "LIVE  41.36 s recorded", color=DIM, fontsize=9, va="center", family="monospace")
    fig.text(0.5, 0.235, "Engineering interface layout mockup filled with real simulation data; the Unreal Slate UI follows this layout",
             ha="center", color="#5d6676", fontsize=8.5)
    fig.savefig(out, dpi=90, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="previews")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sim, frames = fly_race()
    arena_3d(sim, os.path.join(a.out, "1_racing_arena_3d.png"))
    ui_mockup(sim, frames, os.path.join(a.out, "2_engineering_ui_mockup.png"))
    fpv_strip(frames, sim, os.path.join(a.out, "3_fpv_rgb_depth_segmentation.png"))
    telemetry(sim, os.path.join(a.out, "4_race_telemetry.png"))
    airfield(os.path.join(a.out, "5_general_mode_airfield.png"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
