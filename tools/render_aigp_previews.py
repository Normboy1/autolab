"""Preview pictures for the AI Grand Prix match-up, drawn from real lab runs (no Unreal needed).

    PYTHONPATH=python python tools/render_aigp_previews.py --out previews/

The 3D views and charts are matplotlib drawings of simulation output; the FPV
frames come from the core's CPU camera renderer. None of them is an Unreal
Engine screenshot.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: E402

import aerosim  # noqa: E402
from aerosim.aigp import courses, links, racer, spec, vision  # noqa: E402

BG, PANEL, FG, DIM = "#0b0d12", "#12151c", "#d6dbe3", "#7d8696"
ORANGE, CYAN, GREEN, RED = "#ff6a1a", "#19b3ff", "#3ddc84", "#ff4d5e"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": "#2a303b",
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM, "text.color": FG,
                     "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                     "axes.titlecolor": FG, "grid.color": "#232833"})
FOOT = "Preview drawn from AeroSim Lab output (matplotlib + core CPU camera), not an Unreal Engine screenshot"


def quat_to_rot(q):
    return spec.quat_to_R(q)


def box_faces(o):
    c = np.array(o["center"]); h = np.array(o["size"]) / 2; R = quat_to_rot(o["quaternion"])
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
    p = corners @ R.T + c
    p = np.column_stack([p[:, 0], p[:, 1], -p[:, 2]])
    idx = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return [[p[i] for i in f] for f in idx]


def camera_race(scenario, track_path, frames_at=()):
    """Fly the camera-only stack; keep the trajectory, the estimate and a few FPV frames."""
    track = json.load(open(track_path))
    sim = aerosim.Simulation()
    sim.load_scenario(scenario)
    rc = racer.Racer(track, detector=vision.GateDetector())
    est, true, shots = [], [], []
    want = list(frames_at)

    def cb(t, rgb, dets, st):
        est.append(rc.est.p.copy())
        true.append(np.array(st["position"]))
        near = [d for d in dets[:3] if 5.0 < np.linalg.norm(d.t_cam) < 16.0]
        if want and t >= want[0] and near:
            want.pop(0)
            shots.append((t, np.asarray(rgb).copy(), dets, float(np.linalg.norm(rc.est.p - st["position"])),
                          rc.pilot.target.name))
    r = links.SimLink(sim, camera="render", on_frame=cb).run(rc, max_time=150)
    return sim, track, r, np.array(est), np.array(true), shots


def course_3d(sim, track, r, est, true, title, sub, out, box, view=(28, -120)):
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    ax.set_facecolor(BG)
    polys, cols = [], []
    for o in sim.scene_objects():
        g, n = o["group"], o["name"]
        if g.startswith("arena/lights") or n == "ceiling" or "wall" in n and "panel" not in n or "beam" in n:
            continue
        c = np.clip(np.array(o["color"]) * (1.0 + 0.6 * o["emissive"]), 0, 1)
        alpha = 0.95 if g.startswith("track") else 0.45
        for f in box_faces(o):
            polys.append(f)
            cols.append((*c, alpha))
    ax.add_collection3d(Poly3DCollection([[(p[0], p[1], p[2]) for p in f] for f in polys], facecolors=cols,
                                         edgecolors=(0, 0, 0, 0.15), linewidths=0.2))
    L, W, H = box
    for x in np.arange(-L, L + 0.1, 5):
        ax.plot([x, x], [-W, W], [0, 0], color="#1d222b", lw=0.5)
    for y in np.arange(-W, W + 0.1, 5):
        ax.plot([-L, L], [y, y], [0, 0], color="#1d222b", lw=0.5)
    tel = sim.telemetry_arrays(0)
    p = tel["position"]; v = np.linalg.norm(tel["velocity"], axis=1)
    pts = np.column_stack([p[:, 0], p[:, 1], -p[:, 2]])
    lc = Line3DCollection(np.stack([pts[:-1], pts[1:]], axis=1), cmap="plasma", linewidths=2.2)
    lc.set_array(v[:-1])
    ax.add_collection3d(lc)
    ax.plot(est[:, 0], est[:, 1], -est[:, 2], color=CYAN, lw=0.8, alpha=0.8, ls="--")
    for i, gte in enumerate(track["gates"]):
        c = gte["position"]
        ax.text(c[0], c[1], -c[2] + 1.9, str(i + 1), color="#ffd24a" if i == 0 else FG, fontsize=10, weight="bold")
    ax.set_xlim(-L, L); ax.set_ylim(-W, W); ax.set_zlim(0, H)
    ax.set_box_aspect((2 * L, 2 * W, H), zoom=1.25)
    ax.view_init(elev=view[0], azim=view[1])
    ax.invert_yaxis()
    ax.set_axis_off()
    cb = fig.colorbar(lc, ax=ax, shrink=0.45, pad=0.0)
    cb.set_label("speed (m/s)", color=FG)
    err = np.linalg.norm(est - true, axis=1)
    fig.text(0.04, 0.95, title, fontsize=18, weight="bold")
    fig.text(0.04, 0.915, sub, color=DIM, fontsize=11)
    res = (f"Camera-only flight: {'finished' if r['finished'] else 'did not finish'} in {r['race_time']:.2f} s"
           + (f", laps {', '.join(f'{x:.2f}' for x in r['lap_times'])} s" if len(r['lap_times']) > 1 else "")
           + f".  Position estimate error: median {np.median(err):.2f} m, 95th percentile {np.percentile(err, 95):.2f} m"
           + "  (dashed blue = estimate, colored = true path)")
    fig.text(0.04, 0.885, res, color=FG, fontsize=11)
    fig.text(0.5, 0.03, FOOT, ha="center", color=DIM, fontsize=9)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out, dpi=105, bbox_inches="tight", facecolor=BG, pad_inches=0.2)
    plt.close(fig)


def fpv(shots, out):
    import cv2
    n = len(shots)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(16, 6.4))
    for ax, (t, rgb, dets, err, target) in zip(axes.flat, shots):
        img = rgb.copy()
        for k, d in enumerate(dets):
            cv2.polylines(img, [np.int32(d.corners)], True, (61, 220, 132) if k < 3 else (120, 120, 120), 2)
            c = np.int32(d.center_px)
            cv2.putText(img, f"{np.linalg.norm(d.t_cam):.1f} m", (int(c[0]) + 6, int(c[1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        ax.imshow(img)
        ax.set_title(f"{t:.1f} s, next {target.replace('_start_finish', '')}, estimate off {err:.2f} m", fontsize=10)
        ax.axis("off")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Onboard camera as the AIGP sim gives it: 640x360, 90 deg, tilted up 20 deg. "
                 "Green = gate openings found, range from PnP", fontsize=13, weight="bold")
    fig.text(0.5, 0.01, FOOT, ha="center", color=DIM, fontsize=9)
    fig.savefig(out, dpi=100, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def env_observations(out):
    """What the training environments hand a policy, at the same moment."""
    from aerosim.aigp.env import AigpRaceEnv, OpenWorldNavEnv
    env = AigpRaceEnv(track="data/tracks/aigp_vq2_style.json", privileged=("depth", "mask"), randomize=False, seed=0)
    obs, _ = env.reset(seed=0)
    for k in range(70):
        obs, *_ = env.step(np.array([0.0, 0.0, 0.0, 0.2 if k < 40 else -0.43], np.float32))
    ow = OpenWorldNavEnv(gps=False, seed=0, camera={"width": 640, "height": 360, "hfov_deg": 90, "uptilt_deg": -15,
                                                    "max_depth": 2000})
    o2, info = ow.reset(seed=6)
    ow.sim.teleport(0, (np.array(info["true_state"]["position"]) + np.array([0, 0, -45.0])).tolist(), yaw=0.6)
    ow.sim.step(1)
    ow._render()
    o2 = ow._obs(ow.sim.state(0))
    fig, axes = plt.subplots(2, 2, figsize=(16, 9.6))
    axes[0, 0].imshow(obs["image"]); axes[0, 0].set_title("AigpRaceEnv: image (as the AIGP sim sends it)")
    d = np.where(np.isfinite(obs["priv_depth"]), obs["priv_depth"], np.nan)
    axes[0, 1].imshow(np.clip(d, 0, 40), cmap="magma_r"); axes[0, 1].set_title("priv_depth (training only, 0-40 m)")
    axes[1, 0].imshow(obs["priv_mask"], cmap="gray"); axes[1, 0].set_title("priv_mask: gate pixels (training only)")
    axes[1, 1].imshow(o2["image"])
    axes[1, 1].set_title(f"OpenWorldNavEnv, GPS denied: forward camera at {float(o2['agl'][0]):.0f} m above ground")
    for a in axes.flat:
        a.axis("off")
    fig.suptitle("Training environments: Gymnasium API, CTBR or attitude + thrust at 100 Hz, camera at 30 Hz",
                 fontsize=15, weight="bold")
    fig.text(0.5, 0.01, FOOT, ha="center", color=DIM, fontsize=9)
    fig.savefig(out, dpi=100, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="previews")
    ap.add_argument("--only-env", action="store_true", help="draw only the environment observations picture")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env_observations(os.path.join(a.out, "14_aigp_training_envs.png"))
    if a.only_env:
        return
    sim, tr, r, est, true, shots = camera_race("scenarios/racing_aigp_pq.json", "data/tracks/aigp_pq_hall.json",
                                               frames_at=(1.0, 6.0, 11.0, 16.0, 21.0, 26.0))
    course_3d(sim, tr, r, est, true, "AI Grand Prix style hall course (physical-qualifier layout)",
              "10 gates, gate 9 a stacked double flown up and back (11 crossings a lap), 2 laps, closest gates "
              "7.54 m apart, 1.5 m openings", os.path.join(a.out, "11_aigp_hall_course.png"), (27, 13, 10))
    fpv(shots, os.path.join(a.out, "12_aigp_onboard_camera.png"))
    sim, tr, r, est, true, _ = camera_race("scenarios/racing_aigp_vq.json", "data/tracks/aigp_vq2_style.json")
    course_3d(sim, tr, r, est, true, "AI Grand Prix style virtual-qualifier course (VQ2 layout as teams describe it)",
              "15 orange gates, point to point, about 243 m, orange wall panels and floor markings as distractors",
              os.path.join(a.out, "13_aigp_vq2_course.png"), (50, 27, 12), view=(38, -112))


if __name__ == "__main__":
    main()
