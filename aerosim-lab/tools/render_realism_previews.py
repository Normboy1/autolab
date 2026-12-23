"""Preview pictures for the camera model, run scoring and the Betaflight link, from real lab runs.

    PYTHONPATH=python python3 tools/render_realism_previews.py --out previews/ [--betaflight-csv betaflight_flight.csv]

The frames come from the core's CPU camera renderer, passed through aerosim.camera_model; the
charts are matplotlib drawings of simulation output. None of them is an Unreal Engine screenshot.
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import aerosim  # noqa: E402
from aerosim import scoring  # noqa: E402
from aerosim.aigp import courses, links, racer, spec, vision  # noqa: E402
from aerosim.camera_model import CameraModel, CameraParams  # noqa: E402

BG, PANEL, FG, DIM = "#0b0d12", "#12151c", "#d6dbe3", "#7d8696"
ORANGE, CYAN, GREEN, RED, YELLOW = "#ff6a1a", "#19b3ff", "#3ddc84", "#ff4d5e", "#ffd23f"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": "#2a303b",
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM, "text.color": FG,
                     "font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold",
                     "axes.titlecolor": FG, "grid.color": "#232833"})
FOOT = "Preview drawn from AeroSim Lab output (matplotlib + core CPU camera), not an Unreal Engine screenshot"
PILLARS = [(-8, -6), (20, 6), (-30, 9), (-30, 17)]


def fast_turn_frame():
    """Fly the hall course with ideal sightings and keep the rendered frame taken during the
    fastest turn with a gate in view."""
    tr = json.load(open(os.path.join(aerosim.data_dir(), "tracks/aigp_pq_hall.json")))
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/racing_aigp_pq.json")
    best = {"rate": 0.0}

    def on_frame(t, rgb, dets, st):
        rate = float(np.linalg.norm(st["imu_gyro"]))
        if rate > best["rate"] and dets and 6.0 < t < 30.0 and len(dets) >= 1 and dets[0].area > 3000:
            cam = sim.camera(0)
            best.update(rate=rate, t=t, rgb=np.array(cam["rgb"]), depth=np.array(cam["depth"]), gyro=np.array(st["imu_gyro"]),
                        v_body=spec.quat_to_R(st["quaternion"]).T @ np.asarray(st["velocity"]),
                        speed=float(np.linalg.norm(st["velocity"])))

    links.SimLink(sim, camera="oracle", on_frame=on_frame).run(racer.Racer(tr), max_time=32)
    return best


def camera_figure(out):
    f = fast_turn_frame()
    gentle = CameraParams(readout_s=0.008, exposure_s=0.003, auto_exposure=False, jpeg_quality=90)
    default = CameraParams(auto_exposure=False, exposure_s=0.008, readout_s=0.012, jpeg_quality=85, k1=-0.04,
                           mount_error_deg=(0.4, 1.0, 0.0))
    harsh = CameraParams(auto_exposure=True, scene_brightness=0.3, exposure_max_s=0.016, readout_s=0.02,
                         jpeg_quality=60, k1=-0.06, vignetting=0.5, shot_noise=0.0012, read_noise=0.004,
                         white_balance=(1.05, 1.0, 0.94), mount_error_deg=(0.8, 1.5, 0.5))
    shots = [("Renderer (perfect, instant)", f["rgb"], None)]
    for name, p in (("Camera model: bright, 3 ms", gentle), ("Camera model: typical, 8 ms", default),
                    ("Camera model: dim hall, auto exposure", harsh)):
        cam = CameraModel(spec.K, (spec.WIDTH, spec.HEIGHT), spec.camera_to_body(), p, seed=2)
        for _ in range(12 if p.auto_exposure else 1):        # let auto exposure settle
            img = cam.apply(f["rgb"], f["depth"], f["gyro"], f["v_body"])
        shots.append((name, img, dict(cam.last)))
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.4))
    for ax, (name, img, info) in zip(axes.flat, shots):
        ax.imshow(img)
        sub = "" if info is None else (f"\nexposure {info['exposure_s'] * 1e3:.1f} ms, gain {info['gain']:.1f}, "
                                       f"turn blur about {info['blur_px']:.0f} px")
        ax.set_title(name + sub, fontsize=10.5)
        ax.axis("off")
    w = np.degrees(f["gyro"])
    fig.suptitle(f"Same instant through four cameras: {f['speed']:.1f} m/s, turning at {np.linalg.norm(w):.0f} deg/s "
                 f"(roll {w[0]:.0f}, pitch {w[1]:.0f}, yaw {w[2]:.0f})", fontsize=13, weight="bold")
    fig.text(0.5, 0.045, "Motion blur and rolling-shutter lean from the drone's turn and speed (near things smear more), "
             "auto exposure and gain, sensor noise, vignetting, lens, mount tilt, JPEG.", ha="center", color=FG, fontsize=10)
    fig.text(0.5, 0.02, FOOT, ha="center", color=DIM, fontsize=9)
    fig.savefig(out, dpi=100, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def scored_run(seed=1):
    tr = courses.random_course(10000 + seed, avoid=PILLARS)
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/racing_aigp_vq.json")
    sim.load_track_json(json.dumps(tr))
    rec = scoring.RunRecorder(sim, meta={"seed": seed})
    rec.record()
    links.SimLink(sim, camera="render", seed=seed, recorder=rec, camera_effects=True,
                  frame_delay=True).run(
        racer.Racer(tr, detector=vision.GateDetector()), max_time=60)
    return sim, tr, rec, rec.summary()


def scoring_figure(out, seed=1):
    sim, tr, rec, s = scored_run(seed)
    P = np.array(rec.p)
    t = np.array(rec.t)
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.5, 1, 1], hspace=0.35, wspace=0.28)
    ax = fig.add_subplot(gs[:, 0])
    sp = np.linalg.norm(np.array(rec.v), axis=1)
    sc = ax.scatter(P[:, 1], P[:, 0], c=sp, s=2, cmap="plasma")
    est = [(k, e) for k, e in enumerate(rec.est) if e is not None]
    if est:
        E = np.array([e for _, e in est])
        ax.plot(E[:, 1], E[:, 0], color=CYAN, lw=0.8, alpha=0.7, label="flyer's own estimate")
    for k, (c, R) in enumerate(rec.gates):
        half = sim.gates()[k]["width"] / 2
        a, b = c - R[:, 1] * half, c + R[:, 1] * half
        ax.plot([a[1], b[1]], [a[0], b[0]], color=ORANGE, lw=3)
        ax.text(c[1] + 0.6, c[0] + 0.6, sim.gates()[k]["name"].replace("gate_", "g"), fontsize=8, color=DIM)
    for c in s["gates"]["crossings"]:
        x = rec.gates[c["gate"]][0] + rec.gates[c["gate"]][1][:, 1] * c["offset_across_m"]
        if not (c["through_opening"] or c["hit_frame"]):
            continue                                    # crossed the gate's plane beside it: not a pass
        col = GREEN if c["through_opening"] and c["margin_m"] >= 0.15 else (YELLOW if c["through_opening"] else RED)
        ax.plot(x[1], x[0], "o", color=col, ms=6, mec="black")
    placed = {}
    for st in s["strikes"]:
        if st["kind"] in ("estimator", "tracking", "latency", "missed_gates"):
            continue                                    # whole-run strikes: listed, not placed on the map
        k = int(np.searchsorted(t, st["t"]))
        k = min(k, len(P) - 1)
        ax.plot(P[k, 1], P[k, 0], "x", color=RED, ms=12, mew=2.5)
        n = placed.get(k // 200, 0)
        placed[k // 200] = n + 1
        ax.text(P[k, 1] + 0.8, P[k, 0] - 1.2 - 1.4 * n, st["kind"].replace("_", " "), color=RED, fontsize=9, weight="bold")
    ax.set_aspect("equal")
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.legend(loc="lower left", fontsize=8, facecolor=PANEL, edgecolor="#2a303b")
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("speed (m/s)", color=FG)
    r = s["result"]
    ax.set_title(f"Course {seed}: {'finished' if r['finished'] else 'did not finish: ' + (r['dnf_reason'] or 'timeout')}, "
                 f"{r['gates_passed']} gates, {r['duration_s']:.1f} s", fontsize=11)

    ax2 = fig.add_subplot(gs[0, 1])
    through = [c for c in s["gates"]["crossings"] if c["direction"] == "forward" and (c["through_opening"] or c["hit_frame"])]
    ax2.bar(range(len(through)), [c["margin_m"] for c in through],
            color=[GREEN if c["margin_m"] >= 0.15 else (YELLOW if c["margin_m"] >= 0 else RED) for c in through])
    ax2.axhline(0.15, color=YELLOW, ls="--", lw=1)
    ax2.axhline(0.75, color=DIM, ls=":", lw=1)
    ax2.set_xticks(range(len(through)), [c["name"].replace("gate_", "g") for c in through], rotation=60, fontsize=8)
    ax2.set_ylabel("margin to the frame (m)")
    ax2.set_title("Room left at each gate (0.75 m = centre)", fontsize=10)

    ax3 = fig.add_subplot(gs[0, 2])
    if est:
        ks = [k for k, _ in est]
        err = np.linalg.norm(np.array([e for _, e in est]) - P[ks], axis=1)
        ax3.plot(t[ks], err, color=CYAN, lw=1)
        ax3.axhline(rec.lim.estimator_rms_m, color=YELLOW, ls="--", lw=1)
    ax3.set_xlabel("time (s)")
    ax3.set_ylabel("m")
    e = s.get("estimator") or {}
    ax3.set_title(f"Flyer's position estimate error\nRMS {e.get('all', {}).get('rms', 0):.2f} m, "
                  f"near gates {((e.get('near_gates') or {}).get('rms') or 0):.2f} m", fontsize=10)

    ax4 = fig.add_subplot(gs[1, 1])
    lat = [c[0] - c[1] for c in rec.commands if c[1] is not None]
    ax4.hist(np.array(lat) * 1e3, bins=30, color=ORANGE)
    ax4.axvline(rec.lim.latency_budget_s * 1e3, color=YELLOW, ls="--", lw=1)
    ax4.set_xlabel("age of the picture behind each command (ms)")
    ax4.set_title("Capture to command latency", fontsize=10)

    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis("off")
    lines = [f"Strikes: {len(s['strikes'])}"] + [f"{st['t']:6.2f} s  {st['kind'].replace('_', ' ')}: {st['detail']}"
                                                 for st in s["strikes"][:9]]
    lines += ["", f"Gates through the opening: {s['gates']['through']}", f"Closest gate: {s['gates']['min_margin_m']} m",
              f"Clean run: {'yes' if s['clean'] else 'no'}"]
    ax5.text(0.0, 1.0, "\n".join(lines), va="top", family="DejaVu Sans Mono", fontsize=8.6, color=FG)
    ax5.set_title("summary.json, in short", fontsize=10, loc="left")
    fig.suptitle("Run scoring: camera-only reference flyer on a random course, with the camera model and frames 30 ms late",
                 fontsize=13, weight="bold")
    fig.text(0.5, 0.015, FOOT, ha="center", color=DIM, fontsize=9)
    fig.savefig(out, dpi=100, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return s


def betaflight_figure(csv_path, out):
    rows = list(csv.DictReader(open(csv_path)))
    d = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.4), sharex=True)
    ax = axes[0, 0]
    ax.plot(d["t"], -d["z"], color=CYAN, lw=1.5)
    ax.axhline(2.0, color=DIM, ls=":", lw=1)
    ax.set_ylabel("height (m)")
    ax.set_title("Take-off and height hold (throttle loop in the script)")
    ax = axes[0, 1]
    for k, c in (("roll_deg", ORANGE), ("pitch_deg", GREEN), ("yaw_deg", DIM)):
        ax.plot(d["t"], d[k], color=c, lw=1.2, label=k.replace("_deg", ""))
    ax.set_ylabel("attitude (deg)")
    ax.legend(fontsize=8, facecolor=PANEL, edgecolor="#2a303b")
    ax.set_title("Attitude: level hold, then a roll and a pitch step")
    ax = axes[1, 0]
    for k, c in (("p_dps", ORANGE), ("q_dps", GREEN), ("r_dps", DIM)):
        ax.plot(d["t"], d[k], color=c, lw=1, label=k.replace("_dps", ""))
    for v in (67, -67):
        ax.axhline(v, color=YELLOW, ls="--", lw=0.8)
    ax.set_ylabel("body rate (deg/s)")
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=8, facecolor=PANEL, edgecolor="#2a303b")
    ax.set_title("Rates Betaflight flew; dashed = commanded 67 deg/s steps")
    ax = axes[1, 1]
    for k, c in zip(("m1", "m2", "m3", "m4"), (ORANGE, GREEN, CYAN, YELLOW)):
        ax.plot(d["t"], d[k], color=c, lw=0.9, label=k)
    ax.set_ylabel("motor command (0..1)")
    ax.set_xlabel("time (s)")
    ax.legend(fontsize=8, facecolor=PANEL, edgecolor="#2a303b", ncol=4)
    ax.set_title("Motor outputs from Betaflight's mixer")
    for a in axes.flat:
        a.grid(True, lw=0.5)
    fig.suptitle("Real Betaflight 4.5.2 firmware (SITL) flying the lab's X500 over UDP", fontsize=13, weight="bold")
    fig.text(0.5, 0.01, FOOT + "; firmware built from Betaflight's source, not shipped", ha="center", color=DIM, fontsize=9)
    fig.savefig(out, dpi=100, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="previews")
    ap.add_argument("--betaflight-csv", help="flight log from tools/betaflight_fly.py")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    camera_figure(os.path.join(a.out, "18_camera_model.png"))
    s = scoring_figure(os.path.join(a.out, "19_run_scoring.png"), a.seed)
    json.dump(s, open(os.path.join(a.out, "19_run_scoring_summary.json"), "w"), indent=1)
    if a.betaflight_csv:
        betaflight_figure(a.betaflight_csv, os.path.join(a.out, "20_betaflight_sitl_flight.png"))


if __name__ == "__main__":
    main()
