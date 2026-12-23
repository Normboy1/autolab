"""Photos + a chase video of a flight flown by ArduPilot SITL (sitl_flight_test / sitl_montecarlo run).

    PYTHONPATH=python .venv/bin/python tools/sitl_media.py runs/sitl_montecarlo/stork_vtol/run_102
    PYTHONPATH=python .venv/bin/python tools/sitl_media.py runs/sitl_montecarlo/stork/run_203 --no-video

Reads the run's truth.jsonl, the true state the physics sent ArduPilot, with the PWMs ArduPilot
commanded. It picks key moments by flight phase and frames them like a photographer would. Surfaces,
pusher and lift rotors are drawn as commanded. Outputs go to <run>/media/: NN_<shot>.jpg (1920x1080),
contact_sheet.jpg, flight.mp4 (1280x720, 1.5x speed near the ground and 6x in cruise, with a HUD).
"""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from aerosim.fixedwing import AirframeMesh, euler_to_quat, load_fixed_wing  # noqa: E402


def look_at(cam, target):
    v = np.asarray(target) - cam
    return euler_to_quat(0.0, math.atan2(-v[2], math.hypot(v[0], v[1])), math.atan2(v[1], v[0]))


def load(run):
    rows = [json.loads(x) for x in open(os.path.join(run, "truth.jsonl"))]
    vtol = len(rows[0]["rpm"]) > 1 or rows[0]["pwm"][8] != 0
    d = {"t": np.array([r["t"] for r in rows]), "pos": np.array([r["position"] for r in rows]),
         "quat": np.array([r["quaternion"] for r in rows]), "euler": np.array([r["euler"] for r in rows]),
         "vel": np.array([r["velocity"] for r in rows]), "as": np.array([r["airspeed"] for r in rows]),
         "agl": np.array([r["agl"] for r in rows]), "ground": np.array([r["on_ground"] for r in rows]),
         "batt": np.array([r["battery_v"] for r in rows]), "surf": np.array([r["surfaces_deg"] for r in rows]),
         "pwm": np.array([r["pwm"] for r in rows], float)}
    s = d["surf"] / 20.0
    thr = (d["pwm"][:, 8 if vtol else 5] - 1000.0) / 1000.0
    d["act"] = np.c_[np.clip(thr, 0, 1), (s[:, 0] - s[:, 1]) / 2, (s[:, 2] + s[:, 3]) / 2, (s[:, 2] - s[:, 3]) / 2]
    d["lift"] = (d["pwm"][:, 4:8].mean(axis=1) > 1080) if vtol else np.zeros(len(rows), bool)
    d["throttle"] = thr
    return d, vtol


def phase(d, vtol, i):
    if d["ground"][i] and d["agl"][i] < 0.3:
        return "on the ground"
    if vtol and d["lift"][i]:
        if d["as"][i] > 8:
            return "transition"
        return "hover"
    return "wing-borne"


def moments(d, vtol):
    """[(name, index, az, el, dist_in_spans, fov)] key moments, picked from the true state."""
    n = len(d["t"])
    air = np.where(d["agl"] > 0.5)[0]
    if not len(air):
        return []
    a0, a1 = air[0], air[-1]
    roll = np.abs(np.degrees(d["euler"][:, 0]))
    shots = []

    def first(mask, lo=0, hi=None):
        idx = np.where(mask[lo:hi])[0]
        return None if not len(idx) else int(idx[0] + lo)

    def last(mask, lo=0, hi=None):
        idx = np.where(mask[lo:hi])[0]
        return None if not len(idx) else int(idx[-1] + lo)
    wing = ~d["lift"] & (d["agl"] > 60)
    mid = (a0 + a1) // 2
    if vtol:
        shots += [("lift_off", first((d["agl"] > 1.5) & d["lift"]), 130, 6, 2.6, 55),
                  ("hover_climb", first((d["agl"] > 22) & d["lift"]), -60, -10, 3.0, 50),
                  ("transition", first(d["lift"] & (d["as"] > 10)), 100, 3, 3.2, 45)]
    else:
        shots += [("hand_launch", min(a0 + 6, n - 1), 140, 4, 3.2, 50),
                  ("climb_out", first(d["agl"] > 25), -120, -6, 4.0, 45)]
    shots += [("cruise_side", first(wing & (roll < 4), mid), 95, 2, 3.4, 40),
              ("survey_turn", int(np.argmax(np.where(wing, roll, -1))), 60, 18, 3.6, 45),
              ("cruise_top", first(wing & (roll < 6), (mid + a1) // 2), 160, 55, 4.2, 45)]
    if vtol:
        shots += [("back_transition", last(d["lift"] & (d["as"] > 8) & (d["agl"] > 10)), 110, 2, 2.8, 50),
                  ("landing", last(d["lift"] & (d["agl"] > 1.2) & (d["agl"] < 3.0)), 150, 12, 2.4, 55)]
    else:
        shots += [("final_approach", last((d["agl"] > 12) & (d["agl"] < 20) & (d["vel"][:, 2] > 0)), -30, -4, 3.6, 45),
                  ("flare", last((d["agl"] > 1.0) & (d["agl"] < 3.0)), 120, 2, 3.0, 50),
                  ("belly_slide", min(a1 + 8, n - 1), 40, 6, 2.8, 50)]
    return [s for s in shots if s[1] is not None]


def render(sim, mesh, d, i, cam, W, H, fov, vtol):
    q = look_at(cam, d["pos"][i])
    img = np.asarray(sim.render_view(cam.tolist(), q, width=W, height=H, hfov_deg=fov, max_depth=5000,
                                     cinematic=True)["rgb"], np.uint8)[:, :, ::-1].copy()
    mesh.draw(img, cam, q, W, H, fov, d["pos"][i], d["quat"][i], d["act"][i],
              lift=0.7 if (vtol and d["lift"][i]) else 0.0)
    return img


def text(img, s, xy, scale):
    import cv2
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 2, cv2.LINE_AA)


def above_ground(sim, cam):
    g = sim.terrain_height(float(cam[0]), float(cam[1]))
    cam[2] = min(cam[2], -(g + 0.6))
    return cam


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--weather", default="calm", help="world look (lighting/sky preset)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--no-photos", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    import cv2
    from aerosim.surveillance.autonomy import world_sim
    from aerosim.surveillance.targets import TargetWorld
    d, vtol = load(a.run)
    v = load_fixed_wing("stork_vtol" if vtol else "stork")
    mesh = AirframeMesh(os.path.join(ROOT, "data", "vehicles", v["visual"]["render"]), 20.0)
    b = v["geometry"]["b"]
    sim = world_sim(a.weather, 7)
    TargetWorld(sim, seed=7)                                     # places the people + cars in the world
    out = os.path.join(a.run, "media")
    os.makedirs(out, exist_ok=True)
    label = "Stork VTOL" if vtol else "Stork"

    if not a.no_photos:
        W, H = 1920, 1080
        tiles = []
        for k, (name, i, az, el, dist, fov) in enumerate(moments(d, vtol)):
            psi = d["euler"][i, 2]
            A, E = psi + math.radians(az), math.radians(el)
            cam = d["pos"][i] + dist * b * np.array([math.cos(E) * math.cos(A), math.cos(E) * math.sin(A), -math.sin(E)])
            img = render(sim, mesh, d, i, above_ground(sim, cam), W, H, fov, vtol)
            text(img, f"{label}  |  {name.replace('_', ' ')}  |  t {d['t'][i]:.1f} s  {d['as'][i]:.1f} m/s  "
                      f"{d['agl'][i]:.1f} m AGL  |  ArduPlane 4.7.3 SITL", (28, H - 30), 0.85)
            fn = os.path.join(out, f"{k + 1:02d}_{name}.jpg")
            cv2.imwrite(fn, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            tiles.append(cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA))
            print("wrote", fn, flush=True)
        if tiles:
            while len(tiles) % 4:
                tiles.append(np.zeros_like(tiles[0]))
            sheet = np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)])
            cv2.imwrite(os.path.join(out, "contact_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    if not a.no_video:
        video(a, d, vtol, label, b, out)


def plan_video(d, vtol, b, fps):
    """Frame list: (truth index, camera position, playback speed). Chase camera with a smoothed course and a
    slow swing around the tail; 1.5x speed near the ground / in VTOL flight, 6x in cruise."""
    air = np.where(d["agl"] > 0.5)[0]
    i0 = max(0, air[0] - 3 * 20)
    i1 = min(len(d["t"]) - 1, air[-1] + 6 * 20)
    t, chi_s, frames = d["t"][i0], None, []
    while t < d["t"][i1]:
        i = int(np.searchsorted(d["t"], t))
        near = d["agl"][i] < 25 or (vtol and d["lift"][i])
        speed = 1.5 if near else 6.0
        vel = d["vel"][i]
        chi = math.atan2(vel[1], vel[0]) if math.hypot(vel[0], vel[1]) > 3 else d["euler"][i, 2]
        chi_s = chi if chi_s is None else chi_s + min(1.0, 0.08 * speed) * ((chi - chi_s + math.pi) % (2 * math.pi) - math.pi)
        off = math.radians(35) * math.sin(t / 25.0)
        cam = d["pos"][i] - 3.4 * b * np.array([math.cos(chi_s + off), math.sin(chi_s + off), 0.0]) + [0, 0, -1.1 * b]
        frames.append((i, cam, speed))
        t += speed / fps
    return frames


def _video_worker(args):
    import cv2
    from aerosim.surveillance.autonomy import world_sim
    from aerosim.surveillance.targets import TargetWorld
    run, weather, k, nw, frames, fps, W, H, tmp = args
    d, vtol = load(run)
    v = load_fixed_wing("stork_vtol" if vtol else "stork")
    mesh = AirframeMesh(os.path.join(ROOT, "data", "vehicles", v["visual"]["render"]), 20.0)
    label = "Stork VTOL" if vtol else "Stork"
    sim = world_sim(weather, 7)
    world = TargetWorld(sim, seed=7)
    t_world = 0.0
    for f in range(k, len(frames), nw):
        i, cam, speed = frames[f]
        t_w = sum(fr[2] for fr in frames[:f]) / fps                # people/cars keep moving with playback time
        if t_w > t_world:
            world.update(t_w - t_world)
            t_world = t_w
        img = render(sim, mesh, d, i, above_ground(sim, np.array(cam)), W, H, 58, vtol)
        text(img, f"{label}   {phase(d, vtol, i)}", (24, 44), 0.9)
        text(img, f"t {d['t'][i]:6.1f} s   airspeed {d['as'][i]:4.1f} m/s   AGL {d['agl'][i]:5.1f} m   "
                  f"bank {math.degrees(d['euler'][i, 0]):+4.0f}   pusher {100 * d['throttle'][i]:3.0f}%   "
                  f"batt {d['batt'][i]:4.1f} V", (24, H - 26), 0.62)
        text(img, f"x{speed:g}", (W - 90, 44), 0.9)
        text(img, "ArduPlane 4.7.3 SITL  |  aerosim FDM", (W - 430, H - 26), 0.55)
        cv2.imwrite(os.path.join(tmp, f"f{f:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
    return k


def video(a, d, vtol, label, b, out, W=1280, H=720, fps=20):
    import multiprocessing as mp
    import shutil
    import tempfile
    frames = plan_video(d, vtol, b, fps)
    nw = max(1, min(a.workers, len(frames)))
    tmp = tempfile.mkdtemp(prefix="frames_", dir=out)
    print(f"video: {len(frames)} frames ({len(frames) / fps:.0f} s) on {nw} workers", flush=True)
    jobs = [(a.run, a.weather, k, nw, [(i, c.tolist(), s) for i, c, s in frames], fps, W, H, tmp) for k in range(nw)]
    with mp.get_context("spawn").Pool(nw) as pool:
        for k in pool.imap_unordered(_video_worker, jobs):
            print(f"  worker {k} done", flush=True)
    # a frame that failed to write is replaced by the one before it, so the video never stops at a gap
    prev = None
    for f in range(len(frames)):
        fn = os.path.join(tmp, f"f{f:05d}.jpg")
        if not os.path.exists(fn) and prev is not None:
            shutil.copyfile(prev, fn)
            print("  filled missing frame", f, flush=True)
        prev = fn if os.path.exists(fn) else prev
    vid = os.path.join(out, "flight.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(tmp, "f%05d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", vid], check=True)
    shutil.rmtree(tmp)
    print("wrote", vid, flush=True)

if __name__ == "__main__":
    main()
