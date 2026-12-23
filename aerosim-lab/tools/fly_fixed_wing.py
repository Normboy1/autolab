"""Fly a fixed-wing vehicle in the open world: take-off, survey mission, landing; then plots and video.

    PYTHONPATH=python .venv/bin/python tools/fly_fixed_wing.py fly   --vehicle kestrel --weather calm
    PYTHONPATH=python .venv/bin/python tools/fly_fixed_wing.py video runs/fixed_wing/kestrel_survey
    PYTHONPATH=python .venv/bin/python tools/fly_fixed_wing.py hangar --vehicle kestrel   # CAD beauty shots
    PYTHONPATH=python .venv/bin/python tools/fly_fixed_wing.py design --vehicle kestrel   # design sheet

fly    runs FixedWingPilot (python/aerosim/fixedwing.py) in lock-step at 100 Hz on the 500 Hz
       physics, writes telemetry.npz, summary.json and flight.png (map, profile, airspeed,
       attitude, surfaces, battery).
video  replays the telemetry in the cinematic renderer with the CAD airframe drawn in
       (live control surfaces, prop disc), real time for take-off and landing, sped up in cruise.
hangar renders the CAD mesh from a few angles over the airfield.
design one-page design sheet: three views, mass breakdown, lift curve, derivatives.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

import aerosim  # noqa: E402
from aerosim.fixedwing import AirframeMesh, FixedWingPilot, Mission, euler_to_quat, load_fixed_wing  # noqa: E402

RUNWAY_ALT = 35.95


def survey_mission(cruise=16.0, alt=110.0, legs=5, spacing=100.0, launch="runway", approach_speed=11.5):
    """Take off north from the airfield, mow a 800 m x 400 m block to the north-west, land southbound."""
    wps, survey = [], []
    for i in range(legs):
        e = -1000.0 - i * spacing
        a, b = (-300.0, 500.0) if i % 2 == 0 else (500.0, -300.0)
        survey.append(len(wps) + 1)
        wps += [(a, e, alt), (b, e, alt)]
    return Mission(runway_start=(-1040.0, -900.0), runway_heading_deg=0.0, waypoints=wps,
                   land_heading_deg=180.0, touchdown=(-320.0, -900.0), ground_alt=RUNWAY_ALT,
                   cruise=cruise, survey=survey, launch=launch, approach_speed=approach_speed)


HAND_LAUNCH = {"altitude_agl": 1.9, "speed": 12.0, "pitch_deg": 0.0}   # a firm, level overarm throw


def make_sim(vehicle_file, weather, seed=7, launch="runway"):
    sim = aerosim.Simulation()
    veh = {"config": vehicle_file, "name": "uav", "position": [-1040.0, -900.0, 0.0], "yaw_deg": 0.0, "mode": "manual"}
    if launch == "hand":
        th = math.radians(HAND_LAUNCH["pitch_deg"])
        veh.update(airborne=True, altitude_agl=HAND_LAUNCH["altitude_agl"],
                   velocity=[HAND_LAUNCH["speed"] * math.cos(th), 0.0, -HAND_LAUNCH["speed"] * math.sin(th)])
    sc = {"name": "fixed-wing survey", "mode": "general", "physics_rate": 500, "log_rate": 20, "seed": seed,
          "environment": "arenas/open_world.json", "weather": {"preset": weather}, "vehicles": [veh]}
    sim.load_scenario_json(json.dumps(sc))
    return sim


def launch_type(v):
    return "hand" if v.get("visual", {}).get("launch") == "hand" else "runway"


def render_npz(v):
    vis = v["visual"]
    rel = vis["render"] if "render" in vis else vis["mesh"].replace("_body_frd.ply", "_render.npz")
    return os.path.join(ROOT, "data", "vehicles", rel)


def vehicle_file(name):
    p = name if name.endswith(".json") else f"vehicles/{name}.json"
    return p


def fly(args):
    v = load_fixed_wing(args.vehicle)
    launch = launch_type(v)
    sim = make_sim(vehicle_file(args.vehicle), args.weather, args.seed, launch)
    vs = v.get("design", {}).get("stall_speed", 8.0)
    cruise = args.cruise or v.get("design", {}).get("cruise_speed", 16.0)
    mission = survey_mission(cruise=cruise, alt=args.alt, legs=args.legs, launch=launch,
                             approach_speed=max(11.5, round(1.3 * vs, 1)))
    pilot = FixedWingPilot(v, mission)
    keys = ("t", "pos", "vel", "euler", "quat", "omega", "airspeed", "alpha", "beta", "agl", "act", "soc", "volt", "amp",
            "wind")
    log = {k: [] for k in keys}
    cmds = []
    t0 = time.time()
    crashed = False
    while not pilot.done and sim.time < args.max_s:
        st = sim.state(0)
        if st["crashed"]:
            crashed = True
            break
        u = pilot.update(st, sim)
        sim.set_actuators(0, u)
        sim.step(5)
        log["t"].append(st["t"]); log["pos"].append(st["position"]); log["vel"].append(st["velocity"])
        log["euler"].append(st["euler"]); log["quat"].append(st["quaternion"]); log["omega"].append(st["omega"])
        log["airspeed"].append(st["airspeed"]); log["alpha"].append(st["alpha"]); log["beta"].append(st["beta"])
        log["agl"].append(st["agl"]); log["act"].append(u); log["soc"].append(st["battery_soc"])
        log["volt"].append(st["battery_v"]); log["amp"].append(st["battery_a"]); log["wind"].append(st["wind"])
        cmds.append(dict(pilot.cmd))
    arr = {k: np.asarray(x, float) for k, x in log.items()}
    phases = np.array([c["phase"] for c in cmds])
    out = args.out or os.path.join(ROOT, "runs", "fixed_wing", f"{v['name']}_survey_{args.weather}")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "telemetry.npz"), phase=phases, wp=np.array([c["wp"] for c in cmds]),
                        theta_c=np.array([c["theta_c"] for c in cmds]), phi_c=np.array([c["phi_c"] for c in cmds]),
                        **arr)
    # summary
    def first(ph):
        i = np.where(phases == ph)[0]
        return int(i[0]) if len(i) else None
    t = arr["t"]
    i_air, i_td = (None if launch == "hand" else first("climbout")), first("rollout")
    pos = arr["pos"]
    summ = {"vehicle": v["name"], "weather": args.weather, "launch": launch, "crashed": crashed, "landed": pilot.phase == "stopped",
            "flight_time_s": round(float(t[-1]), 1), "wall_s": round(time.time() - t0, 1),
            "takeoff_roll_m": round(float(np.linalg.norm(pos[i_air, :2] - pos[0, :2])), 1) if i_air else None,
            "liftoff_speed": round(float(arr["airspeed"][i_air]), 2) if i_air else None,
            "touchdown_sink_mps": round(pilot.touchdown_vz, 2) if pilot.touchdown_vz is not None else None,
            "touchdown_point": [round(float(x), 1) for x in pos[i_td, :2]] if i_td else None,
            "touchdown_offset_from_aim_m": round(float(np.linalg.norm(pos[i_td, :2] - np.array(mission.touchdown))), 1) if i_td else None,
            "centerline_error_at_touchdown_m": round(float(pos[i_td, 1] - mission.touchdown[1]), 2) if i_td else None,
            "rollout_m": round(float(np.linalg.norm(pos[-1, :2] - pos[i_td, :2])), 1) if i_td else None,
            "waypoints_reached": int(max(c["wp"] for c in cmds)), "waypoints_total": len(mission.waypoints) + 2,
            "battery_used_pct": round(float((arr["soc"][0] - arr["soc"][-1]) * 100), 1),
            "max_bank_deg": round(float(np.degrees(np.abs(arr["euler"][:, 0]).max())), 1),
            "min_airspeed_airborne": round(float(arr["airspeed"][(arr["agl"] > 2)].min()), 2) if np.any(arr["agl"] > 2) else None,
            "max_alpha_deg": round(float(np.degrees(arr["alpha"][arr["agl"] > 2].max())), 1) if np.any(arr["agl"] > 2) else None}
    m_cr = (phases == "mission") & (np.abs(arr["euler"][:, 0]) < math.radians(5))
    if m_cr.any():
        summ["cruise_throttle"] = round(float(arr["act"][m_cr, 0].mean()), 3)
        summ["cruise_power_W"] = round(float((arr["volt"][m_cr] * arr["amp"][m_cr]).mean()), 1)
        summ["cruise_airspeed"] = round(float(arr["airspeed"][m_cr].mean()), 2)
        summ["endurance_estimate_min"] = round(float(summ["flight_time_s"] / 60 / max(1e-3, summ["battery_used_pct"] / 100) * 0.8), 0)
    # cross-track on the survey legs
    xt = []
    for i in range(len(mission.waypoints) // 2):
        a, b = np.array(mission.waypoints[2 * i][:2]), np.array(mission.waypoints[2 * i + 1][:2])
        on = ((np.array([c["wp"] for c in cmds]) == 2 * i + 2) & (phases == "mission") &
              (np.array([c["seg"] for c in cmds]) == "line"))
        if on.any():
            d = (b - a) / np.linalg.norm(b - a)
            rel = pos[on, :2] - a
            along = rel @ d
            mid = (along > 100) & (along < np.linalg.norm(b - a) - 50)
            if mid.any():
                xt.append(np.abs(rel[mid] @ np.array([-d[1], d[0]])))
    if xt:
        xt = np.concatenate(xt)
        summ["survey_crosstrack_rms_m"] = round(float(np.sqrt(np.mean(xt ** 2))), 2)
        summ["survey_crosstrack_max_m"] = round(float(xt.max()), 2)
    json.dump({"summary": summ, "mission": mission.__dict__}, open(os.path.join(out, "summary.json"), "w"), indent=1,
              default=lambda o: list(o) if isinstance(o, tuple) else str(o))
    plot(arr, phases, mission, os.path.join(out, "flight.png"), v["name"], summ)
    print(json.dumps(summ, indent=1))
    print("wrote", out)


def plot(a, phases, mission, path, name, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = a["t"]
    pal = {"roll": "#888", "rotate": "#c80", "climbout": "#e60", "mission": "#1f77b4", "approach": "#2a2",
           "flare": "#a0a", "rollout": "#555", "stopped": "#000"}
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(2, 3, (1, 4))
    for ph, c in pal.items():
        m = phases == ph
        if m.any():
            ax.plot(a["pos"][m, 1], a["pos"][m, 0], ".", ms=1.2, color=c, label=ph)
    w = np.array(mission.waypoints)
    ax.plot(w[:, 1], w[:, 0], "k--", lw=0.6, alpha=0.5)
    ax.plot([-900, -900], [-1050, -150], color="#999", lw=6, alpha=0.35, solid_capstyle="butt", label="runway")
    ax.plot(mission.touchdown[1], mission.touchdown[0], "x", color="#a0a", ms=10)
    ax.set_aspect("equal"); ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)"); ax.legend(markerscale=8, fontsize=8)
    ax.set_title(f"{name}: survey flight, open world")
    ax = fig.add_subplot(2, 3, 2)
    ax.plot(t, -a["pos"][:, 2], label="altitude (datum)"); ax.plot(t, a["agl"], label="AGL")
    ax.set_ylabel("m"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = fig.add_subplot(2, 3, 3)
    ax.plot(t, a["airspeed"], label="airspeed"); ax.axhline(mission.cruise, ls=":", c="k", lw=0.8)
    ax.plot(t, np.degrees(a["alpha"]), label="alpha (deg)"); ax.set_ylabel("m/s | deg"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = fig.add_subplot(2, 3, 5)
    ax.plot(t, np.degrees(a["euler"][:, 0]), label="roll"); ax.plot(t, np.degrees(a["euler"][:, 1]), label="pitch")
    ax.set_ylabel("deg"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = fig.add_subplot(2, 3, 6)
    for i, n in enumerate(("throttle", "aileron", "elevator", "rudder")):
        ax.plot(t, a["act"][:, i], lw=0.8, label=n)
    ax.plot(t, a["soc"], "k", lw=1.2, label="battery SoC")
    ax.set_xlabel("t (s)"); ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    txt = (f"take-off roll {summ.get('takeoff_roll_m')} m @ {summ.get('liftoff_speed')} m/s   "
           f"touchdown sink {summ.get('touchdown_sink_mps')} m/s, {summ.get('touchdown_offset_from_aim_m')} m from aim   "
           f"survey cross-track rms {summ.get('survey_crosstrack_rms_m')} m   battery {summ.get('battery_used_pct')}%")
    fig.suptitle(txt, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- video
W, H, FOV = 1280, 720, 70.0
_W = {}


def _worker_init(vfile, weather, npz, maxdef):
    _W["sim"] = make_sim(vfile, weather)
    _W["mesh"] = AirframeMesh(npz, maxdef)


def _frame(job):
    import cv2
    i, cam_p, cam_q, pos, quat, act, hud, out = job
    sim = _W["sim"]
    img = np.asarray(sim.render_view(list(cam_p), list(cam_q), width=W, height=H, hfov_deg=FOV, max_depth=4000,
                                     cinematic=True)["rgb"], np.uint8)[:, :, ::-1].copy()
    _W["mesh"].draw(img, np.asarray(cam_p), cam_q, W, H, FOV, np.asarray(pos), quat, act)
    draw_hud(img, hud)
    cv2.imwrite(os.path.join(out, f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return i


def draw_hud(img, h):
    import cv2
    cv2.rectangle(img, (0, 0), (W, 46), (18, 18, 22), -1)
    cv2.putText(img, h["top"], (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
    if h.get("speed"):
        cv2.putText(img, h["speed"], (W - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (120, 200, 255), 2, cv2.LINE_AA)
    # surfaces + throttle bars
    x0, y0 = 16, H - 150
    cv2.rectangle(img, (x0 - 8, y0 - 26), (x0 + 250, y0 + 120), (18, 18, 22), -1)
    cv2.putText(img, "control surfaces", (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    for k, (n, val, signed) in enumerate((("throttle", h["act"][0], False), ("aileron", h["act"][1], True),
                                          ("elevator", h["act"][2], True), ("rudder", h["act"][3], True))):
        y = y0 + 10 + 27 * k
        cv2.putText(img, n, (x0, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        bx, bw = x0 + 80, 160
        cv2.rectangle(img, (bx, y), (bx + bw, y + 12), (60, 60, 66), -1)
        if signed:
            c = bx + bw // 2
            e = int(c + val * bw / 2)
            cv2.rectangle(img, (min(c, e), y), (max(c, e), y + 12), (40, 160, 255), -1)
            cv2.line(img, (c, y - 2), (c, y + 14), (200, 200, 200), 1)
        else:
            cv2.rectangle(img, (bx, y), (bx + int(val * bw), y + 12), (60, 200, 90), -1)
    # mini map
    mm = 230
    x0, y0 = W - mm - 14, H - mm - 14
    cv2.rectangle(img, (x0, y0), (x0 + mm, y0 + mm), (22, 22, 26), -1)
    lo, hi = np.array([-1150.0, -1500.0]), np.array([600.0, -800.0])
    sc = mm / max(hi - lo)

    def m(p):
        return int(x0 + (p[1] - lo[1]) * sc + (mm - (hi[1] - lo[1]) * sc) / 2), int(y0 + mm - (p[0] - lo[0]) * sc)
    cv2.line(img, m((-1050, -900)), m((-150, -900)), (110, 110, 110), 4)
    for a, b in zip(h["route"][:-1], h["route"][1:]):
        cv2.line(img, m(a), m(b), (80, 80, 80), 1, cv2.LINE_AA)
    if len(h["track"]) > 1:
        cv2.polylines(img, [np.array([m(p) for p in h["track"]], np.int32)], False, (40, 140, 255), 2, cv2.LINE_AA)
    cv2.circle(img, m(h["track"][-1]), 4, (255, 255, 255), -1)


def chase_camera(pos, chi, th_cam, dist=7.5, up=2.2):
    back = np.array([math.cos(chi), math.sin(chi), 0.0])
    cam = pos - dist * back + np.array([0, 0, -up])
    return cam, euler_to_quat(0.0, th_cam, chi)


def video(args):
    d = np.load(os.path.join(args.run, "telemetry.npz"))
    summ = json.load(open(os.path.join(args.run, "summary.json")))
    mission = summ["mission"]
    v = load_fixed_wing(summ["summary"]["vehicle"])
    npz = render_npz(v)
    t, pos, quat, act, phase = d["t"], d["pos"], d["quat"], d["act"], d["phase"]
    vel, agl, Va, soc = d["vel"], d["agl"], d["airspeed"], d["soc"]
    # time map: real time near the ground, faster at altitude
    fps = args.fps
    frames, tv = [], 0.0
    while tv <= t[-1]:
        i = min(int(np.searchsorted(t, tv)), len(t) - 1)
        if phase[i] in ("roll", "rotate", "climbout", "flare", "rollout") or (phase[i] == "approach" and agl[i] < 12):
            speed = 1.0
        elif phase[i] == "approach":
            speed = 2.0
        else:
            speed = args.cruise_speed
        if phase[i] in ("rollout", "stopped") and np.hypot(*vel[i, :2]) < 2.0:
            break
        frames.append((i, speed))
        tv += speed / fps
    scale = v["geometry"]["b"] / 2.2                      # chase distance follows the wingspan
    label = "built from the STL/STEP pack" if "render" in v["visual"] else "CAD-designed fixed wing"
    # smoothed chase camera heading
    chi_s = None
    jobs = []
    out = args.out or os.path.join(args.run, "video.mp4")
    tmp = out + ".frames"
    os.makedirs(tmp, exist_ok=True)
    route = [tuple(mission["runway_start"])] + [tuple(w[:2]) for w in mission["waypoints"]] + [tuple(mission["touchdown"])]
    for k, (i, speed) in enumerate(frames):
        vv = vel[i]
        chi = math.atan2(vv[1], vv[0]) if np.hypot(vv[0], vv[1]) > 2 else d["euler"][i, 2]
        if chi_s is None:
            chi_s = chi
        a = 1 - math.exp(-speed / fps / 0.6)
        chi_s = chi_s + a * ((chi - chi_s + math.pi) % (2 * math.pi) - math.pi)
        cam, q = chase_camera(pos[i], chi_s, math.radians(-12), dist=7.5 * scale, up=2.2 * scale)
        ph = str(phase[i])
        top = (f"{v['name'].upper()}  ({label})   t {t[i]:6.1f} s   {ph:<9}   airspeed {Va[i]:5.1f} m/s   "
               f"AGL {agl[i]:6.1f} m   bank {math.degrees(d['euler'][i, 0]):+5.0f}   battery {soc[i] * 100:5.1f}%")
        hud = {"top": top, "speed": f"x{speed:g}" if speed != 1 else "", "act": act[i].tolist(), "route": route,
               "track": [tuple(p[:2]) for p in pos[:i + 1:50]] + [tuple(pos[i, :2])]}
        jobs.append((k, cam.tolist(), q, pos[i].tolist(), quat[i].tolist(), act[i].tolist(), hud, tmp))
    print(f"{len(jobs)} frames ({len(jobs) / fps:.0f} s of video) from {t[-1]:.0f} s of flight")
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_worker_init,
                 initargs=(vehicle_file(v["name"]), summ["summary"]["weather"], npz, v.get("max_deflection_deg", 25))) as pool:
        for n, _ in enumerate(pool.imap_unordered(_frame, jobs, chunksize=4)):
            if n % 200 == 0:
                print(f"  {n}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", os.path.join(tmp, "%05d.jpg"),
                    "-c:v", "libx264", "-crf", str(args.crf), "-pix_fmt", "yuv420p", out], check=True)
    for fn in os.listdir(tmp):
        os.remove(os.path.join(tmp, fn))
    os.rmdir(tmp)
    print("wrote", out, f"({os.path.getsize(out) / 1e6:.1f} MB)")


def hangar(args):
    import cv2
    v = load_fixed_wing(args.vehicle)
    npz = render_npz(v)
    sim = make_sim(vehicle_file(args.vehicle), "calm")
    mesh = AirframeMesh(npz, v.get("max_deflection_deg", 25))
    pos = np.array([-640.0, -905.0, -RUNWAY_ALT - v.get("contact", {}).get("radius", 0.23)])
    quat = euler_to_quat(0, math.radians(2), math.radians(20))
    tiles = []
    for az, el, dist in ((150, -12, 3.6), (215, -22, 3.4), (90, -70, 4.2), (30, -8, 3.4)):
        dist *= v["geometry"]["b"] / 2.2
        a, e = math.radians(az), math.radians(el)
        off = dist * np.array([math.cos(e) * math.cos(a + math.radians(20)), math.cos(e) * math.sin(a + math.radians(20)),
                               math.sin(e)])
        cam = pos + off
        look = pos - cam
        yaw = math.atan2(look[1], look[0])
        pitch = math.atan2(-look[2], np.hypot(look[0], look[1]))
        q = euler_to_quat(0, pitch, yaw)
        img = np.asarray(sim.render_view(cam.tolist(), q, width=960, height=600, hfov_deg=55, max_depth=3000,
                                         cinematic=True)["rgb"], np.uint8)[:, :, ::-1].copy()
        mesh.draw(img, cam, q, 960, 600, 55, pos, quat, [0.0, 0.5, -0.4, 0.3])
        tiles.append(img)
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    out = args.out or os.path.join(ROOT, "runs", "fixed_wing", f"{v['name']}_hangar.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", out)


def design_sheet(args):
    """One page: three views from the CAD mesh, mass breakdown, polars, key numbers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    v = load_fixed_wing(args.vehicle)
    base = os.path.dirname(render_npz(v))
    rep = json.load(open(os.path.join(base, "design_report.json")))
    d = np.load(os.path.join(base, f"{v['name']}_render.npz"))
    V, F, C = d["vertices"], d["faces"], d["colors"] / 255.0
    fig = plt.figure(figsize=(16, 10))
    views = [("top (x fwd, y right)", 1, 0, 2, 1, -1), ("side", 0, 2, 1, -1, -1), ("front", 1, 2, 0, 1, -1)]
    for k, (title, iu, iv, idep, su, sv) in enumerate(views):
        ax = fig.add_subplot(2, 3, k + 1)
        tri = V[F]
        order = np.argsort(tri[:, :, idep].mean(1) * (1 if k != 1 else -1))
        polys = np.stack([tri[:, :, iu] * su, tri[:, :, iv] * sv], -1)[order]
        if k == 0:
            polys = np.stack([tri[:, :, 1], tri[:, :, 0]], -1)[np.argsort(tri[:, :, 2].mean(1))[::-1]]
            cols = C[np.argsort(tri[:, :, 2].mean(1))[::-1]]
        elif k == 1:
            polys = np.stack([-tri[:, :, 0], -tri[:, :, 2]], -1)[np.argsort(tri[:, :, 1].mean(1))[::-1]]
            cols = C[np.argsort(tri[:, :, 1].mean(1))[::-1]]
        else:
            polys = np.stack([tri[:, :, 1], -tri[:, :, 2]], -1)[np.argsort(-tri[:, :, 0].mean(1))[::-1]]
            cols = C[np.argsort(-tri[:, :, 0].mean(1))[::-1]]
        ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors=cols * 0.7, linewidths=0.15))
        ax.autoscale(); ax.set_aspect("equal"); ax.set_title(title); ax.grid(alpha=0.25)
        if k == 1:
            ax.plot(0, 0, "k+", ms=14); ax.annotate("CG", (0, 0), (8, 8), textcoords="offset points")
    ax = fig.add_subplot(2, 3, 4)
    parts = sorted(rep["parts"], key=lambda p: -p["mass_kg"])
    names = [p["part"] for p in parts[:14]] + ["other"]
    ms = [p["mass_kg"] * 1000 for p in parts[:14]] + [sum(p["mass_kg"] for p in parts[14:]) * 1000]
    ax.barh(names[::-1], ms[::-1], color="#4a7fb5"); ax.set_xlabel("g")
    ax.set_title(f"mass breakdown: {rep['mass_kg'] * 1000:.0f} g")
    ai = rep["aero_info"]
    ax = fig.add_subplot(2, 3, 5)
    ax.plot(ai["polar_alpha_deg"], ai["polar_CL"], "o-", label="CL")
    ax.set_xlabel("alpha (deg)"); ax.set_ylabel("CL"); ax.grid(alpha=0.3)
    ax2 = ax.twinx(); ax2.plot(ai["polar_alpha_deg"], np.array(ai["polar_CL"]) / np.array(ai["polar_CD"]), "s-", c="#d62728", label="L/D")
    ax2.set_ylabel("L/D", color="#d62728"); ax.set_title("lift curve and L/D (AeroBuildup + NeuralFoil)")
    ax = fig.add_subplot(2, 3, 6); ax.axis("off")
    dz = v["design"]; a = v["aero"]; g = v["geometry"]
    lines = [f"{v['name'].upper()}  - tools/cad/{v['name']}_uav.py", "",
             f"span {g['b']:.2f} m   area {g['S']:.3f} m2   MAC {g['c']:.3f} m   AR {g['b']**2 / g['S']:.1f}",
             f"mass {v['mass']:.3f} kg   wing loading {v['mass'] / g['S']:.1f} kg/m2",
             f"CG {dz['cg_from_nose_m'] * 1000:.0f} mm, NP {dz['neutral_point_from_nose_m'] * 1000:.0f} mm from spinner",
             f"static margin {dz['static_margin'] * 100:.1f}% MAC",
             f"Ixx {v['inertia'][0][0]:.3f}  Iyy {v['inertia'][1][1]:.3f}  Izz {v['inertia'][2][2]:.3f} kg m2",
             f"stall {dz['stall_speed']:.1f} m/s   cruise {dz['cruise_speed']:.0f} m/s   CLmax {dz['CL_max']:.2f}",
             f"trim: alpha {dz['trim']['alpha_deg']:.1f} deg, elevator {dz['trim']['elevator_deg']:.1f} deg, "
             f"throttle {dz['trim']['throttle']:.2f}",
             f"L/D cruise {dz['trim']['LD']:.1f}   max {dz['LD_max']:.1f}   e {g['e']:.2f}", "",
             f"CLa {a['CLa']:.2f}  Cma {a['Cma']:.3f}  Cmq {a['Cmq']:.1f}  Cmde {a['Cmde']:.2f}",
             f"Clb {a['Clb']:.3f}  Clp {a['Clp']:.3f}  Clda {a['Clda']:.3f}",
             f"Cnb {a['Cnb']:.3f}  Cnr {a['Cnr']:.3f}  Cndr {a['Cndr']:.3f}",
             f"prop 13x8: k_motor {v['propulsion']['k_motor']:.1f} m/s, C_prop {v['propulsion']['C_prop']:.2f}",
             f"battery {v['battery']['cells']}S {v['battery']['capacity_mah']:.0f} mAh"]
    ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=10)
    fig.tight_layout()
    out = args.out or os.path.join(ROOT, "runs", "fixed_wing", f"{v['name']}_design_sheet.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fly")
    p.add_argument("--vehicle", default="kestrel")
    p.add_argument("--weather", default="calm")
    p.add_argument("--cruise", type=float, default=None, help="default: the vehicle design cruise speed")
    p.add_argument("--alt", type=float, default=110.0)
    p.add_argument("--legs", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-s", type=float, default=900.0)
    p.add_argument("--out")
    p = sub.add_parser("video")
    p.add_argument("run")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--cruise-speed", type=float, default=6.0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    p.add_argument("--crf", type=int, default=24)
    p.add_argument("--out")
    p = sub.add_parser("hangar")
    p.add_argument("--vehicle", default="kestrel")
    p.add_argument("--out")
    p = sub.add_parser("design")
    p.add_argument("--vehicle", default="kestrel")
    p.add_argument("--out")
    a = ap.parse_args()
    {"fly": fly, "video": video, "hangar": hangar, "design": design_sheet}[a.cmd](a)


if __name__ == "__main__":
    main()
