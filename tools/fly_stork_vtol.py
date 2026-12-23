"""Fly the Flightory Stork VTOL (4+1 quadplane) in the open world: vertical take-off from a pad,
transition to wing-borne flight, survey on the pusher, back-transition and vertical landing.

    PYTHONPATH=python .venv/bin/python tools/fly_stork_vtol.py fly   --weather calm
    PYTHONPATH=python .venv/bin/python tools/fly_stork_vtol.py video runs/fixed_wing/stork_vtol_calm

The engine has no hybrid vehicle type, so the quadplane is two models of the same airframe
(both from tools/cad/stork_uav.py, same mass, CG and inertia):

  stork_vtol_hover.json  multirotor on the four lift rotors (F90 1300 kV, 7 in) for take-off,
                         transition, back-transition and landing; the engine's velocity loop flies it
  stork_vtol.json        fixed wing with the booms, stopped lift props and skids in its drag, flown by
                         FixedWingPilot on the pusher

At each switch the state is handed over: position, velocity and heading carry across and the new
model starts wings level. Wing lift during the transition is not modelled (the rotors carry the
whole weight up to hand-over at 13.5 m/s, 1.3 x stall), so hover power there is on the high side.
Battery state is carried across as the sum of what each segment used.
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
sys.path.insert(0, os.path.join(ROOT, "tools"))

import aerosim  # noqa: E402
from aerosim.fixedwing import AirframeMesh, FixedWingPilot, Mission, load_fixed_wing  # noqa: E402
from fly_fixed_wing import chase_camera, draw_hud, render_npz, survey_mission  # noqa: E402
import fly_fixed_wing as ffw  # noqa: E402

PAD = (-560.0, -860.0)          # take-off / landing pad on the apron, west of the tower
HOVER_AGL = 30.0                # transition height above the pad
HANDOVER = 13.5                 # airspeed at which the wing takes over (1.3 x stall)
BACK_DIST = 70.0                # back-transition point: this far before the pad on the landing line
LAND_HEADING = 180.0            # back over the airfield southbound


def scenario(vfile, weather, seed, pos, yaw_deg, mode, airborne=None):
    veh = {"config": vfile, "name": "stork", "position": [pos[0], pos[1], 0.0], "yaw_deg": yaw_deg, "mode": mode}
    if airborne:
        veh.update(airborne=True, altitude_agl=airborne["agl"], velocity=list(airborne["vel"]))
    sim = aerosim.Simulation()
    sim.load_scenario_json(json.dumps({"name": "stork vtol", "mode": "general", "physics_rate": 500, "log_rate": 20,
                                       "seed": seed, "environment": "arenas/open_world.json",
                                       "weather": {"preset": weather}, "vehicles": [veh]}))
    return sim


class Log:
    keys = ("t", "pos", "vel", "euler", "quat", "airspeed", "alpha", "agl", "act", "lift", "soc")

    def __init__(self):
        self.d = {k: [] for k in self.keys}
        self.phase, self.mode = [], []
        self.t0 = 0.0          # time at the start of the current segment
        self.used = 0.0        # battery fraction used by finished segments

    def add(self, st, act, lift, phase, mode):
        self.d["t"].append(self.t0 + st["t"]); self.d["pos"].append(st["position"]); self.d["vel"].append(st["velocity"])
        self.d["euler"].append(st["euler"]); self.d["quat"].append(st["quaternion"]); self.d["airspeed"].append(st["airspeed"])
        self.d["alpha"].append(st["alpha"]); self.d["agl"].append(st["agl"]); self.d["act"].append(list(act))
        self.d["lift"].append(lift); self.d["soc"].append(1.0 - self.used - (1.0 - st["battery_soc"]))
        self.phase.append(phase); self.mode.append(mode)

    def end_segment(self, st):
        self.t0 += st["t"]
        self.used += 1.0 - st["battery_soc"]


def lift_level(st, vmax):
    rpm = np.asarray(st.get("rotor_rpm", [0.0]), float)
    return float(np.clip(np.mean(rpm) * 2 * math.pi / 60.0 / vmax, 0, 1)) if len(rpm) else 0.0


def fly(args):
    hv = json.load(open(os.path.join(ROOT, "data", "vehicles", "stork_vtol_hover.json")))
    v = load_fixed_wing("stork_vtol")
    wmax = hv["motor"]["max_speed"]
    log = Log()
    dt = 0.01
    probe = scenario("vehicles/stork_vtol_hover.json", args.weather, args.seed, PAD, 0.0, "velocity")
    hg = -float(probe.state(0)["position"][2])                      # pad height above datum
    mission_wps = survey_mission(cruise=v["design"]["cruise_speed"], alt=args.alt, legs=args.legs).waypoints
    hl = math.radians(LAND_HEADING)
    back_pt = (PAD[0] - BACK_DIST * math.cos(hl), PAD[1] - BACK_DIST * math.sin(hl))
    mission = Mission(runway_start=PAD, runway_heading_deg=0.0, waypoints=mission_wps, land_heading_deg=LAND_HEADING,
                      touchdown=back_pt, ground_alt=hg + HOVER_AGL + 5, cruise=v["design"]["cruise_speed"],
                      approach_speed=HANDOVER + 0.5, glide_deg=0.0, final_length=420.0, launch="air")
    first = np.array(mission_wps[0][:2])
    out_hdg = math.atan2(first[1] - PAD[1], first[0] - PAD[0])
    events = {}
    crashed = None

    # ---------------------------------------------------------------- 1: vertical take-off and transition
    sim = probe
    phase = "vtol_takeoff"
    t_ph = 0.0
    u_fwd = 0.0
    while True:
        st = sim.state(0)
        if st["crashed"]:
            crashed = phase
            break
        pos, vel = np.asarray(st["position"]), np.asarray(st["velocity"])
        h = -pos[2]
        vz = -float(np.clip(0.9 * (hg + HOVER_AGL - h), -1.0, 3.0))       # NED: climb at up to 3 m/s
        if phase == "vtol_takeoff":
            vh = np.clip(0.6 * (np.array(PAD) - pos[:2]), -2, 2)
            yaw = out_hdg if h - hg > 4 else 0.0
            sim.set_setpoint(0, velocity=[float(vh[0]), float(vh[1]), vz], yaw=float(yaw))
            if abs(hg + HOVER_AGL - h) < 0.6 and abs(vel[2]) < 0.4 and abs(((st["euler"][2] - out_hdg + math.pi) % (2 * math.pi)) - math.pi) < 0.05:
                phase, t_ph = "transition", 0.0
                events["takeoff_s"] = log.t0 + st["t"]
        else:
            u_fwd = min(HANDOVER + 1.0, u_fwd + 1.6 * dt)
            d = np.array([math.cos(out_hdg), math.sin(out_hdg)])
            vh = u_fwd * d
            sim.set_setpoint(0, velocity=[float(vh[0]), float(vh[1]), vz], yaw=float(out_hdg))
            if st["airspeed"] >= HANDOVER:
                break
        log.add(st, [0.0, 0.0, 0.0, 0.0], lift_level(st, wmax), phase, "hover")
        sim.step(5)
        t_ph += dt
        if log.t0 + st["t"] > 120:
            crashed = "transition timeout"
            break
    if not crashed:
        events["transition_s"] = log.t0 + st["t"] - events["takeoff_s"]
        log.end_segment(st)
        hand = {"pos": st["position"], "vel": st["velocity"], "agl": st["agl"], "yaw": st["euler"][2]}

    # ---------------------------------------------------------------- 2: wing-borne survey
    if not crashed:
        sim = scenario("vehicles/stork_vtol.json", args.weather, args.seed + 1, hand["pos"], math.degrees(hand["yaw"]),
                       "manual", {"agl": hand["agl"], "vel": hand["vel"]})
        pilot = FixedWingPilot(v, mission)
        td = np.array(back_pt)
        while True:
            st = sim.state(0)
            if st["crashed"]:
                crashed = "wing " + pilot.phase
                break
            u = pilot.update(st, sim)
            pos = np.asarray(st["position"])
            to_go = float(np.dot(td - pos[:2], [math.cos(hl), math.sin(hl)]))
            if pilot.phase == "approach" and to_go <= 0.0:
                break
            sim.set_actuators(0, u)
            log.add(st, u, 0.0, "wing_" + pilot.phase if pilot.phase != "approach" else "wing_final", "wing")
            sim.step(5)
            if st["t"] > args.max_s:
                crashed = "wing timeout"
                break
        if not crashed:
            events["wing_s"] = st["t"]
            log.end_segment(st)
            hand = {"pos": st["position"], "vel": st["velocity"], "agl": st["agl"], "yaw": st["euler"][2]}

    # ---------------------------------------------------------------- 3: back-transition and vertical landing
    landing = {}
    if not crashed:
        sim = scenario("vehicles/stork_vtol_hover.json", args.weather, args.seed + 2, hand["pos"],
                       math.degrees(hand["yaw"]), "velocity", {"agl": hand["agl"], "vel": hand["vel"]})
        phase = "back_transition"
        t_ph = 0.0
        d = np.array([math.cos(hl), math.sin(hl)])
        n = np.array([-d[1], d[0]])
        u_fwd = float(np.dot(hand["vel"][:2], d))
        h_hold = -float(hand["pos"][2])
        t_ground = None
        while True:
            st = sim.state(0)
            if st["crashed"]:
                crashed = phase
                break
            pos, vel = np.asarray(st["position"]), np.asarray(st["velocity"])
            h, agl = -pos[2], float(st["agl"])
            rel = pos[:2] - np.array(PAD)
            if phase == "back_transition":
                along = float(rel @ d)                                       # negative: before the pad
                togo = max(0.0, -along)
                # stop on the pad: braking profile at ~2 m/s^2 on the rotors, a gentle creep for the last metres
                u_cmd = min(u_fwd, max(min(1.5, 0.6 * togo), math.sqrt(2 * 2.0 * togo)))
                vh = u_cmd * d - 0.5 * float(rel @ n) * n
                vz = -float(np.clip(0.8 * (h_hold - h), -1.5, 1.5))
                sim.set_setpoint(0, velocity=[float(vh[0]), float(vh[1]), vz], yaw=float(hl))
                if np.hypot(*vel[:2]) < 1.0 and np.linalg.norm(rel) < 6:
                    phase, t_ph = "vtol_landing", 0.0
                    events["back_transition_s"] = t_ph
            else:
                vh = np.clip(-0.7 * rel, -1.5, 1.5)
                ok = np.linalg.norm(rel) < 1.5
                vz = float(np.clip(0.25 + 0.2 * agl, 0.4, 1.6)) if ok else 0.0
                sim.set_setpoint(0, velocity=[float(vh[0]), float(vh[1]), vz], yaw=float(hl))
                if st["on_ground"]:
                    if t_ground is None:
                        t_ground = st["t"]
                        landing = {"touchdown_vz": round(float(log.d["vel"][-1][2]), 2) if log.d["vel"] else None,
                                   "pad_offset_m": round(float(np.linalg.norm(rel)), 2)}
                    if st["t"] - t_ground > 1.0:
                        break
            log.add(st, [0.0, 0.0, 0.0, 0.0], lift_level(st, wmax), phase, "hover")
            sim.step(5)
            t_ph += dt
            if st["t"] > 180:
                crashed = "landing timeout"
                break
        if not crashed:
            log.end_segment(st)

    # ---------------------------------------------------------------- outputs
    arr = {k: np.asarray(x, float) for k, x in log.d.items()}
    phases, modes = np.array(log.phase), np.array(log.mode)
    out = args.out or os.path.join(ROOT, "runs", "fixed_wing", f"stork_vtol_{args.weather}")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "telemetry.npz"), phase=phases, mode=modes, **arr)
    t = arr["t"]

    def dur(p):
        m = phases == p
        return round(float(m.sum() * dt), 1)

    wing = modes == "wing"
    summ = {"vehicle": "stork_vtol", "weather": args.weather, "crashed": crashed or False, "landed": bool(landing),
            "flight_time_s": round(float(t[-1]), 1), "pad": PAD, "pad_height_m": round(hg, 2),
            "vertical_takeoff_s": dur("vtol_takeoff"), "transition_s": dur("transition"),
            "wing_borne_s": round(float(wing.sum() * dt), 1), "back_transition_s": dur("back_transition"),
            "vertical_landing_s": dur("vtol_landing"), **landing,
            "battery_used_pct": round(float((1 - arr["soc"][-1]) * 100), 1),
            "max_tilt_hover_deg": round(float(np.degrees(np.abs(arr["euler"][~wing, :2]).max())), 1) if (~wing).any() else None,
            "min_airspeed_wing": round(float(arr["airspeed"][wing].min()), 2) if wing.any() else None,
            "waypoints_reached": int(pilot.k) if 'pilot' in locals() else 0, "waypoints_total": len(mission.waypoints) + 2}
    hov = (~wing) & (phases == "vtol_takeoff") & (np.abs(arr["vel"][:, 2]) < 0.3) & (arr["agl"] > 20)
    if wing.any():
        cr = wing & (phases == "wing_mission") & (np.abs(arr["euler"][:, 0]) < math.radians(5))
        summ["wing_cruise_pusher_throttle"] = round(float(arr["act"][cr, 0].mean()), 3) if cr.any() else None
    if hov.any():
        summ["hover_lift_rotor_speed"] = round(float(arr["lift"][hov].mean()), 3)
    json.dump({"summary": summ, "mission": {**mission.__dict__, "pad": PAD, "back_transition_point": back_pt}},
              open(os.path.join(out, "summary.json"), "w"), indent=1,
              default=lambda o: list(o) if isinstance(o, tuple) else str(o))
    plot(arr, phases, modes, mission, back_pt, os.path.join(out, "flight.png"), summ)
    print(json.dumps(summ, indent=1))
    print("wrote", out)


PHASE_COL = {"vtol_takeoff": "#9467bd", "transition": "#e377c2", "back_transition": "#e377c2", "vtol_landing": "#9467bd",
             "wing_mission": "#1f77b4", "wing_final": "#2ca02c"}


def plot(a, phases, modes, mission, back_pt, path, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, pos = a["t"], a["pos"]
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(1, 3, 1)
    for ph, c in PHASE_COL.items():
        m = phases == ph
        if m.any():
            ax.plot(pos[m, 1], pos[m, 0], ".", ms=1.5, c=c, label=ph)
    ax.plot([-900, -900], [-1050, -150], c="#bbb", lw=6, zorder=0, label="runway (unused)")
    ax.plot(PAD[1], PAD[0], "s", c="k", ms=8, label="pad")
    ax.plot(back_pt[1], back_pt[0], "x", c="#d62728", ms=10, label="back-transition")
    ax.set_aspect("equal"); ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)"); ax.legend(fontsize=8, markerscale=6)
    ax.set_title("stork VTOL: pad to pad survey")
    def shade(ax):
        for ph in ("vtol_takeoff", "transition", "back_transition", "vtol_landing"):
            m = phases == ph
            if m.any():
                ax.axvspan(t[m][0], t[m][-1], color=PHASE_COL[ph], alpha=0.12, lw=0)
    ax = fig.add_subplot(2, 3, 2); shade(ax)
    ax.plot(t, -pos[:, 2], label="altitude (datum)"); ax.plot(t, a["agl"], label="AGL"); ax.set_ylabel("m"); ax.legend(); ax.grid(alpha=.3)
    ax = fig.add_subplot(2, 3, 3); shade(ax)
    ax.plot(t, a["airspeed"], label="airspeed"); ax.axhline(HANDOVER, ls=":", c="k", lw=0.8, label="hand-over")
    ax.plot(t, -a["vel"][:, 2], label="climb rate"); ax.set_ylabel("m/s"); ax.legend(); ax.grid(alpha=.3)
    ax = fig.add_subplot(2, 3, 5); shade(ax)
    ax.plot(t, np.degrees(a["euler"][:, 0]), label="roll"); ax.plot(t, np.degrees(a["euler"][:, 1]), label="pitch")
    ax.set_ylabel("deg"); ax.set_xlabel("t (s)"); ax.legend(); ax.grid(alpha=.3)
    ax = fig.add_subplot(2, 3, 6); shade(ax)
    ax.plot(t, a["lift"], label="lift rotors (speed / max)"); ax.plot(t, a["act"][:, 0], label="pusher throttle")
    ax.plot(t, a["soc"], c="k", label="battery SoC"); ax.set_xlabel("t (s)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.suptitle(f"hover {summ['vertical_takeoff_s']} s, transition {summ['transition_s']} s, wing {summ['wing_borne_s']} s, "
                 f"back-transition {summ['back_transition_s']} s, landing {summ['vertical_landing_s']} s; "
                 f"pad offset {summ.get('pad_offset_m')} m, battery {summ['battery_used_pct']}%  (shaded: rotor-borne)")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ----------------------------------------------------------------------------- video
_W = {}


def _init(weather, npz, maxdef):
    _W["sim"] = scenario("vehicles/stork_vtol_hover.json", weather, 1, PAD, 0.0, "velocity")
    _W["mesh"] = AirframeMesh(npz, maxdef)


def _frame(job):
    import cv2
    i, cam_p, cam_q, pos, quat, act, lift, hud, out = job
    W, H, FOV = ffw.W, ffw.H, ffw.FOV
    img = np.asarray(_W["sim"].render_view(list(cam_p), list(cam_q), width=W, height=H, hfov_deg=FOV, max_depth=4000,
                                           cinematic=True)["rgb"], np.uint8)[:, :, ::-1].copy()
    _W["mesh"].draw(img, np.asarray(cam_p), cam_q, W, H, FOV, np.asarray(pos), quat, act, lift=lift)
    draw_hud(img, hud)
    cv2.imwrite(os.path.join(out, f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return i


def video(args):
    d = np.load(os.path.join(args.run, "telemetry.npz"))
    summ = json.load(open(os.path.join(args.run, "summary.json")))
    mission = summ["mission"]
    v = load_fixed_wing("stork_vtol")
    npz = render_npz(v)
    t, pos, quat, act, phase, mode = d["t"], d["pos"], d["quat"], d["act"], d["phase"], d["mode"]
    vel, agl, Va, soc, lift = d["vel"], d["agl"], d["airspeed"], d["soc"], d["lift"]
    fps = args.fps
    frames, tv = [], 0.0
    while tv <= t[-1]:
        i = min(int(np.searchsorted(t, tv)), len(t) - 1)
        speed = 1.0 if (mode[i] == "hover" or (phase[i] == "wing_final" and agl[i] < 60)) else args.cruise_speed
        if phase[i] == "wing_mission" and np.linalg.norm(pos[i, :2] - np.array(PAD)) < 260:
            speed = 2.0                                          # just after the transition, near the pad
        frames.append((i, speed))
        tv += speed / fps
    for _ in range(int(fps * 1.5)):                              # hold on the pad
        frames.append((len(t) - 1, 1.0))
    scale = v["geometry"]["b"] / 2.2
    out = args.out or os.path.join(args.run, "video.mp4")
    tmp = out + ".frames"
    os.makedirs(tmp, exist_ok=True)
    route = [tuple(mission["pad"])] + [tuple(w[:2]) for w in mission["waypoints"]] + \
            [tuple(mission["back_transition_point"]), tuple(mission["pad"])]
    jobs, chi_s = [], None
    for k, (i, speed) in enumerate(frames):
        vv = vel[i]
        chi = math.atan2(vv[1], vv[0]) if np.hypot(vv[0], vv[1]) > 3 else d["euler"][i, 2]
        chi_s = chi if chi_s is None else chi_s + (1 - math.exp(-speed / fps / 0.8)) * ((chi - chi_s + math.pi) % (2 * math.pi) - math.pi)
        rotor = mode[i] == "hover"
        cam, q = chase_camera(pos[i], chi_s, math.radians(-14 if rotor else -12), dist=(6.0 if rotor else 7.5) * scale,
                              up=2.4 * scale)
        label = {"vtol_takeoff": "VERTICAL TAKE-OFF", "transition": "TRANSITION (rotors -> wing)",
                 "back_transition": "BACK-TRANSITION (wing -> rotors)", "vtol_landing": "VERTICAL LANDING",
                 "wing_mission": "WING-BORNE SURVEY", "wing_final": "WING-BORNE, inbound"}.get(str(phase[i]), str(phase[i]))
        top = (f"STORK VTOL (from your STL pack)   t {t[i]:6.1f} s   {label:<33}  airspeed {Va[i]:5.1f} m/s   "
               f"AGL {agl[i]:6.1f} m   battery {soc[i] * 100:5.1f}%")
        a4 = act[i].tolist()
        if rotor:
            a4 = [float(lift[i]), 0.0, 0.0, 0.0]                 # bar 1 shows the lift rotors in hover
        hud = {"top": top, "speed": f"x{speed:g}" if speed != 1 else "", "act": a4, "route": route,
               "track": [tuple(p[:2]) for p in pos[:i + 1:50]] + [tuple(pos[i, :2])]}
        jobs.append((k, cam.tolist(), q, pos[i].tolist(), quat[i].tolist(), act[i].tolist(),
                     float(lift[i]) if rotor else 0.0, hud, tmp))
    print(f"{len(jobs)} frames ({len(jobs) / fps:.0f} s of video) from {t[-1]:.0f} s of flight")
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init, initargs=(summ["summary"]["weather"], npz, v.get("max_deflection_deg", 25))) as pool:
        for n, _ in enumerate(pool.imap_unordered(_frame, jobs, chunksize=4)):
            if n % 200 == 0:
                print(f"  {n}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", os.path.join(tmp, "%05d.jpg"),
                    "-c:v", "libx264", "-crf", str(args.crf), "-pix_fmt", "yuv420p", out], check=True)
    for fn in os.listdir(tmp):
        os.remove(os.path.join(tmp, fn))
    os.rmdir(tmp)
    print("wrote", out, f"({os.path.getsize(out) / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fly")
    p.add_argument("--weather", default="calm")
    p.add_argument("--alt", type=float, default=110.0)
    p.add_argument("--legs", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-s", type=float, default=900.0)
    p.add_argument("--out")
    p = sub.add_parser("video")
    p.add_argument("run")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--cruise-speed", type=float, default=8.0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    p.add_argument("--crf", type=int, default=24)
    p.add_argument("--out")
    a = ap.parse_args()
    {"fly": fly, "video": video}[a.cmd](a)


if __name__ == "__main__":
    main()
