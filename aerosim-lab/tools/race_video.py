"""Record a race of a trained policy as a video with the drone's state, orientation and motors.

    python tools/race_video.py runs/race_bc/best --out runs/race_bc/race.mp4

Panels (1920x1080):
  * onboard camera: cinematic lighting by default, reference RGB with --reference or --detector
  * track map: top view, north up, flown path coloured by speed
  * attitude: artificial horizon (actual roll/pitch, with the policy's commanded attitude as a
    yellow marker), heading tape, and a 3D view of the airframe with its thrust vector
  * motors: the quad-X layout as the engine defines it (core/src/vehicle.cpp quad_x:
    M0 front-right, M1 rear-left, M2 front-left, M3 rear-right), each rotor's throttle command
    (0-1) and RPM, plus the policy's collective thrust command
  * state: position, velocity, body rates, battery, and speed / throttle traces

The policy flies one clean episode (no randomisation, no estimator noise) in the state-based
env, as `train_race.py eval` seed 0; frames are taken every 1/--fps s of simulated time.
Needs ffmpeg on PATH for H.264; falls back to OpenCV's mp4v.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy_sim import TRACKS, fly_episode  # noqa: E402

from aerosim.aigp.detectors import load_detector  # noqa: E402
from aerosim.control.teacher import load_any  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


W, H = 1920, 1080
FPV = (10, 10, 1200, 675)                 # x, y, w, h
MAP = (1220, 10, 690, 330)
ATT = (1220, 350, 690, 335)
MOT = (10, 695, 600, 375)
STA = (620, 695, 590, 375)
PLT = (1220, 695, 690, 375)

BG = (14, 10, 8)                          # BGR
PANEL = (28, 22, 19)
EDGE = (63, 56, 50)
FG = (249, 244, 239)
DIM = (190, 176, 165)
ORANGE = (48, 62, 255)
AMBER = (30, 160, 255)
YELLOW = (40, 220, 250)
CYAN = (255, 201, 105)
GREEN = (132, 220, 61)
RED = (94, 77, 255)
SKY = (135, 85, 33)
GROUND = (32, 48, 85)
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

# body (FRD) rotor positions, from MultirotorParams::quad_x: X = {1,-1,1,-1}, Y = {1,-1,-1,1}
ROTORS = [("M0", "FR", (1, 1)), ("M1", "RL", (-1, -1)), ("M2", "FL", (1, -1)), ("M3", "RR", (-1, 1))]
HOVER = 0.29                        # collective thrust (fraction of max) that holds a hover


def configure_vehicle(v):
    """Draw your drone's rotors (any count / layout) and its hover thrust (aerosim.vehicles dict)."""
    global ROTORS, HOVER
    rot = v.get("rotors")
    if rot:
        P = np.array([r["position"][:2] for r in rot], float)
        P = P / max(float(np.max(np.linalg.norm(P, axis=1))), 1e-6) * math.sqrt(2)   # quad-X corners at (+-1, +-1)
        def lab(x, y):
            return ("F" if x > 0.3 else "R" if x < -0.3 else "") + ("R" if y > 0.3 else "L" if y < -0.3 else "")
        ROTORS = [(f"M{i}", lab(x, y) or "-", (float(x), float(y))) for i, (x, y) in enumerate(P)]
    HOVER = float(v["mass"]) * 9.81 / (len(rot or [0] * 4) * float(v["prop"]["max_thrust"]))


def text(img, s, xy, scale=0.55, color=FG, thick=1):
    cv2.putText(img, s, (int(xy[0]), int(xy[1])), FONT, scale, color, thick, AA)


def panel(img, box, title=None):
    x, y, w, h = box
    cv2.rectangle(img, (x, y), (x + w, y + h), PANEL, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), EDGE, 1)
    if title:
        for offset in (13, 20):
            cv2.line(img, (x + offset, y + 24), (x + offset + 4, y + 11), ORANGE, 2, AA)
        text(img, title, (x + 34, y + 24), 0.5, FG)
    cv2.line(img, (x + 1, y + 1), (x + 46, y + 1), ORANGE, 2, AA)


def heat(u):
    """0..1 -> blue..amber..red (BGR)."""
    u = float(np.clip(u, 0, 1))
    stops = [(0.0, (160, 90, 40)), (0.5, (30, 160, 255)), (1.0, (60, 60, 255))]
    for (u0, c0), (u1, c1) in zip(stops[:-1], stops[1:]):
        if u <= u1:
            f = (u - u0) / (u1 - u0)
            return tuple(int(a + (b - a) * f) for a, b in zip(c0, c1))
    return stops[-1][1]


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# ----------------------------------------------------------------------------- flight
def fly(policy, track, fps, seed, detector=None, cinematic=True, vehicle=None):
    """Fly the policy once; keep a frame (camera, state, command, detections) every 1/fps s."""
    frames, trail = [], []
    nxt = [0.0]

    def on_step(env, raw, a, info):
        sim = env.sim
        st = sim.state(0)
        trail.append((st["t"], np.array(st["position"]), float(np.linalg.norm(st["velocity"])),
                      float(np.mean(st["actuators"]))))
        done = info["race"]["finished"] or info["race"]["dnf"] or info.get("crashed")
        if st["t"] < nxt[0] and not done:
            return
        nxt[0] += 1.0 / fps
        cam = sim.camera(0, width=FPV[2], height=FPV[3], cinematic=cinematic and detector is None)
        keep = {k: (np.array(v, float) if hasattr(v, "__len__") and not isinstance(v, str) else v) for k, v in st.items()}
        keep["target"] = None if info["race"]["finished"] else int(info["race"]["next_gate"])
        keep["race_clock"] = float(info["race"]["race_time"])
        kind, sp, thrust = policy.command(a, np.asarray(raw["attitude"], float))
        cmd = {"kind": kind, "thrust": float(thrust),
               "euler": _quat_euler(sp) if kind == "attitude" else None, "rates": None if kind == "attitude" else np.asarray(sp)}
        dets = None
        if detector is not None:                     # the detector sees the AIGP camera's 640x360 frame
            small = np.asarray(sim.camera(0)["rgb"], np.uint8)
            found = detector.detect(small)
            dets = (found, list(getattr(detector, "last_raw", []) or []))
        frames.append((len(trail) - 1, np.asarray(cam["rgb"], np.uint8).copy(), cmd, keep,
                       int(info["race"]["gates_passed"]), dets))

    env, info = fly_episode(policy, track, seed=seed, randomize=False, noise=False, on_step=on_step, vehicle=vehicle)
    return env.sim.gates(), frames, trail, info


def _quat_euler(q):
    w, x, y, z = q
    return np.array([math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
                     math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
                     math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))])


def draw_detections(img, x0, y0, scale, dets):
    """Detector output (computed on the 640x360 frame) over the onboard view."""
    found, raw = dets
    for r in raw:
        b = (np.asarray(r["box"]) * scale).astype(int)
        cv2.rectangle(img, (x0 + b[0], y0 + b[1]), (x0 + b[2], y0 + b[3]), (255, 160, 40), 2, AA)
        text(img, f"gate {r['score']:.2f}", (x0 + b[0], y0 + max(14, b[1] - 6)), 0.5, (255, 160, 40))
        if r.get("kpts") is not None:
            for kx, ky, *c in r["kpts"]:
                if not c or c[0] > 0.3:
                    cv2.circle(img, (x0 + int(kx * scale), y0 + int(ky * scale)), 5, GREEN, -1, AA)
        if r.get("mask") is not None:
            m = cv2.resize((r["mask"] > 0.5).astype(np.uint8), (FPV[2], FPV[3]), interpolation=cv2.INTER_NEAREST) > 0
            roi = img[y0:y0 + FPV[3], x0:x0 + FPV[2]]
            roi[m] = (0.6 * roi[m] + 0.4 * np.array([255, 80, 200])).astype(np.uint8)
    for d in found:
        c = (d.corners * scale).astype(np.int32) + np.array([x0, y0])
        cv2.polylines(img, [c], True, YELLOW, 2, AA)
        if d.t_cam is not None:
            cx, cy = (d.center_px * scale).astype(int)
            text(img, f"{d.range:.1f} m", (x0 + cx - 24, y0 + cy + 6), 0.6, YELLOW, 2)


# ----------------------------------------------------------------------------- widgets
def camera_hud(img, st, track, passed, count, cinematic):
    """A narrow telemetry overlay with the actual sim clock and gate counter."""
    x, y, w, h = FPV
    view = img[y:y + h, x:x + w]
    for row, size, reverse in [(0, 72, False), (h - 100, 100, True)]:
        alpha = np.linspace(0.13, 1, size, dtype=np.float32)
        if reverse:
            alpha = alpha[::-1]
        region = view[row:row + size]
        region[:] = (region * alpha[:, None, None]).astype(np.uint8)
    cv2.fillConvexPoly(view, np.array([[21, 18], [53, 18], [36, 39], [31, 32], [39, 25], [26, 25]]), ORANGE, AA)
    text(view, "AEROSIM", (65, 36), 0.68, FG, 2)
    text(view, f"/   {track.upper()}    /    {'FPV' if cinematic else 'SENSOR RGB'}", (181, 35), 0.51, DIM)
    text(view, "RACE TIME", (w - 272, 36), 0.46, DIM)
    text(view, f"{st['race_clock']:06.2f} s", (w - 160, 39), 0.88, FG, 2)
    speed = float(np.linalg.norm(st["velocity"]))
    for x0, title, value in [(24, "SPEED  M/S", f"{speed:.1f}"), (172, "ALTITUDE  M", f"{st['altitude']:.1f}"),
                             (w - 165, "GATES", f"{passed:02d} / {count:02d}")]:
        text(view, title, (x0, h - 56), 0.42, DIM)
        text(view, value, (x0, h - 22), 0.95, FG, 2)
    for i in range(count):
        a, b = int(i * w / count), int((i + 1) * w / count)
        cv2.rectangle(view, (a, h - 6), (b - 3, h - 2), ORANGE if i < passed else EDGE, -1)


def horizon(img, c, R, roll, pitch, roll_cmd, pitch_cmd):
    """Artificial horizon: sky/ground split by the actual attitude; yellow = commanded."""
    k = R / math.radians(45)                       # pixels per radian of pitch
    S = 2 * R + 2
    hz = np.zeros((S, S, 3), np.uint8)
    hz[:] = SKY
    cc = np.array([S / 2, S / 2])
    d = np.array([math.cos(roll), -math.sin(roll)])      # horizon direction on screen
    n = np.array([math.sin(roll), math.cos(roll)])       # towards the ground
    h0 = cc + n * k * pitch
    L = 4 * R
    poly = np.array([h0 - d * L, h0 + d * L, h0 + d * L + n * L, h0 - d * L + n * L], np.int32)
    cv2.fillPoly(hz, [poly], GROUND, AA)
    cv2.line(hz, tuple((h0 - d * L).astype(int)), tuple((h0 + d * L).astype(int)), FG, 2, AA)
    for deg in (-30, -20, -10, 10, 20, 30):          # pitch ladder
        p = cc + n * k * (pitch - math.radians(deg))
        half = R * (0.22 if deg % 20 else 0.34)
        a_, b_ = p - d * half, p + d * half
        cv2.line(hz, tuple(a_.astype(int)), tuple(b_.astype(int)), FG, 1, AA)
        text(hz, f"{abs(deg)}", b_ + d * 6 + np.array([0, 4]), 0.35, FG)
    # commanded attitude: where the horizon line would be, as a dashed yellow line
    if roll_cmd is not None:                          # a CTBR policy commands rates, not an attitude
        hc = cc + np.array([math.sin(roll_cmd), math.cos(roll_cmd)]) * k * pitch_cmd
        dc = np.array([math.cos(roll_cmd), -math.sin(roll_cmd)])
        for s0 in np.arange(-R, R, 16):
            a_, b_ = hc + dc * s0, hc + dc * (s0 + 9)
            cv2.line(hz, tuple(a_.astype(int)), tuple(b_.astype(int)), YELLOW, 2, AA)
    mask = np.zeros((S, S), np.uint8)
    cv2.circle(mask, (S // 2, S // 2), R, 255, -1, AA)
    x0, y0 = int(c[0] - S / 2), int(c[1] - S / 2)
    roi = img[y0:y0 + S, x0:x0 + S]
    m = mask[..., None].astype(np.float32) / 255
    roi[:] = (hz * m + roi * (1 - m)).astype(np.uint8)
    cv2.circle(img, tuple(map(int, c)), R, EDGE, 2, AA)
    # fixed aircraft symbol
    cx, cy = map(int, c)
    cv2.line(img, (cx - 46, cy), (cx - 14, cy), ORANGE, 4, AA)
    cv2.line(img, (cx + 14, cy), (cx + 46, cy), ORANGE, 4, AA)
    cv2.circle(img, (cx, cy), 4, ORANGE, -1, AA)
    # roll scale and pointer
    for deg in (-60, -45, -30, -20, -10, 0, 10, 20, 30, 45, 60):
        a = math.radians(deg) - math.pi / 2
        r0, r1 = R + 3, R + (12 if deg % 30 == 0 else 7)
        cv2.line(img, (int(cx + r0 * math.cos(a)), int(cy + r0 * math.sin(a))),
                 (int(cx + r1 * math.cos(a)), int(cy + r1 * math.sin(a))), DIM, 1, AA)
    a = -roll - math.pi / 2
    tip = (cx + (R - 4) * math.cos(a), cy + (R - 4) * math.sin(a))
    cv2.circle(img, (int(tip[0]), int(tip[1])), 5, FG, -1, AA)


def heading_tape(img, box, yaw_deg):
    x, y, w, h = box
    cv2.rectangle(img, (x, y), (x + w, y + h), (22, 17, 15), -1)
    ppd = w / 120.0
    for deg in range(int(yaw_deg) - 70, int(yaw_deg) + 71):
        if deg % 10:
            continue
        px = int(x + w / 2 + (deg - yaw_deg) * ppd)
        if not x < px < x + w:
            continue
        dd = deg % 360
        lab = {0: "N", 90: "E", 180: "S", 270: "W"}.get(dd, f"{dd:03d}" if dd % 30 == 0 else "")
        cv2.line(img, (px, y + h - (12 if lab else 6)), (px, y + h), DIM, 1, AA)
        if lab:
            (tw, _), _ = cv2.getTextSize(lab, FONT, 0.4, 1)
            text(img, lab, (px - tw // 2, y + 15), 0.4, FG if len(lab) == 1 else DIM)
    cv2.line(img, (x + w // 2, y), (x + w // 2, y + h), ORANGE, 2, AA)
    text(img, f"{yaw_deg % 360:05.1f}", (x + w // 2 - 22, y + h + 16), 0.45, ORANGE)


def airframe_3d(img, c, scale, q, act):
    """The quad in 3D, from a fixed camera south of the track looking north, 55 deg down."""
    az, el = 0.0, math.radians(55)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    right = np.array([-math.sin(az), math.cos(az), 0.0])
    up = np.cross(right, fwd)
    Rb = quat_R(q)

    def proj(p_body):
        p = Rb @ p_body
        return (int(c[0] + scale * (p @ right)), int(c[1] - scale * (p @ up)))

    def depth(p_body):
        return float((Rb @ p_body) @ fwd)

    # ground reference grid (level plane under the drone)
    for gx in np.linspace(-0.9, 0.9, 7):
        for a_, b_ in (((gx, -0.9, 0.5), (gx, 0.9, 0.5)), ((-0.9, gx, 0.5), (0.9, gx, 0.5))):
            pa = (int(c[0] + scale * (np.array(a_) @ right)), int(c[1] - scale * (np.array(a_) @ up)))
            pb = (int(c[0] + scale * (np.array(b_) @ right)), int(c[1] - scale * (np.array(b_) @ up)))
            cv2.line(img, pa, pb, (48, 40, 36), 1, AA)
    top = (int(c[0] + scale * (np.array([0.9, 0, 0.5]) @ right)), int(c[1] - scale * (np.array([0.9, 0, 0.5]) @ up)))
    text(img, "N", (top[0] - 6, top[1] - 6), 0.45, DIM)

    arm = 0.62
    parts = []
    for i, (name, lab, (sx, sy)) in enumerate(ROTORS):
        hub = np.array([sx, sy, 0.0]) * arm / math.sqrt(2)
        parts.append((depth(hub), i, hub))
    # arms and body
    for _, i, hub in parts:
        cv2.line(img, proj(np.zeros(3)), proj(hub), (120, 110, 104), 4, AA)
    body = [np.array(p) for p in ((0.2, 0.1, 0), (0.2, -0.1, 0), (-0.2, -0.1, 0), (-0.2, 0.1, 0))]
    cv2.fillPoly(img, [np.array([proj(p) for p in body], np.int32)], (70, 62, 58), AA)
    # front marker (the camera side)
    cv2.line(img, proj(np.array([0.2, 0, 0])), proj(np.array([0.42, 0, 0])), ORANGE, 4, AA)
    cv2.circle(img, proj(np.array([0.42, 0, 0])), 5, ORANGE, -1, AA)
    # rotor discs, far ones first, coloured by throttle
    ang = np.linspace(0, 2 * math.pi, 28)
    for _, i, hub in sorted(parts, key=lambda t: -t[0]):
        ring = [proj(hub + 0.2 * np.array([math.cos(t), math.sin(t), 0])) for t in ang]
        col = heat(act[i])
        overlay = img.copy()
        cv2.fillPoly(overlay, [np.array(ring, np.int32)], col, AA)
        cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
        cv2.polylines(img, [np.array(ring, np.int32)], True, col, 2, AA)
        text(img, ROTORS[i][0], np.array(proj(hub)) + np.array([-10, 5]), 0.4, FG)
    # thrust vector: body -z, length by mean throttle
    tl = 0.25 + 0.9 * float(np.mean(act))
    cv2.arrowedLine(img, proj(np.zeros(3)), proj(np.array([0, 0, -tl])), GREEN, 2, AA, tipLength=0.15)


def motors(img, box, act, rpm, thrust_cmd, max_rpm):
    x, y, w, h = box
    n = len(ROTORS)
    panel(img, box, "MOTORS  (quad-X, top view, nose up)" if n == 4 else f"MOTORS  ({n} rotors, top view, nose up)")
    # diagram
    cx, cy, d = x + 165, y + 205, 92
    for _, _, (sx, sy) in ROTORS:
        cv2.line(img, (cx, cy), (int(cx + sy * d), int(cy - sx * d)), (110, 100, 94), 6, AA)
    cv2.rectangle(img, (cx - 22, cy - 34), (cx + 22, cy + 34), (70, 62, 58), -1)
    cv2.arrowedLine(img, (cx, cy + 10), (cx, cy - 58), ORANGE, 3, AA, tipLength=0.3)
    text(img, "nose", (cx - 18, cy - 64), 0.4, ORANGE)
    for i, (name, lab, (sx, sy)) in enumerate(ROTORS):
        px, py = int(cx + sy * d), int(cy - sx * d)      # body x forward = screen up, y right
        r_full = 46 if n <= 4 else (34 if n <= 6 else 26)
        cv2.circle(img, (px, py), r_full, (50, 43, 39), -1, AA)
        cv2.circle(img, (px, py), max(3, int(r_full * act[i])), heat(act[i]), -1, AA)
        cv2.circle(img, (px, py), r_full, EDGE, 1, AA)
        text(img, f"{name} {lab}", (px - 26, py - r_full - 6), 0.42, FG)
        text(img, f"{act[i] * 100:3.0f}%", (px - 20, py + 6), 0.5, FG, 1)
    # bars
    bx, by, bh = x + 345, y + 60, 250
    bw = 36 if n <= 4 else max(12, int(196 / n) - 8)
    gap = 14 if n <= 4 else 8
    for i, (name, lab, _) in enumerate(ROTORS):
        xx = bx + i * (bw + gap)
        cv2.rectangle(img, (xx, by), (xx + bw, by + bh), (45, 38, 34), -1)
        fh = int(bh * float(np.clip(act[i], 0, 1)))
        cv2.rectangle(img, (xx, by + bh - fh), (xx + bw, by + bh), heat(act[i]), -1)
        # RPM tick
        ry = int(by + bh - bh * float(np.clip(rpm[i] / max_rpm, 0, 1)))
        cv2.line(img, (xx - 4, ry), (xx + bw + 4, ry), FG, 2, AA)
        text(img, name, (xx + 6, by + bh + 20), 0.45, FG)
        text(img, f"{rpm[i] / 1000:4.1f}k", (xx, by + bh + 40), 0.4, DIM)
    # collective thrust command from the policy (hover = 0.29)
    tx = bx + n * (bw + gap) + 8
    text(img, "cmd", (tx - 2, by - 8), 0.4, DIM)
    cv2.rectangle(img, (tx, by), (tx + 14, by + bh), (45, 38, 34), -1)
    th = int(bh * float(np.clip(thrust_cmd, 0, 1)))
    cv2.rectangle(img, (tx, by + bh - th), (tx + 14, by + bh), GREEN, -1)
    hy = int(by + bh - bh * HOVER)
    cv2.line(img, (tx - 3, hy), (tx + 17, hy), DIM, 1, AA)
    text(img, "throttle 0-100% (bar), RPM (white tick), policy thrust cmd (green)", (x + 12, y + h - 10), 0.38, DIM)


def state_panel(img, box, st, cmd, g, n_gates):
    x, y, w, h = box
    panel(img, box, "VEHICLE STATE")
    roll, pitch, yaw = np.degrees(st["euler"])
    om = np.degrees(st["omega"])
    v = st["velocity"]
    Rb = quat_R(st["quaternion"])
    vb = Rb.T @ v
    rows = [
        ("time", f"{st['t']:6.2f} s", FG),
        ("speed", f"{np.linalg.norm(v):5.2f} m/s", AMBER),
        ("gates", f"{g} / {n_gates}", CYAN),
        ("altitude", f"{st['altitude']:5.2f} m", FG),
        ("position N E D", f"{st['position'][0]:+6.1f} {st['position'][1]:+6.1f} {st['position'][2]:+5.1f} m", FG),
        ("vel body F R D", f"{vb[0]:+5.1f} {vb[1]:+5.1f} {vb[2]:+5.1f} m/s", FG),
        ("roll pitch yaw", f"{roll:+6.1f} {pitch:+6.1f} {yaw % 360:6.1f} deg", FG),
        (("cmd roll pitch", f"{math.degrees(cmd['euler'][0]):+6.1f} {math.degrees(cmd['euler'][1]):+6.1f} deg", YELLOW)
         if cmd["euler"] is not None else
         ("cmd rates", " ".join(f"{math.degrees(r):+5.0f}" for r in cmd["rates"]) + " deg/s", YELLOW)),
        ("rates p q r", f"{om[0]:+6.0f} {om[1]:+6.0f} {om[2]:+6.0f} deg/s", FG),
        ("battery", f"{st['battery_v']:5.2f} V  {st['battery_a']:5.1f} A  {st['battery_soc'] * 100:4.1f}%", FG),
    ]
    for i, (k, val, col) in enumerate(rows):
        yy = y + 58 + i * 31
        if i % 2 == 0:
            cv2.rectangle(img, (x + 10, yy - 21), (x + w - 10, yy + 7), (37, 31, 27), -1)
        text(img, k.upper(), (x + 16, yy), 0.45, DIM)
        text(img, val, (x + 200, yy), 0.58 if i < 3 else 0.52, col, 2 if i < 3 else 1)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", help="directory, model file (.zip .onnx .pt2 .pt) or config (.json .yaml)")
    ap.add_argument("--detector", help="draw a gate detector's view on the camera: classic, YOLO .pt/.onnx or config")
    ap.add_argument("--track", default="vq2", choices=TRACKS)
    ap.add_argument("--vehicle", help="your drone (tools/my_drone.py): name, vehicle file, spec sheet or URDF")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reference", action="store_true", help="Show the sensor camera lighting instead of spectator lighting")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to hold the last frame")
    args = ap.parse_args()
    if args.fps <= 0 or args.hold < 0:
        ap.error("FPS must be positive and hold time must be nonnegative")
    out = args.out or (os.path.join(args.policy, "race.mp4") if not args.policy.startswith("controller:") else os.path.join(ROOT, "runs", "controllers", args.policy[11:].replace("/", "_").replace(".json", "") + ".mp4"))

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    print("flying...", flush=True)
    with open(os.path.join(ROOT, "data", TRACKS[args.track][0])) as f:
        track = json.load(f)
    policy = load_any(args.policy, track, args.vehicle)
    if args.vehicle:
        from aerosim.vehicles import load_vehicle
        configure_vehicle(load_vehicle(args.vehicle))
    detector = load_detector(args.detector) if args.detector else None
    print(policy.describe() + ("\n" + detector.describe() if detector else ""), flush=True)
    cinematic = not args.reference and detector is None
    gates, frames, trail, info = fly(policy, args.track, args.fps, args.seed, detector, cinematic=cinematic,
                                     vehicle=args.vehicle)
    rs = info["race"]
    n_gates = len(gates) * track.get("laps", 1) if track.get("loop", True) else len(gates) - 1
    t_end = trail[-1][0]
    result = (f"FINISHED  {rs['race_time']:.2f} s" if rs["finished"]
              else f"DNF: {rs['dnf_reason'] or 'stalled'}")
    max_rpm = max(1.0, max(float(np.max(f[3]["rotor_rpm"])) for f in frames)) * 1.05
    print(f"{result}; {len(frames)} frames", flush=True)

    # static layer
    base = np.full((H, W, 3), BG, np.uint8)
    for box, title in ((MAP, "TRACK  (top view, north up)"), (ATT, "ATTITUDE"), (PLT, None)):
        panel(base, box, title)
    pts = np.array([g["center"][:2] for g in gates] + [s[1][:2] for s in trail])
    mx, my, mw, mh = MAP[0] + 10, MAP[1] + 34, MAP[2] - 20, MAP[3] - 44
    e0, e1 = pts[:, 1].min() - 3, pts[:, 1].max() + 3
    n0, n1 = pts[:, 0].min() - 3, pts[:, 0].max() + 3
    sc = min(mw / (e1 - e0), mh / (n1 - n0))
    ox, oy = mx + (mw - sc * (e1 - e0)) / 2, my + (mh - sc * (n1 - n0)) / 2

    def to_px(p):
        return int(ox + (p[1] - e0) * sc), int(oy + (n1 - p[0]) * sc)
    for e in range(math.ceil(e0 / 10), math.ceil(e1 / 10)):
        cv2.line(base, to_px((n0, 10 * e)), to_px((n1, 10 * e)), (44, 36, 32), 1)
    for n in range(math.ceil(n0 / 10), math.ceil(n1 / 10)):
        cv2.line(base, to_px((10 * n, e0)), to_px((10 * n, e1)), (44, 36, 32), 1)
    for i, g in enumerate(gates):
        c = np.array(g["center"])
        side = np.array([-math.sin(g["yaw"]), math.cos(g["yaw"])]) * g["width"] / 2 * 1.8
        p1, p2 = to_px(c[:2] - side), to_px(c[:2] + side)
        cv2.line(base, p1, p2, CYAN, 3, AA)
        text(base, "S" if i == 0 else str(i), (p2[0] + 4, p2[1] - 3), 0.38, DIM)

    px0, py0, pw, ph = PLT[0] + 50, PLT[1] + 30, PLT[2] - 70, 150
    qx0, qy0, qh = px0, PLT[1] + 225, 110
    text(base, "speed m/s", (PLT[0] + 12, PLT[1] + 22), 0.45, DIM)
    text(base, "mean throttle %", (PLT[0] + 12, qy0 - 12), 0.45, DIM)
    vtop = max(10, math.ceil(max(row[2] for row in trail) / 5) * 5)
    for v in range(0, vtop + 1, vtop // 5):
        yy = int(py0 + ph - v / vtop * ph)
        cv2.line(base, (px0, yy), (px0 + pw, yy), (40, 33, 30), 1)
        text(base, f"{v}", (px0 - 26, yy + 5), 0.38, DIM)
    for u in (0, 50, 100):
        yy = int(qy0 + qh - u / 100 * qh)
        cv2.line(base, (qx0, yy), (qx0 + pw, yy), (40, 33, 30), 1)
        text(base, f"{u}", (qx0 - 32, yy + 5), 0.38, DIM)
    text(base, f"AEROSIM   /   {args.track.upper()}   /   {args.policy[-54:]}", (PLT[0] + 12, PLT[1] + PLT[3] - 10), 0.42, DIM)

    def sx(t):
        return int(px0 + t / max(t_end, 1e-6) * pw)

    ffmpeg = shutil.which("ffmpeg")
    proc = writer = None
    if ffmpeg:
        proc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                 "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-", "-c:v", "libx264",
                                 "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out],
                                stdin=subprocess.PIPE)
    else:
        writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))

    def emit(img):
        if proc:
            proc.stdin.write(img.tobytes())
        else:
            writer.write(img)

    img = None
    for fi, (k, rgb, cmd, st, g, dets) in enumerate(frames):
        img = base.copy()
        # onboard camera
        x, y, w, h = FPV
        img[y:y + h, x:x + w] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)[:h, :w]
        if dets is not None:
            draw_detections(img, x, y, w / 640.0, dets)
        cv2.rectangle(img, (x, y), (x + w, y + h), EDGE, 1)
        camera_hud(img, st, args.track, g, n_gates, cinematic)
        # map
        tr = trail[:k + 1]
        for a_, b_ in zip(tr[:-1:2], tr[2::2]):
            cv2.line(img, to_px(a_[1]), to_px(b_[1]), heat(b_[2] / 10.0), 2, AA)
        p = st["position"]
        yaw = st["euler"][2]
        if st["target"] is not None:
            target = np.array(gates[st["target"]]["center"])
            cv2.circle(img, to_px(target), 10, AMBER, 1, AA)
            # Use the spare margins on tall courses for the next checkpoint.
            if mw - (e1 - e0) * sc > 280:
                text(img, "NEXT GATE", (mx + 12, my + 65), 0.43, DIM)
                text(img, "S" if st["target"] == 0 else f"{st['target']:02d}", (mx + 12, my + 108), 1.23, AMBER, 2)
                text(img, "DISTANCE", (mx + 12, my + 166), 0.43, DIM)
                text(img, f"{np.linalg.norm(target - p):.1f} m", (mx + 12, my + 201), 0.77, FG, 2)
                text(img, "HEIGHT", (mx + mw - 120, my + 65), 0.43, DIM)
                text(img, f"{-target[2]:.1f} m", (mx + mw - 120, my + 104), 0.77, CYAN, 2)
                text(img, "HEADING", (mx + mw - 120, my + 166), 0.43, DIM)
                text(img, f"{math.degrees(yaw) % 360:05.1f}", (mx + mw - 120, my + 201), 0.77, FG, 2)
        cv2.circle(img, to_px(p), 9, FG, 1, AA)
        cv2.circle(img, to_px(p), 6, ORANGE, -1, AA)
        hp = np.array(to_px(p)) + 16 * np.array([math.sin(yaw), -math.cos(yaw)])
        cv2.line(img, to_px(p), tuple(hp.astype(int)), ORANGE, 2, AA)
        # attitude
        ax, ay, aw, ah = ATT
        roll_c, pitch_c = (cmd["euler"][0], cmd["euler"][1]) if cmd["euler"] is not None else (None, None)
        horizon(img, (ax + 160, ay + 158), 118, st["euler"][0], st["euler"][1], roll_c, pitch_c)
        heading_tape(img, (ax + 330, ay + 280, 340, 26), math.degrees(yaw))
        airframe_3d(img, (ax + 505, ay + 150), 125, st["quaternion"], st["actuators"])
        text(img, "actual", (ax + 20, ay + 318), 0.4, FG)
        text(img, "- - commanded", (ax + 80, ay + 318), 0.4, YELLOW)
        text(img, "airframe (fixed view from south, above)", (ax + 350, ay + 24), 0.45, DIM)
        # motors and state
        motors(img, MOT, st["actuators"], st["rotor_rpm"], cmd["thrust"], max_rpm)
        state_panel(img, STA, st, cmd, g, n_gates)
        # traces
        pts_v = np.array([(sx(s[0]), int(py0 + ph - min(s[2], vtop) / vtop * ph)) for s in tr[::3]], np.int32)
        pts_u = np.array([(sx(s[0]), int(qy0 + qh - s[3] * qh)) for s in tr[::3]], np.int32)
        if len(pts_v) > 1:
            cv2.polylines(img, [pts_v], False, AMBER, 2, AA)
            cv2.polylines(img, [pts_u], False, GREEN, 2, AA)
        cv2.line(img, (sx(st["t"]), py0), (sx(st["t"]), qy0 + qh), DIM, 1)
        if fi == len(frames) - 1:
            col = GREEN if rs["finished"] else RED
            (tw, th), _ = cv2.getTextSize(result, FONT, 1.6, 3)
            cx, cy = x + w // 2 - tw // 2, y + h // 2
            cv2.rectangle(img, (cx - 20, cy - th - 20), (cx + tw + 20, cy + 20), (0, 0, 0), -1)
            text(img, result, (cx, cy), 1.6, col, 3)
        emit(img)
    for _ in range(int(args.hold * args.fps)):
        emit(img)
    if proc:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the race")
    else:
        writer.release()
    cv2.imwrite(os.path.splitext(out)[0] + "_final.png", img)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
