"""Replay video of a dogfight log (tools/dogfight.py output).

    PYTHONPATH=python .venv/bin/python tools/dogfight_video.py runs/dogfight/seed3 --t0 0 --t1 45

A director camera follows the action: whoever is about to score or be shot down, otherwise the closest
fight. Each Stork is drawn from its CAD mesh with live control surfaces, tinted by team. Tracers, smoke
from damaged and downed aircraft, name tags with health bars, a kill feed, the score and a minimap go on
top. Writes <run>/dogfight.mp4 (1280x720, 20 fps, real time).
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from aerosim.fixedwing import AirframeMesh, euler_to_quat, quat_to_R  # noqa: E402

TEAM_BGR = {"Blue": (235, 140, 40), "Red": (50, 60, 230)}
TRACER_BGR = {"Blue": (255, 240, 150), "Red": (120, 200, 255)}
FOV = 60.0
PARTS = ("wing_L", "wing_R", "tail", "motor", "battery", "avionics", "fuselage")
HP_MAX = {"wing_L": 4, "wing_R": 4, "tail": 3, "motor": 3, "battery": 3, "avionics": 2, "fuselage": 6}


def load(run):
    with open(os.path.join(run, "battle.jsonl")) as fh:
        meta = json.loads(fh.readline())["meta"]
        frames = [json.loads(l) for l in fh]
    return meta, frames


def look_at(cam, target):
    v = np.asarray(target, float) - cam
    return euler_to_quat(0.0, math.atan2(-v[2], math.hypot(v[0], v[1])), math.atan2(v[1], v[0]))


def health(hp):
    return float(np.mean([hp[k] / HP_MAX[k] for k in PARTS]))


def plan(meta, frames, t0, t1):
    """Camera per frame: (frame index, cam pos, look point, focus idx). Smoothed, sequential."""
    names = {c["name"]: c["idx"] for c in meta["crafts"]}
    kills = [e for e in meta["events"] if e["kind"] == "kill"]
    hits = [e for e in meta["events"] if e["kind"] == "hit"]
    out, cam_s, look_s, focus = [], None, None, None
    hold_until = -1.0
    for fi, fr in enumerate(frames):
        t = fr["t"]
        if t < t0 or t > t1:
            continue
        cs = fr["c"]
        P = [np.array(c["p"]) for c in cs]
        if t >= hold_until:
            new = None
            nxt = [k for k in kills if t - 2.0 <= k["t"] <= t + 5.0]       # a kill coming up: film it
            if nxt:
                new = names[nxt[0]["target"]]
            else:
                hs = [h for h in hits if t <= h["t"] <= t + 3.0 and not h["friendly"]]
                if hs:
                    new = names[hs[0]["target"]]
                else:                                                         # closest live pair
                    best = 1e9
                    for i, a in enumerate(cs):
                        for j, b in enumerate(cs):
                            if i < j and a["alive"] and b["alive"] and meta["crafts"][i]["team"] != meta["crafts"][j]["team"]:
                                d = np.linalg.norm(P[i] - P[j])
                                if d < best:
                                    best, new = d, i
            if new is not None and new != focus:
                focus = new
                hold_until = t + 3.0
        c = cs[focus]
        p = P[focus]
        R = quat_to_R(np.array(c["q"]))
        vel = R[:, 0]
        # the other aircraft in shot: its attacker if someone is behind it, else its target
        other = None
        for j, o in enumerate(cs):
            if j != focus and o["tgt"] == focus and o["alive"] and np.linalg.norm(P[j] - p) < 160:
                other = j
        if other is None and c["tgt"] is not None and np.linalg.norm(P[c["tgt"]] - p) < 160:
            other = c["tgt"]
        heading = math.atan2(vel[1], vel[0])
        if c["wreck"]:
            cam = p + np.array([-14 * math.cos(heading), -14 * math.sin(heading), -6.0])
            look = p
        elif other is not None:
            mid = 0.5 * (p + P[other])
            sep = np.linalg.norm(P[other] - p)
            back = p - P[other]
            back[2] = 0
            back = back / max(np.linalg.norm(back), 1e-3)
            side = np.array([-back[1], back[0], 0.0])
            cam = p + back * (9 + 0.12 * sep) + side * (4 + 0.05 * sep) + np.array([0, 0, -3.0])
            look = 0.65 * p + 0.35 * mid
        else:
            cam = p - 9 * np.array([math.cos(heading), math.sin(heading), 0]) + np.array([0, 0, -2.5])
            look = p + 6 * vel
        cam_s = cam if cam_s is None else cam_s + 0.12 * (cam - cam_s)
        look_s = look if look_s is None else look_s + 0.25 * (look - look_s)
        # keep the focus aircraft close to the camera even when it accelerates
        dv = p - cam_s
        if np.linalg.norm(dv) > 40:
            cam_s = p - dv / np.linalg.norm(dv) * 40
        out.append((fi, cam_s.copy(), look_s.copy(), focus))
    return out


def project(cam, Rc, W, H, pw):
    v = (np.asarray(pw) - cam) @ Rc
    if v[0] < 0.5:
        return None
    f = W / 2 / math.tan(math.radians(FOV) / 2)
    return int(W / 2 + f * v[1] / v[0]), int(H / 2 + f * v[2] / v[0]), float(v[0])


def text(img, s, xy, scale, color=(245, 245, 245), th=2):
    import cv2
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 15, 15), th + 2, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def _tinted(mesh, bgr, k=0.45):
    import copy
    m = copy.copy(mesh)
    rgb = np.array(bgr[::-1], float)
    m.C = mesh.C * (1 - k) + rgb * k
    return m


def _worker(args):
    import cv2
    from aerosim.surveillance.autonomy import world_sim
    run, k, nw, shots, W, H, tmp = args
    meta, frames = load(run)
    teams = [c["team"] for c in meta["crafts"]]
    names = [c["name"] for c in meta["crafts"]]
    base = AirframeMesh(os.path.join(ROOT, "data", "vehicles", "stork_cad", "stork_render.npz"), 20.0)
    mesh = {tm: _tinted(base, TEAM_BGR[tm]) for tm in TEAM_BGR}
    sim = world_sim("calm", 1)
    centre = np.array(meta["centre"])
    kills = [e for e in meta["events"] if e["kind"] == "kill"]
    hits = [e for e in meta["events"] if e["kind"] == "hit" and not e["friendly"]]
    for s in range(k, len(shots), nw):
        fi, cam, look, focus = shots[s]
        cam = np.array(cam)
        g = sim.terrain_height(float(cam[0]), float(cam[1]))
        cam[2] = min(cam[2], -(g + 1.0))
        fr = frames[fi]
        t = fr["t"]
        q = look_at(cam, look)
        Rc = quat_to_R(q)
        img = np.asarray(sim.render_view(cam.tolist(), q, width=W, height=H, hfov_deg=FOV, max_depth=5000,
                                         cinematic=True)["rgb"], np.uint8)[:, :, ::-1].copy()
        cs = fr["c"]
        # smoke: trail of the last few seconds for damaged / downed aircraft
        for i, c in enumerate(cs):
            hl = health(c["hp"])
            if hl > 0.85 and c["alive"]:
                continue
            dense = 1.0 if not c["alive"] else (0.85 - hl) * 2
            for back in range(1, 60, 2):
                if fi - back < 0:
                    break
                pc = frames[fi - back]["c"][i]
                if pc["wreck"] and back > 2:
                    continue
                pr = project(cam, Rc, W, H, pc["p"])
                if pr is None:
                    continue
                r = int(np.clip((0.4 + 0.05 * back) * 900 / pr[2], 1, 60))
                over = img.copy()
                shade = 60 if not c["alive"] else 150
                cv2.circle(over, pr[:2], r, (shade, shade, shade), -1, cv2.LINE_AA)
                a = max(0.0, 0.5 * dense * (1 - back / 60))
                cv2.addWeighted(over, a, img, 1 - a, 0, img)
        # tracers: each round as a short streak away from its shooter
        for b in fr["b"]:
            p = np.array(b[:3])
            o = int(b[3])
            d = p - np.array(cs[o]["p"])
            n = np.linalg.norm(d)
            if n < 1.0:
                continue
            tail = p - d / n * 5.0
            a, c2 = project(cam, Rc, W, H, p), project(cam, Rc, W, H, tail)
            if a and c2:
                cv2.line(img, a[:2], c2[:2], TRACER_BGR[teams[o]], 2, cv2.LINE_AA)
        # aircraft, far to near
        order = sorted(range(len(cs)), key=lambda i: -np.linalg.norm(np.array(cs[i]["p"]) - cam))
        for i in order:
            c = cs[i]
            mesh[teams[i]].draw(img, cam, q, W, H, FOV, np.array(c["p"]), np.array(c["q"]), c["act"])
            pr = project(cam, Rc, W, H, c["p"])
            if pr is None or pr[2] > 900:
                continue
            u, v, z = pr
            col = TEAM_BGR[teams[i]]
            off = int(np.clip(700 / z, 14, 70))
            label = names[i] + ("" if c["alive"] else "  DOWN")
            text(img, label, (u - 30, v - off - 10), 0.5, col, 1)
            hl = health(c["hp"])
            cv2.rectangle(img, (u - 30, v - off - 4), (u + 30, v - off), (30, 30, 30), -1)
            cv2.rectangle(img, (u - 30, v - off - 4), (u - 30 + int(60 * hl), v - off),
                          (80, 220, 80) if hl > 0.6 else (40, 190, 240) if hl > 0.3 else (40, 40, 230), -1)
            if c["fire"]:
                text(img, "*", (u + 34, v - off), 0.6, (80, 240, 255), 2)
        # hit markers on screen
        for h in hits:
            if t - 0.6 <= h["t"] <= t:
                j = names.index(h["target"])
                pr = project(cam, Rc, W, H, cs[j]["p"])
                if pr:
                    text(img, f"HIT {h['part'].replace('_', ' ')}", (pr[0] + 18, pr[1] + 18), 0.55, (60, 230, 255), 1)
        # HUD: score, clock, kill feed, minimap
        alive = {tm: sum(1 for i, c in enumerate(cs) if c["alive"] and teams[i] == tm) for tm in TEAM_BGR}
        text(img, "BLUE", (24, 44), 0.9, TEAM_BGR["Blue"])
        text(img, f"{alive['Blue']}  -  {alive['Red']}", (110, 44), 0.9)
        text(img, "RED", (210, 44), 0.9, TEAM_BGR["Red"])
        text(img, f"{int(t // 60)}:{t % 60:04.1f}", (W // 2 - 40, 44), 0.9)
        y = 40
        for e in kills:
            if e["t"] <= t <= e["t"] + 10:
                who = f"{e['by']} > " if e["by"] else ""
                text(img, f"{who}{e['target']}  ({e['cause']})", (W - 520, y), 0.55, TEAM_BGR[e["team"]], 1)
                y += 26
        mm, ms = 170, 1400.0
        x0, y0 = W - mm - 20, H - mm - 20
        over = img.copy()
        cv2.rectangle(over, (x0, y0), (x0 + mm, y0 + mm), (20, 20, 20), -1)
        cv2.addWeighted(over, 0.5, img, 0.5, 0, img)
        for i, c in enumerate(cs):
            dx = (c["p"][1] - centre[1]) / ms * mm + mm / 2          # east -> right
            dy = -(c["p"][0] - centre[0]) / ms * mm + mm / 2         # north -> up
            if 0 <= dx < mm and 0 <= dy < mm:
                rr = 5 if i == focus else 3
                cv2.circle(img, (int(x0 + dx), int(y0 + dy)), rr, TEAM_BGR[teams[i]] if c["alive"] else (90, 90, 90), -1)
        fc = cs[focus]
        text(img, f"{names[focus]}  {fc['mode']}   {fc['v']:4.1f} m/s   {fc['g']:+4.1f} g   alt {-fc['p'][2] - 37:4.0f} m   "
                  f"ammo {fc['ammo']}", (24, H - 26), 0.6)
        text(img, "aerosim FDM | AI dogfight (game)", (24, H - 56), 0.5, (200, 200, 200), 1)
        cv2.imwrite(os.path.join(tmp, f"f{s:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return k


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    meta, frames = load(a.run)
    shots = plan(meta, frames, a.t0, a.t1)
    tmp = tempfile.mkdtemp(prefix="dfv_", dir=a.run)
    print(f"{len(shots)} frames on {a.workers} workers", flush=True)
    jobs = [(a.run, k, a.workers, [(f, c.tolist(), l.tolist(), fo) for f, c, l, fo in shots], a.width, a.height, tmp)
            for k in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for k in pool.imap_unordered(_worker, jobs):
            print(f"  worker {k} done", flush=True)
    prev = None
    for s in range(len(shots)):
        fn = os.path.join(tmp, f"f{s:05d}.jpg")
        if not os.path.exists(fn) and prev:
            shutil.copyfile(prev, fn)
        prev = fn if os.path.exists(fn) else prev
    out = a.out or os.path.join(a.run, "dogfight.mp4")
    fps = round(1.0 / meta["dt"])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(tmp, "f%05d.jpg"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", out], check=True)
    shutil.rmtree(tmp)
    print("wrote", out)


if __name__ == "__main__":
    main()
