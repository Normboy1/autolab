"""In-sim photos of a flown fixed-wing / quadplane run: key moments, framed like a photographer would.

    PYTHONPATH=python .venv/bin/python tools/sim_photos.py runs/fixed_wing/stork_survey_calm
    PYTHONPATH=python .venv/bin/python tools/sim_photos.py runs/fixed_wing/stork_vtol_calm

Each shot picks a moment from telemetry.npz (by phase), places the camera relative to the aircraft's
heading (azimuth from the nose, elevation, distance in wingspans), renders the open world with the
cinematic renderer and draws the CAD airframe at its logged attitude with live surfaces / rotors.
Writes photos/<nn>_<name>.jpg (1920x1080) and a contact sheet.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from aerosim.fixedwing import AirframeMesh, euler_to_quat, load_fixed_wing  # noqa: E402
from fly_fixed_wing import make_sim, render_npz  # noqa: E402

W, H = 1920, 1080

# (name, phase or list of phases, which moment: fraction through that phase or "max_bank"/"agl<x",
#  camera azimuth from the nose (deg, + = right side), elevation (deg, + = above), distance (wingspans), fov)
FIXED_WING = [
    ("hand_launch", "climbout", 0.04, 140, 4, 3.2, 50),
    ("climb_out", "climbout", 0.45, -120, -6, 4.0, 45),
    ("survey_turn", "mission", "max_bank", 60, 18, 3.6, 45),
    ("cruise_side", "mission", 0.30, 95, 2, 3.4, 40),
    ("cruise_top", "mission", 0.55, 160, 55, 4.2, 45),
    ("final_approach", "approach", 0.8, -30, -4, 3.6, 45),
    ("flare", "flare", 0.6, 120, 2, 3.0, 50),
    ("belly_slide", "rollout", 0.2, 40, 6, 2.8, 50),
]
VTOL = [
    ("lift_off", "vtol_takeoff", 0.18, 130, 6, 2.6, 55),
    ("hover_climb", "vtol_takeoff", 0.7, -60, -10, 3.0, 50),
    ("transition", "transition", 0.75, 100, 3, 3.2, 45),
    ("wing_cruise", "wing_mission", 0.3, 70, 8, 3.2, 42),
    ("survey_turn", "wing_mission", "max_bank", -150, 20, 3.6, 45),
    ("inbound", "wing_final", 0.5, -25, -3, 3.4, 45),
    ("back_transition", "back_transition", 0.45, 110, 2, 2.8, 50),
    ("landing", "vtol_landing", 0.85, 150, 12, 2.4, 55),
]


def pick(d, phase, how):
    ph = d["phase"]
    idx = np.where(np.isin(ph, [phase] if isinstance(phase, str) else phase))[0]
    if not len(idx):
        return None
    if how == "max_bank":
        return int(idx[np.argmax(np.abs(d["euler"][idx, 0]))])
    return int(idx[min(len(idx) - 1, int(how * len(idx)))])


def look_at(cam, target):
    v = np.asarray(target) - cam
    return euler_to_quat(0.0, math.atan2(-v[2], math.hypot(v[0], v[1])), math.atan2(v[1], v[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out")
    a = ap.parse_args()
    import cv2
    d = dict(np.load(os.path.join(a.run, "telemetry.npz")))
    summ = json.load(open(os.path.join(a.run, "summary.json")))["summary"]
    vtol = "mode" in d
    v = load_fixed_wing("stork_vtol" if vtol else summ["vehicle"])
    mesh = AirframeMesh(render_npz(v), v.get("max_deflection_deg", 25))
    sim = make_sim(f"vehicles/{v['name']}.json", summ["weather"])
    b = v["geometry"]["b"]
    out = a.out or os.path.join(a.run, "photos")
    os.makedirs(out, exist_ok=True)
    tiles = []
    for k, (name, phase, how, az, el, dist, fov) in enumerate(VTOL if vtol else FIXED_WING):
        i = pick(d, phase, how)
        if i is None:
            print("skip", name, "(phase not flown)")
            continue
        pos, quat, act = d["pos"][i], d["quat"][i], d["act"][i]
        hover = vtol and str(d["mode"][i]) == "hover"
        psi = d["euler"][i, 2]
        A, E = psi + math.radians(az), math.radians(el)
        cam = pos + dist * b * np.array([math.cos(E) * math.cos(A), math.cos(E) * math.sin(A), -math.sin(E)])
        ground = -sim.terrain_height(float(cam[0]), float(cam[1]))
        if cam[2] > ground - 0.4:            # keep the camera above the grass
            cam[2] = ground - 0.4
        q = look_at(cam, pos)
        img = np.asarray(sim.render_view(cam.tolist(), q, width=W, height=H, hfov_deg=fov, max_depth=5000,
                                         cinematic=True)["rgb"], np.uint8)[:, :, ::-1].copy()
        mesh.draw(img, cam, q, W, H, fov, pos, quat, act, lift=float(d["lift"][i]) if hover else 0.0)
        cap = f"{name.replace('_', ' ')}   t {d['t'][i]:.1f} s   {d['airspeed'][i]:.1f} m/s   {d['agl'][i]:.1f} m AGL"
        cv2.putText(img, cap, (28, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.putText(img, cap, (28, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 245, 245), 2, cv2.LINE_AA)
        fn = os.path.join(out, f"{k + 1:02d}_{name}.jpg")
        cv2.imwrite(fn, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        tiles.append(cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA))
        print("wrote", fn)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)])
    cv2.imwrite(os.path.join(out, "contact_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", os.path.join(out, "contact_sheet.jpg"))


if __name__ == "__main__":
    main()
