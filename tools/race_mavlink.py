#!/usr/bin/env python3
"""Fly a trained racing policy over the AIGP MAVLink protocol, exactly as against the official sim.

Starts the lab's AIGP server (a separate process: MAVLink 2 on UDP 14550, JPEG video on
UDP 5600) and runs the policy as the team client. The policy gets only what crosses the
wire: ATTITUDE, HIGHRES_IMU and camera frames. Position and velocity come from the
camera + IMU gate-map estimator; it sends SET_ATTITUDE_TARGET (CTBR) at 100 Hz.

    PYTHONPATH=python AEROSIM_DATA=data .venv/bin/python tools/race_mavlink.py runs/race_ppo/best
    ... --server-only / --client-only   to run the two halves in separate terminals or machines

Rendering 640x360 on the CPU limits the server to about 0.25x real time.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
os.environ.setdefault("AEROSIM_DATA", os.path.join(ROOT, "data"))

from train_race import TRACKS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("policy", nargs="?", help="trained policy directory (model.zip + vecnormalize.pkl)")
    ap.add_argument("--track", default="vq2", choices=TRACKS)
    ap.add_argument("--rate", type=float, default=0.25, help="server real-time factor")
    ap.add_argument("--max-wall", type=float, default=900.0)
    ap.add_argument("--client-only", action="store_true", help="do not start the server (connect to one)")
    ap.add_argument("--out", help="write the run summary and estimated path here (JSON)")
    a = ap.parse_args()
    if not a.policy:
        ap.error("policy directory required")

    from aerosim.aigp.client import AigpClient
    from aerosim.aigp.rl import Policy, PolicyRacer
    from aerosim.aigp.vision import GateDetector

    track_rel, scenario = TRACKS[a.track]
    track = json.load(open(os.path.join(ROOT, "data", track_rel)))
    racer = PolicyRacer(track, Policy(a.policy), detector=GateDetector())
    client = AigpClient(racer)                      # binds UDP 14550 (MAVLink) and 5600 (video) first
    server = None
    if not a.client_only:
        env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"))
        server = subprocess.Popen([sys.executable, "-m", "aerosim.aigp.server", "--scenario", scenario,
                                   "--track", os.path.join(ROOT, "data", track_rel), "--rate", str(a.rate)],
                                  env=env, stdout=subprocess.PIPE, text=True)
    t0 = time.time()
    try:
        stats = client.run(max_wall=a.max_wall, stop=lambda: server is not None and server.poll() is not None)
    finally:
        client.close()
    result = None
    if server is not None:
        try:
            out, _ = server.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            server.terminate()
            out, _ = server.communicate()
        for line in out.splitlines():
            if line.startswith("{"):
                result = json.loads(line)
    summary = {"client": stats, "gates_by_estimate": racer.i, "of": len(racer.seq), "wall_s": round(time.time() - t0, 1),
               "server": result}
    print(json.dumps(summary, indent=1, default=float))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({**summary, "estimated_path": racer.log}, f, default=float)


if __name__ == "__main__":
    main()
