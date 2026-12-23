"""Command the autonomous UAV from the shell (server: tools/uav_server.py).

    uav_cmd.py status                 uav_cmd.py takeoff [--alt 90]
    uav_cmd.py patrol [--follow person|vehicle|any] [--box n0 n1 e0 e1]
    uav_cmd.py track                  uav_cmd.py goto N E [--alt A]
    uav_cmd.py follow ID|nearest [--hover]   uav_cmd.py look N E    uav_cmd.py camera-auto
    uav_cmd.py zoom 18|auto           uav_cmd.py hold    uav_cmd.py rtl
    uav_cmd.py tracks                 uav_cmd.py watch   (live telemetry)
    uav_cmd.py reset [--airframe stork|stork_vtol] [--weather calm|windy|...]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
from aerosim.surveillance.client import UAVClient  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--url", default=os.environ.get("UAV_URL", "http://127.0.0.1:8765"))
    ap.add_argument("--alt", type=float)
    ap.add_argument("--follow", default="none")
    ap.add_argument("--box", type=float, nargs=4)
    ap.add_argument("--hover", action="store_true")
    ap.add_argument("--airframe")
    ap.add_argument("--weather")
    a = ap.parse_args()
    u = UAVClient(a.url)
    act, x = a.action, a.args
    if act == "status":
        s = u.state()
        print(f"{s['airframe']}  {s['state']}  task: {s['task']}")
        print(f"pos ({s['n']}, {s['e']})  alt {s['alt']} m (AGL {s['agl']})  airspeed {s['airspeed']}  battery {s['battery']}%")
        print(f"tracks {len(s['tracks'])}, sightings {s['sightings']}")
        return
    if act == "tracks":
        for t in u.state()["tracks"]:
            print(f"#{t['id']:<3} {t['cls']:8s} ({t['n']:7.1f}, {t['e']:7.1f})  {t['speed']:4.1f} m/s  ±{t['sigma_m']} m  conf {t['conf']}")
        return
    if act == "watch":
        for s in u.stream():
            print(f"\rt {s['t']:7.1f}  {s['state']:15s} {s['task'][:40]:40s} AGL {s['agl']:6.1f}  V {s['airspeed']:5.1f}  "
                  f"batt {s['battery']:5.1f}%  tracks {len(s['tracks'])}   ", end="", flush=True)
    r = {"takeoff": lambda: u.takeoff(a.alt),
         "patrol": lambda: u.patrol(box=[[a.box[0], a.box[1]], [a.box[2], a.box[3]]] if a.box else None, auto_follow=a.follow, alt=a.alt),
         "track": u.track_vehicle,
         "goto": lambda: u.goto(float(x[0]), float(x[1]), a.alt),
         "follow": lambda: u.follow(x[0] if x and x[0] == "nearest" else int(x[0]) if x else "nearest", hover=a.hover),
         "look": lambda: u.look(float(x[0]), float(x[1])),
         "camera-auto": u.camera_auto,
         "zoom": lambda: u.zoom(x[0] if x[0] == "auto" else float(x[0])),
         "hold": u.hold, "rtl": u.rtl, "land": u.rtl,
         "reset": lambda: u.reset(a.airframe, a.weather)}.get(act)
    if r is None:
        sys.exit(f"unknown action {act}")
    print(json.dumps(r()))


if __name__ == "__main__":
    main()
