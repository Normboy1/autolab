"""Real-time autonomous surveillance sim + ground control. Open the printed URL in a browser.

    PYTHONPATH=python .venv/bin/python tools/uav_server.py                     # Stork VTOL, calm
    PYTHONPATH=python .venv/bin/python tools/uav_server.py --airframe stork --weather windy
    PYTHONPATH=python .venv/bin/python tools/uav_server.py --detector runs/surveil/detector/weights/best.pt

Then command it from the browser, from Python (aerosim.surveillance.client.UAVClient) or from the
shell (tools/uav_cmd.py), or over MAVLink: QGroundControl / MAVProxy / pymavlink on UDP 14550
(see aerosim.surveillance.mav and tools/mav_demo.py). --host 0.0.0.0 lets other machines on your network connect.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from aerosim.surveillance.live import serve  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--airframe", default="stork_vtol", choices=["stork_vtol", "stork"])
    ap.add_argument("--weather", default="calm", choices=["calm", "breezy", "windy", "dusk", "fog"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--detector", default="auto", help="'oracle', a YOLO .pt, or 'auto' (trained model if present)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--camera-hz", type=float, default=5.0)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--mavlink", action="append", default=None, metavar="URL",
                    help="MAVLink link (pymavlink URL), repeatable; default udpout:127.0.0.1:14550 "
                         "(QGroundControl). 'none' turns MAVLink off. e.g. udpout:127.0.0.1:14540, tcpin:0.0.0.0:5760")
    ap.add_argument("--fc", default="auto", choices=["auto", "ardupilot", "builtin"],
                    help="flight controller: ardupilot = ArduPlane SITL on the high-fidelity Stork physics, autonomy as "
                         "a companion computer (sim-to-real setup); builtin = the engine's model + built-in pilot; "
                         "auto = ardupilot if it is built")
    ap.add_argument("--sitl-instance", type=int, default=0,
                    help="ArduPilot SITL instance I (ports move by 10 I: MAVLink tcp 5760+10I, QGC udp 14550+10I)")
    ap.add_argument("--no-alerts", action="store_true", help="turn off person alerts (pictures + messages)")
    ap.add_argument("--alert-classes", default="person", help="comma list: person, vehicle")
    ap.add_argument("--no-mac-notify", action="store_true", help="no macOS notification-centre messages")
    hook_file = os.path.expanduser("~/.config/aerosim/alert_webhook")
    saved_hook = open(hook_file).read().strip() if os.path.exists(hook_file) else None
    ap.add_argument("--alert-webhook", default=os.environ.get("STORK_ALERT_WEBHOOK") or saved_hook,
                    help="also message a phone: an ntfy.sh topic URL (picture attached) or a Slack/Discord webhook "
                         "URL (env STORK_ALERT_WEBHOOK, else ~/.config/aerosim/alert_webhook); 'none' turns it off")
    a = ap.parse_args()
    det = a.detector
    if det == "auto":
        best = os.path.join(ROOT, "runs", "surveil", "detector", "weights", "best.pt")
        det = best if os.path.exists(best) else "oracle"
    print("detector:", det)
    if a.alert_webhook not in (None, "", "none") and not a.no_alerts:
        print("phone alerts:", a.alert_webhook.split("/")[2], "(topic in ~/.config/aerosim/alert_webhook)")
    fc = a.fc
    if fc == "auto":
        from aerosim.fdm.sitl import AP_DIR
        fc = "ardupilot" if os.path.exists(os.path.join(AP_DIR, "build", "sitl", "bin", "arduplane")) else "builtin"
    print("flight controller:", fc)
    if fc == "ardupilot":
        i = a.sitl_instance
        print(f"ArduPlane SITL instance {i}: MAVLink tcp:127.0.0.1:{5760 + 10 * i} (companion), "
              f"QGroundControl udp {14550 + 10 * i}")
    serve(a.host, a.port, backend=fc, sitl_instance=a.sitl_instance, airframe=a.airframe, weather=a.weather, seed=a.seed, detector=det,
          camera_hz=a.camera_hz, time_scale=a.time_scale,
          mavlink=[] if a.mavlink == ["none"] else (a.mavlink or ["udpout:127.0.0.1:14550"]),
          alerts=None if a.no_alerts else {"classes": tuple(c.strip() for c in a.alert_classes.split(",") if c.strip()),
                                           "notify_mac": not a.no_mac_notify,
                                           "webhook": None if a.alert_webhook in (None, "", "none") else a.alert_webhook})
