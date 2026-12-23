"""Check our ArduPilot .parm files against the firmware's real parameter table.

ArduPilot silently skips unknown names in --defaults files, so a renamed parameter (4.7 moved many to SI
names/units) just stops doing anything. This boots SITL, downloads every parameter, and reports:
  - names in our files that the firmware does not have (typos / renamed), and
  - values that did not take (e.g. a range clamp).

    PYTHONPATH=python .venv/bin/python tools/check_parm.py --airframe stork_vtol --instance 3
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))


def read_parm(path):
    out = {}
    for line in open(path):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.replace(",", " ").split()
        if len(parts) >= 2:
            out[parts[0]] = (float(parts[1]), os.path.basename(path))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--airframe", default="stork_vtol", choices=["stork_vtol", "stork"])
    ap.add_argument("--instance", type=int, default=3)
    a = ap.parse_args()
    os.environ.setdefault("MAVLINK20", "1")
    from pymavlink import mavutil
    from aerosim.fdm.sitl import StorkSITL
    want = {}
    for f in ("common.parm", f"{a.airframe}.parm"):
        want.update(read_parm(os.path.join(ROOT, "data", "ardupilot", f)))
    sitl = StorkSITL(a.airframe, weather="calm", seed=1, instance=a.instance,
                     workdir=os.path.join(ROOT, "runs", "check_parm", a.airframe)).start()
    try:
        m = None
        for _ in range(60):
            try:
                m = mavutil.mavlink_connection(sitl.mavlink_url, source_system=250)
                break
            except OSError:
                time.sleep(0.5)
        m.wait_heartbeat(timeout=60)
        time.sleep(2)
        m.mav.param_request_list_send(m.target_system, m.target_component)
        have, total, last = {}, None, time.time()
        while time.time() - last < 5 and (total is None or len(have) < total):
            p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1)
            if p is None:
                continue
            have[p.param_id] = p.param_value
            total, last = p.param_count, time.time()
        print(f"firmware has {len(have)} params (reported {total})")
        unknown = [(k, v[1]) for k, v in want.items() if k not in have]
        differ = [(k, v[0], have[k], v[1]) for k, v in want.items() if k in have and abs(have[k] - v[0]) > 1e-3 * max(1, abs(v[0]))]
        for k, f in unknown:
            close = [h for h in have if h.startswith(k.split("_")[0] + "_") and k.split("_")[-1] in h][:6]
            print(f"  UNKNOWN  {k:22s} ({f})  similar: {' '.join(close)}")
        for k, w, h, f in differ:
            print(f"  DIFFERS  {k:22s} ({f})  file {w:g}  firmware {h:g}")
        print(f"{len(unknown)} unknown, {len(differ)} differ, {len(want) - len(unknown) - len(differ)} ok")
        return 1 if unknown else 0
    finally:
        sitl.stop()


if __name__ == "__main__":
    sys.exit(main())
