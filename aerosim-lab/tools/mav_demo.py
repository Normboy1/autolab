"""Fly the live surveillance UAV purely over MAVLink, like a ground station would (pymavlink only).

Start the sim first (it sends MAVLink to UDP 14550):
    PYTHONPATH=python .venv/bin/python tools/uav_server.py
Then:
    .venv/bin/python tools/mav_demo.py                      # mission upload -> AUTO -> follow a person -> RTL
    .venv/bin/python tools/mav_demo.py --watch              # just print telemetry and status text

Close QGroundControl first (it listens on 14550 too), or add --mavlink udpout:127.0.0.1:14551 to the
server and pass --url udpin:0.0.0.0:14551 here.
"""
import argparse
import math
import os
import time

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil  # noqa: E402

ORIGIN = (47.397742, 8.545594)
R = 6378137.0


def ll(n, e):
    return (ORIGIN[0] + math.degrees(n / R), ORIGIN[1] + math.degrees(e / (R * math.cos(math.radians(ORIGIN[0])))))


def ne(lat, lon):
    return math.radians(lat - ORIGIN[0]) * R, math.radians(lon - ORIGIN[1]) * R * math.cos(math.radians(ORIGIN[0]))


class Gcs:
    def __init__(self, url):
        self.m = mavutil.mavlink_connection(url, source_system=255, source_component=190)
        hb = self.m.wait_heartbeat(timeout=30)
        if hb is None:
            raise SystemExit("no heartbeat: is tools/uav_server.py running?")
        print(f"connected: system {self.m.target_system}, type {hb.type}, mode {self.m.flightmode}")
        self.last = {}

    def pump(self, secs=0.0, quiet=False):
        end = time.time() + secs
        while True:
            msg = self.m.recv_match(blocking=True, timeout=0.1)
            if msg is not None:
                t = msg.get_type()
                self.last[t] = msg
                if t == "STATUSTEXT" and not quiet:
                    print(f"   [uav] {msg.text}")
            if time.time() >= end:
                return

    def status(self):
        p, h = self.last.get("GLOBAL_POSITION_INT"), self.last.get("VFR_HUD")
        b = self.last.get("SYS_STATUS")
        if p is None or h is None:
            return "(no telemetry yet)"
        n, e = ne(p.lat / 1e7, p.lon / 1e7)
        return (f"{self.m.flightmode:9s} n {n:7.0f} e {e:7.0f}  alt {p.relative_alt / 1000:5.1f} m  "
                f"as {h.airspeed:4.1f} m/s  hdg {h.heading:3d}  batt {b.battery_remaining if b else '?'}%")

    def cmd(self, command, *params, wait=True):
        p = list(params) + [0] * (7 - len(params))
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component, command, 0, *p)
        if not wait:
            return None
        ack = self.m.recv_match(type="COMMAND_ACK", blocking=True, timeout=3)
        res = mavutil.mavlink.enums["MAV_RESULT"][ack.result].name if ack else "no ack"
        print(f"-> {mavutil.mavlink.enums['MAV_CMD'][command].name}: {res}")
        return ack

    def mode(self, name):
        self.m.set_mode(self.m.mode_mapping()[name])
        ack = self.m.recv_match(type="COMMAND_ACK", blocking=True, timeout=3)
        print(f"-> mode {name}: {mavutil.mavlink.enums['MAV_RESULT'][ack.result].name if ack else 'no ack'}")

    def upload(self, pts_ne, alt_rel, rtl=True):
        M = mavutil.mavlink
        items = [(M.MAV_CMD_NAV_WAYPOINT, *ll(-560, -860), 0)]          # seq 0: home (ArduPilot convention)
        items += [(M.MAV_CMD_NAV_WAYPOINT, *ll(n, e), alt_rel) for n, e in pts_ne]
        if rtl:
            items.append((M.MAV_CMD_NAV_RETURN_TO_LAUNCH, 0, 0, 0))
        self.m.mav.mission_count_send(self.m.target_system, self.m.target_component, len(items))
        while True:
            req = self.m.recv_match(type=["MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"], blocking=True,
                                    timeout=5)
            if req is None:
                raise SystemExit("mission upload timed out")
            if req.get_type() == "MISSION_ACK":
                print(f"-> mission upload: {mavutil.mavlink.enums['MAV_MISSION_RESULT'][req.type].name} "
                      f"({len(items)} items)")
                return
            c, lat, lon, z = items[req.seq]
            self.m.mav.mission_item_int_send(self.m.target_system, self.m.target_component, req.seq,
                                             M.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, c, 0, 1, 0, 0, 0, 0,
                                             int(lat * 1e7), int(lon * 1e7), z)

    def adsb_tracks(self):
        tracks = {}
        end = time.time() + 1.2
        while time.time() < end:
            msg = self.m.recv_match(type="ADSB_VEHICLE", blocking=True, timeout=0.2)
            if msg:
                tracks[msg.callsign] = ne(msg.lat / 1e7, msg.lon / 1e7)
        return tracks

    def wait(self, pred, timeout, every=5.0, label=""):
        t0, tp = time.time(), 0
        while time.time() - t0 < timeout:
            self.pump(0.5)
            if time.time() - tp > every:
                print(f"   {label}{self.status()}")
                tp = time.time()
            if pred():
                return True
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="udpin:0.0.0.0:14550")
    ap.add_argument("--watch", action="store_true")
    a = ap.parse_args()
    M = mavutil.mavlink
    g = Gcs(a.url)
    g.pump(2)
    if a.watch:
        while True:
            g.pump(2)
            print(g.status())

    def ext(x):
        s = g.last.get("EXTENDED_SYS_STATE")
        return s is not None and s.landed_state == x

    print("\n1. upload a survey mission over the farm and the field camp (ends with RTL)")
    g.upload([(-760, -1060), (-200, -1060), (-200, -960), (-760, -960), (-760, -860), (-200, -860)], 90)
    g.m.param_set_send("AERO_AUTOFOLLOW", 0)
    print("2. arm and fly the mission in AUTO")
    g.cmd(M.MAV_CMD_COMPONENT_ARM_DISARM, 1)
    g.mode("AUTO")
    g.wait(lambda: ext(M.MAV_LANDED_STATE_IN_AIR) and g.m.flightmode == "AUTO" and
           g.last["VFR_HUD"].airspeed > 13, 120, label="climb  ")
    g.wait(lambda: False, 40, label="auto   ")
    tracks = {}
    for _ in range(40):
        tracks = {k: v for k, v in g.adsb_tracks().items() if k.startswith("PERSON")}
        if tracks:
            break
        g.pump(1.5)
    print("3. camera tracks the UAV reports (ADSB_VEHICLE):",
          {k: (round(n), round(e)) for k, (n, e) in tracks.items()} or "none")
    print("4. follow a person, hovering on the rotors (DO_FOLLOW)")
    tid = int(next(iter(tracks))[6:]) if tracks else 0
    g.cmd(M.MAV_CMD_DO_FOLLOW, tid, 1, 1)
    g.wait(lambda: False, 45, label="follow ")
    print("5. point the camera at the hangars and zoom in")
    lat, lon = ll(-700, -840)
    g.cmd(M.MAV_CMD_DO_SET_ROI_LOCATION, 0, 0, 0, 0, lat, lon, 0)
    g.cmd(M.MAV_CMD_SET_CAMERA_ZOOM, M.ZOOM_TYPE_RANGE, 70)
    g.pump(5)
    g.cmd(M.MAV_CMD_DO_SET_ROI_NONE)
    print("6. go to the tower and loiter there (DO_REPOSITION)")
    lat, lon = ll(-520, -620)
    g.cmd(M.MAV_CMD_DO_REPOSITION, -1, 0, 80, 0, lat, lon, 90)
    g.wait(lambda: False, 35, label="goto   ")
    print("7. return to launch and land")
    g.mode("RTL")
    ok = g.wait(lambda: ext(M.MAV_LANDED_STATE_ON_GROUND), 240, label="rtl    ")
    g.pump(2.0, quiet=True)                                         # let a fresh heartbeat arrive
    hb = g.last.get("HEARTBEAT")
    armed = bool(hb and hb.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)
    print(f"\nlanded: {ok}, armed: {armed}, final: {g.status()}")


if __name__ == "__main__":
    main()
