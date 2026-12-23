"""MAVLink endpoint of the live surveillance UAV, against a stand-in LiveSystem (no rendering)."""
import os
import socket
import threading
import time

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil  # noqa: E402

from aerosim.surveillance import mav as M  # noqa: E402


def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class _Auto:
    vtol, cruise, alt, home_ground = True, 16.0, 125.95, 35.95

    class world:
        @staticmethod
        def ground(n, e):
            return 36.0


class FakeLive:
    def __init__(self):
        self.lock, self.running, self.auto, self.cmds = threading.RLock(), True, _Auto(), []
        self.state = "parked"

    def command(self, c):
        self.cmds.append(c)
        if c["cmd"] in ("patrol", "takeoff"):
            self.state = "airborne"

    def telemetry(self, truth=False):
        return {"t": 1.0, "state": self.state, "task_kind": "patrol" if self.state == "airborne" else "hold",
                "n": -560.0, "e": -860.0, "alt": 36.1, "agl": 0.1, "airspeed": 0.0, "groundspeed": 0.0, "climb": 0.0,
                "vn": 0.0, "ve": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "home": [-560.0, -860.0], "home_alt": 35.95,
                "battery": 100.0, "rotors": True, "act": [0, 0, 0, 0], "gimbal": {"pan": 0, "tilt": 40, "hfov": 45},
                "tracks": [{"id": 3, "cls": "person", "n": -500.0, "e": -810.0, "vn": 0.0, "ve": 0.0, "speed": 0.0,
                            "age_s": 0.2}],
                "events": [{"t": 0.5, "kind": "ready", "text": "stork_vtol on the pad"}], "wp": 0}


def test_geodesy_round_trip():
    lat, lon = M.ned_to_ll(-560.0, -860.0)
    n, e = M.ll_to_ned(lat, lon)
    assert abs(n + 560) < 1e-6 and abs(e + 860) < 1e-6


def test_mavlink_endpoint_end_to_end():
    port = _free_port()
    live = FakeLive()
    gcs = mavutil.mavlink_connection(f"udpin:127.0.0.1:{port}", source_system=255, source_component=190)
    ep = M.MavlinkEndpoint(live, urls=[f"udpout:127.0.0.1:{port}"])
    try:
        hb = gcs.wait_heartbeat(timeout=5)
        assert hb is not None and hb.type == mavutil.mavlink.MAV_TYPE_VTOL_QUADROTOR
        assert gcs.flightmode == "QSTABILIZE"
        ts, tc = gcs.target_system, 1

        def ack(cmd):
            t0 = time.time()
            while time.time() - t0 < 3:
                a = gcs.recv_match(type="COMMAND_ACK", blocking=True, timeout=0.5)
                if a and a.command == cmd:
                    return a.result
            return None

        # tracks are published as ADSB_VEHICLE
        a = gcs.recv_match(type="ADSB_VEHICLE", blocking=True, timeout=3)
        assert a is not None and a.callsign == "PERSON3"
        # mission upload (seq 0 = home), then AUTO flies it as a patrol
        pts = [(-560, -860, 0), (-700, -900, 80), (-700, -700, 80)]
        gcs.mav.mission_count_send(ts, tc, len(pts) + 1)
        sent = 0
        while True:
            r = gcs.recv_match(type=["MISSION_REQUEST_INT", "MISSION_ACK"], blocking=True, timeout=3)
            assert r is not None
            if r.get_type() == "MISSION_ACK":
                assert r.type == mavutil.mavlink.MAV_MISSION_ACCEPTED
                break
            if r.seq < len(pts):
                n, e, z = pts[r.seq]
                cmd = mavutil.mavlink.MAV_CMD_NAV_WAYPOINT
            else:
                n, e, z, cmd = 0, 0, 0, mavutil.mavlink.MAV_CMD_NAV_RETURN_TO_LAUNCH
            lat, lon = M.ned_to_ll(n, e)
            gcs.mav.mission_item_int_send(ts, tc, r.seq, mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, cmd, 0, 1,
                                          0, 0, 0, 0, int(lat * 1e7), int(lon * 1e7), z)
            sent += 1
        assert sent == 4 and len(ep.mission) == 4
        gcs.set_mode(gcs.mode_mapping()["AUTO"])
        assert ack(mavutil.mavlink.MAV_CMD_DO_SET_MODE) == mavutil.mavlink.MAV_RESULT_ACCEPTED
        p = [c for c in live.cmds if c["cmd"] == "patrol"][-1]
        assert len(p["wps"]) == 2 and abs(p["wps"][0][0] + 700) < 0.5 and abs(p["wps"][0][2] - (35.95 + 80)) < 1e-6
        assert ep.mission_rtl
        # follow the camera track, then an unknown one is refused
        gcs.mav.command_long_send(ts, tc, mavutil.mavlink.MAV_CMD_DO_FOLLOW, 0, 3, 1, 1, 0, 0, 0, 0)
        assert ack(mavutil.mavlink.MAV_CMD_DO_FOLLOW) == mavutil.mavlink.MAV_RESULT_ACCEPTED
        assert live.cmds[-1] == {"cmd": "follow", "track": 3, "cls": "person", "hover": True}
        gcs.mav.command_long_send(ts, tc, mavutil.mavlink.MAV_CMD_DO_FOLLOW, 0, 9, 0, 0, 0, 0, 0, 0)
        assert ack(mavutil.mavlink.MAV_CMD_DO_FOLLOW) == mavutil.mavlink.MAV_RESULT_FAILED
        # go-to, camera ROI, zoom, RTL
        lat, lon = M.ned_to_ll(-520, -620)
        gcs.mav.command_long_send(ts, tc, mavutil.mavlink.MAV_CMD_DO_REPOSITION, 0, -1, 0, 80, 0, lat, lon, 90)
        assert ack(mavutil.mavlink.MAV_CMD_DO_REPOSITION) == mavutil.mavlink.MAV_RESULT_ACCEPTED
        c = live.cmds[-1]
        assert c["cmd"] == "orbit" and abs(c["n"] + 520) < 0.5 and c["radius"] == 80 and abs(c["alt"] - 125.95) < 1e-6
        gcs.mav.command_long_send(ts, tc, mavutil.mavlink.MAV_CMD_SET_CAMERA_ZOOM, 0,
                                  mavutil.mavlink.ZOOM_TYPE_RANGE, 100, 0, 0, 0, 0, 0)
        assert ack(mavutil.mavlink.MAV_CMD_SET_CAMERA_ZOOM) == mavutil.mavlink.MAV_RESULT_ACCEPTED
        assert live.cmds[-1] == {"cmd": "zoom", "hfov": 18.0}
        gcs.set_mode(gcs.mode_mapping()["RTL"])
        assert ack(mavutil.mavlink.MAV_CMD_DO_SET_MODE) == mavutil.mavlink.MAV_RESULT_ACCEPTED
        assert live.cmds[-1] == {"cmd": "rtl"}
        # parameters
        gcs.mav.param_set_send(ts, tc, b"AERO_CRUISE", 18.0, mavutil.mavlink.MAV_PARAM_TYPE_REAL32)
        v = gcs.recv_match(type="PARAM_VALUE", blocking=True, timeout=3)
        assert v.param_id == "AERO_CRUISE" and v.param_value == 18.0 and live.cmds[-1] == {"cmd": "speed", "v": 18.0}
    finally:
        ep.close()
        gcs.close()
