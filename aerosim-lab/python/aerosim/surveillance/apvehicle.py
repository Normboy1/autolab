"""The flight controller as the companion computer sees it: an ArduPilot (ArduPlane / QuadPlane) MAVLink link.

Works the same against SITL (tcp:127.0.0.1:5760) and the real aircraft (the SpeedyBee's UART to the
companion, e.g. /dev/serial0,921600). Everything here is the *estimated* state ArduPilot reports.
"""
import math
import os
import threading
import time

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil  # noqa: E402

M = mavutil.mavlink
ORIGIN = (47.397742, 8.545594)          # lat, lon of the world's local (0, 0)
R_E = 6378137.0


def ll_to_ne(lat, lon):
    return (math.radians(lat - ORIGIN[0]) * R_E,
            math.radians(lon - ORIGIN[1]) * R_E * math.cos(math.radians(ORIGIN[0])))


def ne_to_ll(n, e):
    return (ORIGIN[0] + math.degrees(n / R_E), ORIGIN[1] + math.degrees(e / (R_E * math.cos(math.radians(ORIGIN[0])))))


class APVehicle:
    def __init__(self, url="tcp:127.0.0.1:5760", sysid=245, timeout=90):
        t0 = time.time()
        while True:
            try:
                self.m = mavutil.mavlink_connection(url, source_system=sysid, source_component=M.MAV_COMP_ID_ONBOARD_COMPUTER)
                break
            except OSError:
                if time.time() - t0 > timeout:
                    raise
                time.sleep(0.5)
        if self.m.wait_heartbeat(timeout=timeout) is None:
            raise RuntimeError("no heartbeat from the flight controller")
        self.lock = threading.Lock()
        self.s = {"n": 0.0, "e": 0.0, "alt": 0.0, "rel_alt": 0.0, "vn": 0.0, "ve": 0.0, "vd": 0.0, "roll": 0.0,
                  "pitch": 0.0, "yaw": 0.0, "p": 0.0, "q": 0.0, "r": 0.0, "airspeed": 0.0, "groundspeed": 0.0,
                  "throttle": 0, "batt_pct": 100.0, "batt_v": 0.0, "batt_a": 0.0, "mode": self.m.flightmode, "armed": False,
                  "landed_state": 1, "vtol_state": 0, "mission_seq": 0, "home": None, "t_boot": 0.0, "ekf_ok": False,
                  "wp_dist": 0}
        self.texts = []                  # (time, severity, text)
        self.acks = {}
        self.mission_items = None
        self.running = True
        self.m.mav.request_data_stream_send(self.m.target_system, self.m.target_component, M.MAV_DATA_STREAM_ALL, 10, 1)
        for msg_id, hz in ((M.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 20), (M.MAVLINK_MSG_ID_ATTITUDE, 25),
                           (M.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 4), (M.MAVLINK_MSG_ID_HOME_POSITION, 0.5)):
            self.command_long(M.MAV_CMD_SET_MESSAGE_INTERVAL, msg_id, int(1e6 / hz))
        threading.Thread(target=self._reader, daemon=True).start()

    # ------------------------------------------------------------------ incoming
    def _reader(self):
        while self.running:
            try:
                msg = self.m.recv_match(blocking=True, timeout=0.2)
            except Exception:
                msg = None
            if msg is None:
                continue
            t = msg.get_type()
            with self.lock:
                s = self.s
                if t == "GLOBAL_POSITION_INT":
                    s["n"], s["e"] = ll_to_ne(msg.lat / 1e7, msg.lon / 1e7)
                    s["alt"], s["rel_alt"] = msg.alt / 1000.0, msg.relative_alt / 1000.0
                    s["vn"], s["ve"], s["vd"] = msg.vx / 100.0, msg.vy / 100.0, msg.vz / 100.0
                    s["t_boot"] = msg.time_boot_ms / 1000.0
                elif t == "ATTITUDE":
                    s["roll"], s["pitch"], s["yaw"] = msg.roll, msg.pitch, msg.yaw
                    s["p"], s["q"], s["r"] = msg.rollspeed, msg.pitchspeed, msg.yawspeed
                elif t == "VFR_HUD":
                    s["airspeed"], s["groundspeed"], s["throttle"] = msg.airspeed, msg.groundspeed, msg.throttle
                elif t == "WIND":                                    # the autopilot's own wind estimate
                    s["wind_from_deg"], s["wind_speed"] = float(msg.direction) % 360.0, float(msg.speed)
                elif t == "SYS_STATUS":
                    s["batt_pct"] = float(msg.battery_remaining)
                    s["batt_v"], s["batt_a"] = msg.voltage_battery / 1000.0, msg.current_battery / 100.0
                elif t == "HEARTBEAT" and msg.get_srcSystem() == self.m.target_system and \
                        msg.get_srcComponent() == 1:
                    s["mode"] = self.m.flightmode
                    s["armed"] = bool(msg.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)
                elif t == "EXTENDED_SYS_STATE":
                    s["landed_state"], s["vtol_state"] = msg.landed_state, msg.vtol_state
                elif t == "MISSION_CURRENT":
                    s["mission_seq"] = msg.seq
                elif t == "NAV_CONTROLLER_OUTPUT":
                    s["wp_dist"] = msg.wp_dist
                elif t == "HOME_POSITION":
                    s["home"] = ll_to_ne(msg.latitude / 1e7, msg.longitude / 1e7) + (msg.altitude / 1000.0,)
                elif t == "STATUSTEXT":
                    self.texts.append((time.time(), msg.severity, msg.text))
                    if "is using GPS" in msg.text:
                        s["ekf_ok"] = True
                elif t == "COMMAND_ACK":
                    self.acks[msg.command] = (msg.result, time.time())
                elif t in ("MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK") and self.mission_items is not None:
                    self._mission_reply(msg)

    def state(self):
        with self.lock:
            return dict(self.s)

    def pop_texts(self):
        out, self.texts = self.texts, []
        return out

    # ------------------------------------------------------------------ outgoing
    def command_long(self, cmd, *p):
        p = list(p) + [0] * (7 - len(p))
        self.m.mav.command_long_send(self.m.target_system, self.m.target_component, cmd, 0, *p)

    def command_int(self, cmd, frame=M.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, p=(0, 0, 0, 0), x=0, y=0, z=0.0):
        self.m.mav.command_int_send(self.m.target_system, self.m.target_component, frame, cmd, 0, 0, *p, x, y, z)

    def set_mode(self, name):
        self.m.set_mode(self.m.mode_mapping()[name])

    def arm(self):
        self.command_long(M.MAV_CMD_COMPONENT_ARM_DISARM, 1)

    def set_param(self, name, value):
        self.m.mav.param_set_send(self.m.target_system, self.m.target_component, name.encode(), float(value),
                                  M.MAV_PARAM_TYPE_REAL32)

    def reposition(self, n, e, alt_msl, radius=None, speed=-1):
        """GUIDED: fly to (n, e) and loiter there (radius m, positive = clockwise)."""
        lat, lon = ne_to_ll(n, e)
        flags = M.MAV_DO_REPOSITION_FLAGS_CHANGE_MODE
        self.command_int(M.MAV_CMD_DO_REPOSITION, M.MAV_FRAME_GLOBAL_INT, (speed, flags, radius or 0, math.nan),
                         int(lat * 1e7), int(lon * 1e7), float(alt_msl))

    def guided_course(self, course_rad, accel=6.0):
        self.command_int(M.MAV_CMD_GUIDED_CHANGE_HEADING, M.MAV_FRAME_GLOBAL, (0, math.degrees(course_rad) % 360.0, accel, 0))

    def guided_airspeed(self, v, accel=1.0):
        self.command_int(M.MAV_CMD_GUIDED_CHANGE_SPEED, M.MAV_FRAME_GLOBAL, (0, float(v), accel, 0))

    def guided_altitude(self, alt_msl, rate=2.0):
        self.command_int(M.MAV_CMD_GUIDED_CHANGE_ALTITUDE, M.MAV_FRAME_GLOBAL, (0, 0, rate, 0), z=float(alt_msl))

    def change_speed(self, v):
        self.command_long(M.MAV_CMD_DO_CHANGE_SPEED, 0, float(v), -1)

    # ------------------------------------------------------------------ missions
    def upload_mission(self, items):
        """items: (command, lat, lon, rel_alt, (p1, p2, p3, p4)); item 0 is home. Returns immediately; the reader
        answers the autopilot's requests."""
        self.mission_items = items
        self.mission_ok = None
        self.m.mav.mission_count_send(self.m.target_system, self.m.target_component, len(items))

    def _mission_reply(self, r):
        if r.get_type() == "MISSION_ACK":
            self.mission_ok = r.type == M.MAV_MISSION_ACCEPTED
            self.mission_items = None
            return
        if r.seq >= len(self.mission_items):
            return
        c, lat, lon, z, p = self.mission_items[r.seq]
        frame = M.MAV_FRAME_MISSION if c in (M.MAV_CMD_DO_JUMP, M.MAV_CMD_DO_CHANGE_SPEED) else M.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT
        self.m.mav.mission_item_int_send(self.m.target_system, self.m.target_component, r.seq, frame, c, 0, 1, *p,
                                         int(lat * 1e7), int(lon * 1e7), z)

    def wait_mission(self, timeout=8.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if getattr(self, "mission_ok", None) is not None:
                return self.mission_ok
            time.sleep(0.05)
        return False

    def close(self):
        self.running = False
        try:
            self.m.close()
        except Exception:
            pass
