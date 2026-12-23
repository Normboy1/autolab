"""MAVLink vehicle endpoint for the live surveillance UAV: the simulated Stork looks like an autopilot.

QGroundControl, MAVProxy, MAVSDK or a pymavlink script can connect, see it on the map, upload a
mission, switch modes and send commands; the onboard autonomy (camera tracking, patrol, follow) flies
the airframe. The vehicle identifies as ArduPilot (ArduPlane / QuadPlane mode numbers), so
`master.set_mode("GUIDED")`, MAVProxy's `mode AUTO` and QGC's mode menu work unchanged.

Out (to every link):  HEARTBEAT, SYS_STATUS, BATTERY_STATUS, ATTITUDE, GLOBAL_POSITION_INT,
  LOCAL_POSITION_NED, GPS_RAW_INT, VFR_HUD, HOME_POSITION, EXTENDED_SYS_STATE, MISSION_CURRENT,
  GIMBAL_DEVICE_ATTITUDE_STATUS, STATUSTEXT (autonomy events), ADSB_VEHICLE (one per camera track,
  callsign PERSON<id> / CAR<id>, so ground stations draw the tracks on their map).

In:
  modes     AUTO (fly the uploaded mission, else the default search patrol), GUIDED / LOITER / CIRCLE /
            QLOITER / QHOVER (loiter here), TAKEOFF, RTL / QRTL / QLAND / AUTOLAND (go home and land)
  commands  ARM_DISARM, NAV_TAKEOFF / NAV_VTOL_TAKEOFF, NAV_RETURN_TO_LAUNCH, NAV_LAND / NAV_VTOL_LAND,
            DO_SET_MODE, MISSION_START, DO_REPOSITION and NAV_LOITER_UNLIM (fly to lat/lon and orbit),
            DO_CHANGE_SPEED, DO_SET_ROI_LOCATION / DO_SET_ROI / DO_SET_ROI_NONE (camera),
            DO_GIMBAL_MANAGER_PITCHYAW, SET_CAMERA_ZOOM, CAMERA_TRACK_POINT (follow what is under that
            point of the picture), CAMERA_STOP_TRACKING, REQUEST_MESSAGE, SET_MESSAGE_INTERVAL,
            REQUEST_AUTOPILOT_CAPABILITIES
            aerosim extensions: DO_FOLLOW (param1 track id, 0 = nearest; param2 class 0 any / 1 person /
            2 vehicle; param3 1 = hover on the rotors), USER_1 (param1 0 = search patrol, 1 = road
            patrol for vehicles; param2 auto-follow 0 none / 1 person / 2 vehicle / 3 any)
  messages  SET_POSITION_TARGET_GLOBAL_INT (go-to), mission upload/download/clear (waypoints and
            loiters become the patrol route; a final RTL / LAND item lands after one lap),
            PARAM_REQUEST_LIST / READ / SET (AERO_* parameters below)

Geography: the open world's local NED frame is placed at ORIGIN (flat earth); altitudes are AMSL
with the world datum as sea level.
"""
import math
import os
import threading
import time

import numpy as np

os.environ.setdefault("MAVLINK20", "1")                 # MAVLink 2 (mission_type, extensions)
from pymavlink import mavutil  # noqa: E402
from pymavlink.dialects.v20 import ardupilotmega as mav  # noqa: E402

ORIGIN = (47.397742, 8.545594)          # lat, lon of local (0, 0)
R_EARTH = 6378137.0
MODES = mavutil.mode_mapping_bynumber(mav.MAV_TYPE_FIXED_WING)        # ArduPlane numbering
MODE_ID = {v: k for k, v in MODES.items()}
HOLD_MODES = {"GUIDED", "LOITER", "CIRCLE", "QLOITER", "QHOVER"}
HOME_MODES = {"RTL", "QRTL", "QLAND", "AUTOLAND", "LOITERALTQLAND"}
FOLLOW_CLS = {0: None, 1: "person", 2: "vehicle"}
AUTO_FOLLOW = {0: "none", 1: "person", 2: "vehicle", 3: "any"}
NAV_POINTS = {mav.MAV_CMD_NAV_WAYPOINT, mav.MAV_CMD_NAV_LOITER_UNLIM, mav.MAV_CMD_NAV_LOITER_TURNS,
              mav.MAV_CMD_NAV_LOITER_TIME, mav.MAV_CMD_NAV_LOITER_TO_ALT, mav.MAV_CMD_NAV_SPLINE_WAYPOINT}
NAV_HOME = {mav.MAV_CMD_NAV_RETURN_TO_LAUNCH, mav.MAV_CMD_NAV_LAND, mav.MAV_CMD_NAV_VTOL_LAND}
FORCE = 21196


def ned_to_ll(n, e):
    lat = ORIGIN[0] + math.degrees(n / R_EARTH)
    lon = ORIGIN[1] + math.degrees(e / (R_EARTH * math.cos(math.radians(ORIGIN[0]))))
    return lat, lon


def ll_to_ned(lat, lon):
    return (math.radians(lat - ORIGIN[0]) * R_EARTH,
            math.radians(lon - ORIGIN[1]) * R_EARTH * math.cos(math.radians(ORIGIN[0])))


def _quat(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2),
                              math.cos(yaw / 2), math.sin(yaw / 2))
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy]


class MavlinkEndpoint:
    """Runs a thread that bridges LiveSystem <-> MAVLink on one or more links (pymavlink URLs)."""

    def __init__(self, live, urls=("udpout:127.0.0.1:14550",), sysid=1, tracks_as_adsb=True):
        self.live, self.sysid, self.tracks_as_adsb = live, sysid, tracks_as_adsb
        self.links = [mavutil.mavlink_connection(u, source_system=sysid, source_component=1, dialect="ardupilotmega",
                                                 autoreconnect=True) for u in urls]
        self.urls = list(urls)
        self.armed = False
        self.hold = False                 # last loiter came from a hold-type mode
        self.mission = []                 # MISSION_ITEM_INT-like dicts, seq 0 = home (ArduPilot convention)
        self.mission_rtl = False
        self.mission_seq = []             # patrol waypoint index -> mission seq
        self.auto_mission = False
        self._last_wp = None
        self._upload = None               # (link, count, items) while a mission is being received
        self._event_t = -1.0
        self._event_seen = set()
        self._t = {}
        self._last_state = None
        self.params = {"SYSID_THISMAV": float(sysid), "AERO_AUTOFOLLOW": 0.0, "AERO_FOLLOW_HOVR": 1.0,
                       "AERO_CRUISE": float(live.auto.cruise), "AERO_ALT": float(live.auto.alt - live.auto.home_ground),
                       "AERO_TRACK_ADSB": 1.0 if tracks_as_adsb else 0.0}
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ loop
    def _loop(self):
        while self.running and self.live.running:
            for link in self.links:
                for _ in range(200):
                    try:
                        m = link.recv_match(blocking=False)
                    except Exception:
                        m = None
                    if m is None:
                        break
                    try:
                        self._handle(link, m)
                    except Exception as ex:                  # never let a bad packet kill the link
                        self._text(f"mavlink: {type(m).__name__}: {ex}", mav.MAV_SEVERITY_WARNING, link)
            try:
                self._telemetry()
            except Exception:
                pass
            time.sleep(0.02)

    def _due(self, key, hz):
        now = time.time()
        if now - self._t.get(key, 0.0) >= 1.0 / hz:
            self._t[key] = now
            return True
        return False

    def _all(self, fn):
        for link in self.links:
            try:
                fn(link.mav)
            except Exception:
                pass

    # ------------------------------------------------------------------ state mapping
    def _vtol(self):
        return self.live.auto.vtol

    def _mode(self, s):
        st, kind = s["state"], s.get("task_kind")
        if st in ("parked", "landed", "crashed", "fault"):
            return "QSTABILIZE" if self._vtol() else "MANUAL"
        if st in ("launch", "vtol_climb"):
            return "TAKEOFF"
        if kind == "rtl":
            return "QLAND" if (self._vtol() and st in ("hover", "landing")) else "RTL"
        if kind == "patrol":
            return "AUTO"
        if kind == "orbit" and self.hold:
            return "QLOITER" if s.get("rotors") else "LOITER"
        return "GUIDED"

    def _is_armed(self, s):
        return self.armed or s["state"] not in ("parked", "landed", "crashed")

    def _home(self, s):
        return s["home"][0], s["home"][1], s["home_alt"]

    # ------------------------------------------------------------------ telemetry out
    def _telemetry(self):
        s = self.live.telemetry()
        tb = int(s["t"] * 1000) & 0xFFFFFFFF
        vtol = self._vtol()
        if s["state"] in ("landed", "crashed") and self._last_state not in (None, "landed", "crashed"):
            self.armed = False                                   # auto-disarm on landing
        self._last_state = s["state"]
        self._mission_progress(s)
        if self._due("hb", 1):
            base = mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | mav.MAV_MODE_FLAG_GUIDED_ENABLED | \
                mav.MAV_MODE_FLAG_STABILIZE_ENABLED | (mav.MAV_MODE_FLAG_AUTO_ENABLED if s.get("task_kind") == "patrol" else 0)
            if self._is_armed(s):
                base |= mav.MAV_MODE_FLAG_SAFETY_ARMED
            sysst = mav.MAV_STATE_CRITICAL if s["state"] in ("crashed", "fault") else (
                mav.MAV_STATE_ACTIVE if self._is_armed(s) else mav.MAV_STATE_STANDBY)
            typ = mav.MAV_TYPE_VTOL_QUADROTOR if vtol else mav.MAV_TYPE_FIXED_WING
            mode = MODE_ID[self._mode(s)]
            self._all(lambda m: m.heartbeat_send(typ, mav.MAV_AUTOPILOT_ARDUPILOTMEGA, base, mode, sysst))
            batt = s["battery"]
            sensors = 0x3FFFFFFF & 0x0020FFFF
            self._all(lambda m: m.sys_status_send(sensors, sensors, sensors, 200, int(16800 - 2800 * (1 - batt / 100)),
                                                   int(1500 * (0.3 + (1 if s["rotors"] else 0))), int(batt),
                                                   0, 0, 0, 0, 0, 0))
            cells = [int((16800 - 2800 * (1 - batt / 100)) / 4)] * 4 + [65535] * 6
            self._all(lambda m: m.battery_status_send(0, mav.MAV_BATTERY_FUNCTION_ALL, mav.MAV_BATTERY_TYPE_LION, 2500,
                                                       cells, 150, -1, -1, int(batt)))
            n, e, a = self._home(s)
            lat, lon = ned_to_ll(n, e)
            self._all(lambda m: m.home_position_send(int(lat * 1e7), int(lon * 1e7), int(a * 1000), 0, 0, 0,
                                                      [1, 0, 0, 0], 0, 0, 0))
            self._all(lambda m: m.gps_global_origin_send(int(ORIGIN[0] * 1e7), int(ORIGIN[1] * 1e7), 0))
        if self._due("att", 10):
            r, p, y = (math.radians(s[k]) for k in ("roll", "pitch", "yaw"))
            self._all(lambda m: m.attitude_send(tb, r, p, y, 0, 0, 0))
            lat, lon = ned_to_ll(s["n"], s["e"])
            rel = s["alt"] - s["home_alt"]
            hdg = int((s["yaw"] % 360) * 100)
            self._all(lambda m: m.global_position_int_send(tb, int(lat * 1e7), int(lon * 1e7), int(s["alt"] * 1000),
                                                            int(rel * 1000), int(s["vn"] * 100), int(s["ve"] * 100),
                                                            int(-s["climb"] * 100), hdg))
            self._all(lambda m: m.local_position_ned_send(tb, s["n"], s["e"], -s["alt"], s["vn"], s["ve"], -s["climb"]))
        if self._due("hud", 4):
            thr = int(100 * (s["act"][3] if len(s["act"]) > 3 else 0))
            self._all(lambda m: m.vfr_hud_send(s["airspeed"], s["groundspeed"], int(s["yaw"] % 360),
                                               max(0, min(100, thr)), s["alt"], s["climb"]))
            st = s["state"]
            vs = (mav.MAV_VTOL_STATE_TRANSITION_TO_FW if st == "transition" else
                  mav.MAV_VTOL_STATE_TRANSITION_TO_MC if st == "back_transition" else
                  mav.MAV_VTOL_STATE_MC if s["rotors"] or st == "parked" else mav.MAV_VTOL_STATE_FW) if vtol \
                else mav.MAV_VTOL_STATE_UNDEFINED
            ls = (mav.MAV_LANDED_STATE_ON_GROUND if st in ("parked", "landed", "crashed") else
                  mav.MAV_LANDED_STATE_TAKEOFF if st in ("launch", "vtol_climb") else
                  mav.MAV_LANDED_STATE_LANDING if st == "landing" else mav.MAV_LANDED_STATE_IN_AIR)
            self._all(lambda m: m.extended_sys_state_send(vs, ls))
            g = s["gimbal"]
            q = _quat(0.0, -math.radians(g["tilt"]), math.radians(g["pan"]))
            self._all(lambda m: m.gimbal_device_attitude_status_send(0, 0, tb, 0, q, 0, 0, 0, 0, 0, 0, 0))
        if self._due("gps", 2):
            lat, lon = ned_to_ll(s["n"], s["e"])
            cog = int((math.degrees(math.atan2(s["ve"], s["vn"])) % 360) * 100)
            self._all(lambda m: m.gps_raw_int_send(int(s["t"] * 1e6), 3, int(lat * 1e7), int(lon * 1e7),
                                                    int(s["alt"] * 1000), 80, 120, int(s["groundspeed"] * 100), cog, 14))
            if s.get("task_kind") == "patrol" and self.mission_seq and s.get("wp") is not None:
                seq = self.mission_seq[s["wp"] % len(self.mission_seq)]
                self._all(lambda m: m.mission_current_send(seq))
        if self.tracks_as_adsb and self.params["AERO_TRACK_ADSB"] and self._due("adsb", 2):
            self._adsb(s)
        for ev in s["events"]:
            key = (ev["t"], ev["text"])
            if ev["t"] >= self._event_t and key not in self._event_seen:
                self._event_seen.add(key)
                self._event_t = ev["t"]
                sev = mav.MAV_SEVERITY_ALERT if ev["kind"] == "alert" else \
                    mav.MAV_SEVERITY_WARNING if ev["kind"] in ("warn", "lost") else mav.MAV_SEVERITY_INFO
                self._text(ev["text"], sev)

    def _adsb(self, s):
        with self.live.lock:
            ground = self.live.auto.world.ground
            tracks = [(tr, ground(tr["n"], tr["e"])) for tr in s["tracks"]]
        for tr, gz in tracks:
            lat, lon = ned_to_ll(tr["n"], tr["e"])
            name = ("PERSON" if tr["cls"] == "person" else "CAR") + str(tr["id"])
            hdg = int((math.degrees(math.atan2(tr["ve"], tr["vn"])) % 360) * 100)
            emitter = mav.ADSB_EMITTER_TYPE_POINT_OBSTACLE if tr["cls"] == "person" else \
                mav.ADSB_EMITTER_TYPE_SERVICE_SURFACE
            flags = mav.ADSB_FLAGS_VALID_COORDS | mav.ADSB_FLAGS_VALID_ALTITUDE | mav.ADSB_FLAGS_VALID_HEADING | \
                mav.ADSB_FLAGS_VALID_VELOCITY | mav.ADSB_FLAGS_VALID_CALLSIGN
            self._all(lambda m: m.adsb_vehicle_send(0xAE0000 + int(tr["id"]), int(lat * 1e7), int(lon * 1e7), 0,
                                                    int(gz * 1000), hdg, int(tr["speed"] * 100), 0,
                                                    name.encode()[:8], emitter, min(255, int(tr["age_s"])), flags, 0))

    def _text(self, text, sev=mav.MAV_SEVERITY_INFO, link=None):
        b = text.encode("ascii", "replace")[:50]
        if link is not None:
            link.mav.statustext_send(sev, b)
        else:
            self._all(lambda m: m.statustext_send(sev, b))

    # ------------------------------------------------------------------ commands in
    def _cmd(self, c):
        self.live.command(c)

    def _ack(self, link, command, result=mav.MAV_RESULT_ACCEPTED):
        link.mav.command_ack_send(command, result)

    def _set_mode(self, name):
        s = self.live.telemetry()
        if name == "AUTO":
            self._start_mission(s)
        elif name in HOLD_MODES:
            self.hold = True
            if s["state"] in ("parked", "landed"):
                return False
            self._cmd({"cmd": "hold"})
        elif name in HOME_MODES:
            self._cmd({"cmd": "rtl"})
        elif name == "TAKEOFF":
            self.armed = True
            self._cmd({"cmd": "takeoff", "alt": self.params["AERO_ALT"]})
        elif name in ("MANUAL", "QSTABILIZE", "FBWA", "STABILIZE") and s["state"] in ("parked", "landed"):
            pass                                                 # ground modes: nothing to do
        else:
            return False
        return True

    def _start_mission(self, s):
        af = AUTO_FOLLOW.get(int(self.params["AERO_AUTOFOLLOW"]), "none")
        self.armed = True
        pts = self._mission_points(s)
        if pts:
            self.mission_seq = [p[3] for p in pts]
            self._cmd({"cmd": "patrol", "wps": [p[:3] for p in pts], "auto_follow": af})
            self._text(f"AUTO: mission of {len(pts)} waypoints")
        else:
            self.mission_seq = []
            self._cmd({"cmd": "patrol", "auto_follow": af})
            self._text("AUTO: no mission uploaded, flying the search patrol")
        self.auto_mission = bool(pts)
        self._last_wp = None
        self.hold = False

    def _mission_points(self, s):
        out = []
        self.mission_rtl = False
        with self.live.lock:
            ground = self.live.auto.world.ground
            for it in self.mission[1:]:                          # seq 0 is home
                if it["command"] in NAV_POINTS:
                    n, e = ll_to_ned(it["x"] / 1e7, it["y"] / 1e7)
                    out.append((n, e, self._alt(it["frame"], it["z"], n, e, s, ground), it["seq"]))
                elif it["command"] in NAV_HOME:
                    self.mission_rtl = True
                    break
        return out

    def _alt(self, frame, z, n, e, s, ground=None):
        if frame in (mav.MAV_FRAME_GLOBAL, mav.MAV_FRAME_GLOBAL_INT):
            return float(z)
        if frame in (mav.MAV_FRAME_GLOBAL_TERRAIN_ALT, mav.MAV_FRAME_GLOBAL_TERRAIN_ALT_INT) and ground is not None:
            return float(ground(n, e) + z)
        return float(s["home_alt"] + z)                          # relative to home

    def _mission_progress(self, s):
        if not (self.auto_mission and s.get("task_kind") == "patrol" and s.get("wp") is not None):
            self._last_wp = None
            return
        wp = s["wp"]
        if self._last_wp is not None and wp != self._last_wp:
            self._all(lambda m: m.mission_item_reached_send(self.mission_seq[self._last_wp % len(self.mission_seq)]))
            if wp == 0 and self.mission_rtl:
                self._text("mission complete: returning to land")
                self.auto_mission = False
                self._cmd({"cmd": "rtl"})
        self._last_wp = wp

    def _goto(self, lat, lon, alt_m=None, frame=mav.MAV_FRAME_GLOBAL_RELATIVE_ALT, radius=None):
        s = self.live.telemetry()
        n, e = ll_to_ned(lat, lon)
        c = {"cmd": "orbit", "n": n, "e": e}
        if alt_m is not None and not (isinstance(alt_m, float) and math.isnan(alt_m)) and alt_m > 0:
            c["alt"] = self._alt(frame, alt_m, n, e, s)
        if radius and radius > 20:
            c["radius"] = float(radius)
        self.hold = False
        self.armed = True
        self._cmd(c)

    def _look_angles(self, pitch_deg, yaw_deg):
        s = self.live.telemetry()
        dep = -pitch_deg
        if dep < 3:
            return False
        rng = max(s["agl"], 5.0) / math.tan(math.radians(dep))
        az = math.radians(s["yaw"] + yaw_deg)
        self._cmd({"cmd": "look", "n": s["n"] + rng * math.cos(az), "e": s["e"] + rng * math.sin(az)})
        return True

    def _track_point(self, x, y):
        """Follow the camera track nearest to the ground point under image point (x, y) in 0..1."""
        with self.live.lock:
            a = self.live.auto
            st = a._state()
            pos, quat = np.asarray(st["position"]), np.asarray(st["quaternion"])
            g = a.cam.geolocate(a.wsim, x * a.cam.m.width, y * a.cam.m.height, pos, quat)
            tracks = [tr.summary(a.t) for tr in a.tracker.confirmed()]
        if g is None or not tracks:
            return None
        best = min(tracks, key=lambda tr: math.hypot(tr["n"] - g[0], tr["e"] - g[1]))
        if math.hypot(best["n"] - g[0], best["e"] - g[1]) > 40.0:
            return None
        return best["id"]

    def _command(self, link, m, is_int):
        c = m.command
        p = [m.param1, m.param2, m.param3, m.param4]
        if is_int:
            lat, lon, z, frame = m.x / 1e7, m.y / 1e7, m.z, m.frame
        else:
            lat, lon, z, frame = m.param5, m.param6, m.param7, mav.MAV_FRAME_GLOBAL_RELATIVE_ALT
        s = self.live.telemetry()
        on_ground = s["state"] in ("parked", "landed")
        R = mav.MAV_RESULT_ACCEPTED
        if c == mav.MAV_CMD_COMPONENT_ARM_DISARM:
            if p[0] >= 0.5:
                self.armed = True
            elif on_ground or int(p[1]) == FORCE:
                self.armed = False
            else:
                R = mav.MAV_RESULT_DENIED
        elif c in (mav.MAV_CMD_NAV_TAKEOFF, mav.MAV_CMD_NAV_VTOL_TAKEOFF):
            if not on_ground:
                R = mav.MAV_RESULT_TEMPORARILY_REJECTED
            else:
                self.armed = True
                alt = z if z and z > 5 else self.params["AERO_ALT"]
                self._cmd({"cmd": "takeoff", "alt": float(alt)})
        elif c in (mav.MAV_CMD_NAV_RETURN_TO_LAUNCH, mav.MAV_CMD_NAV_LAND, mav.MAV_CMD_NAV_VTOL_LAND):
            self._cmd({"cmd": "rtl"})
        elif c == mav.MAV_CMD_DO_SET_MODE:
            name = MODES.get(int(p[1]))
            R = R if name and self._set_mode(name) else mav.MAV_RESULT_DENIED
        elif c == mav.MAV_CMD_MISSION_START:
            self._start_mission(s)
        elif c in (mav.MAV_CMD_DO_REPOSITION, mav.MAV_CMD_NAV_LOITER_UNLIM):
            if not lat and not lon:
                R = mav.MAV_RESULT_DENIED
            else:
                rad = p[2] if c == mav.MAV_CMD_DO_REPOSITION else p[2]
                self._goto(lat, lon, z, frame, abs(rad) if rad and not math.isnan(rad) else None)
        elif c == mav.MAV_CMD_DO_CHANGE_SPEED:
            if p[1] > 0:
                self._cmd({"cmd": "speed", "v": float(p[1])})
                self.params["AERO_CRUISE"] = float(np.clip(p[1], 12.5, 22.0))
        elif c in (mav.MAV_CMD_DO_SET_ROI_LOCATION, mav.MAV_CMD_DO_SET_ROI):
            n, e = ll_to_ned(lat, lon)
            self._cmd({"cmd": "look", "n": n, "e": e})
        elif c == mav.MAV_CMD_DO_SET_ROI_NONE:
            self._cmd({"cmd": "gimbal"})
        elif c == mav.MAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW:
            R = R if self._look_angles(p[0], p[1]) else mav.MAV_RESULT_DENIED
        elif c == mav.MAV_CMD_SET_CAMERA_ZOOM:
            kind, val = int(p[0]), p[1]
            if kind == mav.ZOOM_TYPE_RANGE:
                self._cmd({"cmd": "zoom", "hfov": float(50.0 - 32.0 * np.clip(val, 0, 100) / 100.0)})
            elif kind == mav.ZOOM_TYPE_FOCAL_LENGTH and val > 0:
                self._cmd({"cmd": "zoom", "hfov": float(np.clip(math.degrees(2 * math.atan(18.0 / val)), 18, 50))})
            else:
                R = mav.MAV_RESULT_UNSUPPORTED
        elif c == mav.MAV_CMD_CAMERA_TRACK_POINT:
            tid = self._track_point(p[0], p[1])
            if tid is None:
                R = mav.MAV_RESULT_FAILED
            else:
                self._cmd({"cmd": "follow", "track": tid, "hover": bool(self.params["AERO_FOLLOW_HOVR"])})
        elif c == mav.MAV_CMD_CAMERA_STOP_TRACKING:
            self.hold = True
            self._cmd({"cmd": "hold"})
        elif c == mav.MAV_CMD_DO_FOLLOW:
            tid = int(p[0]) if p[0] >= 1 else "nearest"
            cls = FOLLOW_CLS.get(int(p[1]))
            ids = [tr["id"] for tr in s["tracks"] if cls is None or tr["cls"] == cls]
            if (tid == "nearest" and not ids) or (tid != "nearest" and tid not in [tr["id"] for tr in s["tracks"]]):
                self._ack(link, c, mav.MAV_RESULT_FAILED)
                return self._text("follow: no such camera track", mav.MAV_SEVERITY_WARNING, link)
            self._cmd({"cmd": "follow", "track": tid, "cls": FOLLOW_CLS.get(int(p[1])), "hover": p[2] >= 0.5})
        elif c == mav.MAV_CMD_USER_1:
            af = AUTO_FOLLOW.get(int(p[1]), "none")
            self.armed = True
            self.auto_mission, self.mission_seq = False, []
            self._cmd({"cmd": "track_vehicle"} if int(p[0]) == 1 else {"cmd": "patrol", "auto_follow": af})
        elif c == mav.MAV_CMD_REQUEST_MESSAGE:
            R = R if self._send_requested(link, int(p[0]), s) else mav.MAV_RESULT_UNSUPPORTED
        elif c == mav.MAV_CMD_REQUEST_AUTOPILOT_CAPABILITIES:
            self._send_requested(link, mav.MAVLINK_MSG_ID_AUTOPILOT_VERSION, s)
        elif c in (mav.MAV_CMD_SET_MESSAGE_INTERVAL, mav.MAV_CMD_REQUEST_PROTOCOL_VERSION):
            pass
        else:
            R = mav.MAV_RESULT_UNSUPPORTED
        self._ack(link, c, R)

    def _send_requested(self, link, msg_id, s):
        if msg_id == mav.MAVLINK_MSG_ID_AUTOPILOT_VERSION:
            caps = (mav.MAV_PROTOCOL_CAPABILITY_MISSION_INT | mav.MAV_PROTOCOL_CAPABILITY_COMMAND_INT |
                    mav.MAV_PROTOCOL_CAPABILITY_SET_POSITION_TARGET_GLOBAL_INT | mav.MAV_PROTOCOL_CAPABILITY_MAVLINK2 |
                    mav.MAV_PROTOCOL_CAPABILITY_PARAM_FLOAT)
            link.mav.autopilot_version_send(caps, (4 << 24) | (5 << 16), 0, 0, 0, [0] * 8, [0] * 8, [0] * 8, 0, 0,
                                            self.sysid)
            return True
        if msg_id == mav.MAVLINK_MSG_ID_HOME_POSITION:
            n, e, a = self._home(s)
            lat, lon = ned_to_ll(n, e)
            link.mav.home_position_send(int(lat * 1e7), int(lon * 1e7), int(a * 1000), 0, 0, 0, [1, 0, 0, 0], 0, 0, 0)
            return True
        return False

    # ------------------------------------------------------------------ messages in
    def _handle(self, link, m):
        t = m.get_type()
        if t == "BAD_DATA" or m.get_srcSystem() == self.sysid:
            return
        if t == "COMMAND_LONG":
            if m.target_system in (0, self.sysid):
                self._command(link, m, False)
        elif t == "COMMAND_INT":
            if m.target_system in (0, self.sysid):
                self._command(link, m, True)
        elif t == "SET_MODE":
            name = MODES.get(int(m.custom_mode))
            ok = bool(name and self._set_mode(name))
            link.mav.command_ack_send(mav.MAV_CMD_DO_SET_MODE, mav.MAV_RESULT_ACCEPTED if ok else mav.MAV_RESULT_DENIED)
        elif t == "SET_POSITION_TARGET_GLOBAL_INT":
            if not (m.type_mask & 0b111):                         # position not ignored
                self._goto(m.lat_int / 1e7, m.lon_int / 1e7, m.alt, m.coordinate_frame)
        elif t == "PARAM_REQUEST_LIST":
            names = sorted(self.params)
            for i, k in enumerate(names):
                link.mav.param_value_send(k.encode(), self.params[k], mav.MAV_PARAM_TYPE_REAL32, len(names), i)
        elif t == "PARAM_REQUEST_READ":
            names = sorted(self.params)
            k = m.param_id if m.param_index < 0 else (names[m.param_index] if m.param_index < len(names) else None)
            if k in self.params:
                link.mav.param_value_send(k.encode(), self.params[k], mav.MAV_PARAM_TYPE_REAL32, len(names),
                                          names.index(k))
        elif t == "PARAM_SET":
            self._param_set(link, m.param_id, float(m.param_value))
        elif t == "MISSION_COUNT":
            if getattr(m, "mission_type", 0) == mav.MAV_MISSION_TYPE_MISSION:
                self._upload = (link, m.count, {})
                if m.count == 0:
                    self.mission = []
                    link.mav.mission_ack_send(m.get_srcSystem(), m.get_srcComponent(), mav.MAV_MISSION_ACCEPTED)
                else:
                    link.mav.mission_request_int_send(m.get_srcSystem(), m.get_srcComponent(), 0)
            else:
                link.mav.mission_ack_send(m.get_srcSystem(), m.get_srcComponent(), mav.MAV_MISSION_UNSUPPORTED,
                                          m.mission_type)
        elif t in ("MISSION_ITEM_INT", "MISSION_ITEM") and self._upload:
            _, count, items = self._upload
            x, y = (m.x, m.y) if t == "MISSION_ITEM_INT" else (int(m.x * 1e7), int(m.y * 1e7))
            items[m.seq] = {"seq": m.seq, "frame": m.frame, "command": m.command, "x": x, "y": y, "z": m.z,
                            "params": [m.param1, m.param2, m.param3, m.param4], "autocontinue": m.autocontinue}
            if len(items) >= count:
                self.mission = [items[i] for i in range(count)]
                self._upload = None
                link.mav.mission_ack_send(m.get_srcSystem(), m.get_srcComponent(), mav.MAV_MISSION_ACCEPTED)
                self._text(f"mission received: {count} items")
            else:
                link.mav.mission_request_int_send(m.get_srcSystem(), m.get_srcComponent(), m.seq + 1)
        elif t == "MISSION_REQUEST_LIST":
            if getattr(m, "mission_type", 0) == mav.MAV_MISSION_TYPE_MISSION:
                link.mav.mission_count_send(m.get_srcSystem(), m.get_srcComponent(), len(self.mission))
            else:
                link.mav.mission_count_send(m.get_srcSystem(), m.get_srcComponent(), 0, getattr(m, "mission_type", 0))
        elif t in ("MISSION_REQUEST_INT", "MISSION_REQUEST"):
            if m.seq < len(self.mission):
                it = self.mission[m.seq]
                link.mav.mission_item_int_send(m.get_srcSystem(), m.get_srcComponent(), it["seq"], it["frame"],
                                               it["command"], 0, it["autocontinue"], *it["params"], it["x"], it["y"],
                                               it["z"])
        elif t == "MISSION_CLEAR_ALL":
            if getattr(m, "mission_type", 0) in (mav.MAV_MISSION_TYPE_MISSION, mav.MAV_MISSION_TYPE_ALL):
                self.mission = []
            link.mav.mission_ack_send(m.get_srcSystem(), m.get_srcComponent(), mav.MAV_MISSION_ACCEPTED)
        elif t == "MISSION_SET_CURRENT":
            pass

    def _param_set(self, link, name, val):
        if name not in self.params:
            return
        if name == "AERO_CRUISE":
            val = float(np.clip(val, 12.5, 22.0))
            self._cmd({"cmd": "speed", "v": val})
        elif name == "AERO_ALT":
            val = float(np.clip(val, 30.0, 400.0))
            self._cmd({"cmd": "alt", "alt": self.live.auto.home_ground + val})
        elif name == "SYSID_THISMAV":
            val = float(self.sysid)                               # fixed for this session
        self.params[name] = val
        names = sorted(self.params)
        link.mav.param_value_send(name.encode(), val, mav.MAV_PARAM_TYPE_REAL32, len(names), names.index(name))

    def image_captured(self, alert):
        """CAMERA_IMAGE_CAPTURED for an alert picture (geotagged with the person's position)."""
        s = self.live.telemetry()
        base = self.live.alerts.base_url if getattr(self.live, "alerts", None) else ""
        url = (base + alert["photos"].get("closeup", "")).encode()[:205]
        lat, lon = alert["lat"], alert["lon"]
        q = _quat(0.0, -math.radians(s["gimbal"]["tilt"]), math.radians(s["gimbal"]["pan"] + s["yaw"]))
        tb, tu = int(s["t"] * 1000) & 0xFFFFFFFF, int(time.time() * 1e6)
        self._all(lambda m: m.camera_image_captured_send(tb, tu, 0, int(lat * 1e7), int(lon * 1e7),
                                                          int(s["alt"] * 1000), int((s["alt"] - s["home_alt"]) * 1000),
                                                          q, int(alert["id"]) - 1, 1, url))

    def close(self):
        self.running = False
        for link in self.links:
            try:
                link.close()
            except Exception:
                pass
