"""Surveillance autonomy as a companion computer on top of ArduPilot (sim-to-real architecture).

Same commands, camera, tracker, alerts and telemetry as Autonomy, but the aircraft is flown by ArduPlane
(SITL here, the SpeedyBee F405 Wing on the real Stork) and everything the autonomy decides with comes
from what a real companion computer would have:

  vehicle state   ArduPilot's EKF3 estimate over MAVLink (position, velocity, attitude, airspeed, battery)
  targets         the camera picture (rendered at the TRUE pose: the real camera sees the real world),
                  geolocated with the ESTIMATED pose, so navigation error shows up as target error
  flight          ArduPilot modes and commands: AUTO missions (take-off, patrol), GUIDED with course /
                  airspeed / altitude slews (wing-borne follow), GUIDED reposition (orbit; VTOL hover
                  follow with Q_GUIDED_MODE=1), RTL / QRTL / AUTO landing

    sitl = StorkSITL("stork_vtol").start()
    auto = CompanionAutonomy("stork_vtol", sitl=sitl)      # or url="/dev/serial0,921600" on the aircraft
"""
import math
import time

import numpy as np

from .apvehicle import M, APVehicle, ne_to_ll
from .autonomy import FW_LAUNCH, FW_TOUCHDOWN, PAD, Autonomy
from .camera import euler_quat


class CompanionAutonomy(Autonomy):
    def __init__(self, airframe="stork_vtol", weather="calm", seed=7, detector=None, render_inline=False,
                 camera_hz=5.0, sitl=None, url="tcp:127.0.0.1:5760", targets=None):
        super().__init__(airframe, weather=weather, seed=seed, detector=detector, render_inline=render_inline,
                         camera_hz=camera_hz, targets=targets)
        self.sitl = sitl
        self.ap = APVehicle(url)
        self.home = PAD if self.vtol else FW_LAUNCH
        self._issued = None
        self._want_takeoff = False
        self._takeoff_t = None
        self._flown = False
        self._next_fly = 0.0
        self._q_guided = None
        self._follow_ref = None
        self._issued_t = None
        self.fc_mode = self.ap.state()["mode"]
        self.event("ready", f"companion computer linked to ArduPilot ({self.fc_mode})")

    # ------------------------------------------------------------------ state (estimate) / truth (rendering)
    def _state(self):
        if self._st is not None:
            return self._st
        s = self.ap.state()
        n, e, alt = s["n"], s["e"], s["alt"]
        if s["home"] is None and not s["ekf_ok"]:
            st = dict(self._parked)
            st["battery_soc"] = s["batt_pct"] / 100.0
            self._st = st
            return st
        q = euler_quat(s["roll"], s["pitch"], s["yaw"])
        self._st = {"position": np.array([n, e, -alt]), "velocity": np.array([s["vn"], s["ve"], s["vd"]]),
                    "euler": np.array([s["roll"], s["pitch"], s["yaw"]]), "quaternion": np.asarray(q, float),
                    "airspeed": s["airspeed"], "agl": alt - self.world.ground(n, e), "battery_soc": s["batt_pct"] / 100.0,
                    "on_ground": s["landed_state"] == M.MAV_LANDED_STATE_ON_GROUND, "crashed": False,
                    "omega": np.array([s["p"], s["q"], s["r"]]), "alpha": 0.0, "t": self.t}
        return self._st

    def render_state(self):
        tr = self.sitl.truth() if self.sitl is not None else None
        if not tr:
            return self._state()
        return {"position": np.array(tr["position"]), "velocity": np.array(tr["velocity"]),
                "quaternion": np.array(tr["quaternion"]), "euler": np.array(tr["euler"]), "truth": tr}

    def battery(self):
        return self.ap.state()["batt_pct"] / 100.0

    def camera_job(self):
        st, rs = self._state(), self.render_state()
        return {"t": self.t, "pos": np.asarray(rs["position"]).copy(), "quat": np.asarray(rs["quaternion"]).copy(),
                "est_pos": np.asarray(st["position"]).copy(), "est_quat": np.asarray(st["quaternion"]).copy(),
                "mount": self.cam.m.to_dict()}

    def ingest(self, dets, job):
        if "est_pos" in job:
            job = dict(job, pos=job["est_pos"], quat=job["est_quat"])
        super().ingest(dets, job)

    # ------------------------------------------------------------------ hooks called by Autonomy._apply
    def _takeoff(self):
        self._want_takeoff = True
        self._issued = None

    def _rtl(self):
        self.task = {"kind": "rtl"}
        self.prev_task = None
        self._issued = None

    def _start_transition(self):
        self._issued = None

    def _start_back_transition(self, task=False):
        self._issued = None

    # ------------------------------------------------------------------ main loop
    def step(self):
        while self._pending:
            self._apply(self._pending.pop(0))
            self._issued = None
        self._st = None
        self._update_state()
        for _, sev, text in self.ap.pop_texts():
            if sev <= M.MAV_SEVERITY_WARNING or any(k in text for k in ("Transition", "Land", "Mission", "VTOL", "Takeoff",
                                                                          "armed", "Reached")):
                self.event("fc", text)
        if self.t >= self._next_fly:
            self._next_fly = self.t + 0.2
            try:
                self._fly()
            except Exception as ex:                                   # keep flying; report
                self.event("warn", f"companion: {type(ex).__name__}: {ex}"[:120])
        self.t += self.dt
        self._camera_and_world()
        if int(round(self.t / self.dt)) % 10 == 0:
            self._log()

    def _update_state(self):
        s = self.ap.state()
        self.fc_mode = s["mode"]
        ls, vs = s["landed_state"], s["vtol_state"]
        if not s["armed"] or ls == M.MAV_LANDED_STATE_ON_GROUND:
            if self._flown and not s["armed"]:
                if self.state != "landed":
                    self.state = "landed"
                    self.event("state", "landed and disarmed")
                    self.task = {"kind": "hold"}
            elif not self._want_takeoff:
                self.state = "parked" if not self._flown else self.state
            return
        self._flown = True
        if ls == M.MAV_LANDED_STATE_TAKEOFF:
            new = "vtol_climb" if self.vtol else "launch"
        elif ls == M.MAV_LANDED_STATE_LANDING:
            new = "landing"
        elif self.vtol and vs == M.MAV_VTOL_STATE_MC:
            new = "hover"
        elif self.vtol and vs == M.MAV_VTOL_STATE_TRANSITION_TO_FW:
            new = "transition"
        elif self.vtol and vs == M.MAV_VTOL_STATE_TRANSITION_TO_MC:
            new = "back_transition"
        else:
            new = "airborne"
        if new != self.state:
            self.state = new
            self.event("state", new.replace("_", " "))

    # ------------------------------------------------------------------ task -> ArduPilot
    def _rel(self, alt_msl):
        return float(alt_msl - self.home_ground)

    def _q_guided_mode(self, v):
        if self.vtol and self._q_guided != v:
            self.ap.set_param("Q_GUIDED_MODE", v)
            self._q_guided = v

    def _fly(self):
        s = self.ap.state()
        if self._want_takeoff:
            return self._do_takeoff(s)
        if self.state in ("parked", "landed"):
            return
        t = self.task
        kind = t.get("kind")
        key = (kind, id(t))
        if kind == "rtl":
            if self._issued != key:
                self._issued = key
                if self.vtol:
                    self.ap.set_mode("QRTL" if self.state == "hover" else "RTL")
                else:
                    self._fw_landing()
            return
        if self.state in ("vtol_climb", "launch") or (self._takeoff_t is not None and self.t - self._takeoff_t < 25.0):
            return                                                    # let the take-off finish
        if kind == "patrol":
            if self._issued != key:
                self._issued = key
                self._q_guided_mode(0)
                self._patrol_mission(t)
            seq = s["mission_seq"]
            if t.get("seq0") is not None and seq >= t["seq0"]:
                t["i"] = (seq - t["seq0"]) % max(len(t["wps"]), 1)
            return
        if kind == "orbit":
            if self._issued != key:
                self._issued = key
                self._q_guided_mode(0)
                self.ap.reposition(t["n"], t["e"], t["alt"], radius=t.get("radius", 90.0))
            return
        if kind == "follow":
            tr = self.tracker.get(t["track"])
            if tr is None:
                self.event("lost", f"track {t['track']} lost")
                self._resume()
                self._issued = None
                return
            if t.get("hover") and self.vtol:
                return self._follow_hover(t, tr, key)
            return self._follow_wing(t, tr, key, s)
        if kind == "hold" and self._issued != key:
            self._issued = key
            p = self._state()["position"]
            self._q_guided_mode(0)
            self.ap.reposition(float(p[0]), float(p[1]), float(-p[2]), radius=90.0)

    def _do_takeoff(self, s):
        if self._issued == "takeoff":
            if s["armed"] and self._takeoff_t is None:
                self._takeoff_t = self.t
                if not self.vtol and self.sitl is not None:
                    time.sleep(1.0)
                    self.sitl.throw()                                    # the operator's hand launch
                    self.event("cmd", "hand launch")
            if s["armed"] and self._takeoff_t is not None and self.t - self._takeoff_t > 1.0:
                if s["landed_state"] == M.MAV_LANDED_STATE_IN_AIR or not self.vtol:
                    self._want_takeoff = False
                    self._issued = None
            elif not s["armed"] and (self._issued_t is None or self.t - self._issued_t > 3.0):
                self._issued_t = self.t
                self.ap.arm()
            return
        n0, e0 = self.home
        home = (M.MAV_CMD_NAV_WAYPOINT, *ne_to_ll(n0, e0), 0, (0, 0, 0, 0))
        hold_n, hold_e = (n0 - 150.0, e0 - 150.0) if self.vtol else (n0 + 300.0, e0)
        rel = self._rel(self.alt)
        if self.vtol:
            items = [home, (M.MAV_CMD_NAV_VTOL_TAKEOFF, *ne_to_ll(n0, e0), 30, (0, 0, 0, 0)),
                     (M.MAV_CMD_NAV_LOITER_UNLIM, *ne_to_ll(hold_n, hold_e), rel, (0, 0, 90, 0))]
        else:
            items = [home, (M.MAV_CMD_NAV_TAKEOFF, *ne_to_ll(n0 + 150, e0), 40, (12, 0, 0, 0)),
                     (M.MAV_CMD_NAV_LOITER_UNLIM, *ne_to_ll(hold_n, hold_e), rel, (0, 0, 90, 0))]
        self.ap.upload_mission(items)
        if not self.ap.wait_mission():
            self.event("warn", "take-off mission upload failed")
            return
        self.ap.command_long(M.MAV_CMD_DO_SET_MISSION_CURRENT, 1)
        self.ap.set_mode("AUTO")
        time.sleep(0.3)
        self.ap.arm()
        self._issued, self._issued_t = "takeoff", self.t
        self.event("cmd", "take-off mission sent (AUTO), arming")

    def _patrol_mission(self, t):
        n0, e0 = self.home
        items = [(M.MAV_CMD_NAV_WAYPOINT, *ne_to_ll(n0, e0), 0, (0, 0, 0, 0))]
        for w in t["wps"]:
            items.append((M.MAV_CMD_NAV_WAYPOINT, *ne_to_ll(w[0], w[1]), self._rel(w[2]), (0, 0, 0, 0)))
        if t.get("loop", True):
            items.append((M.MAV_CMD_DO_JUMP, 0, 0, 0, (1, -1, 0, 0)))
        self.ap.upload_mission(items)
        if self.ap.wait_mission():
            t["seq0"] = 1
            self.ap.command_long(M.MAV_CMD_DO_SET_MISSION_CURRENT, 1)
            self.ap.set_mode("AUTO")
        else:
            self.event("warn", "patrol mission upload failed")

    def _fw_landing(self):
        """Straight-in AUTO landing on the north-south strip, INTO the wind the autopilot has estimated (a
        downwind landing floats long at +2x the wind in ground speed). Touchdown at FW_TOUCHDOWN."""
        n0, e0 = FW_TOUCHDOWN
        s = self.ap.state()
        south = True
        if s.get("wind_speed", 0.0) > 1.0:
            south = math.cos(math.radians(s["wind_from_deg"])) < 0      # wind from the south half: land heading south
        k = 1.0 if south else -1.0
        items = [(M.MAV_CMD_NAV_WAYPOINT, *ne_to_ll(*FW_LAUNCH), 0, (0, 0, 0, 0)),
                 (M.MAV_CMD_NAV_WAYPOINT, *ne_to_ll(n0 + k * 550.0, e0), 40, (0, 0, 0, 0)),
                 (M.MAV_CMD_NAV_WAYPOINT, *ne_to_ll(n0 + k * 350.0, e0), 20, (0, 0, 0, 0)),
                 (M.MAV_CMD_NAV_LAND, *ne_to_ll(n0, e0), 0, (0, 0, 0, 0))]
        self.ap.upload_mission(items)
        if self.ap.wait_mission():
            self.ap.command_long(M.MAV_CMD_DO_SET_MISSION_CURRENT, 1)
            self.ap.set_mode("AUTO")
            self.event("state", f"approach to the runway heading {'south' if south else 'north'} into the wind "
                                f"(AUTO landing)")

    def _follow_wing(self, t, tr, key, s):
        st = self._state()
        pos = np.asarray(st["position"])
        vel = np.asarray(st["velocity"])
        chi = math.atan2(vel[1], vel[0]) if math.hypot(vel[0], vel[1]) > 3 else st["euler"][2]
        if self._issued != key:
            self._issued = key
            self._q_guided_mode(0)
            self.ap.reposition(float(tr.x[0]), float(tr.x[1]), max(self.alt, tr.ground + 55.0),
                               radius=80.0)
            self._follow_ref = None
            return
        if s["mode"] != "GUIDED":
            return
        g = self.wing.command(pos, chi, st["airspeed"], tr.x[:2], tr.x[2:], tr.ground)
        h = max(g["h_c"], tr.ground + 55.0)
        va = float(np.clip(g["Va_c"], 12.5, 22.0))
        ref = (round(math.degrees(g["chi_c"]) % 360.0), round(va), round(h / 3))
        if ref != self._follow_ref:
            self._follow_ref = ref
            self.ap.guided_course(g["chi_c"])
            self.ap.guided_airspeed(va)
            self.ap.guided_altitude(h)

    def _follow_hover(self, t, tr, key):
        # stand off behind-right of the target's motion (or south-east of a still one), 35 m up
        v = tr.x[2:]
        sp = float(np.hypot(*v))
        d = (-v / sp) if sp > 0.8 else np.array([-0.7071, 0.7071])
        side = np.array([-d[1], d[0]])
        p = tr.x[:2] + 30.0 * d + 15.0 * side + v * 1.5
        alt = tr.ground + 35.0
        ref = (round(p[0] / 4), round(p[1] / 4), round(alt / 3))
        if self._issued != key or ref != self._follow_ref:
            self._issued = key
            self._follow_ref = ref
            self._q_guided_mode(1)
            self.ap.reposition(float(p[0]), float(p[1]), float(alt))

    # ------------------------------------------------------------------ telemetry
    def telemetry(self, truth=False):
        out = super().telemetry(truth=truth)
        out["fc_mode"] = self.fc_mode
        out["flight_controller"] = "ArduPilot (SITL)" if self.sitl is not None else "ArduPilot"
        rs = self.render_state()
        if "truth" in rs:
            p = np.asarray(rs["position"])
            out["nav_error_m"] = round(float(math.hypot(p[0] - out["n"], p[1] - out["e"])), 2)
            tr = rs["truth"]
            out["true_wind"] = [round(x, 1) for x in tr.get("wind", [0, 0, 0])]
            out["rotor_rpm"] = [round(x) for x in tr.get("rpm", [])]
        return out

    def close(self):
        self.ap.close()


_ = time
