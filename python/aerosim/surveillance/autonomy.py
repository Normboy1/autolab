"""Command-driven camera-only surveillance autonomy for the Stork (fixed wing) and Stork VTOL.

    auto = Autonomy("stork_vtol", weather="calm")
    auto.command({"cmd": "takeoff"})
    auto.command({"cmd": "patrol", "auto_follow": "person"})
    while ...: auto.step()                    # 10 ms; render_inline=True also runs the camera

Commands (dicts, "cmd" plus parameters):
  takeoff   [alt]                       hand launch (Stork) / vertical take-off + transition (VTOL)
  patrol    [box | wps, alt, auto_follow]  search legs over a box (or given (n, e, alt) waypoints, looped);
                                        auto_follow none|person|vehicle|any
  track_vehicle                         patrol the roads and lock on to the first vehicle seen
  goto      n, e, [alt]                 fly there and loiter
  orbit     n, e, [radius, alt]
  follow    track | "nearest", [cls, hover]   keep a camera track in view (VTOL: hover=True on rotors)
  hold                                  loiter here
  look      n, e  |  gimbal: auto       point the camera at a ground point / back to automatic
  zoom      hfov                        lens field of view (18-50 deg), or "auto"
  speed v | alt alt                     cruise airspeed / altitude above the datum
  rtl / land                            go home and land (runway belly landing / vertical on the pad)

The airframe is flown by FixedWingPilot (wing-borne) and the engine's velocity loop on the lift
rotors (VTOL hover phases); the VTOL hands the state over between its two models as in
tools/fly_stork_vtol.py. Perception: detector -> Tracker (geolocated Kalman tracks). The only use of
simulator truth is rendering the camera picture (and OracleDetector when chosen).
"""
import json
import math
import os

import numpy as np

import aerosim

from ..fixedwing import FixedWingPilot, Mission, load_fixed_wing
from .camera import Camera, CameraMount, Gimbal
from .guidance import HoverTracker, WingTracker, lawnmower, wrap
from .perception import OracleDetector, Tracker
from .targets import TargetWorld

RUNWAY_ALT = 35.95
FW_LAUNCH = (-1040.0, -900.0)          # hand launch, northbound along the runway
FW_TOUCHDOWN = (-320.0, -900.0)        # belly landing, southbound
PAD = (-560.0, -860.0)                 # VTOL pad on the apron
SECTOR = ((-760.0, -180.0), (-1060.0, -560.0))   # default search box (n range, e range)
ROAD_PATROL = [(-600.0, -730.0, 0), (-350.0, -420.0, 0), (-120.0, -140.0, 0), (-350.0, -420.0, 0),
               (-600.0, -730.0, 0), (-760.0, -930.0, 0), (-1000.0, -1300.0, 0), (-760.0, -930.0, 0)]
HANDOVER = 13.5


def _scenario(vfile, weather, seed, pos, yaw_deg, mode, airborne=None):
    veh = {"config": vfile, "name": "uav", "position": [float(pos[0]), float(pos[1]), 0.0], "yaw_deg": float(yaw_deg),
           "mode": mode}
    if airborne:
        veh.update(airborne=True, altitude_agl=float(airborne["agl"]), velocity=[float(x) for x in airborne["vel"]])
    sim = aerosim.Simulation()
    sim.load_scenario_json(json.dumps({"name": "surveillance", "mode": "general", "physics_rate": 500, "log_rate": 20,
                                       "seed": int(seed), "environment": "arenas/open_world.json",
                                       "weather": {"preset": weather}, "vehicles": [veh]}))
    return sim


def world_sim(weather="calm", seed=1):
    """A simulation used only for the world: terrain queries, targets, camera rendering."""
    return _scenario("vehicles/stork.json", weather, seed, PAD, 0.0, "manual", {"agl": 300, "vel": [15, 0, 0]})


class Autonomy:
    def __init__(self, airframe="stork_vtol", weather="calm", seed=7, detector="oracle", render_inline=True,
                 camera_hz=5.0, cruise_alt_agl=90.0, targets=None):
        self.airframe = airframe
        self.vtol = airframe == "stork_vtol"
        self.weather, self.seed = weather, seed
        self.v = load_fixed_wing(airframe)
        self.hover_v = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))), "data", "vehicles", "stork_vtol_hover.json"))) if self.vtol else None
        self.wsim = world_sim(weather, seed)
        self.world = TargetWorld(self.wsim, seed=seed, **(targets or {}))
        self.cam = Camera(CameraMount(azimuth_deg=-70.0, depression_deg=40.0, hfov_deg=45.0))
        self.gimbal = Gimbal(self.cam.m)
        self.tracker = Tracker(self.cam)
        self.detector = OracleDetector(self.world, seed=seed) if detector == "oracle" else detector
        self.render_inline = render_inline
        self.camera_dt = 1.0 / camera_hz
        self.cruise = self.v["design"]["cruise_speed"]
        self.home_ground = RUNWAY_ALT
        self.alt = RUNWAY_ALT + cruise_alt_agl
        self.wing = WingTracker(V=self.cruise - 1.0)
        self.hover = HoverTracker()
        self.t = 0.0
        self.dt = 0.01
        self.sim = None
        self.pilot = None
        self.state = "parked"
        self.task = {"kind": "hold"}
        self.prev_task = None
        self.look_point = None
        self.zoom = "auto"
        self.used_batt = 0.0
        self.events = []
        self.sightings = {}
        self.last_cam_t = -1.0
        self.frame = None
        self.last_dets = []
        self.follow_lost_t = None
        self._route = None
        self._st = None
        self._pending = []
        self.done = False
        pos0 = PAD if self.vtol else FW_LAUNCH
        g = self.world.ground(*pos0)
        self._parked = {"position": np.array([pos0[0], pos0[1], -(g + (0.134 if self.vtol else 1.5))]),
                        "velocity": np.zeros(3), "euler": np.zeros(3), "quaternion": np.array([1.0, 0, 0, 0]),
                        "airspeed": 0.0, "agl": 0.134 if self.vtol else 1.5, "battery_soc": 1.0, "on_ground": True,
                        "omega": np.zeros(3), "alpha": 0.0, "crashed": False, "t": 0.0}
        self.log = []
        self.event("ready", f"{airframe} on the {'pad' if self.vtol else 'launch point'}, {weather}")

    # ------------------------------------------------------------------ interface
    def event(self, kind, text):
        self.events.append({"t": round(self.t, 1), "kind": kind, "text": text})

    def command(self, c):
        """Queue a command (applied at the start of the next step)."""
        self._pending.append(dict(c))

    def _apply(self, c):
        k = c.get("cmd")
        airborne = self.state in ("airborne", "hover", "vtol_climb", "transition", "launch")
        if k == "takeoff":
            if self.state in ("parked", "landed"):
                if "alt" in c:
                    self.alt = self.home_ground + float(c["alt"])
                self._takeoff()
            return self.event("cmd", f"takeoff ({self.state})")
        if k in ("rtl", "land"):
            if airborne:
                self._rtl()
            return self.event("cmd", "return to home and land")
        if k == "look":
            self.look_point = (float(c["n"]), float(c["e"]))
            return self.event("cmd", f"camera -> ({c['n']:.0f}, {c['e']:.0f})")
        if k == "gimbal":
            self.look_point = None
            return self.event("cmd", "camera: automatic")
        if k == "zoom":
            self.zoom = c.get("hfov", "auto")
            return self.event("cmd", f"zoom {self.zoom}")
        if k == "speed":
            self.cruise = float(np.clip(c["v"], 12.5, 22.0))
            self.wing.V = self.cruise - 1.0
            return self.event("cmd", f"cruise {self.cruise:.1f} m/s")
        if k == "alt":
            self.alt = float(c["alt"])
            return self.event("cmd", f"altitude {self.alt:.0f} m")
        task = None
        if k == "patrol":
            box = c.get("box") or SECTOR
            sp = float(c.get("spacing", 110.0))
            alt = float(c.get("alt", self.alt))
            wps = [(float(w[0]), float(w[1]), float(w[2]) if len(w) > 2 else alt) for w in c["wps"]] if c.get("wps") \
                else lawnmower(box, sp, alt)
            task = {"kind": "patrol", "wps": wps, "i": 0, "auto_follow": c.get("auto_follow", "none"),
                    "box": None if c.get("wps") else box, "loop": bool(c.get("loop", True))}
        elif k == "track_vehicle":
            task = {"kind": "patrol", "wps": [(n, e, self.alt) for n, e, _ in ROAD_PATROL], "i": 0,
                    "auto_follow": "vehicle", "box": None}
        elif k in ("goto", "orbit"):
            task = {"kind": "orbit", "n": float(c["n"]), "e": float(c["e"]), "radius": float(c.get("radius", 90.0)),
                    "alt": float(c.get("alt", self.alt))}
        elif k == "hold":
            p = self._state()["position"]
            task = {"kind": "orbit", "n": float(p[0]), "e": float(p[1]), "radius": 90.0, "alt": float(-p[2])}
        elif k == "follow":
            tid = c.get("track", "nearest")
            if tid == "nearest":
                tid = self._nearest_track(c.get("cls"))
            if tid is None or self.tracker.get(int(tid)) is None:
                return self.event("warn", "follow: no such track")
            task = {"kind": "follow", "track": int(tid), "hover": bool(c.get("hover", False)) and self.vtol}
        if task is None:
            return self.event("warn", f"unknown command {k}")
        if task["kind"] != "follow":
            self.prev_task = None
        elif self.task.get("kind") == "patrol":
            self.prev_task = self.task
        self.task = task
        self.event("cmd", self._task_text())
        if self.vtol and self.state == "hover" and not (task["kind"] == "follow" and task.get("hover")):
            self._start_transition()
        if self.vtol and task["kind"] == "follow" and task.get("hover"):
            if self.state == "airborne":
                self._start_back_transition(task=True)
            elif self.state == "transition":                      # still on the rotors: just stay there
                self.state = "hover"
                self.event("state", "hovering")
        if self.state in ("parked", "landed"):
            self._takeoff()

    def _task_text(self):
        t = self.task
        if t["kind"] == "patrol":
            return f"patrol ({len(t['wps'])} legs pts, auto-follow {t['auto_follow']})"
        if t["kind"] == "orbit":
            return f"orbit ({t['n']:.0f}, {t['e']:.0f}) r {t['radius']:.0f} m"
        if t["kind"] == "follow":
            tr = self.tracker.get(t["track"])
            return f"follow track {t['track']} ({tr.cls if tr else '?'}){' in hover' if t.get('hover') else ''}"
        return t["kind"]

    def _nearest_track(self, cls=None):
        p = self._state()["position"]
        best, bd = None, None
        for tr in self.tracker.confirmed():
            if cls and tr.cls != cls:
                continue
            d = math.hypot(tr.x[0] - p[0], tr.x[1] - p[1])
            if bd is None or d < bd:
                best, bd = tr.id, d
        return best

    # ------------------------------------------------------------------ state machine
    def _state(self):
        if self.sim is None:
            return self._parked
        if self._st is None:
            self._st = self.sim.state(0)
        return self._st

    def _takeoff(self):
        if self.vtol:
            self.sim = _scenario("vehicles/stork_vtol_hover.json", self.weather, self.seed, PAD, 0.0, "velocity")
            self.state = "vtol_climb"
            self._seg_t0 = self.t
        else:
            mission = Mission(runway_start=FW_LAUNCH, runway_heading_deg=0.0, waypoints=[], land_heading_deg=180.0,
                              touchdown=FW_TOUCHDOWN, ground_alt=RUNWAY_ALT, cruise=self.cruise, launch="hand",
                              approach_speed=max(11.5, round(1.3 * self.v["design"]["stall_speed"], 1)))
            self.sim = _scenario("vehicles/stork.json", self.weather, self.seed, FW_LAUNCH, 0.0, "manual",
                                 {"agl": 1.9, "vel": [12.0, 0.0, 0.0]})
            self.pilot = FixedWingPilot(self.v, mission)
            self.state = "launch"
        self._st = None
        self.event("state", self.state)

    def _end_segment(self, st):
        self.used_batt += 1.0 - st["battery_soc"]

    def _start_transition(self):
        st = self._state()
        p = np.asarray(st["position"])
        self._tr_hdg = st["euler"][2]
        if self.task["kind"] == "patrol":
            w = self.task["wps"][self.task["i"]]
            self._tr_hdg = math.atan2(w[1] - p[1], w[0] - p[0])
        elif self.task["kind"] == "orbit":
            self._tr_hdg = math.atan2(self.task["e"] - p[1], self.task["n"] - p[0]) + 0.6
        self._tr_u = float(np.hypot(*st["velocity"][:2]))
        self._tr_h = -p[2]
        self.state = "transition"
        self.event("state", "transition (rotors -> wing)")

    def _to_wing(self, st):
        self._end_segment(st)
        hand = {"agl": st["agl"], "vel": st["velocity"]}
        self.sim = _scenario("vehicles/stork_vtol.json", self.weather, self.seed + 1, st["position"],
                             math.degrees(st["euler"][2]), "manual", hand)
        mission = Mission(runway_start=PAD, runway_heading_deg=0.0, waypoints=[], land_heading_deg=180.0,
                          touchdown=PAD, ground_alt=self.home_ground + 40.0, cruise=self.cruise, launch="air",
                          approach_speed=HANDOVER + 0.5, glide_deg=0.0, final_length=400.0)
        self.pilot = FixedWingPilot(self.v, mission)
        self.state = "airborne"
        self._st = None
        self.event("state", "wing-borne")

    def _start_back_transition(self, task=False):
        st = self._state()
        self._bt_target = None if task else PAD
        self._end_segment(st)
        self.sim = _scenario("vehicles/stork_vtol_hover.json", self.weather, self.seed + 2, st["position"],
                             math.degrees(st["euler"][2]), "velocity", {"agl": st["agl"], "vel": st["velocity"]})
        self._bt_u = float(np.hypot(*st["velocity"][:2]))
        self._bt_hdg = math.atan2(st["velocity"][1], st["velocity"][0])
        self._bt_h = -st["position"][2]
        self.pilot = None
        self.state = "back_transition"
        self._st = None
        self.event("state", "back-transition (wing -> rotors)")

    def _rtl(self):
        self.task = {"kind": "rtl"}
        self.prev_task = None
        if not self.vtol:
            if self.state in ("airborne", "launch"):
                self.pilot.guide = None
                self.pilot.return_home(self._state()["position"])
                self.state = "landing"
                self.event("state", "returning to land on the runway")
        else:
            if self.state == "hover":
                p = self._state()["position"]
                if math.hypot(p[0] - PAD[0], p[1] - PAD[1]) < 60.0:
                    self.state = "landing"
                    self.event("state", "vertical landing")
                else:
                    self._start_transition()                  # fly home on the wing

    # ------------------------------------------------------------------ step
    def step(self):
        while self._pending:
            self._apply(self._pending.pop(0))
        if self.sim is None:
            self._camera_and_world()
            self.t += self.dt
            return
        st = self._state()
        if st["crashed"]:
            if self.state != "crashed":
                self.state = "crashed"
                self.event("crash", "vehicle crashed")
            self.done = True
            return
        if self.state in ("launch", "airborne") or (self.state == "landing" and not self.vtol):
            self._wing_step(st)
        else:
            self._hover_step(st)
        if self.sim is not None:                                  # None once landed this step
            self.sim.step(5)
        self._st = None
        self.t += self.dt
        self._camera_and_world()
        if int(round(self.t / self.dt)) % 10 == 0:
            self._log()

    # wing-borne
    def _wing_step(self, st):
        pos = np.asarray(st["position"])
        chi = math.atan2(st["velocity"][1], st["velocity"][0]) if np.hypot(*st["velocity"][:2]) > 3 else st["euler"][2]
        if self.state == "launch" and self.pilot.phase == "mission":
            self.state = "airborne"
            self.event("state", "airborne")
        if self.state == "airborne":
            self.pilot.guide = self._wing_guide(st, pos, chi)
            if self.vtol and self.task["kind"] == "rtl":
                d = math.hypot(PAD[0] + 80.0 - pos[0], PAD[1] - pos[1])
                if d < 25.0 and abs(wrap(chi - math.pi)) < 0.4:
                    self._start_back_transition()
                    return
        u = self.pilot.update(st, self.sim)
        self.sim.set_actuators(0, u)
        self._act = u
        if self.state == "landing" and self.pilot.phase == "stopped":
            self._end_segment(st)
            self.state = "landed"
            self.event("state", f"landed on the runway (sink {self.pilot.touchdown_vz:.2f} m/s)")
            self.sim = None
            self._parked = dict(st)
            self.done = True

    def _wing_guide(self, st, pos, chi):
        t = self.task
        Va = st["airspeed"]
        if t["kind"] == "rtl":                                    # VTOL: line up southbound over the pad
            P = np.array([PAD[0] + 80.0, PAD[1]])
            entry = np.array([PAD[0] + 330.0, PAD[1]])
            if np.linalg.norm(pos[:2] - entry) < 40:
                self._rtl_final = True
            if getattr(self, "_rtl_final", False):
                e_c = pos[1] - P[1]
                chi_c = math.pi - (-math.radians(40) * (2 / math.pi) * math.atan(0.05 * e_c))
                return {"chi_c": chi + wrap(chi_c - chi), "h_c": self.home_ground + 40.0, "Va_c": HANDOVER + 0.5}
            d = entry - pos[:2]
            return {"chi_c": chi + wrap(math.atan2(d[1], d[0]) - chi), "h_c": self.home_ground + 60.0, "Va_c": self.cruise}
        if t["kind"] == "follow":
            tr = self.tracker.get(t["track"])
            if tr is None:
                self.event("lost", f"track {t['track']} lost")
                self._resume()
                return self._wing_guide(st, pos, chi)
            g = self.wing.command(pos, chi, Va, tr.x[:2], tr.x[2:], tr.ground)
            g["h_c"] = max(g["h_c"], self.home_ground + 55.0)
            return g
        if t["kind"] == "orbit":
            g = self.wing.command(pos, chi, Va, (t["n"], t["e"]), (0.0, 0.0), self.world.ground(t["n"], t["e"]))
            far = math.hypot(t["n"] - pos[0], t["e"] - pos[1]) > 2.5 * t["radius"]
            if far:
                g["chi_c"] = chi + wrap(math.atan2(t["e"] - pos[1], t["n"] - pos[0]) - chi)
                g["phi_ff"] = 0.0
                g["Va_c"] = self.cruise
            g["h_c"] = t["alt"]
            return g
        if t["kind"] == "patrol":
            wps = t["wps"]
            i = t["i"] % len(wps)
            a = np.array(wps[i - 1][:2]) if i > 0 else pos[:2]
            b = np.array(wps[i][:2])
            q = b - a
            if np.linalg.norm(q) < 1:
                q = b - pos[:2]
            chi_q = math.atan2(q[1], q[0])
            e_py = -math.sin(chi_q) * (pos[0] - a[0]) + math.cos(chi_q) * (pos[1] - a[1])
            chi_c = chi_q - math.radians(60) * (2 / math.pi) * math.atan(0.025 * e_py)
            if np.dot(pos[:2] - b, q) >= -25.0:
                t["i"] = (i + 1) % len(wps)
            return {"chi_c": chi + wrap(chi_c - chi), "h_c": wps[i][2], "Va_c": self.cruise, "max_bank_deg": 32.0}
        return {"chi_c": chi, "h_c": self.alt, "Va_c": self.cruise}

    def _resume(self):
        self._af_cooldown = self.t + 45.0                         # patrol a while before locking on again
        if self.prev_task is not None:
            self.task = self.prev_task
            self.prev_task = None
            self.event("cmd", "resume " + self._task_text())
        else:
            p = self._state()["position"]
            self.task = {"kind": "orbit", "n": float(p[0]), "e": float(p[1]), "radius": 90.0, "alt": float(-p[2])}

    # rotor-borne (VTOL)
    def _hover_step(self, st):
        pos, vel = np.asarray(st["position"]), np.asarray(st["velocity"])
        h = -pos[2]
        dt = self.dt
        self._act = [0.0, 0.0, 0.0, 0.0]
        if self.state == "vtol_climb":
            vz = -float(np.clip(0.9 * (self.home_ground + 30.0 - h), -1.0, 3.0))
            vh = np.clip(0.6 * (np.array(PAD) - pos[:2]), -2, 2)
            self.sim.set_setpoint(0, velocity=[float(vh[0]), float(vh[1]), vz], yaw=float(st["euler"][2]))
            if abs(self.home_ground + 30.0 - h) < 0.8 and abs(vel[2]) < 0.5:
                if self.task["kind"] == "follow" and self.task.get("hover"):
                    self.state = "hover"
                else:
                    self._start_transition()
        elif self.state == "transition":
            self._tr_u = min(HANDOVER + 1.0, self._tr_u + 1.6 * dt)
            d = np.array([math.cos(self._tr_hdg), math.sin(self._tr_hdg)])
            vz = -float(np.clip(0.9 * (self._tr_h - h), -1.0, 2.0))
            self.sim.set_setpoint(0, velocity=[float(self._tr_u * d[0]), float(self._tr_u * d[1]), vz], yaw=float(self._tr_hdg))
            if st["airspeed"] >= HANDOVER:
                self._to_wing(st)
        elif self.state == "back_transition":
            self._bt_u = max(0.0, self._bt_u - 2.2 * dt)
            d = np.array([math.cos(self._bt_hdg), math.sin(self._bt_hdg)])
            if self._bt_target is not None:                    # braking onto the pad
                rel = pos[:2] - np.array(self._bt_target)
                togo = max(0.0, -float(rel @ d))
                u = min(self._bt_u + 2.2 * dt, max(min(1.5, 0.6 * togo), math.sqrt(4.0 * togo)))
                self._bt_u = u
                n = np.array([-d[1], d[0]])
                vh = u * d - 0.5 * float(rel @ n) * n
            else:
                vh = self._bt_u * d
            vz = -float(np.clip(0.8 * (self._bt_h - h), -1.5, 1.5))
            self.sim.set_setpoint(0, velocity=[float(vh[0]), float(vh[1]), vz], yaw=float(self._bt_hdg))
            if np.hypot(*vel[:2]) < 1.0:
                if self._bt_target is not None:
                    self.state = "landing"
                    self.event("state", "vertical landing")
                else:
                    self.state = "hover"
                    self.event("state", "hovering")
        elif self.state == "hover":
            t = self.task
            tr = self.tracker.get(t["track"]) if t["kind"] == "follow" else None
            if t["kind"] == "follow" and tr is None:
                self.event("lost", f"track {t['track']} lost")
                self._resume()
                self._start_transition()
                return
            if tr is not None:
                c = self.hover.command(pos, st["euler"][2], tr.x[:2], tr.x[2:], tr.ground)
            else:
                c = {"vel_ne": np.zeros(2), "h_c": h, "yaw": st["euler"][2]}
            vz = -float(np.clip(0.8 * (c["h_c"] - h), -2.0, 2.0))
            self.sim.set_setpoint(0, velocity=[float(c["vel_ne"][0]), float(c["vel_ne"][1]), vz], yaw=float(c["yaw"]))
        elif self.state == "landing":
            rel = pos[:2] - np.array(PAD)
            vh = np.clip(-0.7 * rel, -2.0, 2.0)
            near = np.linalg.norm(rel) < 1.5
            vz = float(np.clip(0.25 + 0.2 * st["agl"], 0.4, 1.6)) if near else 0.0
            self.sim.set_setpoint(0, velocity=[float(vh[0]), float(vh[1]), vz], yaw=float(st["euler"][2]))
            if st["on_ground"] and near:
                self._end_segment(st)
                self.state = "landed"
                self.event("state", f"landed on the pad, {np.linalg.norm(rel):.2f} m from the centre")
                self._parked = dict(st)
                self.sim = None
                self.done = True

    # ------------------------------------------------------------------ camera, perception, gimbal
    def _camera_and_world(self):
        if int(round(self.t / self.dt)) % 10 == 0:
            self.world.update(0.1)
        st = self._state()
        pos, quat = np.asarray(st["position"]), np.asarray(st["quaternion"])
        self._point_gimbal(st, pos, quat)
        if self.render_inline and self.t - self.last_cam_t >= self.camera_dt - 1e-9:
            self.last_cam_t = self.t
            job = self.camera_job()
            r = self.cam.render(self.wsim, job["pos"], job["quat"])
            self.frame = r
            self.ingest(self.detector(r["rgb"], r["seg"]), job)

    def camera_job(self):
        st = self._state()
        return {"t": self.t, "pos": np.asarray(st["position"]).copy(), "quat": np.asarray(st["quaternion"]).copy(),
                "mount": self.cam.m.to_dict()}

    def ingest(self, dets, job):
        """Detections from a frame rendered at job's pose (possibly a little while ago)."""
        saved = self.cam.m.to_dict()
        for k, val in job["mount"].items():
            setattr(self.cam.m, k, val)
        pairs = self.tracker.update(self.wsim, dets, job["pos"], job["quat"], job["t"])
        for k, val in saved.items():
            setattr(self.cam.m, k, val)
        self.last_dets = dets
        for d, tr in pairs:
            if tr.confirmed and tr.id not in self.sightings:
                self.sightings[tr.id] = tr.summary(self.t)
                self.event("detect", f"{tr.cls} #{tr.id} at ({tr.x[0]:.0f}, {tr.x[1]:.0f})")
                self._auto_follow(tr)
            elif tr.id in self.sightings:
                if self.task.get("kind") == "patrol" and tr.confirmed:
                    self._auto_follow(tr)
                s = self.sightings[tr.id]
                s.update({k: v for k, v in tr.summary(self.t).items() if k not in ("first_seen_s",)})

    def _auto_follow(self, tr):
        t = self.task
        if t["kind"] != "patrol":
            return
        af = t.get("auto_follow", "none")
        if self.t < getattr(self, "_af_cooldown", -1.0):
            return
        if af == "any" or af == tr.cls:
            # commands are queued until the next step: block the other tracks in this frame from also firing
            self._af_cooldown = self.t + 2.0
            self.command({"cmd": "follow", "track": tr.id, "hover": self.vtol and tr.cls == "person"})

    def _point_gimbal(self, st, pos, quat):
        dt = self.dt
        t = self.task
        tr = self.tracker.get(t["track"]) if t.get("kind") == "follow" else None
        hf = 45.0
        if self.look_point is not None:
            g = self.world.ground(*self.look_point)
            self.gimbal.look_at([self.look_point[0], self.look_point[1], -g], pos, quat, dt)
            hf = 30.0
        elif tr is not None:
            lead = self.t - tr.t_last + 0.3
            p = np.array([tr.x[0] + tr.x[2] * lead, tr.x[1] + tr.x[3] * lead, -(tr.ground + 1.0)])
            self.gimbal.look_at(p, pos, quat, dt)
            hf = 20.0 if tr.cls == "person" else 28.0
        elif t.get("kind") == "orbit":
            g = self.world.ground(t["n"], t["e"])
            self.gimbal.look_at([t["n"], t["e"], -g], pos, quat, dt)
            hf = 40.0
        else:                                                    # search: sweep the left side, 40 deg down
            chi = math.atan2(st["velocity"][1], st["velocity"][0]) if np.hypot(*st["velocity"][:2]) > 3 else st["euler"][2]
            az = chi - math.radians(70) + math.radians(35) * math.sin(0.25 * self.t)
            dep = math.radians(40)
            d = np.array([math.cos(dep) * math.cos(az), math.cos(dep) * math.sin(az), math.sin(dep)])
            self.gimbal.point(*Gimbal.angles_for(d, quat), dt)
        self.gimbal.set_zoom(hf if self.zoom == "auto" else float(self.zoom), dt)

    # ------------------------------------------------------------------ telemetry
    def battery(self):
        st = self._state()
        return 1.0 - self.used_batt - (1.0 - st["battery_soc"]) if self.sim is not None else 1.0 - self.used_batt

    def telemetry(self, truth=False):
        st = self._state()
        p, v = np.asarray(st["position"]), np.asarray(st["velocity"])
        e = np.degrees(np.asarray(st["euler"]))
        out = {"t": round(self.t, 2), "airframe": self.airframe, "state": self.state, "task": self._task_text(),
               "task_kind": self.task.get("kind"), "following": self.task.get("track") if self.task.get("kind") == "follow" else None,
               "n": round(float(p[0]), 1), "e": round(float(p[1]), 1), "alt": round(float(-p[2]), 1),
               "agl": round(float(st["agl"]), 1), "airspeed": round(float(st["airspeed"]), 1),
               "groundspeed": round(float(np.hypot(v[0], v[1])), 1), "climb": round(float(-v[2]), 1),
               "vn": round(float(v[0]), 2), "ve": round(float(v[1]), 2), "home": list(PAD if self.vtol else FW_LAUNCH),
               "home_alt": round(float(self.home_ground), 2), "on_ground": bool(st.get("on_ground", False)),
               "roll": round(float(e[0]), 1), "pitch": round(float(e[1]), 1), "yaw": round(float(e[2]), 1),
               "quat": [round(float(x), 5) for x in st["quaternion"]],
               "battery": round(100 * self.battery(), 1),
               "gimbal": {"pan": round(self.cam.m.azimuth_deg, 1), "tilt": round(self.cam.m.depression_deg, 1),
                          "hfov": round(self.cam.m.hfov_deg, 1)},
               "look_point": self.look_point, "rotors": self.state in ("vtol_climb", "transition", "back_transition", "hover", "landing") and self.vtol,
               "act": [round(float(x), 3) for x in getattr(self, "_act", [0, 0, 0, 0])],
               "tracks": [tr.summary(self.t) for tr in self.tracker.confirmed()],
               "sightings": len(self.sightings),
               "events": self.events[-12:]}
        if self.task.get("kind") == "patrol":
            out["route"] = [list(w[:2]) for w in self.task["wps"]]
            out["wp"] = self.task["i"]
        if truth:
            out["truth"] = [{"n": round(t.n, 1), "e": round(t.e, 1), "kind": t.kind} for t in self.world.targets]
        return out

    def _log(self):
        st = self._state()
        self.log.append({"t": self.t, "pos": list(map(float, st["position"])), "state": self.state,
                         "task": self.task.get("kind"), "batt": self.battery(),
                         "follow": self.task.get("track") if self.task.get("kind") == "follow" else None})
