"""The Matrix fleet: simulated drones flying anywhere on the globe, taking commands in real time.

Every drone is a full aerosim `QuadplaneFDM("stork")`: CAD aero tables, measured prop and motor,
battery that drains, servo lag, wind and turbulence. It flies in a local north-east-down frame
anchored on the WGS84 globe (re-anchored every 20 km), over terrain from the global elevation model.

On top sits a small autopilot:
  navigation   great-circle course to the target, orbit (loiter) guidance, waypoint missions,
               formation following, terrain-aware altitude (target height above the highest ground ahead)
  inner loop   bank / g / airspeed -> surfaces and throttle (aerosim.combat.flight.InnerLoop)

Commands (Fleet.command): goto, orbit, hold, rtl, mission, follow, altitude, speed, recharge.
Low battery (< 20 %) triggers return-to-home by itself.

Simulation only: nothing here talks to a real aircraft.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "aerosim-lab", "python"))

from aerosim.combat.flight import G, InnerLoop, _euler  # noqa: E402
from aerosim.fdm.components import Wind  # noqa: E402
from aerosim.fdm.quadplane import QuadplaneFDM, _euler_q, _q_to_R  # noqa: E402

from . import globe  # noqa: E402

DT = 1.0 / 200
CTRL_EVERY = 4                 # autopilot at 50 Hz
REANCHOR_M = 20000.0
CRUISE = 16.0                  # m/s Stork cruise
ORBIT_R = 90.0
MAX_BANK = math.radians(35)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Drone:
    def __init__(self, name, lat, lon, alt_agl, heading_deg, elev, wind, seed=0):
        self.name = name
        self.elev = elev
        self.anchor = (lat, lon)
        self.fdm = QuadplaneFDM("stork", ground=self._ground, pos=(0.0, 0.0), yaw_deg=heading_deg, wind=wind, seed=seed)
        h = elev.ground(lat, lon) + alt_agl
        self.fdm.p = np.array([0.0, 0.0, -h])
        self.fdm.q = _euler_q(0.0, math.radians(2.0), math.radians(heading_deg))
        self.fdm.vel = _q_to_R(self.fdm.q) @ np.array([CRUISE, 0.0, 0.5])
        self.fdm.on_ground = False
        self.fdm.airspeed = CRUISE
        self.fdm.pusher.omega = 900.0
        self.il = InnerLoop(g_max=2.5)
        self.pwm = self.il.pwm(0, 0, 0, 0.5)
        self.home = (lat, lon)
        self.alt_agl = float(alt_agl)
        self.speed = CRUISE
        self.mode = "HOLD"
        self.target = (lat, lon)
        self.orbit_r = ORBIT_R
        self.orbit_dir = 1
        self.mission = []
        self.mission_i = 0
        self.mission_loop = False
        self.follow = None
        self.status = "flying"
        self.low_batt_warned = False
        self.trail = deque(maxlen=600)
        self._trail_t = -1e9
        self.events = []

    # ------------------------------------------------------------------ globe <-> local
    def _ground(self, n, e):
        lat, lon = globe.offset(self.anchor[0], self.anchor[1], float(n), float(e))
        return self.elev.ground(lat, lon)

    def latlon(self):
        return globe.offset(self.anchor[0], self.anchor[1], float(self.fdm.p[0]), float(self.fdm.p[1]))

    def _reanchor(self):
        if abs(self.fdm.p[0]) > REANCHOR_M or abs(self.fdm.p[1]) > REANCHOR_M:
            lat, lon = self.latlon()
            # the local frame's north rotates slightly across longitude (meridian convergence)
            dgam = math.radians((lon - self.anchor[1] + 180) % 360 - 180) * math.sin(math.radians(lat))
            c, s = math.cos(dgam), math.sin(dgam)
            Rz = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
            self.fdm.vel = Rz @ self.fdm.vel
            qz = np.array([math.cos(-dgam / 2), 0, 0, math.sin(-dgam / 2)])
            w, x, y, z = qz
            a0, a1, a2, a3 = self.fdm.q
            self.fdm.q = np.array([w * a0 - x * a1 - y * a2 - z * a3, w * a1 + x * a0 + y * a3 - z * a2,
                                   w * a2 - x * a3 + y * a0 + z * a1, w * a3 + x * a2 - y * a1 + z * a0])
            self.anchor = (lat, lon)
            self.fdm.p[0] = 0.0
            self.fdm.p[1] = 0.0

    # ------------------------------------------------------------------ autopilot
    def _course_to(self, lat, lon):
        la, lo = self.latlon()
        return globe.bearing(la, lo, lat, lon), globe.distance(la, lo, lat, lon)

    def _orbit_course(self, clat, clon, r, direction):
        la, lo = self.latlon()
        d = globe.distance(clat, clon, la, lo)
        brg_out = globe.bearing(clat, clon, la, lo)                     # centre -> aircraft
        tangent = brg_out + direction * math.pi / 2
        # radial correction: inside -> turn out, outside -> turn in (up to 60 deg)
        corr = float(np.clip((d - r) / r * 1.2, -1.0, 1.0)) * math.radians(60)
        return tangent + direction * corr, d

    def _guidance(self):
        """Course (rad), commanded speed and the height above ground for the current mode."""
        mode = self.mode
        if mode in ("GOTO", "RTL"):
            tgt = self.target if mode == "GOTO" else self.home
            brg, d = self._course_to(*tgt)
            if d < self.orbit_r * 1.2:
                self._event(f"arrived {'home' if mode == 'RTL' else 'at target'}, orbiting")
                self.mode = "ORBIT"
                self.target = tgt
                return self._guidance()
            return brg, self.speed
        if mode == "MISSION":
            if self.mission_i >= len(self.mission):
                if self.mission_loop and self.mission:
                    self.mission_i = 0
                else:
                    self._event("mission complete, orbiting last waypoint")
                    self.mode, self.target = "ORBIT", tuple(self.mission[-1][:2])
                    return self._guidance()
            wp = self.mission[self.mission_i]
            brg, d = self._course_to(wp[0], wp[1])
            if len(wp) > 2 and wp[2] is not None:
                self.alt_agl = float(wp[2])
            if d < 60.0:
                self._event(f"waypoint {self.mission_i + 1}/{len(self.mission)} reached")
                self.mission_i += 1
            return brg, self.speed
        if mode == "FOLLOW" and self.follow is not None and self.follow.status == "flying":
            lead = self.follow
            llat, llon = lead.latlon()
            lhdg = _euler(lead.fdm.q)[2]
            # station 40 m behind and 25 m to the right of the leader
            slat, slon = globe.offset(llat, llon, -40 * math.cos(lhdg) - 25 * math.sin(lhdg),
                                      -40 * math.sin(lhdg) + 25 * math.cos(lhdg))
            brg, d = self._course_to(slat, slon)
            ahead = math.cos(brg - _euler(self.fdm.q)[2]) > 0
            v = float(np.clip(lead.fdm.airspeed + (0.08 * d if ahead else -0.05 * d), 12.0, 22.0))
            self.alt_agl = lead.alt_agl
            return brg, v
        if mode == "FOLLOW":
            self._event("leader lost, holding")
            self.mode = "HOLD"
        if mode == "HOLD":
            self.target = self.latlon()
            self.mode = "ORBIT"
        crs, _ = self._orbit_course(self.target[0], self.target[1], self.orbit_r, self.orbit_dir)
        return crs, self.speed

    def _terrain_floor(self, course):
        """Highest ground under and ahead of the aircraft (0, 250, 500, 900 m along the course)."""
        la, lo = self.latlon()
        h = 0.0
        for s in (0.0, 250.0, 500.0, 900.0):
            a, b = globe.offset(la, lo, s * math.cos(course), s * math.sin(course))
            h = max(h, self.elev.ground(a, b))
        return h

    def control(self):
        f = self.fdm
        if self.status != "flying":
            return
        soc = f.battery.soc
        if soc < 0.20 and not self.low_batt_warned and self.mode != "RTL":
            self.low_batt_warned = True
            self._event(f"battery {100 * soc:.0f} %: returning home")
            self.mode = "RTL"
        course, v_cmd = self._guidance()
        V = max(f.airspeed, 6.0)
        vel = f.vel
        gs = math.hypot(vel[0], vel[1])
        trk = math.atan2(vel[1], vel[0]) if gs > 2 else _euler(f.q)[2]
        err = _wrap(course - trk)
        bank = float(np.clip(math.atan(V * 0.45 * err / G * 2.0), -MAX_BANK, MAX_BANK))
        # altitude: height above the highest ground ahead
        target_h = self._terrain_floor(course) + self.alt_agl
        h = -f.p[2]
        climb = float(np.clip(0.25 * (target_h - h), -4.5, 3.5))
        gamma_cmd = math.asin(climb / V)
        gamma = math.asin(float(np.clip(-vel[2] / max(np.linalg.norm(vel), 1.0), -1, 1)))
        roll = _euler(f.q)[0]
        g = math.cos(gamma) / max(math.cos(roll), 0.3) + V / G * 1.5 * (gamma_cmd - gamma)
        self.pwm = self.il.step(f, bank, g, v_cmd + 0.6 * max(climb, 0.0), DT * CTRL_EVERY)

    def step(self, k):
        if self.status != "flying":
            return
        if k % CTRL_EVERY == 0:
            self.control()
        self.fdm.step(self.pwm, DT)
        if self.fdm.crashed or (self.fdm.on_ground and self.fdm.t > 2.0):
            self.status = "crashed"
            self._event("crashed: " + (self.fdm.crash_reason or "hit the ground"))
        if self.fdm.battery.soc <= 0.0 and self.status == "flying" and not getattr(self, "_flat", False):
            self._flat = True
            self._event("battery empty: gliding")
        self._reanchor()

    def _event(self, text):
        self.events.append(text)

    # ------------------------------------------------------------------ output
    def state(self, t):
        f = self.fdm
        lat, lon = self.latlon()
        roll, pitch, yaw = _euler(f.q)
        gnd = self.elev.ground(lat, lon)
        if t - self._trail_t > 2.0:
            self.trail.append((round(lat, 6), round(lon, 6), round(-f.p[2], 1)))
            self._trail_t = t
        return {
            "name": self.name, "status": self.status, "mode": self.mode,
            "lat": round(lat, 7), "lon": round(lon, 7), "alt": round(-f.p[2], 1), "agl": round(-f.p[2] - gnd, 1),
            "heading": round(math.degrees(yaw) % 360, 1), "roll": round(math.degrees(roll), 1),
            "pitch": round(math.degrees(pitch), 1), "airspeed": round(f.airspeed, 1),
            "groundspeed": round(math.hypot(f.vel[0], f.vel[1]), 1), "vs": round(-f.vel[2], 2),
            "battery": round(100 * f.battery.soc, 1), "volts": round(f.battery.voltage, 2),
            "throttle": round((self.pwm[5] - 1000) / 1000, 2),
            "home": self.home, "target": self.target, "alt_cmd": self.alt_agl, "speed_cmd": self.speed,
            "orbit_r": self.orbit_r, "mission": self.mission, "mission_i": self.mission_i,
            "follow": self.follow.name if self.follow else None,
        }


class FleetError(Exception):
    pass


class Fleet:
    """All drones plus the clock. Thread-safe: the sim runs in its own thread, commands come from the server."""

    def __init__(self, elev=None, wind_ms=3.0, wind_from=270.0, turbulence=0.4):
        self.elev = elev or globe.Elevation()
        self.drones: dict[str, Drone] = {}
        self.lock = threading.RLock()
        self.t = 0.0
        self.k = 0
        self.warp = 1.0
        self.paused = False
        self.wind = (wind_ms, wind_from, turbulence)
        self.listeners = []
        self.log = deque(maxlen=200)
        self.real_rate = 0.0
        self._thread = None
        self._running = False
        self._seed = 0

    # ------------------------------------------------------------------ events
    def emit(self, kind, **kw):
        ev = {"type": "event", "t": round(self.t, 2), "kind": kind, **kw}
        self.log.append(ev)
        for fn in list(self.listeners):
            fn(ev)

    # ------------------------------------------------------------------ commands
    def spawn(self, name=None, lat=39.74, lon=-104.99, alt=120.0, heading=0.0):
        with self.lock:
            name = (name or f"drone{len(self.drones) + 1}").strip()
            if not name or len(name) > 24:
                raise FleetError("name must be 1-24 characters")
            if name in self.drones:
                raise FleetError(f"{name} already exists")
            if not (-85 <= lat <= 85 and -180 <= lon <= 180):
                raise FleetError("lat must be within +-85, lon within +-180")
            alt = float(np.clip(alt, 30.0, 3000.0))
            self._seed += 1
            w = Wind(self.wind[0], self.wind[1], self.wind[2], seed=self._seed)
            d = Drone(name, float(lat), float(lon), alt, float(heading), self.elev, w, seed=self._seed)
            self.drones[name] = d
            self.emit("spawn", drone=name, lat=lat, lon=lon, alt=alt)
            return d.state(self.t)

    def remove(self, name):
        with self.lock:
            self._get(name)
            del self.drones[name]
            for d in self.drones.values():
                if d.follow is not None and d.follow.name == name:
                    d.follow = None
            self.emit("remove", drone=name)
            return {"removed": name}

    def _get(self, name):
        d = self.drones.get(name)
        if d is None:
            raise FleetError(f"no drone called {name!r}")
        return d

    def command(self, name, cmd, **p):
        with self.lock:
            d = self._get(name)
            if d.status != "flying" and cmd not in ("recharge",):
                raise FleetError(f"{name} is {d.status}")
            cmd = cmd.lower()
            if cmd == "goto":
                d.target = (float(p["lat"]), float(p["lon"]))
                d.mode = "GOTO"
                if p.get("alt") is not None:
                    d.alt_agl = float(np.clip(float(p["alt"]), 30, 3000))
            elif cmd == "orbit":
                d.target = (float(p.get("lat", d.latlon()[0])), float(p.get("lon", d.latlon()[1])))
                d.orbit_r = float(np.clip(float(p.get("radius", ORBIT_R)), 50, 5000))
                d.orbit_dir = -1 if str(p.get("direction", "cw")).lower() in ("ccw", "-1", "left") else 1
                d.mode = "GOTO" if globe.distance(*d.latlon(), *d.target) > d.orbit_r * 1.5 else "ORBIT"
            elif cmd == "hold":
                d.mode = "HOLD"
            elif cmd == "rtl":
                d.mode = "RTL"
            elif cmd == "sethome":
                d.home = (float(p.get("lat", d.latlon()[0])), float(p.get("lon", d.latlon()[1])))
            elif cmd == "mission":
                wps = p.get("waypoints") or []
                if not wps:
                    raise FleetError("mission needs waypoints: [[lat, lon, alt?], ...]")
                d.mission = [[float(w[0]), float(w[1]), (float(w[2]) if len(w) > 2 and w[2] is not None else None)]
                             for w in wps][:200]
                d.mission_i = 0
                d.mission_loop = bool(p.get("loop", False))
                d.mode = "MISSION"
            elif cmd == "follow":
                lead = self._get(str(p["leader"]))
                if lead is d:
                    raise FleetError("a drone cannot follow itself")
                d.follow = lead
                d.mode = "FOLLOW"
            elif cmd in ("altitude", "alt"):
                d.alt_agl = float(np.clip(float(p["alt"]), 30, 3000))
            elif cmd == "speed":
                d.speed = float(np.clip(float(p["speed"]), 12.0, 24.0))
            elif cmd == "recharge":                   # sim convenience: a fresh battery
                d.fdm.battery.soc = 1.0
                d.fdm.battery.used_ah = 0.0
                d.low_batt_warned = False
            else:
                raise FleetError(f"unknown command {cmd!r}")
            if d.mode != "FOLLOW":
                d.follow = None
            self.emit("command", drone=name, cmd=cmd, params=p)
            return d.state(self.t)

    def set_warp(self, warp):
        self.warp = float(np.clip(float(warp), 0.0, 64.0))
        self.paused = self.warp == 0
        return {"warp": self.warp}

    # ------------------------------------------------------------------ clock
    def step(self):
        with self.lock:
            for d in self.drones.values():
                d.step(self.k)
                if d.events:
                    for text in d.events:
                        self.emit("drone", drone=d.name, text=text)
                    d.events.clear()
            self.k += 1
            self.t += DT

    def run(self):
        self._running = True
        wall0, sim0 = time.monotonic(), self.t
        rate_t, rate_sim = wall0, self.t
        while self._running:
            now = time.monotonic()
            if self.paused or self.warp <= 0:
                wall0, sim0 = now, self.t
                time.sleep(0.02)
                continue
            target = sim0 + (now - wall0) * self.warp
            n = 0
            while self.t < target and n < 4000:
                self.step()
                n += 1
            if self.t < target - 1.0:                    # can't keep up: drop the backlog, run as fast as we can
                wall0, sim0 = now, self.t
            if now - rate_t > 1.0:
                self.real_rate = (self.t - rate_sim) / (now - rate_t)
                rate_t, rate_sim = now, self.t
            time.sleep(0.002)

    def start(self):
        self._thread = threading.Thread(target=self.run, name="matrix-fleet", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def state(self):
        with self.lock:
            return {"type": "state", "t": round(self.t, 2), "warp": self.warp, "rate": round(self.real_rate, 2),
                    "drones": [d.state(self.t) for d in self.drones.values()]}

    def trails(self):
        with self.lock:
            return {n: list(d.trail) for n, d in self.drones.items()}
