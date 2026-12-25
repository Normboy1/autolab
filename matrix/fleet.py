"""The Matrix fleet: simulated drones in the aerosim open world, taking commands in real time.

Every drone is a full aerosim `QuadplaneFDM("stork")`: CAD aero tables, measured prop and motor, a
battery that drains, servo lag, ISA air, wind and Dryden turbulence. It flies over the valley's terrain
and can crash into the ground, the trees, the lakes, buildings, masts and turbines.

Autopilot:
  navigation   course to the target, orbit (loiter) guidance, waypoint missions, formation station-keeping,
               terrain-aware altitude (height above the highest surface ahead, treetops included),
               a geofence 200 m inside the edge of the world
  inner loop   bank / g / airspeed -> surfaces and throttle (aerosim.combat.flight.InnerLoop)

Drones can start airborne or be hand-launched from the ground (the Stork's real launch: thrown at
12 m/s, then a full-power climb-out).

Squads: Blue and Red fly in formation (Fleet.formation) and dogfight when combat is switched on
(Fleet.set_combat, matrix/combat.py). Every other drone is a bystander: it cannot shoot or be hit.

Commands (Fleet.command): goto, orbit, hold, rtl, mission, follow, altitude, speed, sethome, recharge.
Low battery (< 20 %) returns home by itself. Simulation only: nothing here talks to a real aircraft.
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

from .combat import CALLSIGNS, RALLY, TEAMS, Combat  # noqa: E402
from .formation import SHAPES, slots  # noqa: E402

DT = 1.0 / 200
CTRL_EVERY = 4                 # autopilot at 50 Hz
CRUISE = 16.0                  # m/s Stork cruise
ORBIT_R = 120.0
MAX_BANK = math.radians(35)
LEAD_BANK = math.radians(15)   # a formation leader turns gently so the wingmen can hold station
FENCE = 200.0                  # m inside the world edge
JOIN_DIST = 120.0              # m from the slot: beyond this a wingman flies an intercept
FOLLOW_SLOT = (40.0, 25.0)     # plain `follow`: 40 m behind, 25 m right
PILOT_MODE = {"lead": "attack", "lag": "attack", "pursuit": "chase", "unload": "regain speed"}    # plain words for the UI
SQUAD_SHAPE = {"blue": "v", "red": "diamond"}


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Drone:
    def __init__(self, name, world, n, e, alt_agl, heading_deg, wind, seed=0, launch=False):
        self.name = name
        self.world = world
        self.fdm = QuadplaneFDM("stork", ground=world.ground, pos=(n, e), yaw_deg=heading_deg, wind=wind, seed=seed)
        self.home = (float(n), float(e))
        self.alt_agl = float(alt_agl)
        self.speed = CRUISE
        self.mode = "HOLD"
        self.target = (float(n), float(e))
        self.orbit_r = ORBIT_R
        self.orbit_dir = 1
        self.mission, self.mission_i, self.mission_loop = [], 0, False
        self.follow = None
        self.slot = FOLLOW_SLOT
        self.slot_i = 1
        self.shape = None                  # formation this drone flies in (leader and wingmen)
        self.leading = False
        self.team = None                   # "blue" / "red" for squad drones
        self.fighter = None                # its aerosim.combat Craft while a round is on, or once shot down
        self.dmg = None                    # its battle damage, kept after the round
        self.uid = seed
        self.crash_why = ""
        self._trk, self.turn_rate = None, 0.0
        self.status = "flying"             # flying -> (down: shot, falling ->) crashed
        self.low_batt_warned = False
        self.fenced = False
        self.climb_turn = False
        self.trail = deque(maxlen=900)
        self._trail_t = -1e9
        self.events = []
        self.il = InnerLoop(g_max=2.5)
        if launch:
            self.fdm.hand_launch(speed=12.0, pitch_deg=8.0)
            self.mode = "LAUNCH"
            self.pwm = self.il.pwm(0, 0, 0, 1.0)
            self.target = (n + 400 * math.cos(math.radians(heading_deg)), e + 400 * math.sin(math.radians(heading_deg)))
        else:
            h = world.top(n, e) + alt_agl
            self.fdm.p = np.array([float(n), float(e), -h])
            self.fdm.q = _euler_q(0.0, math.radians(2.0), math.radians(heading_deg))
            self.fdm.vel = _q_to_R(self.fdm.q) @ np.array([CRUISE, 0.0, 0.5])
            self.fdm.on_ground = False
            self.fdm.airspeed = CRUISE
            self.fdm.pusher.omega = 900.0
            self.pwm = self.il.pwm(0, 0, 0, 0.5)

    @property
    def ne(self):
        return float(self.fdm.p[0]), float(self.fdm.p[1])

    # ------------------------------------------------------------------ guidance
    def _course_to(self, n, e):
        pn, pe = self.ne
        return math.atan2(e - pe, n - pn), math.hypot(n - pn, e - pe)

    def _orbit_course(self, cn, ce, r, direction):
        pn, pe = self.ne
        d = math.hypot(pn - cn, pe - ce)
        out = math.atan2(pe - ce, pn - cn)
        corr = float(np.clip((d - r) / r * 1.2, -1.0, 1.0)) * math.radians(60)
        return out + direction * (math.pi / 2 + corr), d

    def _guidance(self):
        mode = self.mode
        if mode == "LAUNCH":
            # climb out straight ahead at full power until 40 m above the ground, then hold there
            if -self.fdm.p[2] - self.world.top(*self.ne) > 40.0:
                self._event("launched, climbing to altitude")
                self.mode = "HOLD"
                return self._guidance()
            return self._course_to(*self.target)[0], 14.0
        if mode in ("GOTO", "RTL"):
            tgt = self.target if mode == "GOTO" else self.home
            brg, d = self._course_to(*tgt)
            if d < self.orbit_r * 1.2:
                self._event(f"arrived {'home' if mode == 'RTL' else 'at target'}, orbiting")
                self.mode, self.target = "ORBIT", tgt
                return self._guidance()
            return brg, self.speed
        if mode == "MISSION":
            if self.mission_i >= len(self.mission):
                if self.mission_loop and self.mission:
                    self.mission_i = 0
                else:
                    self._event("mission complete, orbiting the last waypoint")
                    self.mode, self.target = "ORBIT", tuple(self.mission[-1][:2])
                    return self._guidance()
            wp = self.mission[self.mission_i]
            brg, d = self._course_to(wp[0], wp[1])
            if len(wp) > 2 and wp[2] is not None:
                self.alt_agl = float(wp[2])
            if d < 50.0:
                self._event(f"waypoint {self.mission_i + 1}/{len(self.mission)} reached")
                self.mission_i += 1
            return brg, self.speed
        if mode == "FOLLOW":
            lead = self.follow
            if lead is None or lead.status != "flying":
                self._event("leader lost, holding")
                self.mode = "HOLD"
                return self._guidance()
            return self._station(lead)
        if mode == "HOLD":
            self.target, self.mode = self.ne, "ORBIT"
        return self._orbit_course(self.target[0], self.target[1], self.orbit_r, self.orbit_dir)[0], self.speed

    def _slot(self, lead):
        """Where this wingman should be now: (n, e, v_n, v_e). The slot turns with the leader's track."""
        ln, le = lead.ne
        vn, ve = float(lead.fdm.vel[0]), float(lead.fdm.vel[1])
        trk = math.atan2(ve, vn)
        back, right = self.slot
        rn = -back * math.cos(trk) - right * math.sin(trk)
        re = -back * math.sin(trk) + right * math.cos(trk)
        w = lead.turn_rate
        return ln + rn, le + re, vn - w * re, ve + w * rn

    def _station(self, lead):
        """Formation station-keeping. Far out: an intercept, stacked in height so joining wingmen stay apart.
        Close in: match the slot's velocity and close the remaining error along and across the track."""
        pn, pe = self.ne
        sn, se, vn, ve = self._slot(lead)
        dn, de = sn - pn, se - pe
        d, gs_slot = math.hypot(dn, de), max(math.hypot(vn, ve), 5.0)
        far = float(np.clip((d - 40.0) / 80.0, 0.0, 1.0))
        self._form = (-float(lead.fdm.p[2]) + far * 8.0 * self.slot_i, -float(lead.fdm.vel[2]) * (1 - far))
        self.alt_agl = lead.alt_agl
        if d > JOIN_DIST:
            t = min(d / 25.0, 12.0)
            return math.atan2(de + ve * t, dn + vn * t), 22.0
        un, ue = vn / gs_slot, ve / gs_slot
        along, across = dn * un + de * ue, -dn * ue + de * un
        gs = math.hypot(self.fdm.vel[0], self.fdm.vel[1])
        self._turn_ff = lead.turn_rate
        corr = float(np.clip(math.atan(0.25 * across / gs_slot), -0.8, 0.8))
        want = gs_slot + float(np.clip(0.25 * along, -5.0, 6.0))
        return math.atan2(ve, vn) + corr, float(np.clip(self.fdm.airspeed + want - gs, 12.0, 22.0))

    LOOK = (0.0, 150.0, 300.0, 500.0, 800.0)

    def _terrain_ahead(self, course):
        """[(distance, highest surface)] under and ahead of the aircraft along a course (trees and water included)."""
        pn, pe = self.ne
        return [(s, self.world.top(pn + s * math.cos(course), pe + s * math.sin(course))) for s in self.LOOK]

    def control(self):
        f = self.fdm
        soc = f.battery.soc
        if soc < 0.20 and not self.low_batt_warned and self.mode not in ("RTL", "LAUNCH"):
            self.low_batt_warned = True
            self._event(f"battery {100 * soc:.0f} %: returning home")
            self.mode = "RTL"
        pn, pe = self.ne
        fence = 60.0 if self.mode == "FOLLOW" else FENCE     # wingmen may swing wide of a leader near the edge
        if not self.world.inside(pn, pe, fence) and self.mode != "LAUNCH":
            if not self.fenced:
                self.fenced = True
                self._event("geofence: turning back into the valley")
                self.mode = "GOTO"
                lim = self.world.half - FENCE - 300
                self.target = (float(np.clip(pn, -lim, lim)), float(np.clip(pe, -lim, lim)))
        else:
            self.fenced = False
        self._form, self._turn_ff = None, 0.0
        course, v_cmd = self._guidance()
        V = max(f.airspeed, 6.0)
        vel = f.vel
        gs = math.hypot(vel[0], vel[1])
        trk = math.atan2(vel[1], vel[0]) if gs > 2 else _euler(f.q)[2]
        if self._trk is not None:                            # filtered turn rate: wingmen turn with it
            self.turn_rate += 0.05 * (_wrap(trk - self._trk) / (DT * CTRL_EVERY) - self.turn_rate)
        self._trk = trk
        err = _wrap(course - trk)
        lim = LEAD_BANK if self.leading else MAX_BANK
        bank = float(np.clip(math.atan(V * (0.9 * err + self._turn_ff) / G), -lim, lim))
        h = -f.p[2]
        if self.mode == "LAUNCH":
            bank = float(np.clip(bank, -0.15, 0.15))
            target_h = self.world.top(pn, pe) + 60.0
        else:
            ahead = self._terrain_ahead(course)
            target_h = max(t for _, t in ahead) + self.alt_agl
            if self._form:                                   # hold the leader's height, but never below safe terrain
                target_h = max(self._form[0], max(t for _, t in ahead[:3]) + min(40.0, self.alt_agl))
            # terrain avoidance: if the ground ahead rises faster than the Stork can climb, climb in a turn first
            need = max((t + 0.5 * self.alt_agl - h) / s * V for s, t in ahead if s > 0)
            if need > 2.8 and not self.climb_turn:
                self.climb_turn = True
                self._event("terrain ahead too steep: climbing in a turn")
            elif self.climb_turn and h > target_h - 15:
                self.climb_turn = False
            if self.climb_turn:
                bank = MAX_BANK * 0.85 * self.orbit_dir
                target_h = h + 100.0
        climb = 0.25 * (target_h - h) + (self._form[1] if self._form and not self.climb_turn else 0.0)
        if self._form and V > v_cmd + 1.0:                   # too fast with the throttle closed: trade speed for height
            climb += 0.8 * (V - v_cmd - 1.0)
        # a clean Stork can't descend steeply without speeding up, which wingmen on the inside can't match
        # and a climb at full power leaves them nothing to catch up with
        climb = float(np.clip(climb, *((-1.3, 2.0) if self.leading else (-4.5, 3.5))))
        gamma_cmd = math.asin(climb / V)
        gamma = math.asin(float(np.clip(-vel[2] / max(np.linalg.norm(vel), 1.0), -1, 1)))
        roll = _euler(f.q)[0]
        g = math.cos(gamma) / max(math.cos(roll), 0.3) + V / G * 1.5 * (gamma_cmd - gamma)
        if self.mode == "LAUNCH":
            self.pwm = self.il.step(f, bank, g, None, DT * CTRL_EVERY, throttle=1.0)
        else:
            self.pwm = self.il.step(f, bank, g, v_cmd + 0.6 * max(climb, 0.0), DT * CTRL_EVERY)

    def step(self, k):
        if self.status == "crashed":
            return
        if k % CTRL_EVERY == 0:
            if self.fighter is not None:
                self.pwm = self.fighter.combat.control(self.fighter, DT * CTRL_EVERY)
            else:
                self.control()
            self._collisions()
        if self.status == "crashed":
            return
        self.fdm.step(self.pwm, DT)
        if (self.fdm.crashed or (self.fdm.on_ground and self.fdm.t > 3.0)):
            self._crash(self.fdm.crash_reason or "hit the ground")

    def _collisions(self):
        if self.fdm.t < 1.0 or self.status == "crashed":
            return
        pn, pe = self.ne
        h = -self.fdm.p[2]
        surf = self.world.surface(pn, pe)
        if surf == "water" and h < self.world.water_level + 0.2:
            return self._crash("ditched in the water")
        if surf == "forest" and h < self.world.top(pn, pe) - 0.5:
            return self._crash("flew into the trees")
        obj = self.world.hit_object(pn, pe, h)
        if obj:
            self._crash(f"hit {obj}")

    def _crash(self, why):
        self.status, self.crash_why = "crashed", why
        self.fdm.vel[:] = 0.0
        self._event("crashed: " + why)

    def stand_down(self):
        """Back to the autopilot after a round (an aircraft that was shot down keeps falling)."""
        if self.fighter is None or not self.fighter.alive:
            return
        self.fighter = None
        self.il = InnerLoop(g_max=2.5)
        self.climb_turn, self._trk, self.turn_rate = False, None, 0.0
        self.mode = "HOLD"

    def _event(self, text):
        self.events.append(text)

    def health(self):
        """0..1: how much its most damaged part has left."""
        return min(self.dmg.hp[k] / self.dmg.hp_max[k] for k in self.dmg.hp) if self.dmg else 1.0

    # ------------------------------------------------------------------ output
    def state(self, t):
        f = self.fdm
        pn, pe = self.ne
        roll, pitch, yaw = _euler(f.q)
        top = self.world.top(pn, pe)
        if t - self._trail_t > 1.0:
            self.trail.append((round(pn, 1), round(pe, 1), round(-f.p[2], 1)))
            self._trail_t = t
        c = self.fighter
        return {
            "id": self.uid, "team": self.team, "shape": self.shape, "leading": self.leading,
            "health": round(100 * self.health()), "ammo": c.ammo if c else None,
            "firing": bool(c and c.firing), "fighting": bool(c and c.alive),
            "name": self.name, "status": self.status, "mode": PILOT_MODE.get(c.pilot.mode, c.pilot.mode).upper() if c and c.alive else self.mode,
            "n": round(pn, 2), "e": round(pe, 2), "alt": round(-f.p[2], 2), "agl": round(-f.p[2] - top, 1),
            "q": [round(float(x), 5) for x in f.q],
            "heading": round(math.degrees(yaw) % 360, 1), "roll": round(math.degrees(roll), 1),
            "pitch": round(math.degrees(pitch), 1), "airspeed": round(f.airspeed, 1),
            "groundspeed": round(math.hypot(f.vel[0], f.vel[1]), 1), "vs": round(-f.vel[2], 2),
            "battery": round(100 * f.battery.soc, 1), "volts": round(f.battery.voltage, 2),
            "throttle": round((self.pwm[5] - 1000) / 1000, 2),
            "surfaces": [round(float(x), 1) for x in np.degrees(f.surfaces)],
            "home": self.home, "target": self.target, "alt_cmd": self.alt_agl, "speed_cmd": self.speed,
            "orbit_r": self.orbit_r, "mission": self.mission, "mission_i": self.mission_i,
            "follow": self.follow.name if self.follow else None,
        }


class FleetError(Exception):
    pass


class Fleet:
    """All drones plus the clock. Thread-safe: the sim runs in its own thread, commands come from the server."""

    def __init__(self, world=None, wind_ms=3.0, wind_from=260.0, turbulence=0.4):
        if world is None:
            from .world import World
            world = World()
        self.world = world
        self.drones: dict[str, Drone] = {}
        self.lock = threading.RLock()
        self.t, self.k = 0.0, 0
        self.warp, self.paused = 1.0, False
        self.wind = (wind_ms, wind_from, turbulence)
        self.listeners = []
        self.log = deque(maxlen=200)
        self.real_rate = 0.0
        self._running = False
        self._seed = 0
        self.combat = None                 # the current or last round

    def emit(self, kind, **kw):
        ev = {"type": "event", "t": round(self.t, 2), "kind": kind, **kw}
        self.log.append(ev)
        for fn in list(self.listeners):
            fn(ev)

    def place(self, p):
        """(n, e) from a place name or a pair."""
        if isinstance(p, str):
            if p not in self.world.places:
                raise FleetError(f"unknown place {p!r}; places: {', '.join(sorted(self.world.places))}")
            return self.world.places[p]
        return float(p[0]), float(p[1])

    def _check(self, n, e):
        if not self.world.inside(n, e, 50):
            raise FleetError(f"({n:.0f}, {e:.0f}) is outside the world (+-{self.world.half - 50:.0f} m)")
        return float(n), float(e)

    # ------------------------------------------------------------------ commands
    def spawn(self, name=None, n=None, e=None, alt=120.0, heading=0.0, launch=False, at=None):
        with self.lock:
            name = (name or f"drone{len(self.drones) + 1}").strip()
            if not name or len(name) > 24 or " " in name:
                raise FleetError("name must be 1-24 characters, no spaces")
            if name in self.drones:
                raise FleetError(f"{name} already exists")
            if at is not None:
                n, e = self.place(at)
            if n is None or e is None:
                n, e = self.world.places.get("airfield", (0.0, 0.0))
            n, e = self._check(float(n), float(e))
            alt = float(np.clip(alt, 30.0, 1500.0))
            self._seed += 1
            w = Wind(self.wind[0], self.wind[1], self.wind[2], seed=self._seed)
            d = Drone(name, self.world, n, e, alt, float(heading), w, seed=self._seed, launch=bool(launch))
            self.drones[name] = d
            self.emit("spawn", drone=name, n=round(n, 1), e=round(e, 1), alt=alt, launch=bool(launch))
            return d.state(self.t)

    def remove(self, name):
        with self.lock:
            self._get(name)
            del self.drones[name]
            if self.combat:
                self.combat.drop(name)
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

    def _target(self, p):
        if p.get("place"):
            return self.place(str(p["place"]))
        return self._check(float(p["n"]), float(p["e"]))

    def command(self, name, cmd, **p):
        with self.lock:
            d = self._get(name)
            cmd = cmd.lower()
            if d.status != "flying" and cmd != "recharge":
                raise FleetError(f"{name} is {d.status}")
            if d.fighter is not None and cmd != "recharge":
                raise FleetError(f"{name} is in combat: turn combat off first")
            if cmd == "goto":
                d.target = self._target(p)
                d.mode = "GOTO"
            elif cmd == "orbit":
                d.target = self._target(p) if (p.get("place") or "n" in p) else d.ne
                d.orbit_r = float(np.clip(float(p.get("radius", d.orbit_r)), 50, 1500))
                d.orbit_dir = -1 if str(p.get("direction", "cw")).lower() in ("ccw", "-1", "left") else 1
                d.mode = "GOTO" if math.hypot(d.ne[0] - d.target[0], d.ne[1] - d.target[1]) > d.orbit_r * 1.5 else "ORBIT"
            elif cmd == "hold":
                d.mode = "HOLD"
            elif cmd == "rtl":
                d.mode = "RTL"
            elif cmd == "sethome":
                d.home = self._target(p) if (p.get("place") or "n" in p) else d.ne
            elif cmd == "mission":
                wps = p.get("waypoints") or []
                if not wps:
                    raise FleetError("mission needs waypoints: [[n, e, agl?], ...] or place names")
                pts = []
                for w in wps[:200]:
                    if isinstance(w, str):
                        pts.append([*self.place(w), None])
                    else:
                        nn, ee = self._check(float(w[0]), float(w[1]))
                        pts.append([nn, ee, float(w[2]) if len(w) > 2 and w[2] is not None else None])
                d.mission, d.mission_i, d.mission_loop = pts, 0, bool(p.get("loop", False))
                d.mode = "MISSION"
            elif cmd == "follow":
                lead = self._get(str(p["leader"]))
                if lead is d:
                    raise FleetError("a drone cannot follow itself")
                d.follow, d.mode, d.slot, d.slot_i, d.shape = lead, "FOLLOW", FOLLOW_SLOT, 1, None
                d.leading = False
            elif cmd in ("altitude", "alt"):
                d.alt_agl = float(np.clip(float(p["alt"]), 30, 1500))
            elif cmd == "speed":
                d.speed = float(np.clip(float(p["speed"]), 12.0, 24.0))
            elif cmd == "recharge":                   # sim convenience: a fresh battery
                d.fdm.battery.soc = 1.0
                d.fdm.battery.used_ah = 0.0
                d.low_batt_warned = False
            else:
                raise FleetError(f"unknown command {cmd!r}")
            if d.mode != "FOLLOW" and d.follow is not None:
                d.follow = d.shape = None
            self.emit("command", drone=name, cmd=cmd, params=p)
            return d.state(self.t)

    # ------------------------------------------------------------------ squads: formation and combat
    def _group(self, group):
        """Names -> the drones that can be ordered about. group: all, fleet (no squad), blue, red, or a list."""
        if group in TEAMS and not any(d.team == group and d.status == "flying" for d in self.drones.values()):
            self._muster(group)
        if isinstance(group, (list, tuple)):
            ds = [self._get(str(n)) for n in group]
        elif group in ("all", "fleet", *TEAMS):
            ds = [d for d in self.drones.values() if group == "all" or d.team == (None if group == "fleet" else group)]
        else:
            raise FleetError(f"unknown group {group!r}; groups: all, fleet, blue, red")
        return [d for d in ds if d.status == "flying" and d.fighter is None and d.mode != "LAUNCH"]

    def _release(self, ds):
        for d in ds:
            for w in self.drones.values():                   # wingmen left behind by a departing leader
                if w.follow is d and w not in ds:
                    w.follow, w.shape = None, None
            d.follow, d.shape, d.leading = None, None, False

    def formation(self, shape, group="all", leader=None, spacing=20.0):
        """Form a group up on a leader. The leader keeps its orbit or mission; shape "off" breaks the formation."""
        with self.lock:
            shape = str(shape).lower()
            if shape != "off" and shape not in SHAPES:
                raise FleetError(f"unknown formation {shape!r}; formations: {', '.join(SHAPES)}, off")
            if self.combat and self.combat.active and group in TEAMS:
                raise FleetError(f"{group} is in combat: turn combat off first")
            ds = self._group(group)
            spacing = float(np.clip(float(spacing), 10.0, 80.0))
            if shape == "off":
                self._release(ds)
                for d in ds:
                    if d.mode == "FOLLOW":
                        d.mode = "HOLD"
            else:
                if len(ds) < 2:
                    raise FleetError(f"{group}: a formation needs at least two flying drones")
                lead = self._get(str(leader)) if leader else next(
                    (d for d in ds if d.leading), next((d for d in ds if d.mode != "FOLLOW"), ds[0]))
                if lead not in ds:
                    raise FleetError(f"{lead.name} cannot lead this formation")
                self._release(ds)
                if lead.mode in ("FOLLOW", "HOLD"):
                    lead.target, lead.mode = lead.ne, "ORBIT"
                lead.orbit_r = max(lead.orbit_r, 300.0)      # wide enough for the inside wingman not to stall
                lead.speed = min(lead.speed, CRUISE)
                lead.leading, lead.shape = True, shape
                wing = [d for d in ds if d is not lead]
                for i, (d, sl) in enumerate(zip(wing, slots(shape, len(wing), spacing))):
                    d.follow, d.mode, d.slot, d.slot_i, d.shape = lead, "FOLLOW", sl, i + 1, shape
            self.emit("formation", group=group if isinstance(group, str) else "group", shape=shape, n=len(ds))
            return {"shape": shape, "drones": [d.name for d in ds]}

    def _muster(self, team):
        """Bring a squad to full strength: clear its wrecks and put replacements in the air at its rally point."""
        rn, re = RALLY[team]
        for i, name in enumerate(CALLSIGNS[team]):
            old = self.drones.get(name)
            if old is not None and old.team != team:
                continue                                     # the name belongs to one of the user's own drones
            if old is not None and old.status == "flying":
                continue
            if old is not None:
                self._release([old])
                del self.drones[name]
            n, e = rn + 300.0 - 25.0 * i, re - 25.0 * i
            self.spawn(name, n, e, 150.0, heading=90.0)
            d = self.drones[name]
            d.team, d.home, d.target, d.orbit_r, d.mode = team, (rn, re), (rn, re), 300.0, "ORBIT"

    def squads(self):
        """Blue and Red in the air, in formation."""
        with self.lock:
            for team in TEAMS:
                self._muster(team)
                self.formation(SQUAD_SHAPE[team], team)

    def set_combat(self, on):
        """Switch the dogfight on (fresh squads, full health, ammunition and battery) or off (ceasefire)."""
        with self.lock:
            active = bool(self.combat and self.combat.active)
            if on and not active:
                for team in TEAMS:
                    self._muster(team)
                ds = [d for d in self.drones.values() if d.team and d.status == "flying"]
                self._release(ds)
                for d in ds:
                    d.fdm.battery.soc, d.fdm.battery.used_ah, d.low_batt_warned = 1.0, 0.0, False
                self._seed += 1
                self.combat = Combat(self, ds, seed=self._seed)
                self.emit("combat", on=True, text=f"combat on: {len(ds)} drones engaged")
            elif not on and active:
                self._stand_down("ceasefire")
            return {"active": bool(self.combat and self.combat.active)}

    def _stand_down(self, why):
        self.combat.active = False
        for team in TEAMS:
            ds = [d for d in self.combat.drones if d.team == team and d.status == "flying"]
            for d in ds:
                d.stand_down()
                d.target, d.mode, d.orbit_r, d.alt_agl = RALLY[team], "GOTO", 300.0, 150.0
            if len(ds) > 1:
                self.formation(SQUAD_SHAPE[team], team)
        self.emit("combat", on=False, winner=self.combat.winner, text=why)

    def set_warp(self, warp):
        self.warp = float(np.clip(float(warp), 0.0, 32.0))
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
            if self.combat and self.combat.active and self.combat.tick(DT):
                w = self.combat.winner
                self._stand_down(f"round over: {w} wins" if w else "round over: a draw")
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
            while self.t < target and n < 2000:
                self.step()
                n += 1
            if self.t < target - 1.0:                    # can't keep up: drop the backlog
                wall0, sim0 = now, self.t
            if now - rate_t > 1.0:
                self.real_rate = (self.t - rate_sim) / (now - rate_t)
                rate_t, rate_sim = now, self.t
            time.sleep(0.002)

    def start(self):
        threading.Thread(target=self.run, name="matrix-fleet", daemon=True).start()

    def stop(self):
        self._running = False

    def state(self):
        with self.lock:
            return {"type": "state", "t": round(self.t, 2), "warp": self.warp, "rate": round(self.real_rate, 2),
                    "combat": self.combat.state() if self.combat else None,
                    "drones": [d.state(self.t) for d in self.drones.values()]}

    def trails(self):
        with self.lock:
            return {n: list(d.trail) for n, d in self.drones.items()}
