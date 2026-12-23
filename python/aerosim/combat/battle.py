"""2 teams x N AI Storks dogfighting on the aerosim flight-dynamics model.

Physics: each aircraft is a full QuadplaneFDM (airframe "stork": CAD aero tables, measured prop, motor,
battery, servo lag and rate limits, Dryden turbulence) stepped at 400 Hz. Rounds are point masses with
gravity and quadratic drag, launched with the shooter's velocity plus muzzle velocity and a little
dispersion, and tested segment-by-segment against every aircraft's part spheres in its own body frame.

    b = Battle(seed=3, per_team=3); b.run(300); b.save("runs/dogfight/seed3")
"""
import json
import math
import os

import numpy as np

from ..fdm.components import Wind
from ..fdm.quadplane import QuadplaneFDM, _euler_q, _q_to_R
from .damage import Damage, hit_spheres
from .flight import G, InnerLoop
from .pilot import GIMBAL_LIM, GUN_K, GUN_V0, Pilot

DT = 1.0 / 400
CTRL_EVERY = 8            # inner loop at 50 Hz
BULLET_EVERY = 2          # rounds at 200 Hz
REC_EVERY = 20            # recording at 20 Hz
FIRE_RATE = 16.0          # rounds/s (twin guns)
AMMO = 600
DISPERSION = math.radians(0.35)
GIMBAL_RATE = math.radians(90.0)
BULLET_LIFE = 2.6
CENTRE = (-500.0, -1100.0)

TEAMS = ("Blue", "Red")
CALLSIGNS = {"Blue": ["Viper", "Hawk", "Falcon"], "Red": ["Raven", "Talon", "Shrike"]}


class Craft:
    def __init__(self, idx, team, name, fdm, pilot):
        self.idx, self.team, self.name = idx, team, name
        self.fdm = fdm
        self.dmg = Damage(fdm)
        self.il = InnerLoop(g_max=pilot.g_max)
        self.pilot = pilot
        self.pwm = self.il.pwm(0, 0, 0, 0.7)
        self.ammo = AMMO
        self.gun = np.zeros(2)            # gun mount angles (az right, el up), rad
        self.gun_t = 0.0
        self.alive = True
        self.wreck = False            # on the ground, finished
        self.firing = False
        self.last_hit_by = None
        self.last_hit_t = -1e9
        self.died_t = None
        self.stats = {"shots": 0, "hits": 0, "kills": 0, "damage_dealt": 0.0, "hits_taken": 0, "assists": 0}
        self.attackers = set()


class Battle:
    def __init__(self, seed=1, per_team=3, wind=(3.0, 270.0, 0.6), arena_radius=850.0, start_sep=900.0, alt_agl=150.0,
                 skills=None):
        from ..surveillance.autonomy import world_sim
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.ws = world_sim("calm", 1)
        self._tcache = {}
        self.t = 0.0
        self.crafts = []
        self.events = []
        self.frames = []
        self.over = False
        self.winner = None
        self.end_t = None
        self.wind_spec = wind
        self.sph_c, self.sph_r, self.sph_n = hit_spheres()
        self.bp = np.zeros((0, 3)); self.bv = np.zeros((0, 3)); self.bo = np.zeros(0, int); self.ba = np.zeros(0)
        idx = 0
        for ti, team in enumerate(TEAMS):
            side = -1 if ti == 0 else 1
            heading = 90.0 if ti == 0 else 270.0                  # Blue starts west heading east, Red east heading west
            for k in range(per_team):
                n = CENTRE[0] + (k - (per_team - 1) / 2) * 110.0 + self.rng.normal(0, 15)
                e = CENTRE[1] + side * start_sep / 2 + self.rng.normal(0, 15)
                h = self.ground(n, e) + alt_agl + 25 * (k % 2) + self.rng.normal(0, 5)
                skill = (skills[idx] if skills else float(self.rng.uniform(0.55, 1.0)))
                w = Wind(wind[0], wind[1], wind[2], seed=seed * 10 + idx)
                fdm = QuadplaneFDM("stork", ground=self.ground, pos=(n, e), yaw_deg=heading, wind=w, seed=seed * 10 + idx)
                fdm.p = np.array([n, e, -h])
                fdm.q = _euler_q(0.0, math.radians(2.0), math.radians(heading))
                fdm.vel = _q_to_R(fdm.q) @ np.array([17.0, 0.0, 0.6])
                fdm.on_ground = False
                fdm.airspeed = 17.0
                fdm.pusher.omega = 900.0
                pilot = Pilot(idx, team, skill=skill, rng=np.random.default_rng(seed * 100 + idx), arena_centre=CENTRE,
                              arena_radius=arena_radius, ground=self.ground)
                self.crafts.append(Craft(idx, team, CALLSIGNS[team][k % 3] + (str(k // 3 + 1) if k >= 3 else ""), fdm, pilot))
                idx += 1
        self._prevP = [c.fdm.p.copy() for c in self.crafts]

    def ground(self, n, e):
        key = (int(n // 2), int(e // 2))
        h = self._tcache.get(key)
        if h is None:
            h = self.ws.terrain_height(float(key[0] * 2 + 1), float(key[1] * 2 + 1))
            if len(self._tcache) < 400000:
                self._tcache[key] = h
        return h

    def event(self, kind, **kw):
        e = {"t": round(self.t, 2), "kind": kind, **kw}
        self.events.append(e)
        return e

    # ------------------------------------------------------------------ gun
    def _fire(self, c):
        R = _q_to_R(c.fdm.q)
        az = c.gun[0] + self.rng.normal(0, DISPERSION)
        el = c.gun[1] + self.rng.normal(0, DISPERSION)
        nose = np.array([1.0, math.tan(az), -math.tan(el)])
        d = R @ (nose / np.linalg.norm(nose))
        p0 = c.fdm.p + R @ np.array([0.38, 0.0, 0.0])
        v0 = c.fdm.vel + GUN_V0 * d
        self.bp = np.vstack([self.bp, p0]); self.bv = np.vstack([self.bv, v0])
        self.bo = np.append(self.bo, c.idx); self.ba = np.append(self.ba, 0.0)
        c.ammo -= 1
        c.stats["shots"] += 1

    def _bullets(self, dt):
        if not len(self.bp):
            return
        p0 = self.bp.copy()
        sp = np.linalg.norm(self.bv, axis=1, keepdims=True)
        self.bv = self.bv + (np.array([0.0, 0.0, G]) - GUN_K * sp * self.bv) * dt
        self.bp = self.bp + self.bv * dt
        self.ba = self.ba + dt
        keep = self.ba < BULLET_LIFE
        p1 = self.bp
        for j, c in enumerate(self.crafts):
            if c.wreck:
                continue
            Pj, Pj0 = c.fdm.p, self._prevP[j]
            a = p0 - Pj0                                        # segment relative to the aircraft (it moves too)
            b = p1 - Pj
            ab = b - a
            L2 = np.einsum("ij,ij->i", ab, ab) + 1e-12
            tt = np.clip(-np.einsum("ij,ij->i", a, ab) / L2, 0, 1)
            dmin = np.linalg.norm(a + ab * tt[:, None], axis=1)
            cand = np.where((dmin < 1.0) & (self.bo != c.idx) & keep)[0]
            if not len(cand):
                continue
            R = _q_to_R(c.fdm.q)
            for i in cand:
                ab_ = R.T @ a[i], R.T @ b[i]
                hit = self._seg_spheres(*ab_)
                if hit is None:
                    continue
                part = self.sph_n[hit]
                shooter = self.crafts[int(self.bo[i])]
                keep[i] = False
                self._hit(c, shooter, part, float(np.linalg.norm(self.bv[i] - c.fdm.vel)))
        # rounds that reach the ground
        for i in np.where(keep)[0]:
            if -self.bp[i, 2] < self.ground(self.bp[i, 0], self.bp[i, 1]):
                keep[i] = False
        self.bp, self.bv, self.bo, self.ba = self.bp[keep], self.bv[keep], self.bo[keep], self.ba[keep]

    def _seg_spheres(self, a, b):
        ab = b - a
        L2 = float(ab @ ab) + 1e-12
        rel = self.sph_c - a
        tt = np.clip(rel @ ab / L2, 0, 1)
        d = np.linalg.norm(a + np.outer(tt, ab) - self.sph_c, axis=1)
        inside = np.where(d < self.sph_r)[0]
        if not len(inside):
            return None
        return int(inside[np.argmin(tt[inside])])          # first part along the round's path

    def _hit(self, c, shooter, part, v_impact):
        dmg = 1.0 if v_impact > 120 else 0.5                # spent rounds do less
        was_alive = c.alive
        c.dmg.apply_hit(part, dmg)
        c.stats["hits_taken"] += 1
        if shooter.team != c.team:
            shooter.stats["hits"] += 1
            shooter.stats["damage_dealt"] += dmg
            c.last_hit_by, c.last_hit_t = shooter.idx, self.t
            c.attackers.add(shooter.idx)
            c.pilot.aware[shooter.idx] = self.t                 # getting shot: now he knows
        self.event("hit", target=c.name, by=shooter.name, part=part, hp=round(c.dmg.hp[part], 1),
                   friendly=shooter.team == c.team)
        if c.dmg.frozen and c.il.frozen is None:
            c.il.frozen = list(c.pwm[:5]) + [1000]
        if was_alive and c.dmg.dead:
            self._kill(c, c.dmg.cause())

    def _kill(self, c, cause):
        c.alive = False
        c.died_t = self.t
        killer = None
        if c.last_hit_by is not None and self.t - c.last_hit_t < 30.0:
            killer = self.crafts[c.last_hit_by]
            killer.stats["kills"] += 1
            for a in c.attackers:
                if a != killer.idx:
                    self.crafts[a].stats["assists"] += 1
        if c.il.frozen is None:
            c.il.frozen = list(c.pwm[:5]) + [1000]          # the aircraft is out: no more control or thrust
        c.fdm.pusher.efficiency = 0.0 if c.dmg.destroyed("motor") or c.dmg.destroyed("battery") else c.fdm.pusher.efficiency
        self.event("kill", target=c.name, team=c.team, by=killer.name if killer else None, cause=cause)

    # ------------------------------------------------------------------ main loop
    def step_once(self, k):
        live = [c for c in self.crafts if not c.wreck]
        for c in live:
            if k % CTRL_EVERY == 0:
                if c.alive:
                    bank, g, thr, fire = c.pilot.control(self.t, c, self.crafts)
                    c.pwm = c.il.step(c.fdm, bank, g, None, CTRL_EVERY * DT, throttle=thr)
                    c.firing = bool(fire) and c.ammo > 0 and not c.dmg.frozen
                else:
                    c.pwm = c.il.frozen
                    c.firing = False
                # gun mount servo: rate-limited slew toward the fire-control solution (or back to centre)
                want = c.pilot.gun_cmd if (c.alive and c.pilot.gun_cmd is not None and c.pilot.mode == "lead") else np.zeros(2)
                step = GIMBAL_RATE * CTRL_EVERY * DT
                c.gun = np.clip(c.gun + np.clip(want - c.gun, -step, step), -GIMBAL_LIM, GIMBAL_LIM)
            if c.firing:
                c.gun_t += DT
                while c.gun_t >= 1.0 / FIRE_RATE and c.ammo > 0:
                    c.gun_t -= 1.0 / FIRE_RATE
                    self._fire(c)
            c.fdm.step(c.pwm, DT)
            if c.fdm.crashed or (c.fdm.on_ground and c.fdm.t > 1.0):
                if c.alive:
                    self._kill(c, "hit the ground" if c.fdm.crashed else "forced down")
                if not c.wreck:
                    c.wreck = True
                    c.fdm.vel[:] = 0.0
                    c.fdm.w[:] = 0.0
                    self.event("impact", target=c.name, p=[round(float(x), 1) for x in c.fdm.p])
        # mid-air collisions
        for i in range(len(live)):
            for j in range(i + 1, len(live)):
                a, b = live[i], live[j]
                if np.linalg.norm(a.fdm.p - b.fdm.p) < 0.9:
                    for x, y in ((a, b), (b, a)):
                        if x.alive:
                            x.dmg.hp["fuselage"] = 0.0
                            x.last_hit_by = None                     # a collision is nobody's kill
                            self._kill(x, f"mid-air collision with {y.name}")
        if k % BULLET_EVERY == 0:
            self._bullets(BULLET_EVERY * DT)
            self._prevP = [c.fdm.p.copy() for c in self.crafts]
        self.t += DT
        if k % REC_EVERY == 0:
            self._record()
        # end of the fight
        if not self.over:
            alive = {tm: sum(c.alive for c in self.crafts if c.team == tm) for tm in TEAMS}
            ammo = sum(c.ammo for c in self.crafts if c.alive)
            if min(alive.values()) == 0 or ammo == 0:
                self.over = True
                self.end_t = self.t
                self.winner = None if alive[TEAMS[0]] == alive[TEAMS[1]] else max(alive, key=alive.get)
                self.event("end", winner=self.winner, alive=alive)

    def run(self, t_max=300.0, tail=8.0, progress=None):
        k = 0
        while self.t < t_max and not (self.over and self.t > self.end_t + tail):
            self.step_once(k)
            k += 1
            if progress and k % 4000 == 0:
                progress(self)
        if not self.over:
            alive = {tm: sum(c.alive for c in self.crafts if c.team == tm) for tm in TEAMS}
            self.over, self.end_t = True, self.t
            self.winner = None if alive[TEAMS[0]] == alive[TEAMS[1]] else max(alive, key=alive.get)
            self.event("end", winner=self.winner, alive=alive, reason="time")
        return self

    # ------------------------------------------------------------------ output
    def _record(self):
        cs = []
        for c in self.crafts:
            f = c.fdm
            sd = f.surfaces
            ail = 0.5 * (sd[0] - sd[1]) / math.radians(20)
            ele = 0.5 * (sd[2] + sd[3]) / math.radians(20)
            rud = 0.5 * (sd[2] - sd[3]) / math.radians(20)
            cs.append({"p": [round(float(x), 2) for x in f.p], "q": [round(float(x), 4) for x in f.q],
                       "v": round(float(f.airspeed), 1), "g": round(float(-f.accel_body[2] / G), 2),
                       "act": [round((c.pwm[5] - 1000) / 1000 * (f.pusher.efficiency > 0), 2), round(ail, 2),
                               round(ele, 2), round(rud, 2)],
                       "hp": c.dmg.summary(), "alive": c.alive, "wreck": c.wreck, "fire": c.firing, "ammo": c.ammo,
                       "mode": c.pilot.mode if c.alive else "down",
                       "gun": [round(float(np.degrees(x)), 2) for x in c.gun],
                       "tgt": c.pilot.target.idx if (c.alive and c.pilot.target is not None) else None})
        self.frames.append({"t": round(self.t, 3), "c": cs,
                            "b": [[round(float(x), 1) for x in p] + [int(o)] for p, o in zip(self.bp, self.bo)]})

    def summary(self):
        rows = []
        for c in self.crafts:
            s = dict(c.stats)
            s["accuracy"] = round(s["hits"] / s["shots"], 3) if s["shots"] else 0.0
            rows.append({"name": c.name, "team": c.team, "skill": round(c.pilot.skill, 2), "survived": c.alive,
                         "died_t": round(c.died_t, 1) if c.died_t is not None else None, "hp": c.dmg.summary(),
                         "ammo_left": c.ammo, **s})
        return {"seed": self.seed, "winner": self.winner, "duration_s": round(self.end_t or self.t, 1),
                "wind": {"w20": self.wind_spec[0], "from_deg": self.wind_spec[1], "turbulence": self.wind_spec[2]},
                "teams": {tm: {"alive": sum(r["survived"] for r in rows if r["team"] == tm),
                               "kills": sum(r["kills"] for r in rows if r["team"] == tm)} for tm in TEAMS},
                "pilots": rows, "kills": [e for e in self.events if e["kind"] == "kill"]}

    def save(self, out):
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "battle.jsonl"), "w") as fh:
            fh.write(json.dumps({"meta": {"seed": self.seed, "teams": TEAMS, "dt": DT * REC_EVERY,
                                          "crafts": [{"idx": c.idx, "name": c.name, "team": c.team} for c in self.crafts],
                                          "events": self.events, "centre": CENTRE}}) + "\n")
            for f in self.frames:
                fh.write(json.dumps(f) + "\n")
        json.dump(self.summary(), open(os.path.join(out, "summary.json"), "w"), indent=1)
        return out
