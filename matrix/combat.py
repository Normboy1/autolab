"""Combat mode: the Blue and Red squads dogfight over the valley. A game, simulation only.

The AI pilots, the fictional gun and the part-by-part damage are aerosim's dogfight game
(`aerosim.combat`); this runs them on the live Matrix drones. Only squad drones fight or can be hit.
A round ends when one side is out, both are out of ammunition, or after ROUND_MAX seconds.
"""
from __future__ import annotations

import numpy as np

from aerosim.combat.battle import DISPERSION, FIRE_RATE, GIMBAL_RATE, Battle, Craft  # noqa: F401
from aerosim.combat.pilot import GIMBAL_LIM, Pilot

TEAMS = ("blue", "red")
CALLSIGNS = {"blue": ("viper", "hawk", "falcon", "eagle"), "red": ("raven", "talon", "shrike", "condor")}
CENTRE = (-500.0, -1100.0)
RALLY = {"blue": (-500.0, -1550.0), "red": (-500.0, -650.0)}      # where each squad forms up
ARENA_R = 550.0
SKILL = (0.75, 1.0)
TOUGHNESS = 0.4            # part strength relative to aerosim's dogfight game, so a round lasts a minute or three
HIT_SIZE = 1.6             # hit volumes relative to the real airframe (same reason)
ROUND_MAX = 240.0
MAX_ROUNDS_SENT = 120


class Combat(Battle):
    """One round. Reuses Battle's gun, ballistics and damage; the fleet owns the aircraft and the clock."""

    def __init__(self, fleet, drones, seed=0):                   # deliberately not calling Battle.__init__
        from aerosim.combat.damage import hit_spheres
        self.fleet, self.ws, self._tcache = fleet, fleet.world.sim, {}
        self.rng = np.random.default_rng(seed)
        self.t, self.active, self.winner = 0.0, True, None
        self.sph_c, self.sph_r, self.sph_n = hit_spheres()
        self.sph_r = self.sph_r * HIT_SIZE
        self.bp = np.zeros((0, 3)); self.bv = np.zeros((0, 3)); self.bo = np.zeros(0, int); self.ba = np.zeros(0)
        self.crafts, self.drones = [], list(drones)
        for i, d in enumerate(self.drones):
            d.fdm.pusher.efficiency = 1.0
            pilot = Pilot(i, d.team, skill=float(self.rng.uniform(*SKILL)), rng=np.random.default_rng(seed * 100 + i),
                          arena_centre=CENTRE, arena_radius=ARENA_R, ground=fleet.world.top)
            c = Craft(i, d.team, d.name, d.fdm, pilot)
            c.combat = self
            for k in c.dmg.hp:
                c.dmg.hp[k] = c.dmg.hp_max[k] = max(1.0, TOUGHNESS * c.dmg.hp[k])
            c.pwm = d.pwm
            d.fighter, d.dmg = c, c.dmg
            self.crafts.append(c)
        self._prevP = [c.fdm.p.copy() for c in self.crafts]

    def event(self, kind, **kw):
        """Battle's hooks report here. Single hits are not worth a log line; kills are."""
        if kind == "kill":
            d = next(x for x in self.drones if x.name == kw["target"])
            if d.status == "flying":
                d.status = "down"
            c = d.fighter                                        # controls jam hard over: it spirals in
            c.il.frozen = c.il.pwm(float(self.rng.choice([-0.7, 0.7])), 0.0, 0.0, 0.0)
            n, e = d.ne
            self.fleet.emit("kill", drone=d.name, team=d.team, by=kw["by"], cause=kw["cause"],
                            n=round(n, 1), e=round(e, 1), alt=round(-float(d.fdm.p[2]), 1))

    def control(self, c, dt):
        """Servo commands for one aircraft (called at the autopilot rate)."""
        if not c.alive:
            c.firing = False
            return c.il.frozen
        for x in self.crafts:                                # datalink: a squad always knows where the enemy is
            if x.team != c.team:
                c.pilot.aware[x.idx] = self.t
        bank, g, thr, fire = c.pilot.control(self.t, c, self.crafts)
        c.pwm = c.il.step(c.fdm, bank, g, None, dt, throttle=thr)
        c.firing = bool(fire) and c.ammo > 0 and not c.dmg.frozen
        aim = c.pilot.gun_cmd if c.pilot.gun_cmd is not None and c.pilot.mode == "lead" else np.zeros(2)
        step = GIMBAL_RATE * dt
        c.gun = np.clip(c.gun + np.clip(aim - c.gun, -step, step), -GIMBAL_LIM, GIMBAL_LIM)
        return c.pwm

    def tick(self, dt):
        """After every aircraft has moved: guns, rounds, collisions, and whether the round is over."""
        for d, c in zip(self.drones, self.crafts):
            if d.status == "crashed" and not c.wreck:
                if c.alive:
                    self._kill(c, d.crash_why)
                c.wreck, c.firing = True, False
            if c.firing:
                c.gun_t += dt
                while c.gun_t >= 1.0 / FIRE_RATE and c.ammo > 0:
                    c.gun_t -= 1.0 / FIRE_RATE
                    self._fire(c)
        live = [c for c in self.crafts if not c.wreck]
        for i, a in enumerate(live):
            for b in live[i + 1:]:
                if np.linalg.norm(a.fdm.p - b.fdm.p) < 0.9:
                    for x, y in ((a, b), (b, a)):
                        if x.alive:
                            x.dmg.hp["fuselage"] = 0.0
                            x.last_hit_by = None
                            self._kill(x, f"mid-air collision with {y.name}")
        self._bullets(dt)
        self._prevP = [c.fdm.p.copy() for c in self.crafts]
        self.t += dt
        n = self.alive()
        if min(n.values()) == 0 or self.t > ROUND_MAX or not any(c.ammo for c in self.crafts if c.alive):
            self.winner = None if n["blue"] == n["red"] else max(n, key=n.get)
            return True
        return False

    def drop(self, name):
        """A drone was removed from the fleet mid-round."""
        for d, c in zip(self.drones, self.crafts):
            if d.name == name:
                c.alive, c.wreck, c.firing = False, True, False

    def alive(self):
        return {t: sum(c.alive for c in self.crafts if c.team == t) for t in TEAMS}

    def state(self):
        rounds = [[round(float(p[0]), 1), round(float(p[1]), 1), round(-float(p[2]), 1), round(float(v[0])),
                   round(float(v[1])), round(-float(v[2])), TEAMS.index(self.crafts[int(o)].team)]
                  for p, v, o in zip(self.bp[-MAX_ROUNDS_SENT:], self.bv[-MAX_ROUNDS_SENT:], self.bo[-MAX_ROUNDS_SENT:])]
        return {"active": self.active, "t": round(self.t, 1), "alive": self.alive(), "winner": self.winner,
                "rounds": rounds if self.active else []}
