"""AI fighter pilot: basic fighter manoeuvres (BFM) on top of the inner-loop autopilot.

Every decision period (0.1-0.2 s, depending on skill) the pilot looks at the fight (it knows where every
aircraft is: a game datalink) and picks a mode, then outputs (bank, g, throttle, fire):

  recover   ground/terrain ahead: roll upright and pull (overrides everything)
  avoid     about to collide with someone: unload and turn away
  defend    an enemy has its nose on us from behind: break turn into him, with jinks
  attack    lift-vector pursuit of the chosen target, lead pursuit inside gun range (ballistic lead
            with drop), lag pursuit to avoid overshooting, pure pursuit far away; fire when the
            pipper is on
  extend    too slow: unload, nose low, full power to regain energy
  return    outside the arena: turn back to the centre

Targets are chosen by range and angle-off, sticky so pilots don't dither.
"""
import math

import numpy as np

from ..fdm.quadplane import _q_to_R
from .flight import G, _euler, _wrap

GUN_V0 = 230.0          # m/s muzzle velocity (fictional game gun)
GUN_K = 0.0017          # 1/m: quadratic drag, dv/dt = -k |v| v
GUN_RANGE = 240.0
GIMBAL_LIM = math.radians(7.0)   # the gun sits on a small stabilised mount: +-7 deg in azimuth and elevation


def time_of_flight(s, v0=GUN_V0, k=GUN_K):
    """Time for a round to travel s metres with quadratic drag (closed form)."""
    return (math.exp(min(k * s, 5.0)) - 1.0) / (k * v0)


def lead_point(own_p, own_v, tgt_p, tgt_v, tgt_a=None):
    """Aim point relative to own position for a gun hit: target motion during the time of flight
    (relative to us, rounds inherit our velocity), with gravity drop compensation. Returns (rel, tof)."""
    rel = tgt_p - own_p
    vr = tgt_v - own_v
    tof = 0.0
    for _ in range(3):
        tof = time_of_flight(float(np.linalg.norm(rel + vr * tof)))
        aim = rel + vr * tof
        if tgt_a is not None:
            aim = aim + 0.5 * tgt_a * tof * tof
        aim = aim + np.array([0.0, 0.0, -0.5 * G * tof * tof])      # rounds fall: aim above
    return aim, tof


class Pilot:
    def __init__(self, idx, team, skill=1.0, rng=None, arena_centre=(0.0, 0.0), arena_radius=900.0,
                 floor_agl=55.0, ground=None):
        self.idx, self.team = idx, team
        self.skill = skill
        self.rng = rng or np.random.default_rng(idx)
        self.period = 0.10 - 0.05 * skill                      # decision period (reaction time)
        self.fire_miss = 0.8 + 1.6 * (1 - skill)              # m: how close the pipper must be before firing
        self.g_max = 3.4 + 0.8 * skill
        # corner speed: the slowest speed that still gives g_max = best instantaneous turn rate. Good pilots
        # manage their energy around it; weaker ones fly the fight too fast and turn wide.
        self.v_corner = 9.3 * math.sqrt(self.g_max / 0.85)
        self.v_fight = self.v_corner + 1.0 + 9.0 * (1 - skill)
        self.centre = np.array(arena_centre, float)
        self.radius = arena_radius
        self.floor = floor_agl
        self.ground = ground or (lambda n, e: 0.0)
        self.target = None
        self.mode = "cruise"
        self.cmd = (0.0, 1.0, 0.7, False)
        self.t_next = 0.0
        self.jink_t = 0.0
        self.jink = 0.0
        self.prev_v = {}
        self.i_aim = np.zeros(3)
        self.t_acc = None
        self.aware = {}
        self.gun_cmd = None
        self.fc_err = np.zeros(2)
        self.prev_pip, self.prev_pip_tgt = None, None
        self.burst_until = -1.0
        self.stalemate = 0.0
        self.patience = 10.0 + 12.0 * self.rng.random()
        self.sep_until = -1.0
        self.sep_dir = None
        self.t_last = 0.0

    # ------------------------------------------------------------------ geometry helpers
    @staticmethod
    def _body(R, vec):
        return R.T @ vec

    @staticmethod
    def _angle_off_nose(R, vec):
        d = R.T @ vec
        n = np.linalg.norm(d)
        return math.acos(max(-1.0, min(1.0, d[0] / n))) if n > 1e-6 else 0.0

    def _steer(self, fdm, R, rel, g_max, gain=1.8, vrel=None):
        """Point the nose at rel (NED, relative to us). The turn we want is an acceleration perpendicular to
        the nose, proportional to the angle off (gain, 1/s); the wing must also hold us up against gravity.
        Their sum is the lift vector: its direction around the flight path is the bank angle, its size the g."""
        V = max(fdm.airspeed, 6.0)
        x = R[:, 0]                                          # nose (NED)
        n = float(np.linalg.norm(rel))
        los = rel / max(n, 1e-6)
        eps = math.acos(max(-1.0, min(1.0, float(los @ x))))
        perp = los - float(los @ x) * x
        pn = float(np.linalg.norm(perp))
        if pn < 1e-6:                                         # dead ahead (or dead behind: pick "up")
            perp, pn = (-R[:, 2], 1.0) if eps < 1.0 else (-R[:, 2], 1.0)
        a_cmd = V * gain * min(eps, 1.6) * perp / pn
        if vrel is not None and eps < math.radians(6):       # fine tracking: integrate the residual (gunsight bias)
            self.i_aim = self.i_aim * 0.995 + perp / pn * eps * 0.02
            a_cmd = a_cmd + V * 3.0 * self.i_aim
        else:
            self.i_aim = np.zeros(3)
        if vrel is not None and eps < 0.6:                    # line-of-sight rate feed-forward: turn with the target
            dlos = (vrel - float(vrel @ los) * los) / max(n, 5.0)
            a_cmd = a_cmd + 1.15 * float(np.linalg.norm(fdm.vel)) * dlos
        a_lift = a_cmd + np.array([0.0, 0.0, -G])              # hold 1 g against gravity
        a_lift -= float(a_lift @ x) * x                       # lift acts perpendicular to the nose
        up = np.array([0.0, 0.0, -1.0]) - (-x[2]) * x
        un = float(np.linalg.norm(up))
        up = up / un if un > 1e-6 else -R[:, 2]
        right = np.cross(x, up)
        bank = math.atan2(float(a_lift @ right), float(a_lift @ up))
        g = float(np.linalg.norm(a_lift)) / G
        if eps > math.radians(150):                           # target dead behind: commit to a hard turn
            bank = _wrap(bank)
        return bank, float(np.clip(g, 0.0, g_max)), eps

    # ------------------------------------------------------------------ decision
    def decide(self, t, me, crafts):
        if t < self.t_next:
            return self.cmd
        self.t_next = t + self.period * (0.8 + 0.4 * self.rng.random())
        dtd = t - self.t_last
        self.t_last = t
        fdm = me.fdm
        R = _q_to_R(fdm.q)
        P, Vv = fdm.p, fdm.vel
        V = fdm.airspeed
        roll, pitch, _ = _euler(fdm.q)
        g_max = self.g_max
        fire = False
        thr = 1.0
        # ---- situational awareness: the drone sees forward (camera); behind is a blind spot it checks now and then
        check_six = self.rng.random() < (0.12 + 0.30 * self.skill) * dtd
        for c in crafts:
            if c.team == self.team or not c.alive:
                continue
            rel = c.fdm.p - P
            r = float(np.linalg.norm(rel))
            if r < 30.0 or (r < 700.0 and self._angle_off_nose(R, rel) < math.radians(100)) or (check_six and r < 450):
                self.aware[c.idx] = t
        memory = 2.5 + 3.0 * self.skill
        alive_enemies = [c for c in crafts if c.team != self.team and c.alive and t - self.aware.get(c.idx, -1e9) < memory]

        # ---- recover: terrain now or 4 s ahead
        agl = fdm.agl
        fut = P + Vv * 4.0
        agl_fut = -fut[2] - self.ground(fut[0], fut[1])
        if agl < self.floor or agl_fut < self.floor * 0.5:
            self.mode = "recover"
            g = 0.6 if abs(roll) > math.radians(100) else (g_max if pitch < math.radians(25) else 1.5)
            self.cmd = (0.0, g, 1.0, False)
            return self.cmd

        # ---- avoid collisions (anyone)
        for c in crafts:
            if c is me or not c.fdm or c.wreck:
                continue
            rel = c.fdm.p - P
            r = float(np.linalg.norm(rel))
            if r < 45.0:
                vr = c.fdm.vel - Vv
                tc = -float(rel @ vr) / max(float(vr @ vr), 1e-6)
                if 0 < tc < 2.5 and np.linalg.norm(rel + vr * tc) < 10.0:
                    self.mode = "avoid"
                    d = R.T @ rel
                    bank = _wrap(roll + math.atan2(d[1], -d[2]) + math.pi)
                    self.cmd = (bank, 2.5, 1.0, False)
                    return self.cmd

        # ---- ceiling
        if agl > 380:
            self.cmd = (0.0, 0.4, 0.6, False)
            self.mode = "descend"
            return self.cmd

        if not alive_enemies:
            self.mode = "search"
            rel = np.array([self.centre[0] - P[0], self.centre[1] - P[1], 0.0])
            bank, g, _ = self._steer(fdm, R, rel + np.array([0, 0, -(150 - agl)]), 1.8)
            self.cmd = (float(np.clip(bank, -0.6, 0.6)), g, 0.6, False)
            return self.cmd

        # ---- threats: an enemy with its nose on us, behind our wing line
        threat, tscore = None, 1e9
        for c in alive_enemies:
            rel = c.fdm.p - P
            r = float(np.linalg.norm(rel))
            if r > 320:
                continue
            Rc = _q_to_R(c.fdm.q)
            his_off = self._angle_off_nose(Rc, -rel)            # how far we are off his nose
            our_off = self._angle_off_nose(R, rel)              # where he is from our nose
            if his_off < math.radians(28) and our_off > math.radians(100):
                s = r * (1 + his_off)
                if s < tscore:
                    threat, tscore = c, s

        # ---- target selection (sticky)
        def score(c):
            rel = c.fdm.p - P
            r = float(np.linalg.norm(rel))
            dmg = sum(1 - c.dmg.hp[k] / c.dmg.hp_max[k] for k in c.dmg.hp) / len(c.dmg.hp)
            busy = c.pilot.target is not None and c.pilot.target is not me   # fighting someone else: bounce him
            return r * (1 + self._angle_off_nose(R, rel) / math.pi) * (1 - 0.4 * dmg) * (0.6 if busy else 1.0)
        best = min(alive_enemies, key=score)
        if self.target is None or not self.target.alive or score(best) < 0.7 * score(self.target):
            self.target = best
        tgt = self.target

        # ---- arena edge (only when not in a close fight)
        off_c = np.array([P[0] - self.centre[0], P[1] - self.centre[1]])
        rt = float(np.linalg.norm(tgt.fdm.p - P))
        if np.linalg.norm(off_c) > self.radius and rt > 200 and threat is None:
            self.mode = "return"
            rel = np.array([-off_c[0], -off_c[1], -(160 - agl)])
            bank, g, _ = self._steer(fdm, R, rel, 2.2)
            self.cmd = (float(np.clip(bank, -1.0, 1.0)), g, 1.0, False)
            return self.cmd

        if threat is not None and (V > 11.0 or rt > 150):
            self.mode = "defend"
            rel = threat.fdm.p - P
            bank, g, _ = self._steer(fdm, R, rel, g_max)
            if t > self.jink_t:                                 # unpredictable jinks: hard roll reversals
                self.jink = self.rng.choice([-1.0, 0.0, 1.0]) * math.radians(70) * self.skill
                self.jink_t = t + 0.8 + 1.2 * self.rng.random()
            self.cmd = (_wrap(bank + self.jink), g_max, 1.0, False)
            return self.cmd

        # ---- turning-circle stalemate: unload and separate, then come back for a fresh pass
        if rt < 90 and self._angle_off_nose(R, tgt.fdm.p - P) > math.radians(50):
            self.stalemate += dtd
        else:
            self.stalemate = max(0.0, self.stalemate - 2 * dtd)
        if self.stalemate > self.patience and threat is None:
            self.sep_until = t + 6.0 + 4.0 * self.rng.random()
            away = P - tgt.fdm.p
            away[2] = 0.0
            toc = np.array([self.centre[0] - P[0], self.centre[1] - P[1], 0.0])
            d = away / max(np.linalg.norm(away), 1e-3) + 0.7 * toc / max(np.linalg.norm(toc), 1e-3)
            self.sep_dir = d / max(np.linalg.norm(d), 1e-3)
            self.stalemate = 0.0
            self.patience = 10.0 + 12.0 * self.rng.random()
        if t < self.sep_until and threat is None:
            self.mode = "extend"
            rel = self.sep_dir * 300.0 + np.array([0.0, 0.0, -(150 - agl) * 0.5])
            bank, g, _ = self._steer(fdm, R, rel, 2.0, gain=1.2)
            self.cmd = (float(np.clip(bank, -1.0, 1.0)), g, 1.0, False)
            return self.cmd

        if V < 12.0:
            self.mode = "unload"
            rel = tgt.fdm.p - P
            bank, g, _ = self._steer(fdm, R, rel, 1.0)
            self.cmd = (float(np.clip(bank, -0.7, 0.7)), min(g, 0.7), 1.0, False)
            return self.cmd

        # ---- attack (re-run at the control rate by control(): fine gun tracking)
        self.cmd = self._attack(t, me, crafts, threat_free=True)
        return self.cmd

    def control(self, t, me, crafts):
        """Called at the inner-loop rate. Tactical decisions happen every `period`; between them the gun
        tracking and the trigger keep running on the latest state (a pilot's hands are faster than his plan)."""
        if t >= self.t_next or self.mode not in ("lead", "lag", "pursuit") or self.target is None or not self.target.alive:
            return self.decide(t, me, crafts)
        self.cmd = self._attack(t, me, crafts)
        return self.cmd

    def _attack(self, t, me, crafts, threat_free=True):
        fdm, tgt = me.fdm, self.target
        R = _q_to_R(fdm.q)
        P, Vv, V, agl = fdm.p, fdm.vel, fdm.airspeed, fdm.agl
        g_max = self.g_max
        fire = False
        tv = tgt.fdm.vel
        pv = self.prev_v.get(tgt.idx)
        if pv is not None and t - pv[0] > 1e-3:
            a_new = np.clip((tv - pv[1]) / (t - pv[0]), -45, 45)
            self.t_acc = a_new if self.t_acc is None else self.t_acc + 0.25 * (a_new - self.t_acc)
        self.prev_v[tgt.idx] = (t, tv.copy())
        ta = self.t_acc
        rel = tgt.fdm.p - P
        rt = float(np.linalg.norm(rel))
        closure = -float(rel @ (tv - Vv)) / max(rt, 1e-3)
        # speed: fight near corner speed; when closing on a target from behind, match its speed (+ a little)
        v_goal = self.v_fight
        if rt < 160 and float(rel @ R[:, 0]) > 0:
            v_goal = min(v_goal, float(np.linalg.norm(tv)) + 1.5 + 0.03 * rt)
        thr = float(np.clip(0.5 + 0.2 * (v_goal - V), 0.0, 1.0)) if rt < 220 else 1.0
        if rt < GUN_RANGE * 1.5:
            muzzle = P + R @ np.array([0.38, 0, 0])
            aim, tof = lead_point(muzzle, Vv, tgt.fdm.p, tv, ta)
            if rt < 50 and closure > 9.0:
                self.mode = "lag"
                vt = tv / max(np.linalg.norm(tv), 1e-3)
                steer = rel - vt * 35.0
            else:
                self.mode = "lead"
                steer = aim
            if agl < 120:                                       # the fight is sinking: take it back up
                steer = steer + np.array([0.0, 0.0, -(120 - agl) * 0.02 * rt])
            vr_aim = (tv - Vv) + (ta * tof if ta is not None else 0.0)
            bank, g, _ = self._steer(fdm, R, steer, g_max, gain=2.4, vrel=vr_aim)
            # gunsight: where the lead point sits relative to the boresight (angles right / up)
            d = R.T @ aim
            pip = np.array([math.atan2(d[1], d[0]), math.atan2(-d[2], d[0])]) if d[0] > 0 else None
            cone = math.atan(self.fire_miss / max(rt, 1.0)) + math.radians(0.3)
            self.gun_cmd = None
            if pip is not None and rt < GUN_RANGE and me.ammo > 0:
                # fire control: the lead solution has a skill-dependent tracking error (slow random walk)
                self.fc_err = 0.97 * self.fc_err + self.rng.normal(0, 1, 2) * math.radians(0.35) * (1.25 - self.skill) * 0.25
                sol = pip + self.fc_err
                if float(np.max(np.abs(sol))) < GIMBAL_LIM + math.radians(2):
                    self.gun_cmd = np.clip(sol, -GIMBAL_LIM, GIMBAL_LIM)
                    off = float(np.linalg.norm(me.gun - pip))      # where the gun points vs the true lead
                    lay = float(np.linalg.norm(me.gun - sol))      # where it points vs where it should (as he sees it)
                    if lay < cone and float(np.max(np.abs(sol))) < GIMBAL_LIM:
                        self.burst_until = t + 0.2 + 0.3 * self.rng.random()
                    if t < self.burst_until and lay < 3 * cone:
                        fire = not self._friendly_in_line(me, crafts, R, P, rt)
                    _ = off
            self.prev_pip, self.prev_pip_tgt = pip, tgt
        else:
            self.mode = "pursuit"
            if agl < 140:
                rel = rel + np.array([0.0, 0.0, -(140 - agl) * 3.0])
            bank, g, _ = self._steer(fdm, R, rel, g_max, vrel=tv - Vv)
        return (bank, g, thr, fire)

    def _friendly_in_line(self, me, crafts, R, P, rt):
        nose = R @ np.array([1.0, 0, 0])
        for c in crafts:
            if c is me or c.team != self.team or c.wreck:
                continue
            rel = c.fdm.p - P
            r = float(np.linalg.norm(rel))
            if r < rt + 30 and float(rel @ nose) > 0 and math.acos(min(1.0, float(rel @ nose) / max(r, 1e-6))) < math.radians(8):
                return True
        return False
