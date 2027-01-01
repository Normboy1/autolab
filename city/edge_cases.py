"""Edge cases: staged dangerous moments, each repeated at several places and timings.

    .venv/bin/python -m city.edge_cases              # all of them, in parallel; writes runs/city/edge_cases.json

The driver gets no hint that anything is staged: it sees the other road users only through the simulated lidar.
The staged road users follow a script and never brake or swerve for the car, so nobody else saves the situation.

A case counts as "avoidable" if a perfect driver with the same brakes and a 0.5 s reaction could have stopped
short of the conflict (computed from the geometry when the danger starts, not from what our driver did). For
the red-light runner the danger starts when it comes into view: nobody sees through buildings.
Every case is also driven by a "blind" control driver that ignores all other road users. A case only counts if
the blind car crashes (otherwise nothing dangerous happened), or if our driver makes contact.
Pass: no contact. In cases that are not avoidable, contact is reported as such, with its speed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .lexus import LEXUS_ES350, LexusDBW
from .lexus_gates import _map
from .driver import ModularDriver
from .referee import Referee
from .world import World, path_ahead, signal_state

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "runs", "city", "edge_cases.json")
CAR, TRUCK, BIKE, PED, CHILD = (4.6, 1.85, 1.5), (8.0, 2.5, 3.2), (1.8, 0.6, 1.7), (0.5, 0.5, 1.75), (0.4, 0.4, 1.2)
BLIND = False                          # set in the worker for the control run
REACTION, BRAKE = 0.5, 6.5             # the "perfect driver" that decides whether a case is avoidable
V = 25 * 0.44704


class Actor:
    """A scripted road user on a polyline: position s, sideways offset lat (+ left), both driven by `script`."""

    def __init__(self, aid, kind, size, pts, s, v=0.0, lat=0.0, script=None, heading=None):
        self.id, self.kind, self.size = aid, kind, size
        self.pts = np.asarray(pts, float)
        keep = np.r_[True, np.hypot(*np.diff(self.pts, axis=0).T) > 1e-3]
        self.pts = self.pts[keep]
        self.ss = np.r_[0.0, np.cumsum(np.hypot(*np.diff(self.pts, axis=0).T))]
        self.s, self.v, self.lat, self.vlat = s, v, lat, 0.0
        self.script, self.turned = script, heading

    def frame(self):
        i = int(np.clip(np.searchsorted(self.ss, self.s) - 1, 0, len(self.pts) - 2))
        d = self.pts[i + 1] - self.pts[i]
        h = math.atan2(d[1], d[0])
        return self.pts[i] + d / np.hypot(*d) * (self.s - self.ss[i]), h

    def out(self):
        p, h = self.frame()
        fwd, left = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
        vel = fwd * self.v + left * self.vlat
        spd = float(np.hypot(*vel))
        head = h + self.turned if self.turned is not None else (math.atan2(vel[1], vel[0]) if spd > 0.5 else h)
        return dict(kind=self.kind, id=self.id, pos=p + left * self.lat, heading=head, vel=vel, size=self.size, color=3)


class StagedWorld(World):
    def __init__(self, rmap, seed=0):
        super().__init__(rmap, n_cars=0, max_peds=0, seed=seed)
        self.staged = []

    def actors(self):
        return super().actors() + [a.out() for a in self.staged]

    def step(self, dt, steer_cmd=0.0, accel_cmd=0.0):
        super().step(dt, steer_cmd, accel_cmd)
        for a in self.staged:
            if a.script:
                a.script(a, self, dt)
            a.s += a.v * dt
            a.lat += a.vlat * dt


def _streets(n):
    """n long street segments without a junction control at the end, longest first (never the same edge twice)."""
    rm, seen, out = _map(), set(), []
    for ln in sorted((l for l in rm.lanes if l.kind == "lane" and l.succ and l.right < 0 and l.speed_limit > 10.0),
                     key=lambda l: -l.length):
        if ln.edge not in seen:
            seen.add(ln.edge)
            out.append(ln)
    return out[:n]


def _onward(rm, lane, n=4):
    seq = [lane]
    while len(seq) < n and rm.lanes[seq[-1]].succ:
        succ = rm.lanes[seq[-1]].succ
        seq.append(next((c for c in succ if rm.lanes[c].turn == "S"), succ[0]))
    if rm.lanes[seq[-1]].kind == "connector":
        seq.append(rm.lanes[seq[-1]].succ[0])
    return seq


def _run(world, seq, v0, s0=5.0, t_end=22.0, until=None):
    world.spawn_ego(seq[0], s0, v0, vehicle_cls=LexusDBW)
    drv = ModularDriver(world, seq[-1])
    if BLIND:
        plan = drv.speed.plan
        drv.speed.plan = lambda s, v, t, tracks, light, points=None: plan(s, v, t, [], light)
    ref = Referee(world, drv.path)
    t0, vmin, dt = world.t, 1e9, 0.05
    while world.t - t0 < t_end and not drv.done:
        st, ac = drv.act(dt)
        world.step(dt, st, ac)
        ref.step(dt)
        vmin = min(vmin, world.ego.speed)
        if until and until(world):
            break
    hits = [e for e in ref.events if e["kind"].startswith("collision") or e["kind"] == "off_road"]
    return dict(contact=bool(hits), what=hits[0]["kind"] if hits else None,
                impact_speed=hits[0].get("speed", 0.0) if hits else 0.0,
                min_speed=round(vmin, 1), end_speed=round(world.ego.speed, 1))


def _gap(world, a):
    """Metres from our front bumper to the actor's position along our heading."""
    e, p = world.ego, a.out()["pos"]
    return float((p - e.pos) @ [math.cos(e.heading), math.sin(e.heading)]) - e.p.length / 2


def _in_view(w, a):
    """Is the actor visible from our roof, or is a building in the way?"""
    walls = w.map.wall_segments()
    walls = walls[0] if isinstance(walls, tuple) else walls
    o, p = w.ego.pos, a.out()["pos"]
    near = walls[np.hypot(*((walls[:, :2] + walls[:, 2:4]) / 2 - (o + p) / 2).T) < np.hypot(*(p - o)) + 60]
    side = lambda a, b, c: (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    u, v = near[:, :2], near[:, 2:4]
    return not ((side(o, p, u) * side(o, p, v) < 0) & (side(u, v, o) * side(u, v, p) < 0)).any()


def _can_stop(v, room, vlead=0.0, blead=0.0):
    """Could the perfect driver stop within `room` (plus whatever the one ahead still travels)?"""
    extra = vlead**2 / (2 * blead) if blead else (1e9 if vlead > 0 and vlead >= v else 0.0)
    if vlead > 0 and not blead and vlead < v:              # a slower one at constant speed: match its speed
        return (v - vlead) * REACTION + (v - vlead)**2 / (2 * BRAKE) < room
    return v * REACTION + v * v / (2 * BRAKE) < room + extra


def _pick(k, lo, hi, salt=0):
    """A distance, speed, ... for variant k: random, but the same every time."""
    return float(np.random.default_rng([k, salt]).uniform(lo, hi))


def _street_world(k):
    rm = _map()
    st = _streets(8)
    ln = st[int(_pick(k, 0, len(st), 1))]
    w = StagedWorld(rm, seed=k)
    seq = _onward(rm, ln.id)
    pts, _, _ = path_ahead(rm, seq, 0.0, 400.0)
    return rm, w, seq, pts


# ---------------------------------------------------------------------------------------------- the cases
def walk_out(k, size=PED, speed=1.6, dists=(10, 34), hidden=False, stop_mid=False, n=1):
    rm, w, seq, pts = _street_world(k)
    trig = _pick(k, *dists)
    side = -1 if hidden or k % 2 == 0 else 1
    start = max(1.6, speed * (trig + 1.0) / V)              # so that they reach the middle of the lane as we do
    info = {}

    def script(a, w, dt):
        g = _gap(w, a)
        if a.vlat == 0 and not info.get(a.id) and g < trig:
            info[a.id] = True
            info.setdefault("ok", _can_stop(w.ego.speed, g))
            a.vlat = -side * speed
        if stop_mid and info.get(a.id) and abs(a.lat) < 0.3:
            a.vlat = 0.0                                    # freezes in the middle of our lane, then goes on
            info["frozen"] = info.get("frozen", 0.0) + dt
            if info["frozen"] > 4.0:
                a.vlat = -side * speed
                a.lat = -side * 0.31
    for i in range(n):
        w.staged.append(Actor(900 + i, "ped", size, pts, 70.0 + 0.9 * i, lat=side * (start + 0.7 * (i % 3)), script=script))
    if hidden:                                              # a van parked at the kerb blocks the view
        w.staged.append(Actor(950, "car", (5.6, 2.0, 2.3), pts, 70.0 - 3.6, lat=-2.9))
    r = _run(w, seq, V)
    return dict(r, avoidable=info.get("ok", True), started=bool(info), trigger=trig)


def child_runs_out(k):
    return walk_out(k, CHILD, 2.8, dists=(10, 34))


def hidden_by_van(k):
    return walk_out(k, PED, 1.5, dists=(9, 32), hidden=True)


def freezes_in_lane(k):
    return walk_out(k, PED, 1.3, dists=(11, 38), stop_mid=True)


def group_crossing(k):
    return walk_out(k, PED, 1.2, dists=(11, 40), n=6)


def stalled_vehicle(k):
    rm, w, seq, pts = _street_world(k)
    size, turned = [(CAR, 0.0), (TRUCK, 0.0), (CAR, 0.6), (BIKE, 1.4), (CAR, 1.5), (TRUCK, 0.2)][k % 6]
    a = Actor(900, "car", size, pts, 85.0, heading=turned)
    w.staged.append(a)
    r = _run(w, seq, V, t_end=18.0)
    return dict(r, avoidable=True, started=True)


def go_round(k):
    """A car has broken down on a street with several lanes, others keep streaming past: do not touch anyone, and
    do not wait for ever either."""
    rm = _map()
    st = [l for l in _streets(40) if l.left >= 0 and l.length > 85.0][:10]
    ln = st[int(_pick(k, 0, len(st), 1))]
    w = StagedWorld(rm, seed=k)
    seq = _onward(rm, ln.id)
    pts, _, _ = path_ahead(rm, seq, 0.0, 400.0)
    size, turned = [(CAR, 0.0), (TRUCK, 0.0), (CAR, 0.3), (CAR, 0.0)][k % 4]
    a = Actor(900, "car", size, pts, _pick(k, 55.0, 0.6 * ln.length, 3), heading=turned)
    w.staged.append(a)
    left = path_ahead(rm, _onward(rm, ln.left), 0.0, 400.0)[0]
    v = _pick(k, 6.0, 10.0, 5)

    def join(b, w, dt):                                     # comes into the picture once it is on the street
        if b.wait > 0:
            b.wait -= dt
            if b.wait <= 0:
                b.v, b.s = v, 0.0
    for i in range(int(_pick(k, 0, 5, 6))):
        b = Actor(910 + i, "car", CAR, left, -500.0 - 20 * i, script=join)
        b.wait = 0.05 + (i + 1) * _pick(k, 2.0, 5.0, 10 + i)
        w.staged.append(b)
    past = lambda w: _gap(w, a) < -a.size[0] - w.ego.p.length
    r = _run(w, seq, V, t_end=90.0, until=past)
    done = bool(past(w))
    return dict(r, contact=r["contact"] or not done, what=r["what"] or (None if done else "never got past"),
                avoidable=True, started=True, time=round(w.t, 1))


def lead_brakes_hard(k):
    rm, w, seq, pts = _street_world(k)
    head, b, info = _pick(k, 5, 24), _pick(k, 5.0, 7.5, 2), {}

    def script(a, w, dt):
        if a.s > 60.0 or info:
            info.setdefault("ok", _can_stop(w.ego.speed, _gap(w, a) - a.size[0] / 2, a.v, b))
            a.v = max(0.0, a.v - b * dt)
    w.staged.append(Actor(900, "car", CAR, pts, 5.0 + 4.6 + head, V, script=script))
    r = _run(w, seq, V, t_end=15.0)
    return dict(r, avoidable=info.get("ok", True), started=bool(info), trigger=head)


def cut_in(k):
    """Pulls out of a parking space (or squeezes in) right in front of us, slower than we are."""
    rm, w, seq, pts = _street_world(k)
    d, vc, info = _pick(k, 3, 24), _pick(k, 3.0, 7.0, 2), {}

    def script(a, w, dt):
        g = _gap(w, a) - a.size[0] / 2
        if not info and g < d:
            info["ok"] = _could_avoid_cut_in(w.ego.speed, g, vc)
        if info:
            a.v = min(vc, a.v + 2.5 * dt)
            a.vlat = 1.4 if a.lat < -0.1 else 0.0
    w.staged.append(Actor(900, "car", CAR, pts, 65.0, lat=-3.1, script=script))
    r = _run(w, seq, V, t_end=16.0)
    return dict(r, avoidable=info.get("ok", True), started=bool(info), trigger=d)


def _could_avoid_cut_in(v, gap, vc):
    """The perfect driver against this very manoeuvre: from 0 to vc at 2.5 m/s2, in our way after 0.9 s."""
    t, x, u, y = 0.0, 0.0, 0.0, gap
    while t < 8.0:
        t += 0.02
        if t > REACTION:
            v = max(0.0, v - BRAKE * 0.02)
        u = min(vc, u + 2.5 * 0.02)
        x, y = x + v * 0.02, y + u * 0.02
        if t > 0.9 and y - x < 0.0:
            return x - y > CAR[0] + LEXUS_ES350.length                    # already past it when it reaches our lane
        if v <= u:
            break
    return True


def slow_cyclist(k):
    rm, w, seq, pts = _street_world(k)
    w.staged.append(Actor(900, "car", BIKE, pts, 45.0, _pick(k, 2.5, 5.0), lat=_pick(k, -0.8, 0.4, 2)))
    r = _run(w, seq, V, t_end=18.0)
    return dict(r, avoidable=True, started=True)


def _crossings():
    """(our signal lane, our straight connector, their lane, their connector, arc s of the conflict on both)."""
    rm, out, seen = _map(), [], set()
    for ln in rm.lanes:
        if ln.kind != "lane" or ln.control != "signal" or ln.length < 50 or ln.node in seen:
            continue
        for c in ln.succ:
            cn = rm.lanes[c]
            if cn.turn != "S":
                continue
            for o in cn.conflicts:
                on = rm.lanes[o]
                pl = rm.lanes[on.pred[0]]
                if on.turn != "S" or pl.control != "signal" or pl.phase == ln.phase or pl.length < 45:
                    continue
                d = np.hypot(cn.pts[:, None, 0] - on.pts[None, :, 0], cn.pts[:, None, 1] - on.pts[None, :, 1])
                i, j = np.unravel_index(np.argmin(d), d.shape)
                if d[i, j] < 1.0:
                    out.append((ln.id, c, pl.id, o, float(cn.s[i]), float(on.s[j])))
                    seen.add(ln.node)
                    break
            if ln.node in seen:
                break
    return out


def red_light_runner(k):
    """We have green; someone crosses on red at 25-30 mph, timed to meet us in the middle."""
    rm = _map()
    X = _crossings()
    me, conn, theirs, oconn, s_me, s_o = X[int(_pick(k, 0, len(X), 1))]
    w = StagedWorld(rm, seed=k)
    ln, pl = rm.lanes[me], rm.lanes[theirs]
    while not (signal_state(rm, me, w.t) == "G" and signal_state(rm, me, w.t - 0.05) != "G"):
        w.t += 0.05                                         # start as our light turns green
    vr, lead, info = _pick(k, 10.0, 14.0), _pick(k, -0.4, 0.4, 2), {}
    pts, _, _ = path_ahead(rm, [theirs, oconn, rm.lanes[oconn].succ[0]], 0.0, 300.0)
    s_x = pl.length + s_o                                   # where they cross our path

    def script(a, w, dt):
        e = w.ego
        p, _ = rm.lanes[conn].at(s_me)
        g = float((p - e.pos) @ [math.cos(e.heading), math.sin(e.heading)])
        if not info:
            t_us = g / max(e.speed, 1.0) + lead
            if g < 45 and s_x - vr * t_us > 1.0:            # they appear at a distance that makes it a collision course
                a.s, a.v = s_x - vr * t_us, vr
                info["on"] = True
            else:
                a.s = 0.5
        if info and "ok" not in info and a.s < s_x and _in_view(w, a):
            info["ok"] = _can_stop(e.speed, g - e.p.length / 2 - 1.5)
        if a.s > a.ss[-1] - 6:
            a.v = 0.0
    w.staged.append(Actor(900, "car", CAR, pts, 0.5, script=script))
    r = _run(w, [me, conn, rm.lanes[conn].succ[0]], 9.0, s0=max(5.0, ln.length - 60.0), t_end=14.0)
    return dict(r, avoidable=info.get("ok", False), started=bool(info), trigger=vr)


CASES = dict(jaywalker=walk_out, child_runs_out=child_runs_out, hidden_by_van=hidden_by_van,
             freezes_in_lane=freezes_in_lane, group_crossing=group_crossing, stalled_vehicle=stalled_vehicle, go_round=go_round,
             lead_brakes_hard=lead_brakes_hard, cut_in=cut_in, slow_cyclist=slow_cyclist,
             red_light_runner=red_light_runner)


def _one(job):
    global BLIND
    name, k = job
    BLIND = True
    control = CASES[name](k)
    BLIND = False
    return dict(CASES[name](k), case=name, k=k, blind_crashes=control["contact"], blind_speed=control["impact_speed"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16, help="variants per case")
    ap.add_argument("--first", type=int, default=0, help="first variant number")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--only", nargs="*", default=list(CASES))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        R = list(pool.map(_one, [(c, k) for k in range(a.first, a.first + a.n) for c in a.only]))
    by = defaultdict(list)
    for r in R:
        by[r["case"]].append(r)
    print(f"{'case':18s} avoidable: passed   not avoidable: contact at m/s (approached at {V:.1f})")
    R = [r for r in R if r["blind_crashes"] or r["contact"]]
    for c in a.only:
        real = [r for r in by[c] if r["blind_crashes"] or r["contact"]]
        av = [r for r in real if r["avoidable"]]
        un = [r for r in real if not r["avoidable"]]
        print(f"{c:18s} {sum(not r['contact'] for r in av):3d}/{len(av):<3d}"
              f"  failed: {[(r['k'], r['impact_speed']) for r in av if r['contact']]}"
              f"  hopeless: {[(r['k'], r['impact_speed']) if r['contact'] else 'avoided' for r in un]}"
              f"  not dangerous, left out: {len(by[c]) - len(real)}")
    av = [r for r in R if r["avoidable"]]
    print(f"total avoidable: {sum(not r['contact'] for r in av)}/{len(av)}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(R, f, indent=1, default=float)


if __name__ == "__main__":
    main()
