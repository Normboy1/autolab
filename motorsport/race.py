"""A race of autonomous cars on a real circuit, on the sliding car model.

    python -m motorsport.race                    # one car alone on every circuit, against real F1 laps
    python -m motorsport.race --cars 8 --laps 5  # races: overtakes, contacts, cars off the track
"""
from __future__ import annotations

import argparse
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from .driver import Circuit, Driver, Other
from .dynamics import CAR_2022, LENGTH, WIDTH, RaceCar
from .track import NAMES
from .vehicle import Car

DT, PLAN_EVERY, CONTROL_EVERY = 0.005, 8, 2                 # 200 Hz physics, 100 Hz control, 25 Hz decisions
OUT = Path(__file__).resolve().parents[1] / "runs" / "motorsport"
WET_LOSS = 0.35                                             # share of grip lost on a fully wet track
PUSH = 0.95                                                 # share of the grip the driver plans to use
# Fastest 2022 qualifying laps in the dry [s], from FastF1 (see validation.py)
REAL_2022 = {"Catalunya": 78.750, "Budapest": 77.377, "Suzuka": 89.304, "Austin": 94.356, "Sakhir": 90.558, "Spielberg": 64.984,
             "MexicoCity": 77.775, "SaoPaulo": 70.881, "Monza": 80.161, "Spa": 103.665}


class Entry:
    def __init__(self, i, driver):
        self.i, self.d = i, driver
        self.laps, self.best, self.last, self.finish = [], None, None, None
        self.line_time, self.off, self.off_count = None, False, 0
        self.steer = self.fx = 0.0
        self.s, self.n = driver.s, driver.n                 # where the car really is: for scoring, not for the driver


class Race:
    """Standing start, `laps` laps. The quickest cars start at the back, so there is something to overtake."""

    def __init__(self, circuit, cars=8, laps=3, seed=0, push=PUSH, flying=False, rain_at=None):
        rnd = random.Random(seed)
        self.c, self.laps, self.t, self.k = circuit, laps, 0.0, 0
        self.contacts, self.passes, self._touch, self.entries = 0, 0, set(), []
        self.rain_at, self.raining, self.wet = rain_at, False, 0.0
        base = replace(Car(), **CAR_2022, rho=density(circuit.name))
        for i in range(cars):
            late = i / max(1, cars - 1)
            car = base if cars == 1 else replace(base, power=base.power * (0.95 + 0.08 * late + rnd.uniform(-.01, .01)))
            p = push if cars == 1 else push - 0.09 * (1 - late) + rnd.uniform(-.01, .0)
            d = Driver(circuit, RaceCar(car), p, rnd.random(), base)
            if flying:
                d.place(-30.0, 0.0, d.planned(-30.0))
            else:
                s = -8.0 - 9.0 * i
                n = (-1 if i % 2 else 1) * 3.0
                wr, wl = circuit.at(circuit.wr, s), circuit.at(circuit.wl, s)
                mid = (wl - wr) / 2                          # the grid sits in the middle of the road
                d.place(s, max(1.6 - wr, min(wl - 1.6, mid + n)) if cars > 1 else 0.0)
            self.entries.append(Entry(i, d))
        self.order = [e.i for e in self.entries]
        self.hold = 0.0 if flying else 2.0                  # lights out after two seconds

    def step(self):
        es = self.entries
        if self.rain_at is not None and self.t >= self.rain_at:
            self.raining, self.rain_at = True, None
        self.wet = min(1.0, self.wet + DT / 25) if self.raining else max(0.0, self.wet - DT / 60)
        surface = 1 - WET_LOSS * self.wet
        if self.k % PLAN_EVERY == 0:
            for e in es:
                near = [Other(math.remainder(o.s - e.s, self.c.L), o.n, o.d.rc.st.vx) for o in es if o is not e]
                e.d.plan([Other(*t) for t in e.d.lookout.update(
                    e.d.nav.st.vx, {o.i: (math.remainder(o.s - e.s, self.c.L), o.n, o.d.rc.st.vx, e.n) for o in es if o is not e},
                    DT * PLAN_EVERY).values() if t[0] > -12])
                v = e.d.rc.st.vx
                tow = max((1 - o.ds / 60 for o in near if 4 < o.ds < 60 and abs(o.n - e.n) < 1.5), default=0.0)
                # the 2022 rule: within a second of the car in front, on a straight, the rear wing may open
                e.d.drs = e.d.straight and v > 50 and self.t > 30 and self.wet < 0.1 and any(-2 < o.ds < v for o in near)
                e.d.rc.tow = 0.3 * tow + 0.18 * e.d.drs     # slipstream and DRS both cut drag
        for e in es:
            if self.k % CONTROL_EVERY == 0:
                e.d.sense(DT * CONTROL_EVERY, self.raining)
                e.steer, e.fx = e.d.control(DT * CONTROL_EVERY)
                if self.t < self.hold:
                    e.fx = 0.0
            s0, e.d.rc.surface = e.s, surface
            e.d.rc.step(e.steer, e.fx, DT, e.d.front)
            e.s, e.n = self.c.locate(e.d.rc.st.x, e.d.rc.st.y, e.s)
            lap0, lap1 = math.floor(s0 / self.c.L), math.floor(e.s / self.c.L)
            if lap1 > lap0:
                now = self.t + DT * ((lap1 * self.c.L - s0) / max(e.s - s0, 1e-9))
                if e.line_time is not None:
                    e.last = now - e.line_time
                    e.laps.append(e.last)
                    e.best = min(e.laps)
                    if len(e.laps) >= self.laps and e.finish is None:
                        e.finish = now
                e.line_time = now if lap1 >= 0 else None
            off = e.n > self.c.at(self.c.wl, e.s) or -e.n > self.c.at(self.c.wr, e.s)   # centre of the car over the edge
            e.off_count += off and not e.off
            e.off = off
        if self.k % 10 == 0:
            self._watch()
        self.t += DT
        self.k += 1

    def _watch(self):
        es = self.entries
        for a in es:
            for b in es[a.i + 1:]:
                ds = math.remainder(a.s - b.s, self.c.L)
                hit = abs(ds) < LENGTH and abs(a.n - b.n) < WIDTH
                pair = (a.i, b.i)
                if hit and pair not in self._touch:
                    self.contacts += 1
                    self._touch.add(pair)
                elif not hit and (abs(ds) > LENGTH + 2 or abs(a.n - b.n) > WIDTH + 0.5):
                    self._touch.discard(pair)
        # finished cars keep their place; a pass counts once it is a car length clear
        now = sorted(es, key=lambda e: (e.finish is None, e.finish if e.finish is not None else -e.s))
        order = [e.i for e in now]
        if order != self.order:
            rank = {i: p for p, i in enumerate(self.order)}
            clear = True
            for p, i in enumerate(order):
                for j in order[p + 1:]:
                    if rank[i] > rank[j] and es[i].finish is None and es[i].s - es[j].s < LENGTH:
                        clear = False
            if clear:
                self.passes += sum(rank[i] > rank[j] for p, i in enumerate(order) for j in order[p + 1:])
                self.order = order

    def snapshot(self):
        """Everything the viewer draws, in race order. `sees` and `grip` are what the car itself believes."""
        cars, lead, gap, front = [], self.entries[self.order[0]], 0.0, None
        for i in self.order:
            e = self.entries[i]
            d, st = e.d, e.d.rc.st
            if e.finish and lead.finish:
                gap = e.finish - lead.finish
            elif front:                                     # added up car by car, so the list always reads in order
                gap += max(0.0, front.s - e.s) / max(st.vx, 15)
            front = e
            slip = max(abs(st.steer - math.atan2(st.vy + d.rc.a * st.r, max(st.vx, 6))), abs(math.atan2(st.vy - d.rc.b * st.r, max(st.vx, 6))))
            cars.append(dict(i=i, x=round(st.x, 2), y=round(st.y, 2), h=round(st.psi, 4), v=round(st.vx, 1), st=round(st.steer, 3), fx=round(st.fx),
                             ax=round(st.ax, 1), ay=round(st.ay, 1), s=round(e.s, 1), n=round(e.n, 2), lane=round(d.lane, 2), goal=round(d.goal, 2),
                             lap=max(0, math.floor(e.s / self.c.L)) + 1, gap=round(gap, 2), best=e.best and round(e.best, 3), done=e.finish is not None,
                             why=d.why, drs=d.drs, grip=round(d.grip.value, 2), slip=round(slip, 3), sees=sorted(d.lookout.tracks)))
        return dict(t=round(self.t, 3), hold=self.hold, laps=self.laps, passes=self.passes, contacts=self.contacts, over=self.done,
                    wet=round(self.wet, 2), raining=self.raining, surface=round(1 - WET_LOSS * self.wet, 2), cars=cars)

    @property
    def done(self):
        return all(e.finish is not None for e in self.entries)


def density(name):
    from aerostudio.atmosphere import isa

    from .telemetry import ALTITUDE
    return float(isa(ALTITUDE.get(name, 0.0)).rho)


def solo(name, push=PUSH, laps=2, rain_at=None):
    c = Circuit.load(name)
    r = Race(c, cars=1, laps=laps, push=push, flying=True, rain_at=rain_at)
    e, worst = r.entries[0], 0.0
    while not r.done and r.t < 600:
        r.step()
        worst = max(worst, abs(e.n))
    ideal = c.L and _ideal(c, e.d.rc.car)
    return dict(track=name, lap=e.best, ideal=ideal, off=e.off_count, drift=worst, finished=r.done)


def _ideal(c, car):
    from .dynamics import AxleCar
    from .lapsim import simulate
    return simulate(AxleCar(**car.as_dict()), c.s, c.kappa_np).lap_time


def contest(job):
    name, cars, laps, seed, rain = job
    r = Race(Circuit.load(name), cars, laps, seed, rain_at=rain)
    while not r.done and r.t < 240 * laps:
        r.step()
    return dict(track=name, seed=seed, passes=r.passes, contacts=r.contacts, off=sum(e.off_count for e in r.entries),
                finished=sum(e.finish is not None for e in r.entries), cars=cars, winner_grid=r.order[0] + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cars", type=int, default=1)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--rain", action="store_true", help="it starts to rain during the race")
    ap.add_argument("--rain-at", type=float, default=60.0, help="when the rain starts [s]")
    ap.add_argument("--push", type=float, default=PUSH)
    ap.add_argument("--tracks", nargs="*", default=NAMES)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        if a.cars == 1:
            n = len(a.tracks)
            rows = list(pool.map(solo, a.tracks, [a.push] * n, [4 if a.rain else 2] * n, [a.rain_at if a.rain else None] * n))
            for r in rows:
                r["real"] = REAL_2022.get(r["track"])
                print(f"{r['track']:14} lap {r['lap'] or 0:7.2f}  theory {r['ideal']:7.2f}  "
                      + (f"real F1 {r['real']:7.2f} ({100 * (r['lap'] / r['real'] - 1):+5.1f}%)" if r["real"] and r["lap"] else " " * 24)
                      + f"  off {r['off']}  most off line {r['drift']:.2f} m", flush=True)
            (OUT / "driver.json").write_text(json.dumps(rows, indent=1))
        else:
            rows = list(pool.map(contest, [(t, a.cars, a.laps, s, a.rain_at if a.rain else None) for t in a.tracks for s in range(a.first_seed, a.first_seed + a.seeds)]))
            for r in rows:
                print(f"{r['track']:14} seed {r['seed']}  finished {r['finished']}/{r['cars']}  overtakes {r['passes']:3}  contacts {r['contacts']}  off track {r['off']}")
            print(f"{len(rows)} races, {sum(r['passes'] for r in rows)} overtakes, {sum(r['contacts'] for r in rows)} contacts, "
                  f"{sum(r['off'] for r in rows)} times off the track, {sum(r['finished'] for r in rows)}/{sum(r['cars'] for r in rows)} finished")
            (OUT / "races.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
