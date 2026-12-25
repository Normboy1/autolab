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

    @property
    def dist(self):
        return self.d.s


class Race:
    """Standing start, `laps` laps. The quickest cars start at the back, so there is something to overtake."""

    def __init__(self, circuit, cars=8, laps=3, seed=0, push=PUSH, flying=False):
        rnd = random.Random(seed)
        self.c, self.laps, self.t, self.k = circuit, laps, 0.0, 0
        self.contacts, self.passes, self._touch, self.entries = 0, 0, set(), []
        base = replace(Car(), **CAR_2022, rho=density(circuit.name))
        for i in range(cars):
            late = i / max(1, cars - 1)
            car = base if cars == 1 else replace(base, power=base.power * (0.95 + 0.08 * late + rnd.uniform(-.01, .01)))
            p = push if cars == 1 else push - 0.09 * (1 - late) + rnd.uniform(-.01, .0)
            d = Driver(circuit, RaceCar(car), p)
            if flying:
                d.place(-30.0, 0.0, circuit.at(d.v_plan, -30.0))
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
        if self.k % PLAN_EVERY == 0:
            for e in es:
                near = []
                for o in es:
                    if o is not e:
                        ds = math.remainder(o.d.s - e.d.s, self.c.L)
                        if -12 < ds < 110:
                            near.append(Other(ds, o.d.n, o.d.rc.st.vx))
                e.d.plan(near)
                v = e.d.rc.st.vx
                tow = max((1 - o.ds / 60 for o in near if 4 < o.ds < 60 and abs(o.n - e.d.n) < 1.5), default=0.0)
                # the 2022 rule: within a second of the car in front, on a straight, the rear wing may open
                e.d.drs = e.d.straight and v > 50 and self.t > 30 and any(-2 < o.ds < v for o in near)
                e.d.rc.tow = 0.3 * tow + 0.18 * e.d.drs     # slipstream and DRS both cut drag
        for e in es:
            if self.k % CONTROL_EVERY == 0:
                e.steer, e.fx = e.d.control(DT * CONTROL_EVERY)
                if self.t < self.hold:
                    e.fx = 0.0
            s0 = e.d.s
            e.d.rc.step(e.steer, e.fx, DT, e.d.front)
            e.d.locate()
            lap0, lap1 = math.floor(s0 / self.c.L), math.floor(e.d.s / self.c.L)
            if lap1 > lap0:
                now = self.t + DT * ((lap1 * self.c.L - s0) / max(e.d.s - s0, 1e-9))
                if e.line_time is not None:
                    e.last = now - e.line_time
                    e.laps.append(e.last)
                    e.best = min(e.laps)
                    if len(e.laps) >= self.laps and e.finish is None:
                        e.finish = now
                e.line_time = now if lap1 >= 0 else None
            off = e.d.n > self.c.at(self.c.wl, e.d.s) or -e.d.n > self.c.at(self.c.wr, e.d.s)   # centre of the car over the edge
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
                ds = math.remainder(a.d.s - b.d.s, self.c.L)
                hit = abs(ds) < LENGTH and abs(a.d.n - b.d.n) < WIDTH
                pair = (a.i, b.i)
                if hit and pair not in self._touch:
                    self.contacts += 1
                    self._touch.add(pair)
                elif not hit and (abs(ds) > LENGTH + 2 or abs(a.d.n - b.d.n) > WIDTH + 0.5):
                    self._touch.discard(pair)
        # finished cars keep their place; a pass counts once it is a car length clear
        now = sorted(es, key=lambda e: (e.finish is None, e.finish if e.finish is not None else -e.d.s))
        order = [e.i for e in now]
        if order != self.order:
            rank = {i: p for p, i in enumerate(self.order)}
            clear = True
            for p, i in enumerate(order):
                for j in order[p + 1:]:
                    if rank[i] > rank[j] and es[i].finish is None and es[i].d.s - es[j].d.s < LENGTH:
                        clear = False
            if clear:
                self.passes += sum(rank[i] > rank[j] for p, i in enumerate(order) for j in order[p + 1:])
                self.order = order

    @property
    def done(self):
        return all(e.finish is not None for e in self.entries)


def density(name):
    from aerostudio.atmosphere import isa

    from .telemetry import ALTITUDE
    return float(isa(ALTITUDE.get(name, 0.0)).rho)


def solo(name, push=PUSH, laps=2):
    c = Circuit.load(name)
    r = Race(c, cars=1, laps=laps, push=push, flying=True)
    e, worst = r.entries[0], 0.0
    while not r.done and r.t < 600:
        r.step()
        worst = max(worst, abs(e.d.n))
    ideal = c.L and _ideal(c, e.d.rc.car)
    return dict(track=name, lap=e.best, ideal=ideal, off=e.off_count, drift=worst, finished=r.done)


def _ideal(c, car):
    from .dynamics import AxleCar
    from .lapsim import simulate
    return simulate(AxleCar(**car.as_dict()), c.s, c.kappa_np).lap_time


def contest(job):
    name, cars, laps, seed = job
    r = Race(Circuit.load(name), cars, laps, seed)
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
    ap.add_argument("--push", type=float, default=PUSH)
    ap.add_argument("--tracks", nargs="*", default=NAMES)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        if a.cars == 1:
            rows = list(pool.map(solo, a.tracks, [a.push] * len(a.tracks)))
            for r in rows:
                r["real"] = REAL_2022.get(r["track"])
                print(f"{r['track']:14} lap {r['lap'] or 0:7.2f}  theory {r['ideal']:7.2f}  "
                      + (f"real F1 {r['real']:7.2f} ({100 * (r['lap'] / r['real'] - 1):+5.1f}%)" if r["real"] and r["lap"] else " " * 24)
                      + f"  off {r['off']}  most off line {r['drift']:.2f} m", flush=True)
            (OUT / "driver.json").write_text(json.dumps(rows, indent=1))
        else:
            rows = list(pool.map(contest, [(t, a.cars, a.laps, s) for t in a.tracks for s in range(a.first_seed, a.first_seed + a.seeds)]))
            for r in rows:
                print(f"{r['track']:14} seed {r['seed']}  finished {r['finished']}/{r['cars']}  overtakes {r['passes']:3}  contacts {r['contacts']}  off track {r['off']}")
            print(f"{len(rows)} races, {sum(r['passes'] for r in rows)} overtakes, {sum(r['contacts'] for r in rows)} contacts, "
                  f"{sum(r['off'] for r in rows)} times off the track, {sum(r['finished'] for r in rows)}/{sum(r['cars'] for r in rows)} finished")
            (OUT / "races.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
