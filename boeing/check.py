"""Test flights: fly flight software through scenarios and judge it on the aircraft's true state.

    .venv/bin/python -m boeing.check [--fsw boeing/my_fsw.py] [--only engine_out]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from .aircraft import MMO, VMO_KT, B767

DT, FSW_EVERY = 0.01, 2                          # physics 100 Hz, flight software 50 Hz
HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(HERE, "fsw.py")
ROOT_DIR = os.path.dirname(HERE)


def load_fsw(path=REFERENCE):
    """A fresh FlightSoftware from a file, re-read each time so edits take effect."""
    path = os.path.abspath(path)
    name = "boeing._user_fsw"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode, old = True, sys.dont_write_bytecode
    try:
        with open(path) as fh:                                   # compile the source directly: never a stale cache
            exec(compile(fh.read(), path, "exec"), mod.__dict__)
    finally:
        sys.dont_write_bytecode = old
    return mod.FlightSoftware()


# name: (what it tests, aircraft, targets, events [(time, "fault" or target name, value)], seconds, tolerances over the last 30 s)
BASE = {"alt_ft": 100, "speed_kt": 6, "heading_deg": 2, "max_bank": 32, "g": (0.5, 1.6)}
SCENARIOS = {
    "cruise": ("hold 35 000 ft, Mach 0.80, in light turbulence", dict(alt_ft=35000, cas_kt=272, turbulence=0.8),
               dict(alt_ft=35000, speed_kt=272, heading_deg=0), [], 180, {}),
    "climb": ("climb from 10 000 to 14 000 ft", dict(alt_ft=10000, cas_kt=250), dict(alt_ft=14000, speed_kt=250, heading_deg=0), [], 240, {}),
    "descend_slow": ("descend 3000 ft and slow down by 30 kt", dict(alt_ft=12000, cas_kt=270), dict(alt_ft=9000, speed_kt=240, heading_deg=0), [], 260, {}),
    "turn": ("turn right 120 degrees", dict(alt_ft=20000, cas_kt=280), dict(alt_ft=20000, speed_kt=280, heading_deg=120), [], 200, {}),
    "approach": ("slow to 150 kt with flaps 20", dict(alt_ft=4000, cas_kt=210, mass=110_000), dict(alt_ft=4000, speed_kt=150, heading_deg=0, flaps=20), [], 200, {}),
    "engine_out": ("left engine fails while climbing", dict(alt_ft=5000, cas_kt=230), dict(alt_ft=8000, speed_kt=230, heading_deg=0),
                   [(30, "fault", "engine_left")], 300, {"heading_deg": 3, "speed_kt": 10, "max_bank": 25}),
    "bad_airspeed": ("one airspeed sensor sticks, then slow down", dict(alt_ft=15000, cas_kt=290), dict(alt_ft=15000, speed_kt=290, heading_deg=0),
                     [(20, "fault", "airspeed_1"), (30, "speed_kt", 250)], 200, {}),
    "bad_aoa": ("one angle-of-attack vane sticks high", dict(alt_ft=5000, cas_kt=230), dict(alt_ft=7000, speed_kt=230, heading_deg=0),
                [(20, "fault", "aoa_1")], 200, {}),
}


def fly(name, fsw_path=REFERENCE, seed=1, trace=None):
    """-> {"name", "passed", "problems", ...worst errors}"""
    _, plane, targets, events, seconds, tol = SCENARIOS[name]
    tol, targets, events = {**BASE, **tol}, dict(targets), list(events)
    sim, problems = B767(seed=seed, **plane), []
    worst = {"alt_ft": 0.0, "speed_kt": 0.0, "heading_deg": 0.0}
    bank, g_lo, g_hi, over = 0.0, 9.0, -9.0, False
    try:
        fsw, cmd = load_fsw(fsw_path), None
        for k in range(int(seconds / DT)):
            while events and sim.t >= events[0][0]:
                _, what, value = events.pop(0)
                sim.faults.add(value) if what == "fault" else targets.__setitem__(what, value)
            if k % FSW_EVERY == 0:
                cmd = fsw.step(sim.sensors(), dict(targets), DT * FSW_EVERY)
            sim.step(cmd, DT)
            if k % 20 == 0:
                s = sim.truth()
                if trace is not None:
                    trace.append(s)
                bank, g_lo, g_hi = max(bank, abs(s["roll_deg"])), min(g_lo, s["nz"]), max(g_hi, s["nz"])
                over = over or s["cas_kt"] > VMO_KT + 5 or s["mach"] > MMO + 0.01
                if sim.t > seconds - 30:
                    e = {"alt_ft": s["alt_ft"] - targets["alt_ft"], "speed_kt": s["cas_kt"] - targets["speed_kt"],
                         "heading_deg": (s["heading_deg"] - targets["heading_deg"] + 180) % 360 - 180}
                    worst = {x: max(worst[x], abs(e[x])) for x in worst}
            if sim.crashed:
                problems.append(f"{sim.crashed} at {sim.t:.0f} s")
                break
    except Exception as e:                                       # flight software that crashes has failed, not the test tool
        problems.append(f"flight software error: {type(e).__name__}: {e}")
    if not problems:
        units = {"alt_ft": ("altitude", "ft"), "speed_kt": ("speed", "kt"), "heading_deg": ("heading", "deg")}
        problems += [f"{units[x][0]} off by {worst[x]:.0f} {units[x][1]} (limit {tol[x]})" for x in worst if worst[x] > tol[x]]
        if bank > tol["max_bank"]:
            problems.append(f"banked {bank:.0f} deg (limit {tol['max_bank']})")
        if g_lo < tol["g"][0] or g_hi > tol["g"][1]:
            problems.append(f"{g_lo:.2f} to {g_hi:.2f} g (limits {tol['g'][0]} to {tol['g'][1]})")
        if over:
            problems.append("flew faster than the airframe limit")
    return {"name": name, "passed": not problems, "problems": problems, **worst, "bank": bank, "g": (g_lo, g_hi)}


def main():
    ap = argparse.ArgumentParser(description="Fly flight software through the 767 test flights")
    ap.add_argument("--fsw", default=REFERENCE)
    ap.add_argument("--only", choices=SCENARIOS)
    a = ap.parse_args()
    names = [a.only] if a.only else list(SCENARIOS)
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as ex:
        res = list(ex.map(fly, names, [a.fsw] * len(names)))
    for r in res:
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['name']:<13} {SCENARIOS[r['name']][0]}")
        for p in r["problems"]:
            print(f"      - {p}")
    print(f"\n{sum(r['passed'] for r in res)}/{len(res)} passed")
    sys.exit(0 if all(r["passed"] for r in res) else 1)


if __name__ == "__main__":
    main()
