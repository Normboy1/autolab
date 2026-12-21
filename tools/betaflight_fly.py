#!/usr/bin/env python3
"""Fly a lab quad with real Betaflight firmware in the loop: take off, hold a height, roll and
pitch a little, land. Prints what Betaflight did and writes a CSV log.

    python3 tools/betaflight_fly.py --elf path/to/betaflight_SITL.elf [--vehicle vehicles/x500.json]

Build the firmware first (docs/betaflight.md). The firmware is Betaflight's (GPL-3.0) and is not
part of the lab. Runs in real time: 30 s or so, most of it Betaflight calibrating its barometer.
"""
import argparse
import csv
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import aerosim                                    # noqa: E402
from aerosim import betaflight as bf              # noqa: E402


def fly(elf, vehicle="vehicles/x500.json", workdir=None, height=2.0, log_csv=None, firmware="4.5", quiet=False):
    workdir = workdir or tempfile.mkdtemp(prefix="bf_sitl_")
    sitl = bf.BetaflightSitl(elf, workdir, log=os.path.join(workdir, "sitl.log"))
    sitl.start(configure=not os.path.exists(os.path.join(workdir, "eeprom.bin")))
    sim = aerosim.Simulation()
    sim.load_scenario_json(json.dumps({"name": "betaflight", "mode": "general",
                                       "vehicles": [{"config": vehicle, "name": "quad", "position": [0, 0, 0]}]}))
    cfg = json.load(open(os.path.join(aerosim.data_dir(), vehicle)))
    hover = bf.BetaflightLink.hover_throttle(cfg["mass"], cfg["prop"]["max_thrust"], len(cfg.get("rotors", [0] * 4)))
    link = bf.BetaflightLink(sim, firmware=firmware)
    rows, report = [], {"hover_throttle": round(hover, 3)}
    say = (lambda *a: None) if quiet else print

    def log():
        st = sim.state(0)
        rows.append([round(sim.time, 3), *np.round(st["position"], 3), *np.round(np.degrees(st["euler"]), 2),
                     *np.round(np.degrees(st["imu_gyro"]), 1), *np.round(link.motors, 3)])

    def fly_for(seconds, target_z, level=True, sticks=(0.0, 0.0, 0.0), until=None):
        """Height hold on throttle; attitude hold in acro by turning angle error into rate sticks."""
        end = sim.time + seconds
        while sim.time < end and not (until and until()):
            st = sim.state(0)
            z, vz = st["position"][2], st["velocity"][2]
            thr = hover + 0.12 * (z - target_z) + 0.10 * vz          # NED: z below target -> more throttle
            roll, pitch, yaw = sticks
            if level:
                e = st["euler"]
                p, q, r = -4.0 * e[0], -4.0 * e[1], 0.0
                roll, pitch, yaw = bf.BetaflightLink.rates_to_sticks(p, q, r)
            link.rc(roll=roll, pitch=pitch, yaw=yaw, throttle=float(np.clip(thr, 0.1, 0.95)), arm=True)
            link.step()
            if int(round(sim.time / sim.dt)) % 10 == 0:
                log()

    try:
        report["armed"] = link.arm()                  # waits out boot and sensor calibration
        if not report["armed"]:
            report["arming_blocked_by"] = link.status[1] if link.status else None
            return report
        say("armed; taking off")
        fly_for(4.0, -height)
        st = sim.state(0)
        report["hold_height_m"] = round(-st["position"][2], 2)
        report["hold_tilt_deg"] = round(float(np.degrees(np.abs(st["euler"][:2]).max())), 2)
        for name, sticks, axis, sign in (("roll", (0.1, 0, 0), 0, 1), ("pitch", (0, 0.1, 0), 1, -1)):
            rates = []
            end = sim.time + 0.5
            while sim.time < end:
                fly_for(sim.dt, -height, level=False, sticks=sticks)
                rates.append(sim.state(0)["imu_gyro"][axis])
            got = float(np.degrees(np.mean(rates[len(rates) // 2:])))
            want = sign * 0.1 * bf.MAX_RATE_DPS[axis]
            report[f"{name}_rate_dps"] = {"commanded": round(want, 1), "flown": round(got, 1)}
            say(f"{name}: stick 0.1 -> {got:.0f} deg/s (rates say {want:.0f})")
            fly_for(2.0, -height)
        fly_for(6.0, -0.05, until=lambda: sim.state(0)["on_ground"])   # descend and touch down
        link.rc(throttle=0.0, arm=False)               # disarm on touchdown, as a pilot would
        end = sim.time + 1.0
        while sim.time < end:
            link.step()
            if int(round(sim.time / sim.dt)) % 10 == 0:
                log()
        report["landed"] = bool(sim.state(0)["on_ground"]) and not link.armed
        report["replies"], report["missed"] = link.replies, link.missed
        return report
    finally:
        link.close()
        sitl.stop()
        if log_csv and rows:
            with open(log_csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "x", "y", "z", "roll_deg", "pitch_deg", "yaw_deg", "p_dps", "q_dps", "r_dps",
                            "m1", "m2", "m3", "m4"])
                w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--elf", default=os.environ.get("AEROSIM_BETAFLIGHT_SITL"), help="betaflight_SITL.elf")
    ap.add_argument("--vehicle", default="vehicles/x500.json")
    ap.add_argument("--firmware", default="4.5", choices=["4.5", "4.4"])
    ap.add_argument("--workdir", help="folder for the firmware's eeprom.bin (kept between runs)")
    ap.add_argument("--height", type=float, default=2.0)
    ap.add_argument("--csv", default="betaflight_flight.csv")
    a = ap.parse_args()
    if not a.elf:
        ap.error("give --elf or set AEROSIM_BETAFLIGHT_SITL")
    print(json.dumps(fly(a.elf, a.vehicle, a.workdir, a.height, a.csv, a.firmware), indent=2))


if __name__ == "__main__":
    main()
