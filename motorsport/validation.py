"""Lap-time simulation against real F1 qualifying laps.

    python -m motorsport.validation [--year 2022]

Calibration: power, drag area, downforce area and tyre grip are fitted to ONE lap (Spain, fastest
qualifying lap), on its speed trace. Validation: with those parameters frozen, every other circuit is
predicted and scored on lap time and speed-trace RMS. Monza and Spa are reported apart: teams run
low-downforce wings there, which a single fixed set-up cannot represent (a known limit, not a bug).

Writes runs/motorsport/validation.json and runs/motorsport/plots/*.png.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .lapsim import simulate
from .raceline import min_curvature
from .telemetry import ALTITUDE, EVENTS, best_shift, fastest_qualifying_lap, on_grid
from .track import Track
from .vehicle import Car

OUT = Path(__file__).resolve().parents[1] / "runs" / "motorsport"
CALIBRATION = "Catalunya"
LOW_DOWNFORCE = {"Monza", "Spa"}
FIT = ("power", "cda", "cla", "mu0", "load_sens")


def air_density(track):
    """ISA density at the circuit altitude (aerostudio.atmosphere, validated V-ISA-1). The engine's power
    loss at altitude is not modelled (turbocharged: the hybrid units hold most of it)."""
    from aerostudio.atmosphere import isa
    return float(isa(ALTITUDE.get(track, 0.0)).rho)


def prepare(track):
    t = Track.load(track)
    line = min_curvature(t).line
    s = line.resample(2.0)
    return line, s, line.curvature(s)


def compare(car, prep, lap, shift=None):
    line, s, k = prep
    res = simulate(car, s, k)
    u, vt = on_grid(lap)
    vs = np.interp(u * line.length, s, res.v_kph, period=line.length)
    if shift is None:
        shift = best_shift(vs, vt)
    vs = np.roll(vs, shift)
    return res, u, vs, vt, shift


def calibrate(prep, lap, rho):
    car0 = Car(rho=rho)
    _, _, _, _, shift = compare(car0, prep, lap)
    x0 = np.array([getattr(car0, f) for f in FIT])
    scale = np.array([1e5, 1.0, 1.0, 1.0, 1.0])

    def resid(x):
        car = replace(car0, **dict(zip(FIT, x * scale)))
        res, _, vs, vt, _ = compare(car, prep, lap, shift)
        # speed trace [km/h] plus lap time [s] weighted like ~10 trace points
        return np.concatenate([vs - vt, [3.0 * (res.lap_time - lap.lap_time)]])

    lo = np.array([3e5, 0.6, 1.5, 1.2, 0.0]) / scale
    hi = np.array([9e5, 2.0, 9.0, 3.5, 0.4]) / scale
    sol = least_squares(resid, x0 / scale, bounds=(lo, hi), diff_step=1e-3)
    return replace(car0, **dict(zip(FIT, sol.x * scale))), shift


def run(year=2022):
    OUT.mkdir(parents=True, exist_ok=True)
    preps, laps, rows = {}, {}, []
    for tr in EVENTS:
        try:
            laps[tr] = fastest_qualifying_lap(tr, year)
            preps[tr] = prepare(tr)
        except Exception as e:                                   # missing session or data
            print(f"skip {tr}: {e}")
    car, _ = calibrate(preps[CALIBRATION], laps[CALIBRATION], air_density(CALIBRATION))
    print("calibrated on", CALIBRATION, {f: round(getattr(car, f), 4) for f in FIT})
    for tr, lap in laps.items():
        res, u, vs, vt, shift = compare(replace(car, rho=air_density(tr)), preps[tr], lap)
        role = ("calibration" if tr == CALIBRATION else f"excluded: wet ({lap.compound.lower()})" if lap.wet
                else "held out, low-downforce track" if tr in LOW_DOWNFORCE else "held out")
        rows.append({"track": tr, "role": role, "driver": lap.driver, "real_s": lap.lap_time, "sim_s": res.lap_time,
                     "err_pct": 100 * (res.lap_time / lap.lap_time - 1), "rms_kph": float(np.sqrt(np.mean((vs - vt) ** 2))),
                     "corr": float(np.corrcoef(vs, vt)[0, 1]), "vmax_real": float(vt.max()), "vmax_sim": float(vs.max()),
                     "vmin_real": float(vt.min()), "vmin_sim": float(vs.min()), "compound": lap.compound,
                     "rho": air_density(tr)})
        _plot(tr, u, vs, vt, rows[-1], year)
    held = [r for r in rows if r["role"] == "held out"]
    summary = {"year": year, "car": car.as_dict(), "calibration": CALIBRATION, "rows": rows,
               "held_out_mean_abs_err_pct": float(np.mean([abs(r["err_pct"]) for r in held])) if held else None,
               "held_out_mean_rms_kph": float(np.mean([r["rms_kph"] for r in held])) if held else None}
    (OUT / "validation.json").write_text(json.dumps(summary, indent=2))
    print(f"{'track':12} {'role':30} {'real':>8} {'sim':>8} {'err':>7} {'RMS':>6} {'corr':>6} {'vmax r/s':>11} {'vmin r/s':>11}")
    for r in rows:
        print(f"{r['track']:12} {r['role']:30} {r['real_s']:8.3f} {r['sim_s']:8.3f} {r['err_pct']:+6.2f}% {r['rms_kph']:6.1f} "
              f"{r['corr']:6.3f} {r['vmax_real']:5.0f}/{r['vmax_sim']:<5.0f} {r['vmin_real']:5.0f}/{r['vmin_sim']:<5.0f}")
    if held:
        print(f"held-out mean |lap-time error| {summary['held_out_mean_abs_err_pct']:.2f} %, mean speed RMS {summary['held_out_mean_rms_kph']:.1f} km/h")
    return summary


def _plot(track, u, vs, vt, row, year):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = OUT / "plots"
    d.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(u, vt, "k-", lw=1.2, label=f"{row['driver']} {year} qualifying (FastF1)")
    ax.plot(u, vs, "-", color="#d62728", lw=1.2, label="AutoLab QSS lap sim")
    ax.set_xlabel("lap fraction")
    ax.set_ylabel("speed [km/h]")
    ax.set_title(f"{track} ({row['role']}): real {row['real_s']:.3f} s, sim {row['sim_s']:.3f} s "
                 f"({row['err_pct']:+.2f} %), speed RMS {row['rms_kph']:.1f} km/h")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(d / f"{track}_{year}.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2022)
    run(ap.parse_args().year)
