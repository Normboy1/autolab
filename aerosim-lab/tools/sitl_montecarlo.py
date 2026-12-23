"""Monte-Carlo flight tests: the same mission on many randomised Storks (aerosim.fdm.randomize).

    PYTHONPATH=python .venv/bin/python tools/sitl_montecarlo.py --airframe stork_vtol --n 10 --speedup 3

Each run draws an aircraft (mass, CG, aero, props, motors, battery, servos), weather and sensor noise,
then ArduPlane SITL flies the flight-test mission. Writes runs/sitl_montecarlo/<airframe>/report.json.
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import sitl_flight_test as ft  # noqa: E402

from aerosim.fdm.randomize import sample, write_parm  # noqa: E402
from aerosim.fdm.sitl import StorkSITL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--airframe", default="stork_vtol", choices=["stork_vtol", "stork"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--speedup", type=float, default=3.0)
    ap.add_argument("--tag", default="", help="suffix for the output folder (keeps earlier reports)")
    ap.add_argument("--instance", type=int, default=0, help="SITL instance (ports +10 I), to run batches side by side")
    a = ap.parse_args()
    root = os.path.join(ROOT, "runs", "sitl_montecarlo", a.airframe + (f"_{a.tag}" if a.tag else ""))
    os.makedirs(root, exist_ok=True)
    rows = []
    for i in range(a.n):
        seed = a.seed0 + i
        fdm, wind, sim = sample(seed, a.strength)
        out = os.path.join(root, f"run_{seed}")
        os.makedirs(out, exist_ok=True)
        json.dump({"fdm": fdm, "wind": wind, "sim": sim}, open(os.path.join(out, "draw.json"), "w"), indent=1)
        parm = write_parm(sim, os.path.join(out, "sim_noise.parm"))
        print(f"\n=== run {i + 1}/{a.n} seed {seed}: mass x{fdm['mass_scale']:.3f} CG {fdm['cg_shift_m'][0] * 1000:+.0f} mm "
              f"drag x{fdm['aero_scale']['CD']:.2f} thrust x{fdm['prop_thrust_scale']:.2f} wind {wind['w20']:.1f} m/s "
              f"from {wind['direction_deg']:.0f} turb x{wind['intensity']:.2f} gusts {wind['gust_max']:.1f} m/s", flush=True)
        sitl = StorkSITL(a.airframe, seed=seed, params=fdm, wind=wind, extra_parm=parm, speedup=a.speedup,
                         workdir=os.path.join(out, "sitl"), instance=a.instance)
        sitl.start()
        args = SimpleNamespace(airframe=a.airframe, weather=f"random{seed}", timeout=900 / a.speedup + 60)
        try:
            ft.run(sitl, args, out)
        except SystemExit as ex:
            print("run failed:", ex)
        finally:
            sitl.stop()
        try:
            s = json.load(open(os.path.join(out, "summary.json")))
        except OSError:
            s = {"crashed": None, "landed_and_disarmed": False}
        s.update(seed=seed, mass_scale=fdm["mass_scale"], cg_mm=fdm["cg_shift_m"][0] * 1000, drag=fdm["aero_scale"]["CD"],
                 thrust=fdm["prop_thrust_scale"], wind=wind["w20"], gust=wind["gust_max"])
        s.pop("events", None)
        rows.append(s)
        json.dump(rows, open(os.path.join(root, "report.json"), "w"), indent=1)
    ok = [r for r in rows if r.get("landed_and_disarmed") and not r.get("crashed")]
    print(f"\n{len(ok)}/{len(rows)} flights completed and landed")
    for r in rows:
        print(f"seed {r['seed']}: {'OK ' if r in ok else 'FAIL'} mass x{r['mass_scale']:.2f} cg {r['cg_mm']:+.0f}mm drag x{r['drag']:.2f} "
              f"thrust x{r['thrust']:.2f} wind {r['wind']:.1f} gust {r['gust']:.1f} | landing err {r.get('landing_error_m')} m, "
              f"max bank {r.get('max_bank_deg')}, battery {r.get('battery_used_mAh')} mAh, ekf {r.get('ekf_horizontal_error_m')}")


if __name__ == "__main__":
    main()
