#!/usr/bin/env python3
"""Bring your own drone: describe it, build it, check it, fly it, train on it.

    python tools/my_drone.py new my_hex --frame hex_x          # writes my_hex.yaml: fill in your parts
    python tools/my_drone.py build my_hex.yaml                 # -> data/vehicles/my_hex.json + report
    python tools/my_drone.py check my_hex                      # numbers + a flight test in the open world
    python tools/my_drone.py list                              # the drones the lab knows
    python tools/my_drone.py from-urdf robot.urdf --prop-in 10 --cells 4    # quick build from a URDF

Inputs (any mix, see docs/custom_drones.md): a spec sheet (YAML / JSON), thrust-stand data
(thrust_test: in the spec), a URDF (urdf: in the spec, or from-urdf), or a full vehicle file.
Once built, the name works everywhere a vehicle is taken (--vehicle my_hex): the open-world
trainer (train_open_world.py), the racing controllers, the tuner and the benchmarks.

Python scripts need PYTHONPATH=python (or pip install -e .).
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))
os.environ.setdefault("AEROSIM_DATA", os.path.join(ROOT, "data"))


def cmd_new(a):
    from aerosim.vehicles import FRAMES, template
    if a.frame not in FRAMES:
        sys.exit(f"frame: one of {', '.join(FRAMES)}")
    path = a.out or f"{a.name}.yaml"
    if os.path.exists(path) and not a.force:
        sys.exit(f"{path} exists (--force to overwrite)")
    with open(path, "w") as f:
        f.write(template(a.name, a.frame))
    print(f"wrote {path}: fill in what you know, then  python tools/my_drone.py build {path}")


def _report(v, fly, weather):
    from aerosim.vehicles import check, flight_check, format_report
    rep = check(v)
    fl = None
    if fly and not rep["errors"]:
        print("flying the check in the open world...", flush=True)
        fl = flight_check(v, weather=weather)
    print(format_report(rep, fl))
    return rep, fl


def cmd_build(a):
    from aerosim.vehicles import build, save
    v = build(a.spec)
    out = a.out or os.path.join(ROOT, "data", "vehicles", f"{v['name']}.json")
    save(v, out)
    print(f"wrote {os.path.relpath(out, ROOT) if out.startswith(ROOT) else out}  (sources: "
          + ", ".join(f"{k} <- {s}" for k, s in v["source"].items()) + ")")
    rep, fl = _report(v, not a.no_fly, a.weather)
    if rep["errors"] or (fl and fl.get("result") != "PASS"):
        sys.exit(1)
    print(f"\nuse it:  --vehicle {v['name']}   (e.g. python tools/train_open_world.py --vehicle {v['name']})")


def cmd_from_urdf(a):
    spec = {"name": a.name or os.path.splitext(os.path.basename(a.urdf))[0], "urdf": os.path.abspath(a.urdf)}
    if a.prop_in:
        spec["prop"] = {"diameter_in": a.prop_in, **({"pitch_in": a.pitch_in} if a.pitch_in else {})}
    if a.cells:
        spec["battery"] = {"cells": a.cells, **({"capacity_mah": a.mah} if a.mah else {})}
    if a.kv:
        spec["motor"] = {"kv": a.kv}
    if a.mass_g:
        spec["mass_g"] = a.mass_g
        spec["urdf_mass"] = False
    a.spec = spec
    cmd_build(a)


def cmd_check(a):
    _report(a.vehicle, not a.no_fly, a.weather)


def cmd_list(a):
    for p in sorted(glob.glob(os.path.join(ROOT, "data", "vehicles", "*.json")) +
                    glob.glob(os.path.join(ROOT, "data", "vehicles", "examples", "*.yaml"))):
        try:
            if p.endswith(".json"):
                d = json.load(open(p))
                kind = d.get("type", "?")
                n = len(d.get("rotors", [])) or (4 if kind == "multirotor" else 0)
                desc = f"{kind}{f', {n} rotors' if n else ''}, {d.get('mass', '?')} kg"
            else:
                desc = "example spec sheet (build it)"
        except Exception as e:
            desc = f"unreadable: {e}"
        print(f"  {os.path.relpath(p, os.path.join(ROOT, 'data', 'vehicles')):38s} {desc}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n".join(__doc__.splitlines()[2:]))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("new", help="write a spec-sheet template")
    p.add_argument("name")
    p.add_argument("--frame", default="quad_x")
    p.add_argument("--out")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_new)
    for name, fn in (("build", cmd_build), ("from-urdf", cmd_from_urdf)):
        p = sub.add_parser(name, help="build a vehicle file and check it" if name == "build" else "build straight from a URDF")
        if name == "build":
            p.add_argument("spec", help="spec sheet (.yaml / .json)")
        else:
            p.add_argument("urdf")
            p.add_argument("--name")
            p.add_argument("--prop-in", type=float, help="prop diameter, inches")
            p.add_argument("--pitch-in", type=float)
            p.add_argument("--cells", type=int)
            p.add_argument("--mah", type=float)
            p.add_argument("--kv", type=float, help="motor KV (if the URDF has no Gazebo motor plugins)")
            p.add_argument("--mass-g", type=float, help="all-up mass, if the URDF's inertials do not add up to it")
        p.add_argument("--out", help="vehicle file to write (default data/vehicles/<name>.json)")
        p.add_argument("--no-fly", action="store_true", help="skip the flight test")
        p.add_argument("--weather", default="calm")
        p.set_defaults(fn=fn)
    p = sub.add_parser("check", help="report + flight test for any vehicle (name, file, spec sheet, URDF)")
    p.add_argument("vehicle")
    p.add_argument("--no-fly", action="store_true")
    p.add_argument("--weather", default="calm", help="calm, breezy, windy, ... (the scenario presets)")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("list", help="the drones in data/vehicles")
    p.set_defaults(fn=cmd_list)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
