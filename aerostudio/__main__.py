"""AeroStudio command line.

    python -m aerostudio validate m1 [--skip-cfd] [--procs N]
    python -m aerostudio runs [--solver NAME]
    python -m aerostudio isa ALTITUDE_M
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser(prog="aerostudio")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("milestone", choices=["m1"])
    v.add_argument("--skip-cfd", action="store_true")
    v.add_argument("--procs", type=int, default=6)
    r = sub.add_parser("runs")
    r.add_argument("--solver")
    i = sub.add_parser("isa")
    i.add_argument("h", type=float)
    a = ap.parse_args()
    if a.cmd == "validate":
        from .validation.m1 import run_m1
        checks = run_m1(skip_cfd=a.skip_cfd, procs=a.procs)
        raise SystemExit(0 if all(c.passed for c in checks) else 1)
    if a.cmd == "runs":
        from .catalog import Catalog
        for row in Catalog().runs(a.solver):
            print(json.dumps(row, default=str))
    if a.cmd == "isa":
        from .atmosphere import isa
        print(isa(a.h))


if __name__ == "__main__":
    main()
