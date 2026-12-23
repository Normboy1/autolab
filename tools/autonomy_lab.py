"""Build the city braking study and Ridgeview replay with embedded data and graphics.

    PYTHONPATH=python python tools/autonomy_lab.py
    PYTHONPATH=python python tools/autonomy_lab.py --reuse-city --adapter my_adapter:decide
"""
import argparse
import base64
from pathlib import Path

from portfolio import flight


ROOT = Path(__file__).with_name("portfolio")


def publish(out):
    def data(filename):
        # Keep even adapter-generated strings inert inside script tags.
        return (out / filename).read_text().replace("<", r"\u003c")

    vendor = ROOT / "vendor"
    three = base64.b64encode((vendor / "three.module.min.js").read_bytes()).decode("ascii")
    html = (ROOT / "viewer.html").read_text()
    html = html.replace("/* CSS */", (ROOT / "viewer.css").read_text())
    html = html.replace("/* RENDER */", (ROOT / "ridge.js").read_text())
    html = html.replace("/* PLAYER */", (ROOT / "viewer.js").read_text())
    html = html.replace("THREE_MODULE", "data:text/javascript;base64,"+three)
    html = html.replace("THREE_LICENSE", (vendor / "THREE-LICENSE").read_text())
    html = html.replace("CITY_DATA", data("city.json")).replace("FLIGHT_DATA", data("flight.json"))
    (out / "index.html").write_text(html)
    print(out / "index.html")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("previews/environments/lab"))
    p.add_argument("--adapter", default="aerosim.ridgeview:lake_circuit", help="trusted module:callable")
    p.add_argument("--duration", type=float, default=480., help="maximum simulated flight time, seconds")
    p.add_argument("--start-seed", type=int, default=100)
    p.add_argument("--cities", type=int, default=20)
    p.add_argument("--demo-seed", type=int, default=5)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--reuse-city", action="store_true", help="keep the existing city recordings and trials")
    mode.add_argument("--flight-only", action="store_true", help="export flight.json without running the benchmark")
    args = p.parse_args()
    if not 0.2 <= args.duration <= 3600:
        p.error("Choose a duration between 0.2 and 3600 s")
    if args.reuse_city and not (args.out / "city.json").is_file():
        p.error("Generate city.json with a full run first")
    seeds = range(args.start_seed, args.start_seed+args.cities)
    if not args.flight_only and not args.reuse_city:
        if args.cities < 1 or args.start_seed < 0 or args.demo_seed < 0 or args.demo_seed in seeds:
            p.error("Use positive city count and separate nonnegative evaluation and replay seeds")
        from portfolio.city import collect
        collect(args.out, seeds, args.demo_seed)
    flight.collect(args.out, args.adapter, args.duration)
    if not args.flight_only:
        publish(args.out)


if __name__ == "__main__":
    main()
