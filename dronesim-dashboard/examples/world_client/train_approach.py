"""Train a speed policy in isolated simulations. Optionally fly it in a running world."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flightsim.world.client import WorldClient
from flightsim.world.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("runs/approach.json"))
    parser.add_argument("--fly", metavar="VEHICLE", help="also launch a simulator vehicle after training")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    if args.candidates < 1:
        parser.error("--candidates must be positive")

    results = {}
    for update in train(args.candidates, args.seed):
        results.update(update)
        if "scores" in update:
            scores = update["scores"]
            name = "baseline" if len(scores) == 1 else f"policy {len(scores) - 1}"
            print(f"{name:<12} mean reward {scores[-1]:.2f}")

    for name, result in zip(("baseline", "trained"), results["validation"]):
        print(f"Crosswind test, {name}  {result['status']}  {result['score']} points  {result['elapsed']} s")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results["best"], indent=2) + "\n")
    print(f"Saved {args.out}")

    if args.fly:
        client = WorldClient(args.url, token=os.environ.get("FLIGHTSIM_TOKEN"))
        client.call("vehicle.route", name=args.fly, waypoints=[[16, 9, 5]], speed=8, policy=results["best"])
        print(f"Sent route to {args.fly} in {args.url}")


if __name__ == "__main__":
    main()
