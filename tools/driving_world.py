#!/usr/bin/env python3
"""Write a generated driving city as an environment file (for the headless runner and the
Unreal app) plus a JSON of its lane graph:

    PYTHONPATH=python python3 tools/driving_world.py --seed 0

-> data/arenas/driving_city.json   objects (buildings, trees, signal poles) and ground paint
-> data/driving/city_lanes.json    lanes, turn connectors, intersections and signal timing

The Gymnasium envs build a fresh city every episode from aerosim.driving.city.City and do not
need these files; they are here so other tools can load one fixed city.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from aerosim.driving.city import City  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    a = ap.parse_args()
    c = City(seed=a.seed)
    arena = c.arena()
    arena["name"] = "Driving city"
    arena["description"] = (f"Generated city (aerosim.driving.city, seed {a.seed}): 4 x 4 signalised grid, avenues with two "
                            "lanes each way, sidewalks, rounded kerbs, crosswalks, parks, street trees. Ground paint holds "
                            "the road markings; traffic and signal lamps are added at run time.")
    os.makedirs(os.path.join(a.out, "arenas"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "driving"), exist_ok=True)
    with open(os.path.join(a.out, "arenas", "driving_city.json"), "w") as f:
        json.dump(arena, f, separators=(",", ":"))
    lanes = {"seed": a.seed, "lane_width": 3.5,
             "lanes": [{"id": L.id, "heading": L.heading, "street": L.street, "index": L.index, "lanes": L.lanes,
                        "speed_limit": L.speed_limit, "points": L.path.p.round(3).tolist(), "from": list(L.start_node),
                        "to": list(L.end_node), "next": L.out} for L in c.lanes],
             "connectors": [{"id": k.id, "node": list(k.node), "turn": k.turn, "from_lane": k.from_lane, "to_lane": k.to_lane,
                             "points": k.path.p.round(3).tolist()} for k in c.connectors],
             "intersections": [{"node": list(n), "center": I.center.round(3).tolist(), "signal": I.signal,
                                "phase_offset_s": round(I.offset, 2)} for n, I in c.nodes.items()],
             "signal_plan": {"green_s": c.plan.g, "yellow_s": c.plan.y, "all_red_s": c.plan.r,
                             "phases": ["north-south", "east-west"]}}
    with open(os.path.join(a.out, "driving", "city_lanes.json"), "w") as f:
        json.dump(lanes, f, separators=(",", ":"))
    print(f"{len(arena['objects'])} objects, {len(arena['paint'])} paint polygons, {len(c.lanes)} lanes, "
          f"{len(c.connectors)} connectors")


if __name__ == "__main__":
    main()
