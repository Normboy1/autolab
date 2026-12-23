"""Export the simulated flight, terrain and placed objects for a self-contained replay."""
import json
from dataclasses import asdict

import numpy as np

from aerosim.ridgeview import RidgeviewFlight, load_adapter


def collect(directory, adapter, duration):
    flight = RidgeviewFlight(load_adapter(adapter))
    sim = flight.sim
    frames = []
    status = "time limit"
    for _ in range(round(5*duration)):
        sample, cmd = flight.step()
        frame = asdict(sample)
        frame["command"] = asdict(cmd) if cmd else None
        frames.append(frame)
        if sim.state(0)["crashed"]:
            status = "crashed"
            break
        if len(frames) > 1 and frames[-2]["waypoint_index"] > sample.waypoint_index:
            status = "circuit complete"
            break
    info = sim.terrain_info()
    grid = sim.terrain_grid(step=2)
    terrain = dict(size=info["size"], water=info["water_level"], count=len(grid["north"]),
                   elevation=np.round(grid["ground"], 2).ravel().tolist(),
                   surface=grid["surface"].ravel().tolist(), variant=grid["variant"].ravel().tolist())
    structures = [dict(center=o["center"].tolist(), size=o["size"].tolist(), rgb=o["color"].tolist(),
                       q=o["quaternion"]) for o in sim.scene_objects()]
    result = dict(adapter=adapter, status=status, model="Aerosonde", frames=frames, faults=flight.faults,
                  mission=flight.mission, terrain=terrain, structures=structures)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "flight.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
    print(f"Ridgeview {status} at {frames[-1]['time_s']:.1f} s, {len(flight.faults)} fallback samples")
    return result
