"""Bring your own drone: build a vehicle file from a spec sheet, thrust-stand data or a URDF,
validate it, and fly it anywhere the lab flies a vehicle (open world, race tracks, training).

    from aerosim.vehicles import build, check, load_vehicle
    v = build("my_drone.yaml")                 # -> vehicle dict (the data/vehicles/*.json format)
    report = check(v)                          # derived numbers + warnings
    path = save(v, "data/vehicles/my_drone.json")

See docs/custom_drones.md and tools/my_drone.py.
"""
from .builder import FRAMES, build, frame_rotors, load_spec, save, template  # noqa: F401
from .check import check, flight_check, format_report  # noqa: F401
from .resolve import load_vehicle, resolve_vehicle  # noqa: F401
