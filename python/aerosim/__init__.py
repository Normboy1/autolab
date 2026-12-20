"""AeroSim Lab: Python interface to the shared simulation engine.

    import aerosim
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/racing_aigp.json")
    pilot = aerosim.GatePilot(cruise_speed=7.0)
    while not sim.race_stats()["finished"]:
        pilot.update(sim, 0)
        sim.step(1)

Coordinates are NED (north, east, down) in metres; angles in radians unless a
name ends in ``_deg``.  See docs/python.md.
"""

from ._core import (  # noqa: F401
    GatePilot, GcsLink, Px4Bridge, Simulation, WaypointPilot, data_dir, surface_color, track_json)

__all__ = ["Simulation", "GatePilot", "WaypointPilot", "Px4Bridge", "GcsLink", "data_dir", "surface_color", "track_json", "run_race"]
__version__ = "0.1.0"


def run_race(scenario="scenarios/racing_aigp.json", cruise_speed=7.0, gate_speed=4.5, max_time=180.0):
    """Fly a racing scenario with the reference autopilot; returns (sim, race_stats)."""
    sim = Simulation()
    sim.load_scenario(scenario)
    pilot = GatePilot(cruise_speed=cruise_speed, gate_speed=gate_speed)
    n = int(max_time / sim.dt)
    for _ in range(n):
        pilot.update(sim, 0)
        sim.step(1)
        st = sim.race_stats(0)
        if st["finished"] or st["dnf"]:
            break
    return sim, sim.race_stats(0)
