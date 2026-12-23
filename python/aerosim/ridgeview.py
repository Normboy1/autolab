"""Offline fixed-wing flight adapter for the Ridgeview simulation.

An adapter is a callable from FlightSample to Guidance. Sim time is paused
during a call. No vendor SDK, networking, sensors or real actuators are used.
"""
from dataclasses import dataclass
from importlib import import_module
import math

import aerosim


@dataclass(frozen=True)
class FlightSample:
    sequence: int
    time_s: float
    position_ned_m: tuple
    velocity_ned_mps: tuple
    attitude_wxyz: tuple
    airspeed_mps: float
    agl_m: float
    waypoint_index: int
    waypoint_ned_m: tuple
    reference_altitude_m: float
    cruise_mps: float


@dataclass(frozen=True)
class Guidance:
    sequence: int
    heading_deg: float       # clockwise from north
    airspeed_mps: float
    altitude_m: float        # up from local datum, NOT height above ground


def lake_circuit(sample):
    """Example local adapter. Keep the mission pilot's terrain-aware altitude."""
    n, e, _ = sample.position_ned_m
    north, east, _ = sample.waypoint_ned_m
    course = math.degrees(math.atan2(east-e, north-n)) % 360
    return Guidance(sample.sequence, course, sample.cruise_mps, sample.reference_altitude_m)


def load_adapter(spec):
    """Load a trusted Python callable explicitly selected by the local operator."""
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError("Expected module:callable")
    policy = getattr(import_module(module), name)
    if not callable(policy):
        raise TypeError("Adapter must be callable")
    return policy


def validate(cmd, sample):
    if not isinstance(cmd, Guidance):
        raise TypeError("Expected Guidance")
    if type(cmd.sequence) is not int or cmd.sequence != sample.sequence:
        raise ValueError("Stale or mismatched sequence")
    if not all(math.isfinite(value) and not isinstance(value, bool)
               for value in (cmd.heading_deg, cmd.airspeed_mps, cmd.altitude_m)):
        raise ValueError("Non-finite or invalid command")
    if not 0 <= cmd.heading_deg < 360:
        raise ValueError("Heading outside [0, 360)")
    if not 20 <= cmd.airspeed_mps <= 31:
        raise ValueError("Airspeed outside lab range")
    if not sample.reference_altitude_m - 0.01 <= cmd.altitude_m <= 650:
        raise ValueError("Altitude outside lab range")


class RidgeviewFlight:
    """Advance a single fixed-wing scenario in lockstep, with per-tick fallback."""

    def __init__(self, adapter=lake_circuit, scenario="scenarios/ridgeview_lab.json"):
        self.sim = aerosim.Simulation()
        self.sim.load_scenario(str(scenario))
        if self.sim.num_vehicles != 1 or self.sim.vehicle_type(0) != "fixed_wing" or not self.sim.has_terrain:
            raise ValueError("Expected one fixed wing over terrain")
        self.adapter = adapter
        self.mission = self.sim.mission(0)
        if not self.mission["waypoints"]:
            raise ValueError("The flight requires a waypoint mission")
        self.pilot = aerosim.WaypointPilot.from_mission(self.sim, 0)
        self.steps = round(0.2/self.sim.dt)
        if self.steps < 1 or not math.isclose(self.steps*self.sim.dt, 0.2):
            raise ValueError("Physics rate must be a multiple of 5 Hz")
        self.sequence = 0
        self.faults = []

    def step(self):
        sim = self.sim
        st = sim.state(0)
        if st["crashed"]:
            raise RuntimeError("Flight has ended")
        # Advance the reference pilot even when a custom adapter is in use.
        # If the command is malformed, its current setpoint remains active.
        self.pilot.update(sim, 0)
        i = self.pilot.current
        sample = FlightSample(self.sequence, sim.time, tuple(st["position"]), tuple(st["velocity"]),
                              tuple(st["quaternion"]), st["airspeed"], st["agl"], i,
                              tuple(self.mission["waypoints"][i]), self.pilot.commanded_altitude,
                              self.mission["speed"])
        try:
            cmd = self.adapter(sample)
            validate(cmd, sample)
            sim.set_setpoint(0, heading=math.radians(cmd.heading_deg),
                             airspeed=float(cmd.airspeed_mps), altitude=float(cmd.altitude_m))
        except Exception as exc:  # Third-party adapter errors are recorded and visible to the caller.
            self.faults.append({"sequence": self.sequence, "time_s": sim.time,
                                "error": f"{type(exc).__name__}: {exc}"})
            cmd = None
        sim.step(self.steps)
        self.sequence += 1
        return sample, cmd
