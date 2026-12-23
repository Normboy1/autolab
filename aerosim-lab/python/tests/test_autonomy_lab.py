"""Closed-loop driving comparisons and the simulation-only fixed-wing adapter."""
import dataclasses
import math

import numpy as np
import pytest

from aerosim.driving.benchmark import BrakePlanner, clearance, run_case, setup
from aerosim.driving.env import CityDrivingEnv
from aerosim.ridgeview import Guidance, RidgeviewFlight, lake_circuit, load_adapter, validate


def test_reset_preserves_randomized_wet_grip():
    env = CityDrivingEnv(cameras=(), lidar=False, n_cars=0, n_pedestrians=0)
    for weather, wet in [("rain", 1.), ("clear", 0.)]:
        env.reset(seed=11, options={"weather": weather})
        assert env.car.wet == wet


def test_lead_integrates_scripted_braking_once():
    env, lead, _, _ = setup("braking", 5, True)
    env.scenario["brake_at"] = 0.
    speed = lead.v
    env.step([0., 0.])
    assert speed - lead.v == pytest.approx(7.5*env.dt)
    for _ in range(45):
        env.step([0., -1.])
    assert lead.v == 0.


def test_braking_only_uses_xy_and_wheel_speed():
    planner = BrakePlanner("predictive", 10.)
    for i in range(6):
        xy = np.array([[26.-i, 3.3-i*0.16+d] for d in (-0.09, 0., 0.09)])
        decision = planner.update(xy, 10.)
    assert decision.reason == "Forecast crossing"
    assert decision.acceleration < 0
    assert BrakePlanner("reactive", 10.).update(xy, 10.).reason == "Cruise"


def test_crossing_clearance_uses_pedestrian_orientation():
    env, pedestrian, _, _ = setup("crossing", 5, True)
    car = env.car
    # The pedestrian's width faces the bumper at a perpendicular crossing.
    distance = 1.0 + (car.spec.length + pedestrian.width) / 2
    pedestrian.n = car.n + distance * math.cos(car.yaw)
    pedestrian.e = car.e + distance * math.sin(car.yaw)
    assert clearance(car, pedestrian) == pytest.approx(1.)
    env.close()


def test_paired_study_reproducible_with_independent_controls():
    first = run_case("crossing", 5, True, "predictive")
    assert run_case("crossing", 5, True, "predictive") == first
    baseline = run_case("crossing", 5, True, "reactive")
    assert baseline["entry_mps"] == first["entry_mps"]
    assert baseline["contact"] and first["success"]
    assert first["first_brake_s"] < baseline["first_brake_s"]
    for control in ("waiting", "clear"):
        result = run_case(control, 5, True, "predictive")
        assert result["success"] and result["first_brake_s"] is None


def test_ridgeview_adapts_full_circuit():
    run = RidgeviewFlight(load_adapter("aerosim.ridgeview:lake_circuit"))
    waypoints = set()
    for i in range(2150):
        sample, command = run.step()
        assert sample.time_s == pytest.approx(0.2*i)
        assert command is not None and sample.agl_m > 100
        waypoints.add(sample.waypoint_index)
        if i > 0 and sample.waypoint_index == 0 and len(waypoints) > 1:
            break
    assert len(waypoints) == len(run.mission["waypoints"]) and sample.waypoint_index == 0
    assert not run.faults and not run.sim.state(0)["crashed"]


def test_adapter_failure_uses_current_mission_and_recovers():
    def policy(sample):
        if sample.sequence == 0:
            raise RuntimeError("adapter unavailable")
        if sample.sequence == 1:
            return Guidance(0, 90, 25, 300)
        return lake_circuit(sample)

    run = RidgeviewFlight(policy)
    reference = RidgeviewFlight()
    for _ in range(2):
        sample, cmd = run.step()
        reference.step()
        assert cmd is None
        np.testing.assert_allclose(run.sim.state(0)["position"], reference.sim.state(0)["position"])
    assert len(run.faults) == 2
    sample, cmd = run.step()
    assert cmd.sequence == 2
    for bad in (dict(heading_deg=360), dict(airspeed_mps=math.nan), dict(altitude_m=0),
                dict(altitude_m=900), dict(airspeed_mps=35), dict(sequence=1)):
        with pytest.raises(ValueError):
            validate(dataclasses.replace(cmd, **bad), sample)


def test_adapter_command_changes_trajectory():
    def turn(sample):
        return dataclasses.replace(lake_circuit(sample), heading_deg=45.)

    run, normal = RidgeviewFlight(turn), RidgeviewFlight()
    for _ in range(30):
        run.step()
        normal.step()
    assert not run.faults
    assert np.linalg.norm(run.sim.state(0)["position"] - normal.sim.state(0)["position"]) > 3.
