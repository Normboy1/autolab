"""Repeatable controller and guidance tests on actual simulated X500s."""

import math
import time

import pytest

from flightsim.world.api import Api, ApiError
from flightsim.world.core import World
from flightsim.world.navigation import ApproachPolicy
from flightsim.world.training import NavigationEnv


@pytest.fixture
def world():
    w = World({"environment": {"wind": [2, 1, 0], "turbulence": 0.4}})
    w.spawn({"name": "alpha", "model": "x500/x500.urdf"})
    yield w
    w.stop()


def test_live_and_headless_share_guidance_ticks(world):
    points = [[16, 9, 5], [22, 0, 6]]
    weights = {"gain": 0.6, "brake": 0.12}
    policy = ApproachPolicy(**weights)
    with NavigationEnv(points) as env:
        obs, info = env.reset(seed=1)
        with pytest.raises(ValueError):
            env.step(math.nan)
        total = 0
        while info["active"]:
            obs, reward, done, truncated, info = env.step(min(env.speed, policy(obs)))
            total += reward
        assert done and not truncated and info["status"] == "complete"
        assert info["reached"] == 2
        assert round(total, 2) == info["score"]
        with pytest.raises(RuntimeError):
            env.step(4)
    api = Api(world)
    api.call("vehicle.route", {"name": "alpha", "waypoints": points, "speed": 8, "policy": weights})
    # Run all the ticks in one request. The outer loop must not depend on wall time.
    world.step(round(info["elapsed"] * world.physics_rate) + 1)
    live = world.state()["vehicles"][0]
    assert live["route"] == {**info, "policy": weights}
    assert live["sensors"]["gps"]["t"] > 0
    assert live["armed"] and not live["crashed"]


def test_manual_override_and_restart(world):
    api = Api(world)
    params = {"name": "alpha", "waypoints": [[30, 0, 3]]}
    api.call("vehicle.route", params)
    with pytest.raises(ApiError, match="already running"):
        api.call("vehicle.route", params)
    world.step(3000)
    v = world.vehicles["alpha"]
    assert v.route.status == "flying"
    api.call("vehicle.command", {"name": "alpha", "cmd": "hold"})
    world.step(250)
    assert v.route.status == "cancelled"
    assert v.state()["mode"] == "HOLD"
    api.call("vehicle.fault", {"name": "alpha", "type": "wind_gust", "velocity": [3, 0, 0]})
    world.step()
    assert world.wind.gust[0] == 3
    with pytest.raises(ApiError):
        api.call("vehicle.restart", {"name": "alpha", "fsw": "py:missing.py:Class"})
    assert world.vehicles["alpha"] is v
    before = world.t
    api.call("vehicle.restart", {"name": "alpha"})
    st = world.state()["vehicles"][0]
    assert world.t == before and st["t"] == 0 and st["route"] is None
    assert st["on_ground"] and st["battery"]["soc"] == 1 and not st["faults"]
    assert world.wind.gust == (0, 0, 0)


def test_failsafe_preempts_policy(world):
    world.run_route("alpha", [[80, 0, 5]], 6, {"gain": 0.5, "brake": 1})
    world.step(3000)
    world.fault("alpha", {"type": "gps_dropout"})
    world.step(1100)
    state = world.state()["vehicles"][0]
    assert state["mode"] == "FAILSAFE_LAND" and state["route"]["status"] == "failed"


def test_training_isolated_and_validated(world):
    api = Api(world)
    with pytest.raises(ApiError):
        api.call("training.start", {"candidates": 33})
    before = world.state()
    api.call("training.start", {"candidates": 1})
    with pytest.raises(ApiError, match="already running"):
        api.call("training.start")
    deadline = time.monotonic() + 45
    while world.training.state["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    after = world.state()
    result = after["training"]
    assert result["status"] == "complete"
    assert result["completed"] == result["total"] == 6
    assert len(result["scores"]) == 2 and len(result["validation"]) == 2
    assert set(result["best"]) == {"gain", "brake"}
    assert before == {**after, "training": {"status": "idle"}}


def test_route_rejects_bad_inputs_without_starting(world):
    params = {"name": "alpha", "waypoints": [[1, 2, 3]]}
    for bad in ({"waypoints": []}, {"waypoints": [[1, 2]]}, {"waypoints": [[0, 0, 0]]},
                {"speed": float("inf")}, {"policy": {"gain": -1}}, {"policy": {"gain": 1, "brake": -1}}):
        with pytest.raises(ApiError):
            Api(world).call("vehicle.route", {**params, **bad})
        assert world.vehicles["alpha"].route is None


def test_commands_before_one_step_are_fifo(world):
    world.step(750)
    world.command("alpha", {"cmd": "arm"})
    world.command("alpha", {"cmd": "takeoff", "alt": 4})
    world.step(10)
    assert world.vehicles["alpha"].state()["mode"] == "TAKEOFF"


def test_broken_python_controller_preserves_running_vehicle(world, tmp_path):
    path = tmp_path / "controller.py"
    path.write_text('raise RuntimeError("missing calibration")')
    previous = world.vehicles["alpha"]
    with pytest.raises(ApiError, match="missing calibration"):
        Api(world).call("vehicle.restart", {"name": "alpha", "fsw": f"py:{path}:Controller"})
    assert world.vehicles["alpha"] is previous
    world.step(10)
    assert previous.sim.fsw_mode == "DISARMED"
