"""Farm world: terrain and objects, the ground robot's physics and sensors, and both farm environments."""
import json
import math
import os

import numpy as np
import pytest

import aerosim
from aerosim.farm.env import FarmDroneEnv, FarmRobotEnv, load_layout
from aerosim.farm.robot import GroundRobot


def drive(env, obs, steps, speed=0.5):
    """Ground-truth pure pursuit, only to show that a task can be done."""
    info = {}
    for _ in range(steps):
        s, g = obs["priv_state"], obs["goal"]
        err = math.atan2(g[1] - s[1], g[0] - s[0]) - s[2]
        err = math.atan2(math.sin(err), math.cos(err))
        obs, r, term, trunc, info = env.step(np.array([speed if abs(err) < 0.5 else 0.1, np.clip(2.5 * err, -1, 1)],
                                                      np.float32))
        if term or trunc:
            break
    return obs, info


def test_layout_and_world_match():
    lay = load_layout()
    assert lay["corn"]["row_spacing"] == pytest.approx(0.76)
    assert len(lay["corn"]["lanes"]) >= 50 and len(lay["orchard"]["trees"]) >= 100
    sim = aerosim.Simulation()
    sim.load_scenario_json(json.dumps({"name": "t", "mode": "general", "environment": "arenas/farm.json",
                                       "vehicles": [{"config": "vehicles/x500.json", "name": "v",
                                                     "position": [250, 250, 0]}]}))
    c = lay["corn"]["center"]
    assert sim.terrain_height(*c) == pytest.approx(lay["corn"]["ground"], abs=0.01)
    assert sim.terrain_surface(*c) == "soil"
    kinds = {o["kind"] for o in sim.scene_objects()}
    assert {"crop", "trunk", "canopy", "weed", "rock"} <= kinds
    # rows are nearly continuous walls of stalks at robot height
    z = -(lay["corn"]["ground"] + 0.2)
    row_e = lay["corn"]["rows_east"][5]
    hits = [sim.sphere_collision([c[0] + d, row_e, z], 0.05) for d in np.linspace(-30, 30, 13)]
    assert sum(h >= 0 for h in hits) >= 10                                            # rows have only small gaps


def test_raycast_and_render_view():
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/racing_aigp_pq.json")
    d, ids = sim.raycast(np.array([[-20, -6, -1.0], [-20, -6, -2.0]]), np.array([[0, 0, 1.0], [0, 0, 1.0]]), 50)
    assert d[0] == pytest.approx(1.0, abs=0.05) and d[1] == pytest.approx(2.0, abs=0.05)
    v = sim.render_view([-20, -6, -2], [1, 0, 0, 0], 160, 120)
    assert v["rgb"].shape == (120, 160, 3) and v["depth"].shape == (120, 160)


def test_ground_robot_drives_a_corn_lane_without_touching_the_crop():
    env = FarmRobotEnv(task="row", image_mode="none", privileged=("state",), seed=0)
    obs, info = env.reset(seed=1)
    obs, info = drive(env, obs, 3000)
    assert info["reached"] == info["of"], info
    assert info["crop_damage_m"] == 0.0 and info["collided"] is None
    assert obs["lidar"].min() > 0.2                      # rows either side are seen by the lidar
    assert obs["lidar"].shape == (541,)


def test_ground_robot_physics():
    env = FarmRobotEnv(task="row", image_mode="none", privileged=("state",), wet=False, seed=0)
    obs, info = env.reset(seed=1)
    r = env.robot
    # encoders read wheel speed, which on soil is more than the robot's real speed (slip)
    for _ in range(60):
        obs, *_ = env.step(np.array([0.6, 0.0], np.float32))
    wheel = float(np.mean(obs["wheel_odom"]))
    true = float(np.linalg.norm(r.v[:2]))
    assert 0.7 * wheel < true < 0.95 * wheel
    # GNSS: RTK fixed in the open before the field, degraded (float or lost) under the corn canopy
    assert obs["gnss_quality"][0] == 2
    for _ in range(140):
        env.step(np.array([0.6, 0.0], np.float32))
    qs = [env.step(np.array([0.3, 0.0], np.float32))[0]["gnss_quality"][0] for _ in range(20)]
    assert max(qs) <= 1
    # steering into a row: crop contact, slowed, and damage counted
    for _ in range(40):
        obs, rew, term, trunc, info = env.step(np.array([0.4, 1.0], np.float32))
        if info["crop_contact"]:
            break
    assert info["crop_contact"] and info["crop_damage_m"] > 0
    # tipping over on a steep bank
    sim = env.sim
    robot = GroundRobot(sim, "under_canopy", micro_relief=lambda n, e: 0.9 * e)    # 42 deg cross-slope
    robot.reset(*env.layout["corn"]["center"], 0.0)
    robot.step(0.5, 0.0, 0.05)
    assert robot.tipped


def test_orchard_alleys_with_the_utility_robot():
    env = FarmRobotEnv(task="orchard", image_mode="none", privileged=("state",), seed=0)
    obs, info = env.reset(seed=2)
    obs, info = drive(env, obs, 6000)
    assert info["reached"] == info["of"] and info["collided"] is None, info


def test_robot_camera_and_spaces():
    gym_utils = pytest.importorskip("gymnasium.utils.env_checker")
    gym_utils.check_env(FarmRobotEnv(task="row", image_mode="none", seed=0), skip_render_check=True)
    gym_utils.check_env(FarmDroneEnv(task="spray", image_mode="none", seed=0), skip_render_check=True)
    env = FarmRobotEnv(task="row", privileged=("depth",), seed=0)
    obs, _ = env.reset(seed=1)
    assert obs["image"].shape == (240, 320, 3) and obs["priv_depth"].shape == (240, 320)
    # in a corn lane the camera sees green crop on both sides
    img = obs["image"].astype(int)
    assert (img[:, :40, 1] > img[:, :40, 0]).mean() > 0.6 and (img[:, -40:, 1] > img[:, -40:, 0]).mean() > 0.6


def test_spray_drone_tank_and_mass():
    env = FarmDroneEnv(task="spray", image_mode="none", privileged=("state",), seed=0)
    obs, info = env.reset(seed=3)
    assert obs["tank"][0] == pytest.approx(20.0)
    for k in range(300):
        obs, r, term, trunc, info = env.step(np.array([0, 0, 0, 0.6 if k < 150 else 0.24, 1.0], np.float32))
    assert not info["crashed"] and obs["agl"][0] > 3.0
    assert obs["tank"][0] == pytest.approx(20.0 - 6.0 / 60.0 * 3.0, abs=0.05)     # 6 L/min for 3 s
