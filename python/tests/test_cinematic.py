"""Spectator rendering must not change camera observations or simulation time."""
import numpy as np
import pytest

import aerosim


def compare(camera):
    reference = camera()
    spectator = camera(cinematic=True)
    assert np.any(reference["rgb"] != spectator["rgb"])
    assert spectator["rgb"].dtype == np.uint8
    for key in ("depth", "segmentation"):
        np.testing.assert_array_equal(reference[key], spectator[key])
    np.testing.assert_array_equal(spectator["rgb"], camera(cinematic=True)["rgb"])
    np.testing.assert_array_equal(reference["rgb"], camera(cinematic=False)["rgb"])


@pytest.mark.parametrize("scenario", ["racing_aigp", "racing_aigp_pq", "racing_aigp_vq", "general_open_world", "general_airfield"])
def test_spectator_camera(scenario):
    sim = aerosim.Simulation()
    sim.load_scenario(f"scenarios/{scenario}.json")
    compare(lambda **kw: sim.camera(0, width=97, height=53, **kw))
    assert sim.time == 0


def test_robot_and_driving_views():
    pytest.importorskip("gymnasium")
    from aerosim.driving.env import CityDrivingEnv
    from aerosim.farm.env import FarmRobotEnv

    car = CityDrivingEnv(lidar=False, image_size=(87, 45), n_cars=3, n_pedestrians=2, randomize=False)
    obs, _ = car.reset(seed=5, options={"weather": "rain"})
    compare(lambda **kw: car.car.camera("front", 87, 45, **kw))
    assert car.render(87, 45).shape == (45, 87, 3)
    np.testing.assert_array_equal(obs["camera_front"], car.car.camera("front", 87, 45)["rgb"])
    car.close()

    farm = FarmRobotEnv(task="orchard", image_size=(96, 60), lidar=False)
    obs, _ = farm.reset(seed=2)
    compare(lambda **kw: farm.robot.camera(96, 60, **kw))
    assert farm.render().shape == (60, 96, 3)
    np.testing.assert_array_equal(obs["image"], farm.render(cinematic=False))
    farm.close()


@pytest.mark.parametrize("family", ["racing", "ridgeview", "farm_drone"])
def test_flight_render_keeps_policy_frame(family):
    from aerosim.aigp.env import AigpRaceEnv, OpenWorldNavEnv
    from aerosim.farm.env import FarmDroneEnv

    env = {"racing": AigpRaceEnv, "ridgeview": OpenWorldNavEnv, "farm_drone": FarmDroneEnv}[family](seed=3)
    obs, _ = env.reset(seed=3)
    before = obs["image"].copy()
    now = env.sim.time
    view = env.render()
    assert view.shape == before.shape and np.any(view != before)
    assert env.sim.time == now
    np.testing.assert_array_equal(before, env.render(cinematic=False))
    env.close()


def test_driving_views_follow_the_car_without_affecting_motion():
    from aerosim.driving.env import CityDrivingEnv

    env = CityDrivingEnv(cameras=(), lidar=False, randomize=False, n_cars=5, n_pedestrians=3)
    env.reset(seed=5, options={"weather": "rain"})
    first = env.render(145, 83)
    np.testing.assert_array_equal(first, env.render(145, 83, view="chase"))
    np.testing.assert_array_equal(env.render(145, 83, cinematic=False),
                                  env.render(145, 83, view="high", cinematic=False))
    for name in env.car.spec.sensors:
        np.testing.assert_array_equal(env.render(91, 51, view=name),
                                      env.car.camera(name, 91, 51, cinematic=True)["rgb"])
    with pytest.raises(ValueError, match="Unknown camera"):
        env.render(view="missing")
    assert env.t == 0
    for _ in range(25):
        env.step([0, 0.65])
    moved = env.render(145, 83)
    assert np.any(moved != first)
    assert env.t == pytest.approx(1.25)
    env.close()


def test_farm_plant_meshes_only_affect_spectator_pixels():
    from aerosim.farm.env import FarmRobotEnv
    from aerosim.farm.robot import quat_zyx

    env = FarmRobotEnv(task="row", image_mode="none", image_size=(119, 67), lidar=False)
    env.reset(seed=4)
    for _ in range(180):
        env.step([0.45, 0.0])
    # Under the canopy the sensor hits the row proxies. The eye-level view
    # must actually reveal sky through the leaves at the same pose.
    compare(lambda **kw: env.robot.camera(119, 67, **kw))
    image = env.render()
    assert np.any(image[..., 2] > 125)
    assert env.render(cinematic=False) is None
    now = env.sim.time
    compare(lambda **kw: env.sim.render_view([40, 91, -23], quat_zyx(0, 0, -0.94), 119, 67, 79, -6, 400, **kw))
    assert env.sim.time == now
    env.close()
