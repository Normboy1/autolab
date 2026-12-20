"""Python interface tests (run: PYTHONPATH=python pytest python/tests)."""
import math

import numpy as np
import pytest

import aerosim


@pytest.fixture
def racing():
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/racing_aigp.json")
    return sim


def test_load_and_describe(racing):
    assert racing.mode == "racing"
    assert racing.num_vehicles == 1
    assert racing.vehicle_type(0) == "multirotor"
    assert len(racing.gates()) == 9
    groups = {o["group"].split("/")[0] for o in racing.scene_objects()}
    assert {"arena", "track"} <= groups
    assert racing.weather["indoor"]


def test_errors_raise():
    sim = aerosim.Simulation()
    with pytest.raises(RuntimeError):
        sim.load_scenario("scenarios/does_not_exist.json")
    sim.load_scenario("scenarios/racing_aigp.json")
    with pytest.raises(IndexError):
        sim.state(5)


def test_manual_flight_althold(racing):
    racing.set_mode(0, "althold")
    racing.set_input(0, throttle=1.0)          # climb at full stick for 1.5 s
    racing.step(750)
    racing.set_input(0, throttle=0.5, pitch=-0.3)   # hold altitude, fly forward (stick forward)
    racing.step(500)
    s = racing.state(0)
    assert s["altitude"] > 3.0
    assert s["velocity"][0] > 1.0
    assert not s["crashed"]


def test_external_actuators_and_fault(racing):
    racing.set_mode(0, "angle")
    racing.set_actuators(0, [0.0, 0.0, 0.0, 0.0])
    racing.step(100)
    assert racing.state(0)["mode"] == "external"
    racing.set_motor_efficiency(0, 2, 0.5)
    with pytest.raises(IndexError):
        racing.set_motor_efficiency(0, 9, 0.5)


def test_reference_autopilot_finishes_and_events():
    sim, st = aerosim.run_race()
    assert st["finished"] and st["laps_completed"] == 3
    assert st["collisions"] == 0 and st["missed_gates"] == 0
    assert len(st["lap_times"]) == 3 and st["best_lap"] > 0
    types = [e["type"] for e in sim.events()]
    assert types.count("lap_completed") == 3 and types[-1] == "race_finished"


def test_camera_arrays(racing):
    racing.set_mode(0, "position")
    racing.set_setpoint(0, position=np.array([-23.0, -4.0, -2.0]), yaw=0.0)
    racing.step(1500)
    cam = racing.camera(0, width=160, height=120)
    assert cam["rgb"].shape == (120, 160, 3) and cam["rgb"].dtype == np.uint8
    assert cam["depth"].shape == (120, 160)
    assert np.isfinite(cam["depth"]).all() and cam["depth"].min() > 0.0
    assert (cam["segmentation"] >= 0).any()      # sees arena objects / gates


def test_fixed_wing_waypoints_and_telemetry(tmp_path):
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/general_airfield.json")
    wp = aerosim.WaypointPilot([[200, 0, -60], [200, 250, -80], [-200, 250, -80], [-200, 0, -60]], airspeed=25)
    for _ in range(1500):                         # 60 s with guidance at 25 Hz
        wp.update(sim, 0)
        sim.step(20)
    plane = sim.state(0)
    assert not plane["crashed"] and plane["altitude"] > 40
    assert abs(plane["airspeed"] - 25) < 3
    tel = sim.telemetry_arrays(0)
    assert tel["position"].shape[1] == 3 and len(tel["t"]) == 3000
    assert np.all(np.diff(tel["t"]) > 0) and np.ptp(tel["battery_v"]) > 0
    p = tmp_path / "flight.csv"
    sim.save_telemetry(str(p))
    assert p.read_text().startswith("t,vehicle")


def test_pause_time_scale_and_reset(racing):
    racing.pause()
    assert racing.advance(1.0) == 0
    racing.resume()
    racing.time_scale = 2.0
    assert racing.advance(0.1) == 100            # 0.2 s of sim at 500 Hz
    racing.reset()
    assert racing.time == 0.0


def test_weather_and_gate_editing(racing):
    racing.set_weather("windy", wind=np.array([3.0, 0.0, 0.0]))
    assert racing.weather["name"] == "windy"
    g0 = racing.gates()[0]
    racing.move_gate(0, np.array([-17.0, -4.0, -2.5]), g0["yaw"])
    assert math.isclose(racing.gates()[0]["center"][0], -17.0)
    assert '"gates"' in racing.track_json()


def test_open_world_terrain_api():
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/general_open_world.json")
    assert sim.has_terrain
    info = sim.terrain_info()
    assert info["size"] == 6000 and "town" in info["sites"]
    town = info["sites"]["town"]
    assert sim.terrain_height(947.5, 947.5, "ground") == pytest.approx(town, abs=1e-3)
    assert sim.terrain_surface(-1300, 1500) == "water"
    g = sim.terrain_grid(step=20)
    assert g["ground"].shape == (31, 31) and g["surface"].max() < len(info["surface_names"])
    assert sim.height_above_ground(0) == pytest.approx(120.0, abs=1e-6)
    pilots = [aerosim.WaypointPilot.from_mission(sim, i) for i in range(sim.num_vehicles)]
    for _ in range(50 * 60):
        for i, p in enumerate(pilots):
            p.update(sim, i)
        sim.step(10)
    assert not any(sim.state(i)["crashed"] for i in range(sim.num_vehicles))
    assert sim.state(0)["agl"] > 50
    cam = sim.camera(0, width=64, height=48)
    assert (cam["segmentation"] == -1).sum() + (cam["segmentation"] == -3).sum() > 0   # sees the ground


def test_flat_world_has_no_terrain(racing):
    assert not racing.has_terrain
    assert racing.terrain_info() is None
