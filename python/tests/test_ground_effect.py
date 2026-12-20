"""Rotor ground effect, measured per rotor against what is under each rotor."""
import json

import numpy as np
import pytest

import aerosim


def hover_archer(z, ground_effect=True, steps=4000):
    s = aerosim.Simulation()
    s.load_scenario("scenarios/racing_aigp_pq.json")
    s.set_ground_effect(0, enabled=ground_effect)
    p = s.state(0)["position"]
    s.set_mode(0, "position")
    s.set_setpoint(0, position=[p[0], p[1], z], yaw=0.0)
    zs, rpm = [], []
    for k in range(steps):
        s.step(1)
        if k > steps * 0.6:
            st = s.state(0)
            zs.append(st["position"][2])
            rpm.append(np.mean(st["rotor_rpm"]))
    return np.array(zs), float(np.mean(rpm)), s.ground_effect(0)


def test_hover_settles_near_the_floor_on_less_rotor_speed():
    zs, rpm_low, ge = hover_archer(-0.25)
    _, rpm_high, ge_high = hover_archer(-5.0)
    R = ge["rotor_radius"]
    assert 0.2 < ge["clearance"][0] < 0.27 and ge_high["ratio"] == [1.0] * 4
    z = ge["clearance"][0] + ge["gear_height"]
    expect = 1.0 / (1.0 - (R / (4 * z)) ** 2)
    assert ge["ratio"][0] == pytest.approx(expect, rel=1e-9)
    # thrust goes with rotor speed squared on this drone's ideal propeller: the speed it needs drops by the ratio
    assert (rpm_high / rpm_low) ** 2 == pytest.approx(expect, rel=0.004)
    assert abs(zs.mean() - (-0.25)) < 0.02 and zs.std() < 0.005       # settles, no bobbing


def test_switching_it_off():
    zs, rpm, ge = hover_archer(-0.25, ground_effect=False, steps=600)
    assert ge["ratio"] == [1.0] * 4 and not ge["enabled"]
    s = aerosim.Simulation()
    s.load_scenario("scenarios/racing_aigp_pq.json")
    with pytest.raises(Exception):
        s.set_ground_effect(0, model="no_such_model")
    s.set_ground_effect(0, model="sanchez_cuevas")
    s.step(5)
    assert s.ground_effect(0)["model"] == "sanchez_cuevas" and s.ground_effect(0)["ratio"][0] > 1.0


def farm_sim():
    s = aerosim.Simulation()
    s.load_scenario_json(json.dumps({"name": "t", "mode": "general", "environment": "arenas/farm.json",
                                     "vehicles": [{"config": "vehicles/x500.json", "name": "v",
                                                   "position": [-20, -10, 0], "mode": "position"}]}))
    return s


def test_each_rotor_sees_what_is_under_it():
    s = farm_sim()
    bale = next(o for o in s.scene_objects() if o["name"] == "hay_bale_0")
    c, h = np.array(bale["center"]), bale["size"][0] / 2
    top = c[2] - bale["size"][2] / 2                       # NED z of the bale's top face
    # hover over the bale's north edge: rear rotors over the bale, front rotors past it
    s.teleport(0, [c[0] + h, c[1], top - 0.3], yaw=0.0)
    s.step(1)
    g = s.ground_effect(0)
    rotor_x = [0.17, -0.17, 0.17, -0.17]                    # X500 quad-X order FR, RL, FL, RR
    over = [g["clearance"][i] for i in range(4) if rotor_x[i] < 0]
    past = [g["clearance"][i] for i in range(4) if rotor_x[i] > 0]
    assert all(0.2 < z < 0.4 for z in over)
    assert all(z > 1.0 for z in past)                       # the ground is 1.5 m further down, or out of range
    assert min(g["ratio"][i] for i in range(4) if rotor_x[i] < 0) > 1.005
    assert max(g["ratio"][i] for i in range(4) if rotor_x[i] > 0) < 1.003


def test_on_a_slope_the_uphill_rotors_are_closer():
    s = farm_sim()
    best = None
    for n in np.arange(-280, 280, 20.0):
        for e in np.arange(-280, 280, 20.0):
            g = s.terrain_height(n + 2, e) - s.terrain_height(n - 2, e)
            if best is None or abs(g) > abs(best[2]):
                best = (n, e, g)
    n, e, grad = best
    assert abs(grad) > 0.15                                 # at least about a 2 deg slope somewhere
    ground = s.terrain_height(n, e)
    s.teleport(0, [n, e, -(ground + 0.4)], yaw=0.0)
    s.step(1)
    cl = s.ground_effect(0)["clearance"]
    front = np.mean([cl[0], cl[2]])
    rear = np.mean([cl[1], cl[3]])
    # front rotors are uphill when the ground rises to the north
    assert (front < rear) == (grad > 0)
    assert abs(front - rear) > 0.01
