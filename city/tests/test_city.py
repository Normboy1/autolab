import math

import numpy as np
import pytest

from city.lidar import BUILDING, GROUND, Lidar, LidarSpec
from city.perception import Tracker, Detection, _min_area_rect
from city.planner import idm
from city.vehicle import BMW_320I, Vehicle, derivatives


class _Map:
    """A minimal map stand-in: one square building."""

    def __init__(self, size=10.0, at=(20.0, -5.0), height=8.0):
        x, y = at
        self.poly = np.array([[x, y], [x + size, y], [x + size, y + size], [x, y + size]])
        self.h = height

    def wall_segments(self):
        p = self.poly
        return np.c_[p, np.roll(p, -1, 0)], np.full(4, self.h)


def test_vehicle_matches_commonroad_reference():
    vm = pytest.importorskip("vehiclemodels.vehicle_dynamics_st")
    from vehiclemodels.parameters_vehicle2 import parameters_vehicle2
    p = parameters_vehicle2()
    rng = np.random.default_rng(0)
    for _ in range(300):
        x = np.r_[rng.uniform(-50, 50, 2), rng.uniform(-0.6, 0.6), rng.uniform(0.0, 40.0),
                  rng.uniform(-3, 3), rng.uniform(-1, 1), rng.uniform(-0.2, 0.2)]
        u = np.r_[rng.uniform(-0.6, 0.6), rng.uniform(-14, 14)]
        ref = np.array(vm.vehicle_dynamics_st(list(x), list(u), p))
        assert np.allclose(derivatives(BMW_320I, x, u), ref, rtol=1e-12, atol=1e-12)


def test_steady_state_cornering_understeer():
    """Constant steer at 15 m/s settles to the linear single-track yaw-rate gain v*delta/(L + K v^2)."""
    p = BMW_320I
    v, d = 15.0, 0.03
    car = Vehicle(0, 0, 0, v)
    for _ in range(400):
        car.step(d, 0.0, 0.02)
    L = p.wheelbase
    Fzf, Fzr = p.m * 9.81 * p.b / L, p.m * 9.81 * p.a / L       # axle loads
    Cf, Cr = p.mu * p.C_S * Fzf, p.mu * p.C_S * Fzr             # axle cornering stiffness [N/rad]
    K = p.m / L * (p.b / Cf - p.a / Cr)                          # understeer gradient [rad s^2/m]
    r_expected = v * d / (L + K * v * v)
    assert car.x[5] == pytest.approx(r_expected, rel=0.01)
    # CommonRoad's ST model uses the same load-normalised cornering stiffness front and rear, which
    # makes it exactly neutral-steer (K = 0): a known simplification of the model.
    assert K == pytest.approx(0.0, abs=1e-12)


def test_low_speed_start_is_stable():
    car = Vehicle(0, 0, 0, 0.0)
    for k in range(300):
        car.step(0.3 * math.sin(k * 0.05), 1.5, 0.05, substeps=5)
        assert np.all(np.isfinite(car.x)) and abs(car.x[5]) < 3.0


def test_lidar_ranges_to_wall_and_ground():
    m = _Map()
    spec = LidarSpec(sigma=0.0, dropout=0.0)
    lid = Lidar(m, spec)
    sc = lid.scan((0.0, 0.0, 0.0), [])
    fwd = np.abs(sc["az"]) < 1e-9
    wall = fwd & (sc["label"] == BUILDING)
    # the wall face is 20 m ahead of the car, the sensor 0.3 m ahead of the car's centre
    horiz = np.hypot(sc["xyz"][wall, 0], sc["xyz"][wall, 1])
    assert np.allclose(horiz, 20.0 - spec.mount_forward, atol=1e-6)
    gr = fwd & (sc["label"] == GROUND)
    el = np.arcsin(sc["xyz"][gr, 2] / np.linalg.norm(sc["xyz"][gr], axis=1))
    expect = spec.mount_height / np.tan(-el)
    assert np.allclose(np.hypot(sc["xyz"][gr, 0], sc["xyz"][gr, 1]), expect, rtol=1e-6)


def test_lidar_sees_car_and_occludes_wall():
    m = _Map()
    lid = Lidar(m, LidarSpec(sigma=0.0, dropout=0.0))
    car = dict(kind="car", id=7, pos=np.array([10.0, 0.0]), heading=0.0, vel=np.zeros(2), size=(4.5, 1.8, 1.5))
    sc = lid.scan((0.0, 0.0, 0.0), [car])
    fwd = np.abs(sc["az"]) < 1e-9
    labels = set(sc["label"][fwd].tolist())
    assert 7 in labels
    low = fwd & (sc["xyz"][:, 2] > -1.5) & (sc["xyz"][:, 2] < -0.5)   # beams at car height
    assert np.all(sc["label"][low] != BUILDING)


def test_box_fit_and_tracker_velocity():
    rng = np.random.default_rng(1)
    ctr, th, L, W = _min_area_rect(np.c_[rng.uniform(-2.2, 2.2, 400), rng.uniform(-0.9, 0.9, 400)])
    assert L == pytest.approx(4.4, abs=0.1) and W == pytest.approx(1.8, abs=0.1)
    tr = Tracker()
    for k in range(30):
        t = 0.1 * k
        d = Detection(np.array([5.0 * t, 2.0]), 0.0, 4.5, 1.8, 1.5, "car", 50)
        tracks = tr.update([d], t)
    assert len(tracks) == 1
    assert tracks[0].vel == pytest.approx([5.0, 0.0], abs=0.15)


def test_idm_free_road_and_stop():
    assert idm(0.0, 10.0) > 1.5                     # accelerates from rest
    assert idm(10.0, 10.0, gap=5.0, vlead=0.0) < -5  # brakes hard for a stopped car 5 m ahead
    assert abs(idm(10.0, 10.0)) < 1e-9              # cruises at the desired speed
