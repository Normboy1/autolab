import math

import numpy as np
import pytest

from city.lidar import BUILDING, GROUND, Lidar, LidarSpec
from city.perception import Tracker, Detection, _fit_box, _split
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
    ctr, th, L, W = _fit_box(np.c_[rng.uniform(-2.2, 2.2, 400), rng.uniform(-0.9, 0.9, 400)])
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


def _box_points(cx, cy, l, w, faces, step=0.1):
    """Points on the visible faces ("r" rear, "s" near side) of a box aligned with x."""
    out = []
    if "s" in faces:
        out += [(x, cy - w / 2) for x in np.arange(cx - l / 2, cx + l / 2 + 1e-9, step)]
    if "r" in faces:
        out += [(cx - l / 2, y) for y in np.arange(cy - w / 2, cy + w / 2 + 1e-9, step)]
    return np.array(out)


def test_box_fit_of_an_l_shape_is_not_tilted():
    """A side and a rear seen together: the smallest-area box may lie along the diagonal and be a metre off."""
    for l, w in ((4.6, 1.85), (6.8, 2.2), (12.0, 2.55)):
        ctr, th, L, W = _fit_box(_box_points(10.0, 3.3, l, w, "rs"))
        assert np.allclose(ctr, (10.0, 3.3), atol=0.15)
        assert abs(math.sin(th)) < 0.06 and abs(L - l) < 0.2 and abs(W - w) < 0.2


def test_queue_side_by_side_is_split_and_nothing_is_dropped():
    """Three lanes of stopped cars merged into one blob used to be thrown away as "a wall"."""
    xy = np.vstack([_box_points(8.0 + 5.4 * i, 3.3 * j, 4.6, 1.85, "rs") for i in range(3) for j in range(3)])
    parts = _split(xy, np.arange(len(xy)))
    assert sorted(np.concatenate(parts)) == list(range(len(xy)))
    assert len(parts) >= 9
    for q in parts:
        _, _, L, W = _fit_box(xy[q])
        assert L < 13.0 and W < 3.1


class _Straight:
    """Just enough of a RefPath: 200 m due east."""

    def __init__(self):
        from scipy.spatial import cKDTree
        self.s = np.arange(0.0, 200.0, 0.5)
        self.pts = np.c_[self.s, np.zeros_like(self.s)]
        self.heading, self.length = np.zeros_like(self.s), 199.5
        self.v_curve = np.full_like(self.s, 13.0)
        self.tree = cKDTree(self.pts)
        self.stops, self.junctions, self.changes, self.crosswalk_s = [], [], [], np.array([])

    def at(self, s):
        return np.array([min(max(s, 0.0), self.length), 0.0])


def _planner():
    from city.planner import SpeedPlanner
    return SpeedPlanner(_Straight())


def test_solid_points_ahead_stop_the_car_even_without_a_track():
    wall = np.c_[np.full(12, 32.0), np.linspace(-0.8, 0.8, 12)]
    acc, why = _planner().plan(10.0, 11.0, 0.0, [], lambda i: "G", wall)
    assert why == "obstacle ahead" and acc < -3.0
    beside = wall + [0.0, 3.3]
    acc, why = _planner().plan(10.0, 11.0, 0.0, [], lambda i: "G", beside)
    assert why == "cruise"


def test_slows_for_someone_at_the_kerb():
    from city.perception import Track
    tr = Track(1, np.array([30.0, 2.6, 0.0, 0.0]), np.eye(4), "ped", 0.5, 0.5, 1.7, 0.0, hits=10)
    acc, why = _planner().plan(10.0, 12.0, 0.0, [tr], lambda i: "G")
    assert why.startswith("kerb caution") and acc < 0


def test_rerouting_earns_no_progress():
    """Choosing another way must not count as having driven part of it."""
    from types import SimpleNamespace
    from city.referee import Referee

    def path(length, here):
        return SimpleNamespace(length=length, project=lambda p, hint=None: (0, here, 0.0))
    ref = Referee.__new__(Referee)
    ref.w = SimpleNamespace(ego=SimpleNamespace(pos=np.zeros(2)))
    ref.path, ref.s_first, ref.s_max, ref.done_before, ref.idx = path(104.0, 0.0), 0.0, 50.0, 0.0, None
    for _ in range(20):
        ref.reroute(path(204.0, 6.0))
    assert ref.done_before == pytest.approx(0.5)
    assert ref._share() == 0.0


def test_red_light_holds_the_car_exactly_on_the_junction_edge():
    from city.planner import SpeedPlanner, StopLine
    path = _Straight()
    path.stops = [StopLine(16.5, 0, "signal", 30.0, 20.0)]
    for s in (19.5, 20.0):
        sp = SpeedPlanner(path)
        assert max(sp.plan(s, 0.0, 0.1 * k, [], lambda lane: "R")[0] for k in range(30)) <= 0.0
        sp = SpeedPlanner(path)
        assert max(sp.plan(s, 0.0, 0.1 * k, [], lambda lane: "G")[0] for k in range(30)) > 0.5


def test_steering_guard_slows_a_car_whose_wheels_lag():
    from types import SimpleNamespace as NS
    from city.driver import ModularDriver

    def accel(rate, asked, off):
        ego = NS(x=np.zeros(7), speed=8.0, p=NS(steer_rate_max=rate, wheelbase=2.6), rear_axle=lambda: None)
        d = NS(world=NS(ego=ego), path=NS(project=lambda p, i: (0, 0.0, off)), idx=0, accel=1.0, reason="cruise",
               speed=NS(prev_acc=1.0))
        ModularDriver._steering_guard(d, ego, asked)
        return d.accel
    assert accel(0.39, 0.02, 0.1) == 1.0          # healthy and on its line: left alone
    assert accel(0.19, 0.3, 0.1) < -1.0           # wheels far behind
    assert accel(0.39, 0.0, 2.0) < -1.0           # off its line


def test_traffic_slows_for_corners_but_not_for_straight_junctions():
    from city.roadmap import Lane, _turn_curve
    corner = Lane(0, _turn_curve(np.zeros(2), 0.0, np.array([6.0, -6.0]), -math.pi / 2), 11.0, "connector")
    straight = Lane(1, _turn_curve(np.zeros(2), 0.0, np.array([12.0, 0.0]), 0.0), 11.0, "connector")
    assert 3.0 < corner.turn_speed < 6.0
    assert straight.turn_speed > 100.0
