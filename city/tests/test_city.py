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


def test_brakes_as_hard_as_needed_and_no_harder():
    from city.planner import needed
    assert needed(4.0, 4.0) < 5.0                 # 2 m/s^2 would do, plus reaction time and some to spare
    assert needed(11.2, 9.0) > 8.0                # a real emergency still gets everything


def test_two_lane_changes_exactly_where_asked():
    """Round a stopped car and back in: out of the lane by 20 m, beside it until 50 m, back by 70 m."""
    from types import SimpleNamespace
    from city.planner import RefPath
    from city.roadmap import Lane
    x = np.arange(0.0, 121.0, 1.0)
    lanes = [Lane(0, np.c_[x, 0 * x], 11.0, "lane", edge=0), Lane(1, np.c_[x, 0 * x + 3.3], 11.0, "lane", edge=0)]
    p = RefPath(SimpleNamespace(lanes=lanes, crosswalks=[]), [0, 1, 0], spans=[(8.0, 12.0), (50.0, 20.0)])
    y = np.interp([4.0, 25.0, 45.0, 85.0], p.pts[:, 0], p.pts[:, 1])
    assert np.allclose(y, [0.0, 3.3, 3.3, 0.0], atol=0.15)
    assert [c[2] for c in p.changes] == [1, 0]


def test_corner_of_a_car_standing_at_an_angle_counts():
    from city.perception import Track
    def why(heading):
        tr = Track(1, np.array([20.0, -2.1, 0.0, 0.0]), np.eye(4), "car", 4.6, 1.85, 1.5, heading, hits=10)
        kind = _planner()._object(tr, 10.0, 3.0)
        return kind and kind[0]
    assert why(0.0) == "narrow"                   # parallel: 0.3 m to spare, so go past slowly
    assert why(-0.19) == "stop"                   # 11 degrees across: its corner is in our way


def test_does_not_brake_for_a_pedestrian_behind():
    from city.perception import Track
    def plan(x):
        tr = Track(1, np.array([x, -3.0, 2.5, 2.0]), np.eye(4), "ped", 0.5, 0.5, 1.7, 0.0, hits=20)
        return _planner().plan(50.0, 3.0, 0.0, [tr], lambda i: "G")[1]
    assert not plan(42.0).startswith("yield")
    assert plan(54.0).startswith("yield")


def test_nose_swinging_out_in_a_turn_counts():
    """Left turn of 7 m radius, a car standing beside the path: too close on the outside, fine on a straight."""
    from types import SimpleNamespace
    from city.perception import Track
    from city.planner import RefPath, SpeedPlanner
    from city.roadmap import Lane

    def kind(radius, gap):
        a = np.linspace(0.0, 14.0 / radius, 60)
        turn = np.c_[radius * np.sin(a), radius * (1 - np.cos(a))]
        lane = Lane(0, np.vstack([np.c_[np.linspace(-20, -0.5, 40), np.zeros(40)], turn]), 8.0, "lane", edge=0)
        p = RefPath(SimpleNamespace(lanes=[lane], crosswalks=[]), [0])
        i = int(np.searchsorted(p.s, 27.0))
        h = p.heading[i]
        pos = p.pts[i] + gap * np.array([math.sin(h), -math.cos(h)])       # to the right: outside of the turn
        tr = Track(1, np.r_[pos, 0.0, 0.0], np.eye(4), "car", 4.6, 1.85, 1.5, h, hits=20)
        r = SpeedPlanner(p)._object(tr, 18.0, 2.0)
        return r and r[0]
    assert kind(1000.0, 2.1) == "narrow"
    assert kind(7.0, 2.1) == "stop"
    assert kind(7.0, 3.3) != "stop"


def test_shifted_path_moves_over_and_comes_back():
    from types import SimpleNamespace
    from city.planner import RefPath
    from city.roadmap import Lane
    x = np.arange(0.0, 81.0, 1.0)
    p = RefPath(SimpleNamespace(lanes=[Lane(0, np.c_[x, 0 * x], 11.0, "lane", edge=0)], crosswalks=[]), [0])
    q = p.shifted(10.0, 30.0, 0.8)
    assert np.allclose(np.interp([5.0, 20.0, 60.0], q.pts[:, 0], q.pts[:, 1]), [0.0, 0.8, 0.0], atol=0.02)
    assert np.interp(20.0, q.s, q.v_curve) <= 2.0 < np.interp(60.0, q.s, q.v_curve)
    assert np.abs(p.pts[:, 1]).max() < 1e-6                 # the original is left alone


def test_rehearsal_finds_what_the_body_would_touch():
    from types import SimpleNamespace as NS
    from city.lexus import LEXUS_ES350 as p
    from city.driver import rehearse
    from city.planner import RefPath
    from city.roadmap import Lane
    x = np.arange(0.0, 61.0, 1.0)
    path = RefPath(NS(lanes=[Lane(0, np.c_[x, 0 * x], 11.0, "lane", edge=0)], crosswalks=[]), [0])
    ego = NS(heading=0.0, x=np.zeros(7), rear_axle=lambda: np.array([10.0 - p.b, 0.0]))
    car = lambda y, h: NS(pos=np.array([18.0, y]), heading=h, length=4.6, width=1.85)
    assert rehearse(ego, p, path, [car(2.2, 0.0)])
    assert not rehearse(ego, p, path, [car(1.9, 0.0)])
    assert not rehearse(ego, p, path, [car(2.2, 0.3)])      # same place, but standing at an angle


def test_one_look_predictions_about_far_traffic_do_not_slam_the_brakes(monkeypatch):
    from types import SimpleNamespace as NS
    from city.planner import RefPath, SpeedPlanner
    from city.roadmap import Lane
    x = np.arange(0.0, 201.0, 1.0)
    path = RefPath(NS(lanes=[Lane(0, np.c_[x, 0 * x], 11.0, "lane", edge=0)], crosswalks=[]), [0])

    def brake(at, looks):
        p = SpeedPlanner(path)
        monkeypatch.setattr(p, "_object", lambda *a: ("stop", 55.0, 0.0))
        tr = NS(id=7, cls="car", pos=np.array(at), vel=np.array([-6.0, 0.0]), length=4.6, width=1.85, heading=math.pi,
                hits=20)
        return [p.plan(47.0, 8.0, 0.1 * k, [tr], lambda i: "G")[0] for k in range(looks)]
    far = brake((80.0, 3.0), 3)
    assert far[0] == far[1] == -2.5 and far[2] < -6.0       # still there at the third look: brake for real
    assert brake((56.0, 0.0), 1)[0] < -6.0                  # close and in our way: at once
    assert brake((38.0, 3.0), 3)[2] == -2.5                 # all of it behind us


def test_halves_of_a_divided_road_do_not_overlap_where_they_meet():
    from scipy.spatial import cKDTree
    from city.roadmap import RoadMap
    t = np.radians(18.0)
    lim = 60.0
    e = dict(u="b", v="n", pts=np.array([[lim, 0.0], [0.0, 0.0]]), fwd=3, bwd=0)                    # comes in, westbound
    f = dict(u="n", v="a", pts=np.array([[0.0, 0.0], [lim * np.cos(t), -lim * np.sin(t)]]), fwd=2, bwd=0)   # goes out
    RoadMap._spread_fork(e, f, {0: 7.5}, {"n": 0})
    g = [np.c_[np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, len(q)), q[:, 0]),
               np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, len(q)), q[:, 1])] for q in (e["pts"], f["pts"])]
    assert cKDTree(g[0]).query(g[1])[0].min() > 5 * 3.3 / 2 - 0.8
    assert e["pts"][:, 1].max() > 0.0 and f["pts"][:, 1].min() < 0.0
