"""What the system must do before it goes near a real car. Every closed-loop test runs the real C controller."""
import math

import numpy as np
import pytest

from drive.autonomy import FRONT, Autonomy, Route
from drive.controller import AUTO, ESTOP, READY, STOPPING, Controller, encode
from drive.demo import lot_drive, walker
from drive.simcar import SimCar, run

ROUTE = Route.from_log(lot_drive())
STRAIGHT = Route.from_log(np.c_[np.arange(0, 60, 0.1), np.zeros(600)])
ok = dict(speed=0.0, steer=0.0, speed_ok=1, steer_ok=1)


def drive(route=STRAIGHT, seconds=40, fault=None, at=10.0, seed=0, start=True, **kw):
    car, auto = SimCar(0, 0, 0, seed=seed, **kw), Autonomy(route)

    def tick(c, a):
        if fault and c.t >= at:
            fault(c, a)
    return car, auto, run(car, auto, seconds, tick, start)


def stop_distance(log, at=10.0):
    assert log[np.searchsorted(log[:, 0], at), 4] > 1.8, "the car was not at speed when the fault came"
    assert log[-1, 4] == 0, "the car did not stop"
    d = log[log[:, 0] >= at]
    return np.hypot(d[-1, 1] - d[0, 1], d[-1, 2] - d[0, 2])


# ---------------------------------------------------------------- driving
@pytest.mark.parametrize("seed", range(5))
def test_repeats_the_taught_route(seed):
    car = SimCar(0, 0.3, 0.05, seed=seed)
    auto = Autonomy(ROUTE)
    log = run(car, auto, 120)
    assert auto.done and car.out.fault == 0
    assert max(np.min(np.hypot(*(ROUTE.pts - q).T)) for q in log[::20, 1:3]) < 0.45
    assert np.hypot(*(ROUTE.pts[-1] - log[-1, 1:3])) < 0.5
    assert log[:, 4].max() < 2.24


def test_stops_for_a_standing_person_and_waits():
    car, auto, log = drive(obstacles=[(25.0, 0.3, 0.3)])
    assert car.v == 0 and not auto.done and 0.8 < car.gap() < 3.0


@pytest.mark.parametrize("ahead", [4.0, 5.0, 7.0])
def test_person_steps_out(ahead):
    """Someone appears in the lane `ahead` metres from the bumper at full speed."""
    where = []

    def person(t):
        if t < 10:
            return None
        if not where:
            where.append(car.x + FRONT + ahead)
        return where[0], 0.0, 0.3
    car, auto = SimCar(0, 0, 0, obstacles=[person]), Autonomy(STRAIGHT)
    log = run(car, auto, 25)
    assert log[999, 4] > 1.8 and car.v == 0
    assert log[:, 10].min() > 0.3


def test_goes_on_when_the_person_leaves():
    car, auto, log = drive(ROUTE, 150, obstacles=[walker(6.0, 17.0, 5.0, 0.0)])
    assert auto.done and log[:, 10].min() > 0.8


def test_ignores_things_beside_the_route():
    car, auto, log = drive(seconds=60, obstacles=[(20, 2.2, 0.3), (30, -2.2, 0.3)])
    assert auto.done


# ---------------------------------------------------------------- failures: always a stop, never a surprise
def mute(c, a): c.mute = True
def no_gps(c, a): c.fault_gps = True
def bad_gps(c, a): c.gps_std = 0.5
def no_lidar(c, a): c.fault_lidar = True
def no_speed(c, a): c.fault_speed = True


@pytest.mark.parametrize("fault,code,limit", [(mute, 1, 3.5), (no_gps, 2, 4.0), (bad_gps, 2, 3.5), (no_lidar, 2, 4.0),
                                              (no_speed, 3, 3.0)])
def test_fault_stops_the_car(fault, code, limit):
    car, _, log = drive(fault=fault, seconds=20)
    assert stop_distance(log) < limit
    assert car.out.mode == STOPPING and car.out.fault == code
    assert abs(car.y) < 0.5


def test_estop():
    def press(c, a): c.estop = True
    car, _, log = drive(fault=press, seconds=20)
    assert stop_distance(log) < 1.8 and car.out.mode == ESTOP and car.out.throttle == 0 and not car.out.steer_on


def test_jammed_steering_stops_the_car():
    def jam(c, a): c.fault_steer_jam = True
    car, _, log = drive(ROUTE, 60, fault=jam, at=11.0)
    assert car.v == 0 and car.out.mode == STOPPING


def test_steering_that_does_not_follow_is_a_fault():
    c, n = started()
    for k in range(1, 150):
        c.receive(encode(0.4, 1.0, True, n + k), (n + k) * 10)
        o = c.step(now_ms=(n + k) * 10, **ok)               # the measured angle stays at zero
    assert o.mode == STOPPING and o.fault == 5


def test_overspeed_is_a_fault():
    c, n = started()
    for k, v in enumerate((2.0, 2.7, 2.9), 1):
        c.receive(encode(0, 2.0, True, n + k), (n + k) * 10)
        o = c.step(now_ms=(n + k) * 10, **{**ok, "speed": v})
        assert o.fault == (6 if v > 2.84 else 0)


def test_gps_that_reports_poor_accuracy_is_not_trusted():
    car, auto = SimCar(0, 0, 0), Autonomy(STRAIGHT)
    m = car.sensors()
    assert auto.step(m)[4] == 1
    m.pose_std = 0.3                                        # position still looks right
    assert auto.step(m)[4] == 0 and auto.reason == "position inaccurate"


def test_frozen_computer_repeating_its_last_frame():
    c = Controller()
    f = encode(0, 1, True, 7)
    assert c.receive(f, 0) and not c.receive(f, 50)
    assert not c.receive(encode(0, 1, True, 6), 60) and c.receive(encode(0, 1, True, 8), 100)


def test_every_corrupted_bit_is_rejected():
    good = encode(0.123, 1.5, True, 9)
    for bit in range(64):
        b = bytearray(good)
        b[bit // 8] ^= 1 << bit % 8
        assert not Controller().receive(bytes(b), 0), bit


# ---------------------------------------------------------------- the person in the driver's seat always wins
def started():
    """A controller in AUTO, stationary, foot off the brake."""
    c, n = Controller(), 0
    for n in range(20):
        c.receive(encode(0, 1.5, True, n), n * 10)
        o = c.step(now_ms=n * 10, driver_brake=n < 15, enable=n >= 10, **ok)
    assert o.mode == AUTO
    return c, n


def test_brake_pedal_takes_over_at_once():
    c, n = started()
    o = c.step(now_ms=n * 10 + 10, driver_brake=1, **ok)
    assert o.mode == READY and not o.steer_on and not o.pedals_on


def test_grabbing_the_wheel_takes_over():
    c, n = started()
    for k in range(1, 9):
        c.receive(encode(0, 1.5, True, n + k), (n + k) * 10)
        o = c.step(now_ms=(n + k) * 10, driver_torque=-5.0, **ok)
    assert o.mode == READY


@pytest.mark.parametrize("bad", [dict(speed=1.0), dict(driver_brake=0), dict(speed_ok=0), dict(estop=1),
                                 dict(speed=math.nan), dict(steer=math.nan)])
def test_refuses_to_start(bad):
    c = Controller()
    for n in range(30):
        c.receive(encode(0, 1, True, n), n * 10)
        o = c.step(**{**dict(now_ms=n * 10, driver_brake=1, enable=n > 10), **ok, **bad})
        assert o.mode != AUTO


def test_refuses_to_start_without_a_healthy_computer():
    for frames in (False, True):
        c = Controller()
        for n in range(30):
            if frames:
                c.receive(encode(0, 1, False, n), n * 10)
            assert c.step(now_ms=n * 10, driver_brake=1, enable=n > 10, **ok).mode == READY


def test_estop_reset_never_resumes_driving():
    c, n = started()
    seq = [dict(estop=1)] * 5 + [dict()] * 5 + [dict(driver_brake=1)] * 5 + [dict(driver_brake=1, enable=1)] * 5 + [dict()] * 20
    for k, kw in enumerate(seq, 1):
        c.receive(encode(0, 1.5, True, n + k), (n + k) * 10)
        o = c.step(now_ms=(n + k) * 10, **ok, **kw)
        assert o.mode == (ESTOP if k <= 15 else READY)


def test_random_inputs_never_break_the_rules():
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(40):
        c, n = started()
        steer = 0.0
        t = n * 10
        for k in range(300):
            dt = int(rng.choice([10, 10, 10, 20, 300], p=[.4, .3, .2, .09, .01]))
            t += dt
            if rng.random() < 0.9:
                c.receive(encode(rng.uniform(-3, 3), rng.uniform(0, 60), rng.random() < 0.995, n + k + 1), t)
            sp = rng.choice([rng.uniform(0, 2.5), rng.uniform(0, 4), math.nan], p=[.98, .015, .005])
            foot, stop = rng.random() < 0.01, rng.random() < 0.003
            o = c.step(now_ms=t, speed=sp, steer=steer, speed_ok=1, steer_ok=1, driver_brake=foot, estop=stop,
                       enable=rng.random() < 0.3, driver_torque=rng.normal(0, 1))
            seen.add(o.mode)
            assert math.isfinite(o.steer) and 0 <= o.throttle <= 0.25 and 0 <= o.brake <= 0.75
            assert abs(o.steer) <= 0.5501 and not (o.throttle > 0 and o.brake > 0)
            assert o.mode == AUTO or o.throttle == 0
            if stop:
                assert o.mode == ESTOP and o.brake == 0.75
            if o.mode == READY:
                assert not o.steer_on and not o.pedals_on
            if o.steer_on:
                assert abs(o.steer - steer) <= 0.35 * 0.05 + 1e-4 or o.mode == STOPPING
                steer = o.steer
    assert seen == {READY, AUTO, STOPPING, ESTOP}


# ---------------------------------------------------------------- teaching
def test_bad_recordings_are_refused():
    line = np.c_[np.arange(0, 30, 0.1), np.zeros(300)]
    jump = line.copy()
    jump[150:, 1] += 5
    a = np.linspace(0, 6, 300)
    for xy in (line[:20], jump, np.c_[2.5 * np.cos(a), 2.5 * np.sin(a)], np.full((50, 2), np.nan)):
        with pytest.raises(ValueError):
            Route.from_log(xy)


def test_save_and_load(tmp_path):
    ROUTE.save(tmp_path / "r.json")
    assert np.allclose(Route.load(tmp_path / "r.json").pts, ROUTE.pts, atol=1e-3)
