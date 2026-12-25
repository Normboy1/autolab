"""Checks against closed-form answers (no network: synthetic tracks)."""
import math

import numpy as np
import pytest

from motorsport.lapsim import simulate
from motorsport.raceline import min_curvature
from motorsport.track import Track
from motorsport.vehicle import Car


def circle(R=200.0, n=400, w=6.0):
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return Track.from_points("circle", np.column_stack([R * np.cos(th), R * np.sin(th)]), np.full(n, w), np.full(n, w))


def test_circle_length_and_curvature():
    t = circle()
    assert t.length == pytest.approx(2 * math.pi * 200, rel=1e-6)
    k = t.curvature(t.resample(5.0))
    assert np.allclose(k, 1 / 200, rtol=1e-4)                  # counter-clockwise: positive, turning left
    assert t.winding() == pytest.approx(1.0, abs=1e-3)


def test_frenet_roundtrip():
    t = circle()
    s0 = np.array([10.0, 300.0, 900.0])
    q = t.position(s0) + 2.5 * t.normal(s0)
    s, n = t.to_frenet(q)
    assert np.allclose(s, s0, atol=1e-6) and np.allclose(n, 2.5, atol=1e-6)


def test_raceline_hugs_inside_of_circle():
    # on a circle the minimum-curvature line is the outermost circle (largest radius) inside the limits
    t = circle(w=6.0)
    r = min_curvature(t, car_width=2.0, margin=0.5)
    assert np.allclose(r.offset, -4.5, atol=1e-3)               # right = outside on a left-hand circle
    assert r.line.length == pytest.approx(2 * math.pi * 204.5, rel=1e-4)


def test_corner_speed_closed_form():
    # no downforce, no drag, no load sensitivity: v = sqrt(mu g R)
    car = Car(cla=0.0, cda=0.0, crr=0.0, load_sens=0.0, mu0=1.5)
    R = 50.0
    assert car.corner_speed(np.array([1 / R]))[0] == pytest.approx(math.sqrt(1.5 * 9.81 * R), rel=1e-6)
    # with downforce: m v^2 / R = mu (m g + 1/2 rho ClA v^2)  ->  v^2 = mu m g / (m / R - mu 1/2 rho ClA)
    car = Car(cla=4.0, cda=0.0, crr=0.0, load_sens=0.0, mu0=1.5)
    v2 = 1.5 * car.mass * 9.81 / (car.mass / R - 1.5 * 0.5 * car.rho * 4.0)
    assert car.corner_speed(np.array([1 / R]))[0] == pytest.approx(math.sqrt(v2), rel=1e-6)


def test_top_speed_power_balance():
    # long straight: top speed where P/v = drag + rolling resistance
    car = Car(v_max=200.0)
    s = np.arange(0, 20000.0, 2.0)
    res = simulate(car, s, np.zeros_like(s))
    f = lambda v: car.power / v - car.drag(v) - car.crr * car.fz(v)   # noqa: E731
    lo, hi = 10.0, 200.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    assert res.v.max() == pytest.approx(lo, rel=1e-3)


def test_corner_speed_includes_drag():
    # with drag the steady corner speed is lower: the rear tyres must also push against drag
    R = 300.0
    free = Car(cda=0.0, crr=0.0).corner_speed(np.array([1 / R]))[0]
    real = Car().corner_speed(np.array([1 / R]))[0]
    assert real < free
    car = Car()
    assert car.sustainable(real - 1e-6, 1 / R) and not car.sustainable(real + 1e-3, 1 / R)


def test_lap_on_circle_is_constant_speed():
    t = circle()
    s = t.resample(2.0)
    car = Car()
    res = simulate(car, s, t.curvature(s))
    vc = car.corner_speed(np.array([1 / 200]))[0]
    assert np.allclose(res.v, vc, rtol=1e-6)
    assert res.lap_time == pytest.approx(t.length / vc, rel=1e-3)
