"""The sliding car, the driver and the race, on a made-up circuit (no network)."""
import math

import numpy as np
import pytest

from motorsport.driver import SIDE, Circuit, Driver, Other
from motorsport.dynamics import CAR_2022, AxleCar, RaceCar, axle_loads
from motorsport.race import Race
from motorsport.track import Track
from motorsport.vehicle import G, Car


@pytest.fixture(scope="module")
def circuit():
    # a rounded, kinked loop of about 2.5 km with left and right corners, 12 m wide
    th = np.linspace(0, 2 * math.pi, 300, endpoint=False)
    r = 330 * (1 + 0.24 * np.cos(3 * th) + 0.07 * np.sin(5 * th))
    n = np.full(300, 6.0)
    return Circuit(Track.from_points("test", np.column_stack([1.35 * r * np.cos(th), r * np.sin(th)]), n, n))


def test_braking_moves_load_forward_and_keeps_the_total():
    c = Car(**CAR_2022)
    f0, r0, _ = axle_loads(c, 50, 0)
    f1, r1, _ = axle_loads(c, 50, -30)
    assert f1 > f0 and r1 < r0 and f1 + r1 == pytest.approx(f0 + r0)


def test_steady_corner_matches_geometry():
    rc = RaceCar(Car(**CAR_2022))
    rc.st.vx = 15.0
    for _ in range(600):                                    # gentle corner at constant speed: yaw rate close to v tan(steer) / L
        rc.step(0.04, rc.car.drag(rc.st.vx) + 200, 0.005)
    assert rc.st.r == pytest.approx(rc.st.vx * math.tan(0.04) / 3.6, rel=0.15)


def test_tyres_limit_cornering():
    rc = RaceCar(Car(**CAR_2022))
    rc.st.vx = 40.0
    peak = 0.0
    for _ in range(200):
        rc.step(0.3, 0.0, 0.005)                            # far too much steering
        f, r, mu = rc.loads(rc.st.vx, rc.st.ax)
        peak = max(peak, abs(rc.st.ay) * rc.car.mass / (mu * (f + r)))
    assert peak <= 1.001


def test_axle_model_is_never_faster_than_the_point_mass():
    k = np.array([0.002, 0.01, 0.03])
    assert np.all(AxleCar(**CAR_2022).corner_speed(k) <= Car(**CAR_2022).corner_speed(k) + 1e-3)
    c = AxleCar(**CAR_2022)
    assert c.decel_limit(60, 20.0) < c.decel_limit(60, 0.0) and c.decel_limit(60, 0.0) > 2 * G


def test_locate_inverts_place(circuit):
    d = Driver(circuit, RaceCar(Car(**CAR_2022)))
    d.place(500.0, 1.5, 30.0)
    d.s += 2.0                                              # a slightly wrong guess
    d.locate()
    assert (d.s, d.n) == (pytest.approx(500.0, abs=0.01), pytest.approx(1.5, abs=0.01))


def test_solo_lap_stays_on_the_road_near_the_planned_time(circuit):
    r = Race(circuit, cars=1, laps=2, flying=True)
    e, worst = r.entries[0], 0.0
    while not r.done and r.t < 200:
        r.step()
        if r.t > 4:                                         # it is dropped mid-corner at speed: let it settle first
            worst = max(worst, abs(e.d.n))
    planned = circuit.ds * sum(1 / v for v in e.d.v_plan)
    assert r.done and e.off_count == 0 and worst < 1.6
    assert e.best == pytest.approx(planned, rel=0.03)       # the plan leaves out tyre drag in corners and pedal delay


def test_follows_a_slower_car_when_there_is_no_room(circuit):
    d = Driver(circuit, RaceCar(Car(**CAR_2022)))
    s = circuit.s[int(np.argmax(np.abs(circuit.kappa_np)))]  # the tightest corner: no passing here
    d.place(s, 0.0, 30.0)
    d.plan([Other(9.0, 0.0, 20.0)])
    assert d.why == "Following" and d.limit < 21


def test_leaves_room_for_a_car_alongside(circuit):
    d = Driver(circuit, RaceCar(Car(**CAR_2022)))
    for s in np.arange(0, circuit.L, 50.0):
        d.place(float(s), 0.0, 40.0)
        lo, hi = d.room(40.0, 2.6)
        if hi - lo > 2 * SIDE + 1:
            d.plan([Other(0.0, 2.0, 40.0)])
            assert d.goal <= max(2.0 - SIDE, d.room(40.0)[0]) + 1e-6


def test_race_finishes_without_contact(circuit):
    r = Race(circuit, cars=5, laps=2, seed=3)
    while not r.done and r.t < 300:
        r.step()
    assert r.done and r.contacts == 0 and sum(e.off_count for e in r.entries) == 0
    assert sorted(r.order) == list(range(5))


def test_same_seed_same_race(circuit):
    a, b = (Race(circuit, cars=3, laps=1, seed=5) for _ in range(2))
    for _ in range(3000):
        a.step()
        b.step()
    assert [e.d.s for e in a.entries] == [e.d.s for e in b.entries]
