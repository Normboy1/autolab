"""The sliding car, the driver and the race, on a made-up circuit (no network)."""
import copy
import math
import random

import numpy as np
import pytest

from motorsport.driver import SIDE, Circuit, Driver, Other
from motorsport.dynamics import CAR_2022, AxleCar, RaceCar, axle_loads
from motorsport.race import CONTROL_EVERY, WET_LOSS, Race
from motorsport.sensing import MEMORY, Lookout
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
    s, n = circuit.locate(d.rc.st.x, d.rc.st.y, 502.0)      # from a slightly wrong guess
    assert (s, n) == (pytest.approx(500.0, abs=0.01), pytest.approx(1.5, abs=0.01))


def test_solo_lap_stays_on_the_road_near_the_planned_time(circuit):
    r = Race(circuit, cars=1, laps=2, flying=True)
    e, worst = r.entries[0], 0.0
    while not r.done and r.t < 200:
        r.step()
        if r.t > 4:                                         # it is dropped mid-corner at speed: let it settle first
            worst = max(worst, abs(e.n))
    planned = circuit.ds * sum(1 / e.d.planned(s) for s in circuit.s)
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
    assert [e.s for e in a.entries] == [e.s for e in b.entries]


# ---- what the car works out for itself

def test_navigator_keeps_its_place_with_noisy_sensors(circuit):
    r = Race(circuit, cars=1, laps=1, flying=True)
    e, off, heading = r.entries[0], [], []
    while r.t < 30:
        sensing, now = r.k % CONTROL_EVERY == 0, copy.copy(e.d.rc.st)
        r.step()
        if sensing and r.t > 2:                             # compare with where the car was at the moment it looked
            off.append(math.hypot(e.d.nav.st.x - now.x, e.d.nav.st.y - now.y))
            heading.append(abs(math.remainder(e.d.nav.st.psi - now.psi, 2 * math.pi)))
    assert 0 < max(off) < 0.12 and max(heading) < 0.01      # wrong, as real sensors are, but never by much


def test_learns_that_the_road_is_slippery(circuit):
    r = Race(circuit, cars=1, laps=9, flying=True)
    e = r.entries[0]
    while r.t < 20:
        r.step()
    assert e.d.grip.value > 0.93                            # dry: no false alarm
    r.raining = True                                        # the car is told it rains, not how slippery it is
    while r.t < 75:
        r.step()
    assert r.wet == pytest.approx(1.0) and e.d.rc.surface == pytest.approx(1 - WET_LOSS)
    assert e.d.grip.value == pytest.approx(1 - WET_LOSS, abs=0.09)


def test_rain_costs_time_but_not_the_car(circuit):
    laps = {}
    for rain in (None, 5.0):
        r = Race(circuit, cars=1, laps=4, flying=True, rain_at=rain)
        while not r.done and r.t < 400:
            r.step()
        assert r.done and r.entries[0].off_count == 0
        laps[rain] = r.entries[0].finish
    assert laps[5.0] > 1.05 * laps[None]


def test_a_hidden_car_is_remembered_then_forgotten():
    look = Lookout(random.Random(1))
    both = {1: (15.0, 0.0, 50.0, 0.0), 2: (40.0, 3.0, 50.0, 0.0)}
    hidden = {1: (15.0, 0.0, 50.0, 0.0), 2: (40.0, 0.0, 50.0, 0.0)}
    assert set(look.update(50.0, both, 0.05)) == {1, 2}     # side by side: sees both
    assert set(look.update(50.0, hidden, 0.05)) == {1, 2}   # one behind the other: still remembers it
    for _ in range(int(MEMORY / 0.05) + 1):
        seen = look.update(50.0, hidden, 0.05)
    assert set(seen) == {1}


def test_snapshot_reports_belief_and_truth(circuit):
    r = Race(circuit, cars=3, laps=1, seed=2)
    for _ in range(1500):
        r.step()
    f = r.snapshot()
    assert len(f["cars"]) == 3 and f["surface"] == 1.0
    assert all(c["i"] not in c["sees"] for c in f["cars"])
