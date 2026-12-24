"""GPS-denied navigation, step 1: sensors, harness and baselines."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from nav.baselines import AirspeedDR, InsOnly  # noqa: E402
from nav.harness import Run, errors  # noqa: E402
from nav.sensors import G0, Baro, Gps, Imu, ImuSpec, Mag, quat_to_R  # noqa: E402


def still():
    """A level aircraft at rest: what the sensors should read is known exactly."""
    return SimpleNamespace(p=np.array([0.0, 0.0, -100.0]), vel=np.zeros(3), q=np.array([1.0, 0, 0, 0]),
                           w=np.zeros(3), accel_body=np.array([0.0, 0.0, -G0]), airspeed=0.0)


def test_imu_noise_and_bias_are_realistic():
    rng = np.random.default_rng(0)
    imu, f, dt = Imu(rng), still(), 1 / 200
    g, a = zip(*[imu.measure(f, dt) for _ in range(4000)])
    g, a = np.array(g), np.array(a)
    s = ImuSpec()
    assert np.std(g[:, 0]) == pytest.approx(s.gyro_nd / np.sqrt(dt), rel=0.2)
    assert np.std(a[:, 0]) == pytest.approx(s.accel_nd / np.sqrt(dt), rel=0.2)
    assert np.all(np.abs(g.mean(0)) < 5 * s.gyro_bias0)
    assert a.mean(0)[2] == pytest.approx(-G0, abs=0.1)


def test_baro_drifts_slowly():
    rng = np.random.default_rng(1)
    b, f = Baro(rng), still()
    h = [b.measure(f, 1 / 50) for _ in range(50 * 600)]
    assert abs(np.mean(h[:500]) - 100) < 1.0
    assert abs(np.mean(h[-500:]) - 100) < 5.0


def test_mag_heading():
    rng = np.random.default_rng(2)
    m, f = Mag(rng), still()
    f.q = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])        # heading 90 deg (east)
    v = np.mean([m.measure(f, 0.02) for _ in range(200)], axis=0)
    world = quat_to_R(f.q) @ v
    assert np.degrees(np.arctan2(world[1], world[0])) == pytest.approx(4, abs=4)


def test_gps_modes_and_latency():
    rng = np.random.default_rng(3)
    g, f = Gps(rng), still()
    fixes = [g.measure(f, k * 0.2, 0.2) for k in range(10)]
    assert all(x is not None for x in fixes[1:])
    assert fixes[5]["t"] == pytest.approx(0.8)                            # 0.1 s latency, 5 Hz
    g.set_mode("denied")
    assert g.measure(f, 2.2, 0.2) is None
    g.set_mode("spoofed", direction_deg=90, rate=3.0)
    for k in range(50):
        fix = g.measure(f, 2.4 + 0.2 * k, 0.2)
    assert fix["pos"][1] > 20                                             # dragged east


@pytest.fixture(scope="module")
def flight():
    from matrix.world import World
    run = Run(World(), seed=2, gps_off_at=20.0, duration=140.0, camera=False)
    run.add(InsOnly())
    run.add(AirspeedDR())
    return run.go()


def test_baselines_track_while_gps_is_up(flight):
    for nm in ("INS only", "airspeed dead reckoning"):
        t, dh, _ = errors(flight, nm)
        assert np.max(dh[(t > 5) & (t < 19)]) < 15


def test_ins_diverges_and_dead_reckoning_drifts(flight):
    assert not flight["crashed"]
    t, ins, _ = errors(flight, "INS only")
    _, dr, _ = errors(flight, "airspeed dead reckoning")
    assert ins[-1] > 150                         # 2 minutes of free inertial: hundreds of metres
    assert dr[-1] < ins[-1] and dr[-1] < 250
