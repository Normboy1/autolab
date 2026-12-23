"""The classical control stack: model, mixer, attitude maths, racing line, inner and racing loops."""
import math
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("AEROSIM_DATA", os.path.join(ROOT, "data"))

pytest.importorskip("scipy")

from aerosim.control.model import QuadModel, accel_to_attitude, att_error, euler_to_quat, quat_to_R, yaw_of  # noqa: E402


@pytest.fixture(scope="module")
def m():
    return QuadModel.aigp()


def test_mixer_round_trip(m):
    T, tau = 0.8 * m.max_total * 0.5, np.array([0.3, -0.2, 0.05])
    f = m.mix(T, tau)
    got = m.B @ f
    assert np.allclose(got, [T, *tau], atol=1e-6)
    assert np.all(f >= 0) and np.all(f <= m.max_total / 4 + 1e-9)


def test_mixer_saturation_keeps_roll_pitch(m):
    f = m.mix(0.95 * m.max_total, np.array([2.0, 0.0, 1.0]))
    tx = (m.B @ f)[1]
    assert tx == pytest.approx(2.0, rel=0.05)       # roll/pitch have priority over collective and yaw


def test_hover_command(m):
    u = m.command(np.full(4, m.mass * 9.81 / 4))
    assert np.allclose(u, 0.5395, atol=0.01)        # measured hover command in the engine


def test_accel_to_attitude(m):
    for a, yaw in [([0, 0, 0], 0.3), ([3, -2, -1], -1.0), ([-5, 4, 2], 2.5)]:
        q, thr = accel_to_attitude(np.array(a, float), yaw, m, math.radians(70))
        R = quat_to_R(q)
        f = -R[:, 2] * thr * m.max_total / m.mass          # thrust along -body z
        assert np.allclose(f + [0, 0, 9.81], a, atol=1e-6)
        xc = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        assert abs(R[:, 1] @ xc) < 1e-9                    # nose in the vertical plane of the heading


def test_tilt_limit(m):
    q, _ = accel_to_attitude(np.array([30.0, 0, 0]), 0.0, m, math.radians(40))
    tilt = math.degrees(math.acos(quat_to_R(q)[2, 2]))
    assert tilt == pytest.approx(40.0, abs=1e-6)


def test_att_error():
    q = euler_to_quat(0, 0, 0)
    q_d = euler_to_quat(math.radians(10), 0, 0)
    e = att_error(q, q_d)
    assert np.allclose(e, [math.radians(10), 0, 0], atol=1e-9)


def test_teacher_action_round_trip():
    from aerosim.aigp.rl import action_to_attitude
    from aerosim.control.teacher import command_to_action
    q_now = euler_to_quat(0.1, -0.05, 0.7)
    q_d = euler_to_quat(math.radians(20), math.radians(-15), 0.9)
    a = command_to_action(q_d, 0.45, q_now)
    q2, thr = action_to_attitude(a, q_now)
    assert np.allclose(quat_to_R(q2)[:, 2], quat_to_R(q_d)[:, 2], atol=1e-6)
    assert thr == pytest.approx(0.45, abs=1e-6)
    assert yaw_of(q2) == pytest.approx(0.9, abs=1e-6)


def test_racing_line_through_gates():
    from aerosim.aigp import spec
    from aerosim.control.planner import RacingLine
    from aerosim.control.runner import load_track
    tr = load_track("vq2")
    gates = spec.load_gates(tr)
    line = RacingLine(gates, np.asarray(gates[0].center, float) + [-3, 0, 1.0], laps=int(tr.get("laps", 1)))
    for g in gates:
        c = np.asarray(g.center, float)
        s = line.project(c)
        assert np.linalg.norm(line.ref(s)["p"] - c) < 0.05
    assert np.all(line.v > 0) and line.lap_time_estimate() > 0


@pytest.mark.parametrize("name", ["pid", "lqr", "mpc"])
def test_inner_loops_are_stable(name):
    pytest.importorskip("osqp")
    from aerosim.control.bench import step_test
    from aerosim.control.inner import make_inner
    r = step_test(make_inner(name))
    assert not r["crashed"]
    assert r["peak_after_0.25s_deg"] < 10.0           # tilt settled a quarter second after each step
    assert r["alt_drift_m"] < 0.5


@pytest.mark.parametrize("race,inner", [("mpc", "lqr"), ("mpc", "mpc")])
def test_mpc_finishes_vq2(race, inner):
    pytest.importorskip("osqp")
    from aerosim.control.runner import run_race
    r = run_race(race, inner, "vq2", seed=0)
    assert r["finished"], r
    assert r["race_time"] < 40.0
    assert r["track_rms_m"] < 0.4
