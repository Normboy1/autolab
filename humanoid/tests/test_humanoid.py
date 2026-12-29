"""The robot model needs MuJoCo and the maker's files (python -m humanoid.robot fetches them); skipped without them."""
import os

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from humanoid import env, robot, show  # noqa: E402

if not os.path.exists(robot.XML):
    pytest.skip("the T800 model is not on this machine: python -m humanoid.robot", allow_module_level=True)
trained = pytest.mark.skipif(not os.path.exists(show.WALK), reason="no trained walker")


def test_robot_weighs_what_its_maker_says():
    m = robot.build(full=True, dt=0.002)
    assert m.nu == robot.JOINTS == 25
    assert 80 < m.body_mass.sum() < 90


def test_mirror_twice_is_the_same():
    x = np.random.default_rng(0).normal(size=env.OBS)
    y = x[env.OBS_FLIP] * env.OBS_SIGN
    assert np.allclose(y[env.OBS_FLIP] * env.OBS_SIGN, x)
    assert (robot.MIRROR[robot.MIRROR] == np.arange(robot.JOINTS)).all()


def test_mirrored_robots_stay_mirrored():
    """A robot and its mirror image, given mirrored orders, must do mirrored things."""
    w = env.Walk(2, threads=1, variants=1, push=0, noise=0)
    w.reset(np.arange(2))
    w.state[:] = 0
    w.qpos[:] = w.home
    w.delay[:], w.command[0], w.command[1], w.clock[:] = 0, (0.5, 0.2, 0.3), (0.5, -0.2, -0.3), (0.1, 0.6)
    rng = np.random.default_rng(1)
    for _ in range(8):
        a = rng.normal(size=env.N) * 0.3
        w.step(np.stack([a, a[env.FLIP] * env.FLIP_SIGN]))
    obs, _ = w.look()
    assert np.abs(obs[0] - obs[1][env.OBS_FLIP] * env.OBS_SIGN).max() < 0.05


def test_controller_in_the_exam_matches_training():
    """The exam rebuilds the controller's view of the world by itself. Both must see the same thing."""
    w = env.Walk(1, threads=1, variants=1, push=0, noise=0)
    seen = {}

    class Spy(show.Controller):
        def __init__(self):
            self.w = [(np.zeros((env.N, env.OBS)), np.zeros(env.N))]
            self.reset(clock=float(w.clock[0]))

    c = Spy()
    c.act = w.act[0].copy()
    real = np.concatenate

    def catch(parts, *a, **k):
        out = real(parts, *a, **k)
        seen.setdefault("x", out)
        return out

    obs, _ = w.look()
    q, v = w.qpos[0], w.qvel[0]
    np.concatenate = catch
    try:
        c(v[3:6], env.turn_back(q[None, 3:7], np.array([[0.0, 0, -1]]))[0], q[7:], v[6:], w.command[0])
    finally:
        np.concatenate = real
    assert np.allclose(seen["x"], obs[0], atol=1e-5)


def test_motors_alone_do_not_keep_it_up():
    """Holding the standing pose without feedback falls over: the balance comes from the controller."""
    r = show.Robot(robot.build(full=True, dt=0.002), lambda *a: robot.STAND)
    for _ in range(300):
        r.step((0, 0, 0))
    assert r.fallen


@trained
def test_walks_forward_without_falling():
    r = show.Robot(robot.build(full=True, dt=0.002), show.Controller())
    for _ in range(400):
        r.step((0.6, 0, 0))
    assert not r.fallen
    assert np.linalg.norm(r.d.qpos[:2]) > 3.5


@trained
def test_walks_to_a_clicked_point():
    from humanoid import app
    s = app.Session(seed=0)
    s.call("go", {"x": -2.0, "y": 1.5})                 # behind it: it has to turn round first
    for _ in range(1000):
        s.step()
        if s.goal is None:
            break
    assert s.goal is None and s.falls == 0
    assert np.hypot(*(s.r.d.qpos[:2] - [-2.0, 1.5])) < 0.3


@trained
def test_trouble_passes_and_leaves_nothing_behind():
    from humanoid import app
    s = app.Session(seed=0)
    for kind in ("ice", "knee", "pack"):
        s.cause(kind)
    assert s.m.actuator_gainprm[3, 0] < s.usual["actuator_gainprm"][3, 0]
    for x in s.trouble.values():
        x[0] = 0.01
    s.step()
    assert not s.trouble and all((getattr(s.m, k) == v).all() for k, v in s.usual.items())
    for bad in ({"kind": "meteor"}, {}):
        with pytest.raises((ValueError, KeyError)):
            s.call("trouble", bad)
    with pytest.raises(ValueError):
        s.call("drive", {"forward": float("nan"), "left": 0, "turn": 0})
