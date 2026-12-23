"""Dogfight game: damage changes the physics, gun ballistics, and a short battle runs."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from aerosim.combat.damage import Damage, hit_spheres  # noqa: E402
from aerosim.combat.pilot import GUN_K, GUN_V0, time_of_flight  # noqa: E402
from aerosim.fdm.quadplane import QuadplaneFDM  # noqa: E402


def _aero(fdm, dmg, alpha=0.05, V=16.0):
    qbar = 0.5 * 1.225 * V * V
    CL, CD, _ = fdm.static(alpha, V)
    return dmg.hook(fdm, alpha, 0.0, qbar, CL, CD, 0.0, 0.0, 0.0, V)


def test_intact_aircraft_has_no_damage_forces():
    f = QuadplaneFDM("stork")
    F, M = _aero(f, Damage(f))
    assert np.allclose(F, 0) and np.allclose(M, 0)


def test_left_wing_damage_loses_lift_and_rolls_left():
    f = QuadplaneFDM("stork")
    d = Damage(f)
    for _ in range(4):
        d.apply_hit("wing_L")
    assert d.dead and "left wing" in d.cause()
    F, M = _aero(f, d)
    assert F[2] > 0           # less lift (lift is -z in FRD)
    assert M[0] < 0           # left wing drops


def test_motor_hits_reduce_thrust_and_battery_kill_cuts_power():
    f = QuadplaneFDM("stork")
    d = Damage(f)
    d.apply_hit("motor")
    assert 0 < f.pusher.efficiency < 1
    for _ in range(3):
        d.apply_hit("battery")
    assert f.pusher.efficiency == 0 and d.frozen


def test_time_of_flight_matches_drag_integration():
    s, v, t, dt = 0.0, GUN_V0, 0.0, 1e-4
    while s < 150.0:
        v -= GUN_K * v * v * dt
        s += v * dt
        t += dt
    assert time_of_flight(150.0) == pytest.approx(t, rel=1e-3)


def test_hit_spheres_cover_the_span():
    C, R, N = hit_spheres()
    assert max(C[:, 1] + R) > 0.8 and min(C[:, 1] - R) < -0.8
    assert {"wing_L", "wing_R", "tail", "motor", "battery", "avionics", "fuselage"} <= set(N)


def test_short_battle_runs():
    from aerosim.combat.battle import Battle
    b = Battle(seed=3, per_team=1).run(3.0)
    assert b.frames and all(not c.fdm.crashed for c in b.crafts)
    s = b.summary()
    assert len(s["pilots"]) == 2 and math.isfinite(s["duration_s"])
