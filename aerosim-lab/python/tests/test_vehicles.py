"""Bring-your-own-drone: builder, thrust-stand import, URDF import, checks, N-rotor control, open world."""
import json
import math
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EX = os.path.join(ROOT, "data", "vehicles", "examples")
os.environ.setdefault("AEROSIM_DATA", os.path.join(ROOT, "data"))

from aerosim.vehicles import build, check, frame_rotors, load_vehicle  # noqa: E402
from aerosim.vehicles.check import allocation  # noqa: E402


def _hex_spec(**kw):
    return {"name": "t_hex", "frame": "hex_x", "wheelbase_mm": 680, "mass_g": 3400, "motor": {"kv": 400},
            "prop": {"diameter_in": 13, "pitch_in": 4.4}, "battery": {"cells": 6, "capacity_mah": 10000}, **kw}


def test_quad_x_matches_engine_order():
    r = frame_rotors("quad_x", 0.165)
    d = 0.165 / math.sqrt(2)
    assert [x["spin"] for x in r] == [1, 1, -1, -1]
    assert np.allclose([x["position"][:2] for x in r], [[d, d], [-d, -d], [d, -d], [-d, d]])


@pytest.mark.parametrize("frame,n", [("hex_x", 6), ("hex_plus", 6), ("octo_x", 8), ("y6", 6), ("x8", 8), ("quad_plus", 4)])
def test_frames_balanced(frame, n):
    r = frame_rotors(frame, 0.3)
    assert len(r) == n
    assert sum(x["spin"] for x in r) == 0                      # yaw-balanced
    assert np.allclose(np.mean([x["position"][:2] for x in r], 0), 0, atol=1e-9)
    v = {"mass": 2.0, "rotors": r, "prop": {"max_thrust": 10, "torque_ratio": 0.016}}
    assert np.linalg.matrix_rank(allocation(v)) == 4


def test_spec_sheet_builds_and_checks():
    v = build(_hex_spec())
    assert len(v["rotors"]) == 6 and v["mass"] == 3.4
    rep = check(v)
    assert not rep["errors"], rep["errors"]
    assert 2.0 < rep["thrust_to_weight"] < 5.0
    assert rep["estimated"]                                     # it says what it guessed


def test_underpowered_drone_is_flagged():
    rep = check(build(_hex_spec(mass_g=12000)))
    assert rep["errors"] or rep["warnings"]


def test_max_thrust_overrides_kv():
    v = build(_hex_spec(motor={"max_thrust_g": 2000}))
    assert v["prop"]["max_thrust"] == pytest.approx(2.0 * 9.81, rel=1e-6)


def test_thrust_test_import(tmp_path):
    from aerosim.vehicles.thrust_test import fit_thrust_test, parse
    d = parse(os.path.join(EX, "quad7_motor_test.csv"))
    assert d["u"].min() >= 0 and d["u"].max() == pytest.approx(1.0)        # microseconds -> 0..1
    assert d["thrust"].max() == pytest.approx(1.9 * 9.81, rel=0.05)          # kgf -> N
    res = fit_thrust_test(os.path.join(EX, "quad7_motor_test.csv"), diameter_m=7 * 0.0254, out_dir=str(tmp_path))
    assert res["fit_rms_pct"] < 6
    tab = json.load(open(res["table"]))
    assert 0.08 < np.median(tab["static"]["CT"]) < 0.13
    # percent throttle + grams, no rpm
    rows = [{"Throttle (%)": u, "Thrust (g)": 1500 * (u / 100) ** 2} for u in range(10, 101, 10)]
    r2 = fit_thrust_test(rows)
    assert r2["max_thrust"] == pytest.approx(1.5 * 9.81, rel=0.02)


def test_urdf_import():
    from aerosim.vehicles.urdf import load_urdf
    u = load_urdf(os.path.join(EX, "urdf_quad.urdf"))
    assert u["mass"] == pytest.approx(1.5)
    assert len(u["rotors"]) == 4
    assert [r["spin"] for r in u["rotors"]] == [1, 1, -1, -1]              # from the Gazebo plugins
    # the centre of mass sits forward of the frame centre: positions are relative to it
    assert u["rotors"][0]["position"][0] < 0.18 and u["rotors"][1]["position"][0] < -0.18
    assert u["rotors"][0]["position"][1] == pytest.approx(0.18)             # rotor_0 sits at y = -0.18 in the URDF (y left): +0.18 in FRD (y right)
    assert u["propulsion"]["max_thrust"] == pytest.approx(8.54858e-06 * 1100 ** 2)
    assert u["visual"]


def test_resolve_and_scenario():
    import aerosim
    from aerosim.vehicles.resolve import scenario_with_vehicle
    v = load_vehicle(os.path.join(EX, "hex_survey.yaml"))
    sc = scenario_with_vehicle("scenarios/racing_aigp_vq.json", v)
    sim = aerosim.Simulation()
    sim.load_scenario_json(json.dumps(sc))
    assert len(sim.state(0)["actuators"]) == 6


def test_hex_mixer_round_trip():
    from aerosim.control.model import QuadModel
    m = QuadModel.from_vehicle(build(_hex_spec()))
    assert m.n == 6
    T, tau = m.hover_thrust * 1.2, np.array([0.8, -0.5, 0.1])
    f = m.mix(T, tau)
    assert np.allclose(m.B @ f, [T, *tau], atol=1e-6)
    assert np.allclose(m.hover_share(), m.hover_thrust / 6)


def test_mission_env_and_action_round_trip():
    pytest.importorskip("gymnasium")
    from aerosim.openworld import OBS_DIM, MissionEnv
    env = MissionEnv(build(_hex_spec()), seed=3)
    o, _ = env.reset(seed=3)
    assert o.shape == (OBS_DIM,) and np.all(np.isfinite(o))
    a = np.array([0.3, -0.2, 0.5, 0.1])
    q, t = env.action_to_command(a, env.raw["attitude"])
    assert np.allclose(env.command_to_action(q, t, env.raw["attitude"]), a, atol=1e-6)
    assert env.thrust_from_action(0.0) == pytest.approx(env.hover)
    o, r, term, trunc, info = env.step(np.zeros(4))
    assert o.shape == (OBS_DIM,)


def test_controller_flies_a_mission():
    pytest.importorskip("osqp")
    from aerosim.openworld import run_mission
    r = run_mission("pid", "engine", vehicle=os.path.join(EX, "quad7_stand.yaml"), seed=1, n_waypoints=2)
    assert r["finished"] and not r["crashed"], r


def test_flight_check_passes_x500():
    from aerosim.vehicles import flight_check
    out = flight_check("x500")
    assert out["result"] == "PASS", out
