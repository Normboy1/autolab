"""CAD-designed fixed wing (data/vehicles/kestrel.json) and the python fixed-wing autonomy."""
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))

aerosim = pytest.importorskip("aerosim")
from aerosim.fixedwing import (AirframeMesh, FixedWingPilot, LoopSpec, design_gains,  # noqa: E402
                               euler_to_quat, load_fixed_wing)

KESTREL = os.path.join(ROOT, "data", "vehicles", "kestrel.json")
CAD = os.path.join(ROOT, "data", "vehicles", "kestrel_cad")


def test_vehicle_file_consistent_with_cad_report():
    v = load_fixed_wing("kestrel")
    rep = json.load(open(os.path.join(CAD, "design_report.json")))
    assert v["type"] == "fixed_wing"
    assert v["mass"] == pytest.approx(sum(p["mass_kg"] for p in rep["parts"]), abs=2e-3)
    I = np.array(v["inertia"])
    assert np.allclose(I, I.T) and np.all(np.linalg.eigvalsh(I) > 0)
    # triangle inequality of a physical inertia tensor
    assert I[0, 0] + I[1, 1] >= I[2, 2] and I[1, 1] + I[2, 2] >= I[0, 0]
    a = v["aero"]
    # statically stable in pitch and yaw, dihedral effect, damped, controls with the engine's signs
    assert a["Cma"] < 0 and a["Cnb"] > 0 and a["Clb"] < 0
    assert a["Cmq"] < 0 and a["Clp"] < 0 and a["Cnr"] < 0
    assert a["Clda"] > 0 and a["Cmde"] < 0 and a["Cndr"] < 0
    assert 0.05 <= v["design"]["static_margin"] <= 0.2
    for f in ("kestrel.step", "kestrel_render.npz", "stl/wing_R.stl"):
        assert os.path.exists(os.path.join(CAD, f))


def test_gain_design_signs_and_scheduling():
    v = load_fixed_wing("kestrel")
    for Va in (10.0, 16.0, 24.0):
        g = design_gains(v, Va, LoopSpec())
        assert g["kp_phi"] > 0                 # +aileron rolls right
        assert g["kp_th"] < 0                  # +elevator is nose down
        assert 0.0 < g["K_dc"] <= 1.0
        assert g["kp_h"] > 0 and g["ki_h"] > 0
        assert g["kp_V2"] < 0                  # too slow -> lower the nose
        assert g["k_r"] > 0
    # dynamic pressure rises -> less deflection per radian of error
    assert design_gains(v, 24.0)["kp_phi"] < design_gains(v, 12.0)["kp_phi"]


def _sim(weather="calm", **veh):
    sim = aerosim.Simulation()
    base = {"config": "vehicles/kestrel.json", "name": "k", "position": [-1040.0, -900.0, 0.0], "mode": "manual"}
    base.update(veh)
    sim.load_scenario_json(json.dumps({"name": "t", "mode": "general", "physics_rate": 500,
                                       "environment": "arenas/open_world.json", "weather": {"preset": weather},
                                       "vehicles": [base]}))
    return sim


def test_engine_autopilot_holds_cruise_with_cad_trim():
    sim = _sim(position=[-300.0, -900.0, 0.0], airborne=True, altitude_agl=80, velocity=[16, 0, 0], mode="autopilot",
               setpoint={"altitude": 116, "airspeed": 16, "heading_deg": 0})
    sim.step(500 * 20)
    st = sim.state(0)
    assert not st["crashed"]
    assert abs(-st["position"][2] - 116) < 2 and abs(st["airspeed"] - 16) < 1


@pytest.mark.parametrize("weather", ["calm", "windy"])
def test_takeoff_survey_and_landing(weather):
    from fly_fixed_wing import survey_mission
    sim = _sim(weather)
    pilot = FixedWingPilot("kestrel", survey_mission(legs=2))
    while not pilot.done and sim.time < 600:
        st = sim.state(0)
        assert not st["crashed"], (pilot.phase, st["t"])
        sim.set_actuators(0, pilot.update(st, sim))
        sim.step(5)
    assert pilot.phase == "stopped"
    assert pilot.touchdown_vz is not None and pilot.touchdown_vz < 1.8
    st = sim.state(0)
    assert abs(st["position"][1] - (-900.0)) < 8                      # on the runway centreline
    assert -1050 < st["position"][0] < -150


def test_mesh_draws_into_image():
    v = load_fixed_wing("kestrel")
    mesh = AirframeMesh(os.path.join(CAD, "kestrel_render.npz"), v["max_deflection_deg"])
    assert set(mesh.sense) == {"aileron_R", "aileron_L", "elevator_R", "elevator_L", "rudder"}
    img = np.zeros((240, 320, 3), np.uint8)
    cam = np.array([-6.0, 0.0, -1.0])
    mesh.draw(img, cam, euler_to_quat(0, math.radians(-8), 0), 320, 240, 60, np.zeros(3),
              euler_to_quat(0, 0, 0), [0.0, 0.5, -0.3, 0.2])
    assert (img.sum(2) > 0).mean() > 0.005          # a thin airframe seen from behind
    # a positive aileron command lifts the right trailing edge and drops the left
    V = mesh.posed_vertices([0, 1.0, 0, 0])
    r, l = mesh.vmask["aileron_R"], mesh.vmask["aileron_L"]
    assert V[r][:, 2].mean() < mesh.V[r][:, 2].mean() and V[l][:, 2].mean() > mesh.V[l][:, 2].mean()
