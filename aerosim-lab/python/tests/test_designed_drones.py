"""The build123d designs (tools/cad/heron_uav.py, multirotors.py): sane numbers, and they fly."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
VEH = ROOT / "data" / "vehicles"
sys.path.insert(0, str(ROOT / "tools"))


@pytest.fixture(autouse=True)
def this_checkouts_data(monkeypatch):
    """The compiled engine may carry another checkout's data path: point it at this one."""
    monkeypatch.setenv("AEROSIM_DATA", str(ROOT / "data"))


@pytest.mark.parametrize("name", ["heron", "wren", "atlas"])
def test_mass_properties_match_the_part_list(name):
    v = json.loads((VEH / f"{name}.json").read_text())
    rep = json.loads((VEH / f"{name}_cad" / "design_report.json").read_text())
    assert v["mass"] == pytest.approx(sum(p["mass_kg"] for p in rep["parts"]), abs=0.01)
    J = np.asarray(v["inertia"], float)
    e = np.linalg.eigvalsh(np.diag(J) if J.ndim == 1 else J)
    assert e[0] > 0 and e[0] + e[1] >= e[2]


@pytest.mark.parametrize("name", ["wren", "atlas"])
def test_multirotor_flies(name):
    from aerosim.vehicles.check import check, flight_check
    path = str(VEH / f"{name}.json")
    rep = check(path)
    assert not rep["errors"] and rep["thrust_to_weight"] > 2
    share = np.array(rep["hover_share_pct"])
    assert np.ptp(share) < 1.0                              # the CG sits under the rotor centre
    assert flight_check(path, weather="windy")["result"] == "PASS"


def test_heron_flies_the_survey_and_lands():
    from fly_fixed_wing import make_sim, survey_mission
    from aerosim.fixedwing import FixedWingPilot, load_fixed_wing
    v = load_fixed_wing(str(VEH / "heron.json"))
    assert v["design"]["static_margin"] == pytest.approx(0.12, abs=0.005)
    vs = v["design"]["stall_speed"]
    pilot = FixedWingPilot(v, survey_mission(cruise=v["design"]["cruise_speed"], legs=1, approach_speed=max(11.5, 1.3 * vs)))
    sim = make_sim("vehicles/heron.json", "calm")
    while not pilot.done and sim.time < 600:
        st = sim.state(0)
        assert not st["crashed"]
        sim.set_actuators(0, pilot.update(st, sim))
        sim.step(5)
    assert pilot.phase == "stopped" and pilot.touchdown_vz < 1.5
