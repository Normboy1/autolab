"""Matrix: the Ridgeview world, fleet autopilot and the command API."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from matrix.fleet import DT, Fleet, FleetError  # noqa: E402
from matrix.server import Api, ApiError  # noqa: E402
from matrix.world import World  # noqa: E402


@pytest.fixture(scope="module")
def world():
    return World()


def run(f, seconds):
    for _ in range(int(seconds / DT)):
        f.step()


def test_world_is_flat_and_earth_like(world):
    assert world.size == 6000 and world.half == 3000
    for k in ("airfield", "town", "lake", "south_peak", "wind_farm", "radio_tower", "quarry"):
        assert k in world.places
    assert world.surface(*world.places["lake"]) == "water"
    assert world.ground(*world.places["lake"]) == pytest.approx(world.water_level)
    assert world.ground(*world.places["south_peak"]) > world.ground(*world.places["airfield"]) + 250
    assert world.inside(0, 0) and not world.inside(3100, 0)


def test_export_layout(world):
    meta, blob = world.export()
    n = meta["samples"]
    assert len(blob) == n * n * 10
    assert meta["surface_names"][5] == "water" and len(meta["objects"]) > 300
    json.dumps(meta)


def test_objects_are_solid(world):
    mast = next(o for o in world.objects if "radio" in o["group"] and o["kind"] == "box")
    c = mast["center"]
    assert world.hit_object(c[0], c[1], -c[2])
    assert not world.hit_object(0.0, 0.0, 2000.0)


def test_goto_place_then_orbit(world):
    f = Fleet(world, wind_ms=0.0)
    f.spawn("a", at="airfield", alt=120)
    f.command("a", "goto", place="town")
    run(f, 150)
    s = f.state()["drones"][0]
    tn, te = world.places["town"]
    assert s["status"] == "flying" and s["mode"] == "ORBIT"
    assert ((s["n"] - tn) ** 2 + (s["e"] - te) ** 2) ** 0.5 < 300
    assert 60 < s["agl"] < 220


def test_hand_launch_climbs_out(world):
    f = Fleet(world, wind_ms=2.0)
    f.spawn("l", at="airfield", heading=0, launch=True)
    run(f, 40)
    s = f.state()["drones"][0]
    assert s["status"] == "flying" and s["agl"] > 40


def test_terrain_following_over_the_peak(world):
    f = Fleet(world, wind_ms=0.0)
    f.spawn("p", at="quarry", alt=80, heading=0)
    f.command("p", "goto", place="south_peak")
    run(f, 300)
    s = f.state()["drones"][0]
    assert s["status"] == "flying", s
    pn, pe = world.places["south_peak"]
    assert ((s["n"] - pn) ** 2 + (s["e"] - pe) ** 2) ** 0.5 < 400 and s["agl"] > 30


def test_flying_into_the_lake_ditches(world):
    f = Fleet(world, wind_ms=0.0)
    f.spawn("c", at="lake", alt=60)
    run(f, 1.2)
    f.drones["c"].fdm.p[2] = -(world.water_level + 0.1)
    run(f, 0.1)
    s = f.state()["drones"][0]
    assert s["status"] == "crashed"
    assert "water" in f.log[-1]["text"]


def test_bad_commands_are_rejected(world):
    f = Fleet(world)
    f.spawn("a", at="town")
    with pytest.raises(FleetError):
        f.spawn("a", at="lake")
    with pytest.raises(FleetError):
        f.spawn("b", n=5000, e=0)
    with pytest.raises(FleetError):
        f.command("a", "selfdestruct")
    with pytest.raises(FleetError):
        f.command("a", "goto", place="atlantis")
    with pytest.raises(FleetError):
        f.command("a", "follow", leader="a")


def test_console(world):
    api = Api(Fleet(world))
    assert api.console("spawn x town")["name"] == "x"
    assert api.console("launch y airfield")["mode"] == "LAUNCH"
    assert api.console("goto x wind_farm")["mode"] == "GOTO"
    assert api.console("goto x 100 -200")["target"] == (100.0, -200.0)
    assert api.console("orbit x lake 300")["orbit_r"] == 300
    r = api.console("mission x lake -500,200,80 town loop")
    assert r["mode"] == "MISSION" and len(r["mission"]) == 3
    assert "airfield" in api.console("places")
    assert len(api.console("hold all")) == 2
    with pytest.raises(ApiError):
        api.console("goto x narnia")
    with pytest.raises(ApiError):
        api.console("fly x")
