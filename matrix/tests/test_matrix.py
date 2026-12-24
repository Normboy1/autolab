"""Matrix: globe geometry, elevation, fleet autopilot and the command API."""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from matrix import globe  # noqa: E402
from matrix.fleet import DT, Fleet, FleetError  # noqa: E402
from matrix.server import Api, ApiError  # noqa: E402


def test_offset_and_local_round_trip():
    lat, lon = globe.offset(46.5, 8.0, 12000.0, -7000.0)
    n, e = globe.local(46.5, 8.0, lat, lon)
    assert n == pytest.approx(12000.0, abs=1.0) and e == pytest.approx(-7000.0, abs=1.0)


def test_distance_and_bearing():
    # London -> Paris, about 344 km, bearing ~148 deg
    assert globe.distance(51.5074, -0.1278, 48.8566, 2.3522) == pytest.approx(343.5e3, rel=0.01)
    assert math.degrees(globe.bearing(51.5074, -0.1278, 48.8566, 2.3522)) % 360 == pytest.approx(148, abs=2)


def test_offset_wraps_the_dateline():
    lat, lon = globe.offset(0.0, 179.99, 0.0, 5000.0)
    assert -180 <= lon < -179.9


@pytest.mark.skipif(not os.path.exists(os.path.join(globe.DATA, "elevation.npy")), reason="run matrix/tools/fetch_earth.py")
def test_elevation_known_places():
    e = globe.Elevation()
    assert e.raw(39.74, -104.99) == pytest.approx(1609, abs=150)      # Denver
    assert e.raw(19.43, -99.13) == pytest.approx(2240, abs=200)       # Mexico City
    assert e.raw(30.0, -40.0) < 0                                     # mid-Atlantic
    assert e.ground(30.0, -40.0) == 0.0


def test_drone_flies_to_target_and_orbits():
    f = Fleet(wind_ms=0.0)
    f.spawn("a", 39.74, -104.99, 120, 0)
    f.command("a", "goto", lat=39.75, lon=-104.99, alt=120)
    for _ in range(int(120 / DT)):
        f.step()
    s = f.state()["drones"][0]
    assert s["status"] == "flying" and s["mode"] == "ORBIT"
    assert globe.distance(s["lat"], s["lon"], 39.75, -104.99) < 250
    assert 60 < s["agl"] < 200


def test_bad_commands_are_rejected():
    f = Fleet()
    f.spawn("a", 0.0, 0.0, 100, 0)
    with pytest.raises(FleetError):
        f.spawn("a", 1.0, 1.0)
    with pytest.raises(FleetError):
        f.command("a", "selfdestruct")
    with pytest.raises(FleetError):
        f.command("a", "follow", leader="a")
    api = Api(f)
    with pytest.raises(ApiError):
        api.call("console", {"text": "goto nobody 1 2"})


def test_console_parses_commands():
    f = Fleet()
    api = Api(f)
    s = api.call("console", {"text": "spawn zed 35.36 138.73 300"})
    assert s["name"] == "zed" and s["alt"] > 300
    assert api.call("console", {"text": "orbit zed 250"})["orbit_r"] == 250
    assert api.call("console", {"text": "mission zed 35.37,138.74 35.38,138.75,200"})["mode"] == "MISSION"
    assert "help" in api.call("console", {"text": "help"})
