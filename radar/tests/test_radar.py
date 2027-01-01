import gzip
import json
import os
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from radar import mission
from radar.app import Handler
from radar.gmti.process import Stap, detect, measure, pulse_compress
from radar.track import Geometry, Tracker, wrap
from radar.valley import RADAR, Valley, clutter_scene, fly, raw_echo, receive_array


@pytest.fixture(scope="module")
def world():
    valley, pose = Valley(), fly(1)[0]
    pose["clutter"] = clutter_scene(valley, pose)
    return valley, pose


def test_aircraft_really_flies_and_crabs_in_the_wind(world):
    _, pose = world
    course, heading = np.arctan2(*pose["v"][1::-1]), np.arctan2(*pose["R"][1::-1, 0])
    assert 20 < np.linalg.norm(pose["v"]) < 40
    assert np.allclose(pose["R"] @ pose["R"].T, np.eye(3), atol=1e-9)
    assert abs(course - heading) > np.deg2rad(1)


def test_locate_inverts_observe(world):
    valley, pose = world
    geo = Geometry(valley, pose)
    for n, e in [(900, -900), (1200, -1500), (-400, 200), (0, 1000)]:
        r, u, _ = geo.observe([n, e, 0, 0])
        assert np.allclose(geo.locate(r, u), [n, e], atol=1)


def test_things_that_stand_still_have_no_ground_speed(world):
    valley, pose = world
    geo = Geometry(valley, pose)
    for n, e in [(900, -900), (-400, 200), (0, 1000)]:
        assert abs(geo.ground_speed(*geo.observe([n, e, 0, 0]))) < 0.05
        r, u, v = geo.observe([n, e, 0, 12.0])
        assert abs(geo.ground_speed(r, u, v)) > 5


def test_hills_cast_radar_shadows_and_clutter_follows_the_aircraft(world):
    _, pose = world
    los, rcs, close = pose["clutter"]
    assert 0.3 < (rcs > 0).mean() < 0.95
    assert np.allclose(np.linalg.norm(los, axis=-1), 1)
    assert np.abs(close).max() <= np.linalg.norm(pose["v"]) + 1e-9


def test_finds_a_known_car_from_raw_echoes(world):
    valley, pose = world
    geo, q = Geometry(valley, pose), np.array([pose["p"][0] + 150, 0.0])
    car = (np.array([*q, -valley.height(*q) - 1]), np.array([0.0, 14.0, 0.0]))
    want = geo.observe([*q, *car[1][:2]])
    fake = SimpleNamespace(**{**vars(valley), "buildings": valley.buildings, "visible": lambda *a: True, "cars_at": lambda t: [car]})
    array, T = receive_array()
    stap, found = Stap(RADAR, T, array.alive), 0
    for seed in range(4):                 # the echo fluctuates, so one look may miss
        cube = pulse_compress(RADAR, raw_echo(fake, pose, 0, want[1], array, np.random.default_rng(seed)))
        p = stap.run(cube, want[1])
        found += any(abs(d.r - want[0]) < 15 and abs(d.u - want[1]) < 0.03 and abs(wrap(d.v_close - want[2])) < 1
                     for d in measure(RADAR, stap, p, detect(RADAR, p, mission.PFA), want[1]))
    assert found >= 3


def test_merge_keeps_the_strongest_beam():
    d = lambda r, v, snr: SimpleNamespace(r=r, v_close=v, snr=snr)
    kept = mission.merge([d(2000, 5, 20), d(2004, 5.3, 300), d(2000, 9, 30), d(2500, 5, 15)])
    assert sorted(k.snr for k in kept) == [15, 30, 300]


def test_tracker_follows_a_car_and_drops_it(world):
    valley, pose = world
    rng, geo, trk, x = np.random.default_rng(0), Geometry(valley, pose), Tracker(), np.array([300.0, -300.0, 3.0, 15.0])
    for k in range(25):
        x[:2] += x[2:]
        z = geo.observe(x) + rng.normal(0, [2, 0.006, 0.3])
        out = trk.step([SimpleNamespace(r=z[0], u=z[1], v_close=wrap(z[2]), cov=np.diag([0.006, 0.3]) ** 2)] if k < 18 else [], geo)
        if k == 17:
            assert len(out) == 1 and np.hypot(*(out[0].x[:2] - x[:2])) < 30
    assert out == []


def test_recorded_flight_is_complete_and_meets_its_goals():
    with gzip.open(os.path.join(mission.DATA, "mission.json.gz")) as f:
        d = json.load(f)
    with open(os.path.join(mission.DATA, "result.json")) as f:
        assert json.load(f) == d["result"]
    assert len(d["frames"]) == d["result"]["seconds"]
    assert d["result"]["tracked_when_visible"] > 0.85
    assert d["result"]["position_rmse_m"] < 20
    assert d["result"]["tracks_matching_no_car"] < 0.1


def test_viewer_serves_its_files_and_nothing_else():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        for path in ("/", "/app.js", "/data/mission.json.gz", "/three/build/three.module.min.js"):
            assert urllib.request.urlopen(url + path).status == 200
        for path in ("/../app.py", "/data/../app.py", "/%2e%2e/app.py"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(url + path)
    finally:
        srv.shutdown()
        srv.server_close()
