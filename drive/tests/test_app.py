"""The in-car screen's server: every control, and the promise that the screen cannot start the car."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from drive.app import Ride, clusters, make_handler


def go(r, seconds):
    for _ in range(int(seconds * 100)):
        r.tick()
    return r.state()


def riding():
    r = Ride()
    r.act({"do": "start"})
    s = go(r, 8)
    assert s["title"] == "Driving itself" and s["v"] > 1.5
    return r


def test_parked_car_stays_put_and_is_ready():
    s = go(Ride(), 5)
    assert s["v"] == 0 and s["title"] == "Ready"


def test_whole_ride():
    r = riding()
    s = go(r, 60)
    assert s["title"] == "You've arrived" and s["v"] == 0 and s["left_m"] < 1


def test_person_then_carry_on():
    r = riding()
    r.act({"do": "person"})
    titles = {go(r, 0.2)["title"] for _ in range(60)}
    assert {"Slowing down", "Waiting", "Driving itself"} <= titles
    assert not {"Take over now"} & titles


def test_stop_take_over_and_resume_midway():
    r = riding()
    before = r.state()["left_m"]
    r.act({"do": "stop"})
    assert go(r, 3)["title"] == "Stopped"
    r.act({"do": "drive", "brake": True})
    go(r, 0.5)
    r.act({"do": "drive"})
    assert go(r, 1)["title"] == "Ready"
    r.act({"do": "start"})
    s = go(r, 5)
    assert s["title"] == "Driving itself" and s["left_m"] < before


@pytest.mark.parametrize("what", ["gps", "lidar", "computer"])
def test_losing_something_asks_the_driver(what):
    r = riding()
    r.act({"do": what, "on": True})
    s = go(r, 4)
    assert s["title"] == "Take over now" and s["v"] == 0 and not s[what]


def test_estop_and_reset():
    r = riding()
    r.act({"do": "estop", "on": True})
    assert go(r, 3)["title"] == "Emergency stop"
    r.act({"do": "reset"})
    assert go(r, 2)["title"] == "Emergency stop"         # still pressed in
    r.act({"do": "estop", "on": False})
    r.act({"do": "reset"})
    s = go(r, 2)
    assert s["title"] == "Ready" and s["v"] == 0


def test_teach_then_repeat():
    r = Ride()
    r.act({"do": "record"})
    for steer, t in ((0, 6), (0.6, 5), (0, 4)):
        r.act({"do": "drive", "gas": 0.5, "steer": steer})
        assert go(r, t)["title"] == "Recording route"
    r.act({"do": "drive", "brake": True})
    go(r, 3)
    r.act({"do": "save"})
    assert r.message == "Route saved"
    r.act({"do": "to_start"})
    r.act({"do": "start"})
    assert go(r, 60)["title"] == "You've arrived"


def test_too_short_a_recording_is_explained():
    r = Ride()
    r.act({"do": "record"})
    go(r, 1)
    r.act({"do": "save"})
    assert r.message.startswith("Not saved")


def test_clusters():
    pts = np.array([[5, 0], [5, .2], [5.1, .4], [9, 3], [9, 3.1]])
    assert sorted(round(c[0]) for c in clusters(pts)) == [5, 9]


@pytest.fixture()
def server():
    ride = Ride()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ride))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield ride, f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def post(url, body, **headers):
    q = urllib.request.Request(url + "/act", json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    try:
        return urllib.request.urlopen(q).status
    except urllib.error.HTTPError as e:
        return e.code


def test_server(server):
    ride, url = server
    assert post(url, {"do": "person"}) == 200 and ride.car.obstacles
    assert post(url, {"do": "estop", "on": True}, Origin="http://elsewhere.example") == 403 and not ride.car.estop
    assert post(url, {"do": "nonsense"}) == 400 and post(url, {"do": "drive", "steer": float("nan")}) == 400
    assert post(url, [1]) == 400
    with urllib.request.urlopen(url + "/events") as e:
        assert json.loads(e.readline()[6:])["title"]
    assert json.loads(urllib.request.urlopen(url + "/route").read())["pts"]
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(url + "/three/%2e%2e/%2e%2e/README.md")
