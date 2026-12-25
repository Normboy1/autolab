import http.client
import json
import math
import os
import struct
import threading
from concurrent.futures import ProcessPoolExecutor
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from boeing import app, mesh
from boeing.aircraft import B767, Commands
from boeing.check import ROOT_DIR, SCENARIOS, fly

ZIP = os.path.join(ROOT_DIR, "76682_max.zip")
STARTER = os.path.join(ROOT_DIR, "boeing", "my_fsw.py")


@pytest.mark.parametrize("alt,cas", [(35000, 272), (10000, 250), (4000, 210)])
def test_starts_in_balance(alt, cas):
    a = B767(alt_ft=alt, cas_kt=cas)
    t = (a.trim_throttle - 0.05) / 0.95
    for _ in range(3000):
        a.step(Commands(throttle=(t, t)))
    s = a.truth()
    assert abs(s["alt_ft"] - alt) < 50 and abs(s["cas_kt"] - cas) < 3 and abs(s["roll_deg"]) < 0.5


@pytest.mark.parametrize("control,rate", [("aileron", 0), ("elevator", 1), ("rudder", 2)])
def test_positive_controls_roll_right_pitch_up_yaw_right(control, rate):
    a = B767(alt_ft=10000, cas_kt=250)
    for _ in range(100):
        a.step(Commands(throttle=(0.3, 0.3), **{control: 0.3}))
    assert a.w[rate] > 0.005


def test_left_engine_failure_yaws_left():
    a = B767(alt_ft=10000, cas_kt=250, faults={"engine_left"})
    for _ in range(300):
        a.step(Commands(throttle=(0.8, 0.8)))
    assert a.w[2] < 0


def test_reference_software_passes_every_test_flight():
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as ex:
        bad = {r["name"]: r["problems"] for r in ex.map(fly, SCENARIOS) if not r["passed"]}
    assert not bad


def write(tmp_path, body):
    p = tmp_path / "f.py"
    p.write_text("from boeing.aircraft import Commands\nclass FlightSoftware:\n    def step(self, s, targets, dt):\n        " + body)
    return str(p)


@pytest.mark.parametrize("body", ["return 1 / 0", "return None", "return Commands(aileron=float('nan'))", "return Commands(throttle=(1,))"])
def test_bad_software_is_reported_not_fatal(tmp_path, body):
    path = write(tmp_path, body)
    assert "error" in fly("cruise", path)["problems"][0]
    s = app.Session(path)
    for _ in range(10):
        s.step()
    assert s.error and s.fsw is None and s.state()["t"] > 0.05


def test_restart_reads_the_file_again(tmp_path):
    path = write(tmp_path, "return (")                              # a syntax error
    s = app.Session(path)
    assert "SyntaxError" in s.error
    write(tmp_path, "return Commands()")
    s.call("restart", {})
    s.step()
    assert not s.error and s.fsw is not None


def test_starter_flies_steadily():
    s = app.Session(STARTER)
    for _ in range(3000):
        s.step()
    t = s.sim.truth()
    assert not s.error and not t["crashed"] and abs(t["roll_deg"]) < 5


def test_flies_the_route_by_itself():
    s = app.Session(app.REFERENCE)
    s.call("route", {"on": True})
    nearest, last, seen = dict.fromkeys((w[0] for w in app.ROUTE), 1e9), 0, []
    for _ in range(int(1900 / app.DT)):
        s.step()
        if s.k % 100 == 0:
            t = s.sim.truth()
            for name, n, e, *_ in app.ROUTE:
                nearest[name] = min(nearest[name], math.hypot(t["north_m"] / 1000 - n, t["east_m"] / 1000 - e))
            assert not t["crashed"] and abs(t["roll_deg"]) < 32
        if s.leg != last:
            last = s.leg
            seen.append(app.ROUTE[last][0])
    assert seen[:6] == ["CEDAR", "DELTA", "EMBER", "FROST", "GROVE", "BAKER"]   # all the way round
    assert max(nearest.values()) < 6                                            # it cuts corners to turn in time


def test_touching_the_autopilot_takes_over_from_the_route():
    s = app.Session(app.REFERENCE)
    s.call("route", {"on": True})
    s.step()
    assert s.state()["route"]["to"] == "BAKER"
    s.call("target", {"flaps": 5})
    assert s.route
    s.call("target", {"heading_deg": 200})
    for _ in range(20):
        s.step()
    assert s.state()["route"] is None and s.targets["heading_deg"] == 200


def test_starts_a_new_flight_after_a_crash_only_on_the_route():
    s = app.Session(app.REFERENCE)
    s.sim.crashed = "hit the ground"
    s.tend(0.0)
    s.tend(99.0)
    assert s.sim.crashed                                                        # flown by hand: it waits for you
    s.route = True
    s.tend(100.0)
    s.tend(114.0)
    assert s.sim.crashed
    s.tend(116.0)
    assert not s.sim.crashed and s.route


@pytest.fixture
def server():
    made = []

    def start(token=None):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), app.handler(app.Session(STARTER), token))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        made.append(srv)

        def ask(path, body=None, **headers):
            c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
            h = {k.replace("_", "-"): v for k, v in headers.items()}
            c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **h})
            r = c.getresponse()
            return r.status, r.read()
        return ask
    yield start
    for srv in made:
        srv.shutdown()
        srv.server_close()


def test_server_takes_targets_and_refuses_bad_ones(server):
    ask = server()
    assert ask("/api/target", {"alt_ft": 12000, "flaps": 5})[0] == 200
    assert json.loads(ask("/api/state")[1])["targets"]["alt_ft"] == 12000
    for bad in ({"alt_ft": 1e9}, {"flaps": 7}, {"nope": 1}, {"alt_ft": "x"}, [1]):
        assert ask("/api/target", bad)[0] == 400
    assert ask("/web/../app.py")[0] == 404


def test_model_and_controls_are_not_open_to_others(server):
    ask = server()
    for path in ("/mesh.bin", "/api/state"):
        assert ask(path, Cf_Connecting_Ip="1.2.3.4")[0] == 403
        assert ask(path, Host="evil.example")[0] == 403
    assert ask("/api/restart", {}, Origin="http://evil.example")[0] == 403
    ask = server("secret")
    assert ask("/api/state")[0] == 403 and ask("/api/state?token=no")[0] == 403
    assert ask("/api/state?token=secret", Cf_Connecting_Ip="1.2.3.4")[0] == 200


@pytest.mark.skipif(not os.path.isfile(ZIP), reason="the 767 model is not on this computer")
def test_model_converts_and_surfaces_turn_the_right_way(tmp_path):
    out = str(tmp_path / "m.bin")
    mesh.convert(ZIP, out)
    raw = open(out, "rb").read()
    n = struct.unpack("<I", raw[:4])[0]
    parts, o, pts = json.loads(raw[4:4 + n])["parts"], 4 + n, []
    for p in parts:
        v = np.frombuffer(raw, "<f4", 3 * p["nv"], o).reshape(-1, 3)
        f = np.frombuffer(raw, "<u4", 3 * p["nf"], o + 12 * p["nv"])
        o += 12 * (p["nv"] + p["nf"]) + -(-3 * p["nf"] // 4) * 4
        assert f.max() < p["nv"]
        pts.append(v)
        if p["name"] == "body" or p["name"].startswith("fan"):
            continue
        back = v[v[:, 0].argmin()] - p["pivot"]
        move = np.cross(p["axis"], back)                          # which way the trailing edge goes for a positive turn
        assert move[1 if p["name"] == "rudder" else 2] > 0, p["name"]
    assert o == len(raw) and len(parts) == 19
    size = np.ptp(np.concatenate(pts), axis=0)
    assert abs(size[0] - 48.5) < 0.5 and 42 < size[1] < 48
