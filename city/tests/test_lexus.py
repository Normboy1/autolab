"""The Lexus ES 350 against its published and measured figures, and the same car in every file that describes it."""
import math
import os
import re

import pytest

from city.lexus import FRONT, LEXUS_ES350 as P, REAR, TRACK, TURN_R, LexusDBW, Retrofit
from city.lexus_gates import gate_estop, gate_stuck_throttle
from drive import autonomy

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_weight_and_balance_follow_from_the_weighed_car():
    assert P.wheelbase == pytest.approx(2.780)
    assert P.m == 1642 + 80 + 60
    front = P.m * P.b / P.wheelbase                          # the driver and equipment must not unload the front axle
    assert 994 < front < 1210 and P.m - front < 1070         # the axle ratings on the door label


def test_turning_circle_is_the_published_one():
    rear = P.wheelbase / math.tan(P.steer_max)
    outer = math.hypot(rear + TRACK / 2, P.wheelbase)
    assert outer == pytest.approx(TURN_R, abs=0.05)
    assert P.steer_max < 3.2 / 2 * 2 * math.pi / 16.0        # and within the steering rack's travel


def test_0_to_60_mph_matches_lexus():
    c = LexusDBW(0, 0, 0)
    c.p = type(P)(**{**P.__dict__, "m": 1642 + 80.0})        # without our equipment
    c._firmware = lambda *a: (1.0, 0.0)                      # a foot on the floor instead of our limits
    t = 0.0
    while c.speed < 60 * 0.44704:
        c.step(0.0, 0.0, 0.01)
        t += 0.01
    assert t - Retrofit().engine_tau - 0.15 == pytest.approx(6.8, abs=0.3)


def test_a_throttle_stuck_open_can_be_stopped():
    jam, normal = gate_stuck_throttle(), gate_estop()
    assert normal["stop_distance"] < jam["stop_distance"] <= 30
    assert jam["speed_after"] < 0.01 and jam["crept"] < 0.1


def test_every_file_describes_the_same_car():
    def read(*p):
        with open(os.path.join(ROOT, *p)) as f:
            return f.read()
    def num(text, name):
        return float(re.search(name + r"\s*=?\s*([0-9.]+)", text)[1])
    h, js = read("drive", "firmware", "safety.h"), read("drive", "web", "app.js")
    assert autonomy.L == num(h, "SC_WHEELBASE") == pytest.approx(P.wheelbase)
    assert num(h, "SC_ACC_FULL") == pytest.approx(Retrofit().drive_force_max / P.m, abs=0.05)
    assert autonomy.FRONT == num(js, "FRONT") == pytest.approx(FRONT) and autonomy.REAR == pytest.approx(REAR)
    assert autonomy.HALF_W == pytest.approx(P.width / 2, abs=0.005)
    assert num(js, "COG") == pytest.approx(P.b, abs=0.001)
    tyre = (17 * 25.4 / 2 + 0.55 * 215) / 1000                # P215/55R17
    assert num(js, "TYRE_R") == num(read("city", "web", "viewer.js"), "TYRE_R") == pytest.approx(tyre, abs=0.0005)


def test_3d_model_has_the_real_size_and_separate_wheels(tmp_path):
    import json
    import struct
    from city import lexus_mesh
    path = str(tmp_path / "car.glb")
    r = lexus_mesh.build(path)
    assert r["length"] == pytest.approx(P.length, abs=0.01) and r["height"] == pytest.approx(P.height, abs=0.01)
    assert r["width"] == pytest.approx(P.width, abs=0.01) and r["mb"] < 10
    with open(path, "rb") as f:
        b = f.read()
    J = json.loads(b[20:20 + struct.unpack_from("<I", b, 12)[0]])
    at = {n["name"]: n["translation"] for n in J["nodes"]}
    assert at["wheel_FL"] == pytest.approx([P.a, lexus_mesh.TYRE_R, -TRACK / 2], abs=1e-6)       # forward, up, right
    assert at["wheel_RR"] == pytest.approx([-P.b, lexus_mesh.TYRE_R, TRACK / 2], abs=1e-6)
    lo = [J["accessors"][p["attributes"]["POSITION"]]["min"][0] for p in J["meshes"][0]["primitives"]]
    hi = [J["accessors"][p["attributes"]["POSITION"]]["max"][0] for p in J["meshes"][0]["primitives"]]
    assert max(hi) == pytest.approx(FRONT - P.b, abs=0.02) and min(lo) == pytest.approx(-REAR - P.b, abs=0.03)
