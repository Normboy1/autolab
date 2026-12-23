"""Live world: URDF loading, multi-vehicle stepping, API, server security."""

import json
import math
import os
import urllib.error
import urllib.request

import pytest

from flightsim.fsw import make_fsw
from flightsim.runner import REFERENCE_FSW
from flightsim.simulator import Simulation
from flightsim.world.api import Api, ApiError
from flightsim.world.client import WorldApiError, WorldClient
from flightsim.world.core import World, WorldError
from flightsim.world.server import WorldServer
from flightsim.world.urdf import URDFError, URDFModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
X500 = os.path.join(MODELS, "x500", "x500.urdf")
FSW = f"py:{REFERENCE_FSW}:ReferenceFSW"


def write(tmp_path, name, text):
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return str(p)


def quad_urdf(rotors, extra=""):
    links = ['<link name="base"><inertial><mass value="1.0"/>'
             '<inertia ixx="0.01" iyy="0.01" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial></link>']
    for i, (x, y) in enumerate(rotors):
        links.append(f'<link name="rotor_{i}"><inertial><mass value="0.05"/>'
                     f'<inertia ixx="0" iyy="0" izz="0" ixy="0" ixz="0" iyz="0"/></inertial></link>'
                     f'<joint name="rotor_{i}_joint" type="continuous"><parent link="base"/><child link="rotor_{i}"/>'
                     f'<origin xyz="{x} {y} 0.05"/><axis xyz="0 0 1"/></joint>')
    return f'<robot name="q">{"".join(links)}{extra}</robot>'


# ----------------------------------------------------------------------------- URDF

def test_x500_urdf_matches_px4_airframe():
    params, info = URDFModel(X500).vehicle_params()
    assert params["preset"] == "x500"
    assert params["mass"] == pytest.approx(2.064)
    assert params["arm_length"] == pytest.approx(0.174 * math.sqrt(2), abs=1e-3)
    # rotor hubs 6 cm above the frame origin, CoM slightly raised by the props -> about -5.8 cm FRD
    assert -0.06 <= params["rotor_z"] < -0.05
    assert [(r["joint"], r["motor"], r["direction"]) for r in info["rotors"]] == [
        ("rotor_0_joint", 0, "ccw"), ("rotor_1_joint", 1, "ccw"), ("rotor_2_joint", 2, "cw"), ("rotor_3_joint", 3, "cw")]
    assert info["warnings"] == []


def test_mass_properties_parallel_axis(tmp_path):
    p = write(tmp_path, "q.urdf", quad_urdf([(0.2, -0.2), (-0.2, 0.2), (0.2, 0.2), (-0.2, -0.2)]))
    mp = URDFModel(p).mass_properties()
    assert mp["mass"] == pytest.approx(1.2)
    assert mp["com"][2] == pytest.approx(4 * 0.05 * 0.05 / 1.2)
    # izz = 0.02 + 4 * m * r^2 (rotors 0.2828 m off the z axis)
    assert mp["inertia"][2][2] == pytest.approx(0.02 + 4 * 0.05 * 0.08)


def test_rotor_detection_and_quadrants(tmp_path):
    p = write(tmp_path, "q.urdf", quad_urdf([(0.2, -0.2), (-0.2, 0.2), (0.2, 0.2), (-0.2, -0.2)]))
    params, info = URDFModel(p).vehicle_params()
    assert [r["motor"] for r in info["rotors"]] == [0, 1, 2, 3]
    assert params["arm_length"] == pytest.approx(0.2 * math.sqrt(2), abs=1e-4)

    bad = write(tmp_path, "bad.urdf", quad_urdf([(0.2, -0.2), (0.3, -0.3), (0.2, 0.2), (-0.2, -0.2)]))
    with pytest.raises(URDFError, match="same quadrant"):
        URDFModel(bad).vehicle_params()
    hexa = write(tmp_path, "hex.urdf", quad_urdf([(0.2, 0), (-0.2, 0), (0.1, 0.17), (0.1, -0.17), (-0.1, 0.17), (-0.1, -0.17)]))
    with pytest.raises(URDFError, match="6 rotors"):
        URDFModel(hexa).vehicle_params()


def test_package_uri_and_missing_mesh(tmp_path):
    write(tmp_path, "pkgs/my_pkg/package.xml", "<package><name>my_pkg</name></package>")
    (tmp_path / "pkgs/my_pkg/meshes").mkdir(parents=True)
    (tmp_path / "pkgs/my_pkg/meshes/body.stl").write_bytes(b"\0" * 84)
    urdf = ('<robot name="r"><link name="a"><visual><geometry><mesh filename="package://my_pkg/meshes/body.stl" '
            'scale="0.001 0.001 0.001"/></geometry></visual></link></robot>')
    p = write(tmp_path, "elsewhere/r.urdf", urdf)
    desc = URDFModel(p, package_paths=[str(tmp_path / "pkgs")]).describe(lambda path: "url:" + path)
    g = desc["links"]["a"]["visuals"][0]["geometry"]
    assert g["url"].endswith(os.path.join("my_pkg", "meshes", "body.stl")) and g["scale"] == [0.001] * 3
    with pytest.raises(URDFError, match="cannot find ROS package"):
        URDFModel(p)
    p2 = write(tmp_path, "r2.urdf", urdf.replace("package://my_pkg/meshes/body.stl", "nothere.stl"))
    with pytest.raises(URDFError, match="not found"):
        URDFModel(p2)


# ----------------------------------------------------------------------------- world

def demo_world(**kw):
    cfg = {"world": {"fsw": FSW}, "environment": {"wind": [0, 0, 0], "turbulence": 0.0}}
    cfg.update(kw)
    return World(cfg, base_dir=ROOT, model_dirs=[MODELS])


def test_world_flies_a_fleet():
    w = demo_world()
    w.spawn({"name": "a", "model": "x500/x500.urdf", "pos": [0, 0, 0]})
    w.spawn({"name": "b", "preset": "x500", "pos": [0, 5, 0]})
    w.step(500)                                     # 1 s: estimator converges
    assert w.command("*", {"cmd": "arm"}) == ["a", "b"]
    w.step(250)
    w.command("a", {"cmd": "takeoff", "alt": 8})
    w.command("b", {"cmd": "takeoff", "alt": 4})
    w.step(500 * 8)
    st = {v["name"]: v for v in w.state()["vehicles"]}
    assert st["a"]["mode"] == "HOLD" and -st["a"]["pos"][2] == pytest.approx(8, abs=0.5)
    assert st["b"]["mode"] == "HOLD" and -st["b"]["pos"][2] == pytest.approx(4, abs=0.5)
    assert st["b"]["pos"][1] == pytest.approx(5, abs=0.5)
    # faults and removal
    assert "motor_failure" in w.fault("a", {"type": "motor_failure", "motor": 1, "efficiency": 0.8})
    w.step(10)
    assert w.state()["vehicles"][0]["faults"] == ["motor_failure"]
    w.clear_faults("a")
    w.step(1)
    assert w.state()["vehicles"][0]["faults"] == []
    w.remove("b")
    assert list(w.vehicles) == ["a"]
    w.stop()


def test_live_world_matches_batch_simulation():
    """A world vehicle flies exactly the physics of a batch run given the same commands."""
    env = {"wind": [1.0, 0.5, 0.0], "turbulence": 0.0}
    w = World({"world": {"fsw": FSW, "seed": 3}, "environment": env}, base_dir=ROOT, model_dirs=[MODELS])
    v = w.spawn({"name": "a", "preset": "x500"})
    w.step(500)
    w.command("a", {"cmd": "arm"})
    w.step(500)
    w.command("a", {"cmd": "takeoff", "alt": 6})
    w.step(2500)
    scenario = {"scenario": {"name": "a", "duration": 7.0, "seed": 3, "default_asserts": False},
                "vehicle": v.spec.get("vehicle", {}) | {"preset": "x500"}, "environment": env,
                "commands": [{"t": 1.0, "cmd": "arm"}, {"t": 2.0, "cmd": "takeoff", "alt": 6}]}
    sim = Simulation(scenario, make_fsw(FSW))
    sim.run()
    assert sim.vehicle.state.pos == v.sim.vehicle.state.pos
    assert sim.vehicle.state.q == v.sim.vehicle.state.q
    w.stop()


def test_world_rejects_bad_requests(tmp_path):
    w = demo_world()
    api = Api(w)
    with pytest.raises(ApiError) as e:
        api.call("vehicle.command", {"name": "ghost", "cmd": "arm"})
    assert e.value.code == "rejected"
    with pytest.raises(ApiError, match="outside|not found"):
        api.call("model.add", {"path": "/etc/hosts"})
    outside = write(tmp_path, "evil.urdf", '<robot name="e"><link name="a"/></robot>')
    with pytest.raises(WorldError):
        w.add_model({"path": outside})
    with pytest.raises(ApiError) as e:
        api.call("no.such.op")
    assert e.value.code == "unknown_op"
    w.spawn({"name": "a", "preset": "x500"})
    with pytest.raises(ApiError, match="unknown command"):
        api.call("vehicle.command", {"name": "a", "cmd": "selfdestruct"})
    with pytest.raises(ApiError, match="unknown fault"):
        api.call("vehicle.fault", {"name": "a", "type": "gremlins"})
    with pytest.raises(ApiError, match="already exists"):
        api.call("vehicle.spawn", {"name": "a", "preset": "x500"})
    w.stop()


def test_world_file_loads_demo():
    w = World.from_file(os.path.join(ROOT, "worlds", "demo.toml"))
    info = w.info()
    assert [v["name"] for v in info["vehicles"]] == ["alpha", "bravo", "charlie"]
    assert len(info["models"]) == 6
    assert all(v["model"]["links"] for v in info["vehicles"])
    w.stop()


# ----------------------------------------------------------------------------- server

@pytest.fixture
def server():
    w = demo_world()
    w.add_model({"path": "x500/x500.urdf", "name": "static_x500"})
    srv = WorldServer(w, port=0, token=None)
    srv.start_background()
    w.start()
    yield srv
    srv.shutdown()
    w.stop()


def _req(url, data=None, headers=None, method=None):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_server_rest_ws_and_assets(server):
    base = f"http://127.0.0.1:{server.port}"
    c = WorldClient(base)
    assert "vehicle.spawn" in c.describe()["ops"]
    c.spawn(name="a", preset="x500")
    c.set_speed(10)
    got = []
    for msg in c.stream(rate=20):
        got.append(msg)
        if len(got) >= 3:
            break
    assert got[-1]["vehicles"][0]["name"] == "a" and got[-1]["t"] > got[0]["t"]
    with pytest.raises(WorldApiError, match="rejected"):
        c.command("nobody", "arm")
    # viewer + vendored three.js are served; model meshes only via registered asset URLs
    assert _req(base + "/")[0] == 200
    assert _req(base + "/viewer/vendor/three/build/three.module.min.js")[0] == 200
    url = c.info()["models"][0]["model"]["links"]["base_link"]["visuals"][0]["geometry"]["url"]
    status, body = _req(base + url)
    assert status == 200 and len(body) > 1000
    tok = url.split("/")[2]
    assert _req(base + f"/assets/{tok}/..%2F..%2F..%2Fpyproject.toml")[0] == 404
    assert _req(base + "/viewer/../../core.py")[0] == 404


def test_viewer_offline_assets(server):
    base = f"http://127.0.0.1:{server.port}/viewer/"
    for asset, signature in (
        ("alpine-dusk.webp", b"RIFF"),
        ("vendor/rajdhani/rajdhani-latin-600-normal.woff2", b"wOF2"),
        ("vendor/rajdhani/rajdhani-latin-700-normal.woff2", b"wOF2"),
    ):
        status, body = _req(base + asset)
        assert status == 200 and body.startswith(signature), asset
    for module in ("app", "airframe", "icons", "instruments", "kit", "landscape", "lighting", "mission", "weather"):
        assert _req(base + module + ".js")[0] == 200, module


def test_server_refuses_cross_origin_and_non_json(server):
    base = f"http://127.0.0.1:{server.port}"
    status, _ = _req(base + "/api/sim.pause", b"{}", {"Content-Type": "application/json", "Origin": "http://evil.example"})
    assert status == 403
    status, _ = _req(base + "/api/sim.pause", b"{}", {"Content-Type": "text/plain"})
    assert status == 415
    status, _ = _req(base + "/api/sim.pause", b"{}", {"Content-Type": "application/json",
                                                      "Origin": f"http://127.0.0.1:{server.port}"})
    assert status == 200


def test_server_token():
    w = demo_world()
    srv = WorldServer(w, port=0, token="s3cret")
    srv.start_background()
    try:
        base = f"http://127.0.0.1:{srv.port}"
        assert _req(base + "/api/state")[0] == 401
        assert _req(base + "/api/state", headers={"Authorization": "Bearer s3cret"})[0] == 200
        assert _req(base + "/api/state", headers={"Cookie": "flightsim_token=s3cret"})[0] == 200
        assert _req(base + "/ws")[0] == 401
        assert WorldClient(base, token="s3cret").state()["type"] == "state"
        assert json.loads(_req(base + "/api/state?token=nope")[1])["error"]["code"] == "unauthorized"
    finally:
        srv.shutdown()
        w.stop()
