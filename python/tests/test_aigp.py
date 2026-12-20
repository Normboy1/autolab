"""AI Grand Prix match-up: spec, tracks, camera-only racing stack and the AIGP-protocol link.

Needs OpenCV (pip install opencv-python-headless) for the gate detector and
pymavlink for the protocol test; each test is skipped when its library is missing.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import aerosim
from aerosim.aigp import courses, links, racer, spec

DATA = os.environ.get("AEROSIM_DATA", os.path.join(os.path.dirname(__file__), "..", "..", "data"))


def _track(name):
    with open(os.path.join(DATA, "tracks", name)) as f:
        return json.load(f)


def _sim(scenario, track=None):
    s = aerosim.Simulation()
    s.load_scenario(scenario)
    if track is not None:
        s.load_track_json(json.dumps(track))
    return s


def test_published_numbers():
    assert spec.K[0, 0] == 320 and spec.K[0, 2] == 320 and spec.K[1, 2] == 180
    assert (spec.GATE_INNER, spec.GATE_OUTER, spec.GATE_DEPTH) == (1.5, 2.7, 0.26)
    import struct
    assert struct.calcsize(spec.VIDEO_HEADER) == 24
    # camera axis 20 degrees above the body's nose
    z_cam = spec.camera_to_body() @ np.array([0, 0, 1.0])
    assert z_cam[2] == pytest.approx(-np.sin(np.radians(20)))


def test_quaternion_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        r, p, y = rng.uniform(-1.2, 1.2, 3)
        R = spec.euler_to_R(r, p, y)
        q = spec.R_to_quat(R)
        np.testing.assert_allclose(spec.quat_to_R(q), R, atol=1e-9)
        np.testing.assert_allclose(spec.quat_to_euler(q), (r, p, y), atol=1e-9)


def test_tracks_follow_the_published_format():
    pq = _track("aigp_pq_hall.json")
    vq = _track("aigp_vq2_style.json")
    assert len(vq["gates"]) == 15 and vq["loop"] is False
    assert 230 < courses.course_length(vq) < 255          # teams report about 243 m
    names = [g["name"] for g in pq["gates"]]
    assert "gate_09_lower" in names and "gate_09_upper" in names   # the stacked double gate
    centers = [np.array(g["position"]) for g in pq["gates"]]
    sep = min(np.linalg.norm(a[:2] - b[:2]) for i, a in enumerate(centers) for b in centers[i + 1:]
              if np.linalg.norm(a[:2] - b[:2]) > 0.1)
    assert sep == pytest.approx(7.54, abs=0.05)
    sim = _sim("scenarios/racing_aigp_pq.json")
    assert len(sim.gates()) == 11


def test_random_courses_are_flyable_shapes():
    for seed in range(20):
        tr = courses.random_course(seed)
        gates = spec.load_gates(tr)
        for i, a in enumerate(gates):
            for b in gates[i + 1:]:
                d = np.linalg.norm(a.center - b.center)
                stacked = np.linalg.norm(a.center[:2] - b.center[:2]) < 0.1
                assert stacked or d >= 7.5 - 1e-6


def test_detector_finds_the_gate_in_a_rendered_frame():
    cv2 = pytest.importorskip("cv2")  # noqa: F841
    from aerosim.aigp import vision
    tr = _track("aigp_pq_hall.json")
    sim = _sim("scenarios/racing_aigp_pq.json")
    g = spec.load_gates(tr)[1]
    # 10 m in front of gate_02 and 1.8 m below it: the camera looks 20 degrees up, so a level
    # drone at gate height would see the gate cut off by the bottom edge of the frame
    p = g.center - 10.0 * g.normal + np.array([0, 0, 1.8])
    yaw = float(np.arctan2(g.normal[1], g.normal[0]))
    sim.teleport(0, p.tolist(), yaw=yaw)
    rgb = np.asarray(sim.camera(0)["rgb"])
    assert rgb.shape == (360, 640, 3)
    dets = vision.GateDetector().detect(rgb)
    assert dets, "no gate found"
    R_wb = spec.euler_to_R(0, 0, yaw)
    best = min(np.linalg.norm(p + R_wb @ (spec.camera_to_body() @ d.t_cam) - g.center) for d in dets)
    assert best < 0.5


def test_camera_free_racer_finishes_vq2_style_course_with_ideal_sightings():
    tr = _track("aigp_vq2_style.json")
    sim = _sim("scenarios/racing_aigp_vq.json")
    rc = racer.Racer(tr)
    r = links.SimLink(sim, camera="oracle").run(rc, max_time=90)
    assert r["finished"] and not r["dnf"], r
    assert r["race_time"] < 45


def test_camera_only_racer_starts_the_hall_course():
    pytest.importorskip("cv2")
    from aerosim.aigp import vision
    tr = _track("aigp_pq_hall.json")
    sim = _sim("scenarios/racing_aigp_pq.json")
    rc = racer.Racer(tr, detector=vision.GateDetector())
    r = links.SimLink(sim, camera="render").run(rc, max_time=8.0)
    assert not r["dnf"] and r["gates_passed"] >= 2, r
    assert rc.est.accepted > 20
    st = sim.state(0)
    assert np.linalg.norm(rc.est.p - np.array(st["position"])) < 0.6


def test_video_chunks_round_trip():
    pytest.importorskip("cv2")
    from aerosim.aigp import client, server
    rgb = np.zeros((360, 640, 3), np.uint8)
    rgb[100:200, 200:400] = (249, 61, 11)
    jpeg = server.encode_jpeg(rgb)
    datagrams = server.chunk_frame(7, jpeg, 123_456_789)
    assert len(datagrams) > 1 and all(len(d) <= 24 + server.CHUNK_PAYLOAD for d in datagrams)
    rx = client.VideoReceiver(port=0)
    import socket
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for d in reversed(datagrams):                    # arrival order does not matter
        tx.sendto(d, ("127.0.0.1", rx.port))
    import time
    frame = None
    for _ in range(50):
        frame = rx.poll()
        if frame:
            break
        time.sleep(0.01)
    tx.close()
    rx.close()
    assert frame is not None
    fid, t, data = frame
    assert fid == 7 and t == pytest.approx(0.123456789) and data == jpeg
    img = client.decode_jpeg(data)
    assert abs(int(img[150, 300, 0]) - 249) < 12


def test_protocol_end_to_end_over_udp():
    """Lab sim served over the AIGP protocol in another process; the team-side client flies it."""
    pytest.importorskip("cv2")
    pytest.importorskip("pymavlink")
    from aerosim.aigp import client, vision
    import socket
    ports = []
    for _ in range(2):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
        s.close()
    mav_port, video_port = ports
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    srv = subprocess.Popen([sys.executable, "-m", "aerosim.aigp.server", "--scenario", "scenarios/racing_aigp_pq.json",
                            "--client", f"127.0.0.1:{mav_port}", "--video", f"127.0.0.1:{video_port}",
                            "--rate", "0.25", "--max-time", "6"], env=env, stdout=subprocess.PIPE, text=True)
    rc = racer.Racer(_track("aigp_pq_hall.json"), detector=vision.GateDetector())
    c = client.AigpClient(rc, f"udpin:127.0.0.1:{mav_port}", video_port)
    try:
        stats = c.run(max_wall=120, stop=lambda: srv.poll() is not None)
        out = srv.communicate(timeout=60)[0]
    finally:
        c.close()
        if srv.poll() is None:
            srv.kill()
    result = json.loads(out.strip().splitlines()[-1])
    assert stats["imu"] > 600 and stats["frames"] > 90 and stats["commands"] > 300, stats
    assert result["gates_passed"] >= 1 and not result["dnf"], result


def test_race_env_api_and_hover():
    from aerosim.aigp.env import AigpRaceEnv
    env = AigpRaceEnv(image_mode="none", privileged=("state",), randomize=False, seed=0)
    obs, info = env.reset(seed=3)
    assert obs["gates"].shape == (32, 7) and obs["gates"][:, 6].sum() >= 6
    assert obs["next_gate"].sum() == 1.0
    # climb, then hold: thrust 0.45 normalised is about 1.6x hover on the Archer-like drone
    for k in range(150):
        obs, r, term, trunc, info = env.step(np.array([0, 0, 0, -0.1 if k < 60 else -0.45], np.float32))
        assert not term, info
    z = info["true_state"]["position"][2]
    assert -6.0 < z < -0.5
    assert obs["priv_state"][:3] == pytest.approx(info["true_state"]["position"], abs=1e-4)
    # a new course each reset unless one is given
    o1, i1 = env.reset(seed=5)
    o2, i2 = env.reset(options={"course_seed": i1["course_seed"]})
    np.testing.assert_array_equal(o1["gates"], o2["gates"])


def test_race_env_with_gymnasium_checker():
    gym_utils = pytest.importorskip("gymnasium.utils.env_checker")
    from aerosim.aigp.env import AigpRaceEnv, OpenWorldNavEnv
    gym_utils.check_env(AigpRaceEnv(image_mode="none", seed=0), skip_render_check=True)
    gym_utils.check_env(OpenWorldNavEnv(image_mode="none", seed=0), skip_render_check=True)


def test_race_env_camera_observations():
    from aerosim.aigp.env import AigpRaceEnv
    env = AigpRaceEnv(track=os.path.join(DATA, "tracks", "aigp_pq_hall.json"), privileged=("depth", "mask"), seed=0)
    obs, _ = env.reset(seed=0)
    for _ in range(4):
        obs, *_ = env.step(np.array([0, 0, 0, -0.1], np.float32))
    assert obs["image"].shape == (360, 640, 3) and obs["image"].dtype == np.uint8
    assert obs["priv_depth"].shape == (360, 640)
    assert obs["priv_mask"].sum() > 500          # gate bars in view from the start
    assert 0.0 <= obs["image_age"][0] < 0.04


def test_open_world_env_gps_and_gps_denied():
    from aerosim.aigp.env import OpenWorldNavEnv
    env = OpenWorldNavEnv(image_mode="none", gps=True, seed=1)
    obs, info = env.reset(seed=2)
    assert len(info["waypoints"]) == 4
    for _ in range(50):
        obs, r, term, trunc, info = env.step(np.array([0, 0, 0, -0.3], np.float32))
    assert np.linalg.norm(obs["gps_pos"] - info["true_state"]["position"]) < 5.0
    denied = OpenWorldNavEnv(image_mode="none", gps=False, seed=1)
    obs, _ = denied.reset(seed=2)
    assert "gps_pos" not in obs and "agl" in obs and "goal" in obs
