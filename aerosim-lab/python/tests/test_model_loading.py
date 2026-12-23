"""Loading user policies (SB3 / ONNX / PyTorch, any obs/action layout) and YOLO gate detectors."""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from aerosim.aigp import rl, spec
from aerosim.aigp.detectors import YoloGateDetector, load_detector
from aerosim.aigp.policies import LoadedPolicy, PolicyContext, load_policy

torch = pytest.importorskip("torch")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _ctx(rng, n_act=4):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return PolicyContext(q, rng.normal(size=3) * 10, rng.normal(size=3) * 5, rng.normal(size=3),
                         rng.normal(size=(15, 3)) * 20, rng.normal(size=(15, 3)), 3, 4,
                         np.clip(rng.normal(size=n_act), -1, 1))


def _net(n_in, n_out, seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(n_in, 32), torch.nn.Tanh(), torch.nn.Linear(32, n_out)).eval()


@pytest.fixture
def saved_net(tmp_path):
    net = _net(25, 4)
    torch.save(net, tmp_path / "pol.pt")
    return net, tmp_path


def test_default_observation_is_build_obs(saved_net):
    net, d = saved_net
    pol = load_policy(str(d / "pol.pt"))
    rng = np.random.default_rng(1)
    for _ in range(20):
        c = _ctx(rng)
        pol.reset()
        o = pol.observe(c)
        ref = rl.build_obs(c.q, c.p, c.v, c.gyro, c.gate_centers, c.gate_axes, c.k, c.k2, c.last_action)
        assert np.allclose(o, ref, atol=1e-6)
    assert pol.obs_dim == rl.N_OBS == 25


def test_torch_export_and_onnx_match_the_module(saved_net):
    net, d = saved_net
    x = torch.zeros(1, 25)
    torch.export.save(torch.export.export(net, (x,)), str(d / "pol.pt2"))
    pols = [load_policy(str(d / "pol.pt")), load_policy(str(d / "pol.pt2"))]
    try:
        torch.onnx.export(net, x, str(d / "pol.onnx"), input_names=["obs"], output_names=["act"], dynamo=False)
        pytest.importorskip("onnxruntime")
        pols.append(load_policy(str(d / "pol.onnx")))
    except Exception as e:                              # onnx exporter not installed
        print("onnx skipped:", e)
    rng = np.random.default_rng(2)
    for _ in range(20):
        c = _ctx(rng)
        ref = None
        for p in pols:
            p.reset()
            a = p.act(c)
            ref = a if ref is None else ref
            assert np.allclose(a, ref, atol=1e-5)


def test_custom_layout_config_and_normaliser(tmp_path):
    obs = [{"feature": "v_world", "scale": 0.2}, "quat", "gate1_rel_world", "gate1_dist", "zeros:2", "last_action"]
    n = 3 + 4 + 3 + 1 + 2 + 4
    net = _net(2 * n, 4)
    torch.save(net, tmp_path / "net.pt")
    cfg = {"model": "net.pt", "obs": obs, "frame_stack": 2,
           "normalize": {"mean": [0.5] * (2 * n), "std": [2.0] * (2 * n)},
           "action": {"mode": "ctbr", "max_rate_dps": [100, 100, 50], "thrust": "signed"}}
    (tmp_path / "policy.json").write_text(json.dumps(cfg))
    pol = load_policy(str(tmp_path))
    assert pol.obs_dim == 2 * n and pol.env_control == "ctbr"
    c = _ctx(np.random.default_rng(3))
    x = pol.observe(c)
    assert np.allclose(x[:3], 0.2 * c.v) and np.allclose(x[3:7], c.q)
    assert np.isclose(x[10], np.linalg.norm(c.gate_centers[c.k] - c.p))
    assert np.allclose(x[:n], x[n:])                    # the stack starts filled with the first frame
    pol.reset()
    a = pol.act(c)
    with torch.no_grad():
        ref = net(torch.tensor(np.clip((x - 0.5) / 2.0, -10, 10)[None], dtype=torch.float32)).numpy()[0]
    assert np.allclose(a, np.clip(ref, -1, 1), atol=1e-5)
    kind, rates, thrust = pol.command(np.array([1.0, -0.5, 0.2, 0.0]), c.q)
    assert kind == "ctbr" and np.allclose(rates, np.radians([100, -50, 10])) and thrust == pytest.approx(0.5)


def test_wrong_input_size_is_reported(tmp_path):
    torch.save(_net(30, 4), tmp_path / "n.pt")
    torch.export.save(torch.export.export(_net(30, 4), (torch.zeros(1, 30),)), str(tmp_path / "n.pt2"))
    pytest.importorskip("onnxruntime")
    torch.onnx.export(_net(30, 4), torch.zeros(1, 30), str(tmp_path / "n.onnx"), dynamo=False)
    with pytest.raises(ValueError, match="expects 30 inputs"):
        load_policy(str(tmp_path / "n.onnx"))


def test_attitude_and_quat_commands():
    pol = LoadedPolicy.__new__(LoadedPolicy)
    pol.action_cfg = {"mode": "attitude", "max_tilt_deg": 40, "yaw_step_deg": 30, "thrust": "hover", "hover": 0.29}
    pol.mode = "attitude"
    q_level = np.array([1.0, 0, 0, 0])
    kind, q, th = pol.command(np.array([0.5, -0.25, 1.0, 0.0]), q_level)
    R = spec.quat_to_R(q)
    roll, pitch = math.atan2(R[2, 1], R[2, 2]), -math.asin(R[2, 0])
    assert kind == "attitude" and roll == pytest.approx(math.radians(20)) and pitch == pytest.approx(math.radians(-10))
    assert rl.yaw_of(q) == pytest.approx(math.radians(30)) and th == pytest.approx(0.29)
    pol.mode = "quat"
    pol.action_cfg = {**pol.action_cfg, "thrust": "unit"}
    kind, q, th = pol.command(np.array([-2.0, 0, 0, 0, 0.7]), q_level)
    assert np.allclose(q, [1, 0, 0, 0]) and th == pytest.approx(0.7)


def test_lab_policy_directory_loads_like_before():
    d = os.path.join(ROOT, "runs", "race_bc", "best")
    if not os.path.exists(os.path.join(d, "model.zip")):
        pytest.skip("no trained lab policy in runs/")
    pytest.importorskip("stable_baselines3")
    ref, pol = rl.Policy(d), load_policy(d)
    rng = np.random.default_rng(4)
    for _ in range(10):
        c = _ctx(rng)
        pol.reset()
        pol.last_action = c.last_action
        o = rl.build_obs(c.q, c.p, c.v, c.gyro, c.gate_centers, c.gate_axes, c.k, c.k2, c.last_action)
        assert np.allclose(pol.act(c), np.clip(ref(o), -1, 1), atol=1e-6)


# ----------------------------------------------------------------------------- detectors
class FakeYolo(YoloGateDetector):
    """Returns given raw outputs, to test the corner/PnP conversion of each task."""

    def __init__(self, task, raw, **cfg):
        super().__init__(cfg)
        self.task, self.raw = task, raw

    def _predict(self, rgb):
        return self.raw


def _gate_view(dist=6.0, lateral=0.5, yaw_deg=15.0):
    """Image corners of a gate (inner, outer) seen from a level drone at `dist` m in front of it."""
    g = spec.Gate({"position": [0.0, 0.0, -2.0], "yaw_deg": yaw_deg})
    p = g.center - g.normal * dist + np.array([0.0, lateral, 0.0])
    yaw = math.atan2(*(g.center - p)[1::-1])
    R = spec.euler_to_R(0.0, 0.0, yaw)
    from aerosim.aigp.vision import project_gate
    return g, p, R, project_gate(g, p, R, False), project_gate(g, p, R, True)


def _range_true(g, p, R):
    return float(np.linalg.norm(g.center - p))


def test_pose_keypoints_give_the_gate_pose():
    g, p, R, inner, outer = _gate_view()
    kp = np.column_stack([inner[[2, 0, 3, 1]], np.ones(4)])            # any order
    det = FakeYolo("pose", [{"box": np.r_[outer.min(0), outer.max(0)], "score": 0.9, "cls": 0, "kpts": kp}])
    d = det.detect(np.zeros((spec.HEIGHT, spec.WIDTH, 3), np.uint8))
    assert len(d) == 1 and d[0].reproj_px < 0.5
    assert d[0].range == pytest.approx(_range_true(g, p, R), rel=0.02)


def test_box_and_mask_give_range():
    import cv2
    g, p, R, inner, outer = _gate_view(yaw_deg=0.0, lateral=0.0)
    box = np.r_[outer.min(0), outer.max(0)]
    d = FakeYolo("detect", [{"box": box, "score": 0.8, "cls": 0}]).detect(np.zeros((360, 640, 3), np.uint8))
    # a box can't show perspective: with the camera's 20 deg uptilt the box is a bit larger than the
    # gate's square face, so range reads short; approximate by design
    assert d and d[0].range == pytest.approx(_range_true(g, p, R), rel=0.12)
    ring = np.zeros((360, 640), np.float32)
    cv2.fillPoly(ring, [outer.astype(np.int32)], 1.0)
    cv2.fillPoly(ring, [inner.astype(np.int32)], 0.0)
    d = FakeYolo("segment", [{"box": box, "score": 0.8, "cls": 0, "mask": ring}]).detect(np.zeros((360, 640, 3), np.uint8))
    assert d and d[0].range == pytest.approx(_range_true(g, p, R), rel=0.05)


def test_hidden_keypoint_rejects_pose_and_falls_back_to_box():
    g, p, R, inner, outer = _gate_view()
    kp = np.column_stack([inner, [1, 1, 0.1, 1]])
    det = FakeYolo("pose", [{"box": np.r_[outer.min(0), outer.max(0)], "score": 0.9, "cls": 0, "kpts": kp}])
    d = det.detect(np.zeros((360, 640, 3), np.uint8))
    assert len(d) == 1 and d[0].kind == "pose"
    assert d[0].range == pytest.approx(_range_true(g, p, R), rel=0.15)


def test_classic_detector_is_the_default():
    assert load_detector(None).describe().startswith("classic")


def test_dataset_generator_writes_yolo_labels(tmp_path):
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"))
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "make_gate_dataset.py"), "--out", str(tmp_path),
                    "--n", "8", "--tracks", "vq2", "--val", "0.5"], check=True, env=env, capture_output=True)
    for task, cols in (("detect", 5), ("pose", 5 + 12)):
        labels = [f for s in ("train", "val") for f in (tmp_path / task / "labels" / s).glob("*.txt")]
        assert len(labels) == 8
        rows = [line.split() for f in labels for line in f.read_text().splitlines()]
        assert rows and all(len(r) == cols for r in rows)
        assert all(0 <= float(v) <= 1 for r in rows for v in r[1:5])
    assert "kpt_shape: [4, 3]" in (tmp_path / "pose" / "data.yaml").read_text()
