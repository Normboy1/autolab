"""Real-camera model: each effect does what a camera does, with the right sign and size."""
import math
import os

import numpy as np
import pytest

from aerosim.aigp import spec
from aerosim.camera_model import CameraModel, CameraParams, FrameDelay, params_from

W, H = spec.WIDTH, spec.HEIGHT


def clean(**kw):
    p = CameraParams(auto_exposure=False, readout_s=0.0, exposure_s=0.004, blur_samples=1, shot_noise=0.0,
                     read_noise=0.0, vignetting=0.0)
    for k, v in kw.items():
        setattr(p, k, v)
    return CameraModel(spec.K, (W, H), spec.camera_to_body(), p, seed=0)


def bar(x0=310, x1=330, y0=100, y1=260):
    img = np.zeros((H, W, 3), np.uint8)
    img[y0:y1, x0:x1] = 255
    return img


def centroid_x(img, rows):
    out = []
    for r in rows:
        xs = np.nonzero(img[r, :, 0] > 128)[0]
        out.append(xs.mean())
    return np.array(out)


def test_all_off_is_identity():
    img = (np.random.default_rng(1).random((H, W, 3)) * 255).astype(np.uint8)
    out = clean().apply(img)
    assert np.abs(out.astype(int) - img).max() <= 1


def test_rolling_shutter_skews_with_yaw():
    r = math.radians(400)                       # yaw right
    cam = clean(readout_s=0.02)
    out = cam.apply(bar(), body_rates=(0, 0, r))
    top, bottom = centroid_x(out, [101, 258])
    want = spec.FX * r * 0.02 * (157 / (H - 1))    # rows read later see the bar further left
    assert top - bottom == pytest.approx(want, rel=0.15)


def test_motion_blur_length_follows_rate_and_exposure():
    def width(rate_dps, exposure):
        cam = clean(blur_samples=9, exposure_s=exposure)
        out = cam.apply(bar(), body_rates=(0, 0, math.radians(rate_dps)))
        xs = np.nonzero(out[180, :, 0] > 10)[0]
        return xs.max() - xs.min()
    base = width(0, 0.004)
    assert base == pytest.approx(20, abs=1)
    grow = width(400, 0.010) - base
    assert grow == pytest.approx(spec.FX * math.radians(400) * 0.010, rel=0.25)
    assert width(400, 0.003) < width(400, 0.010)


def test_translation_blur_smears_near_more_than_far():
    img = np.zeros((H, W, 3), np.uint8)
    img[170:190, 150:160] = 255                 # left object, near
    img[170:190, 480:490] = 255                 # right object, far
    depth = np.full((H, W), 50.0)
    depth[:, :320] = 2.0
    cam = clean(blur_samples=9, exposure_s=0.01)
    v_body = spec.camera_to_body() @ np.array([6.0, 0.0, 0.0])   # moving right in camera axes, 6 m/s
    out = cam.apply(img, depth, velocity_body=v_body)
    near = np.nonzero(out[180, :320, 0] > 10)[0]
    far = np.nonzero(out[180, 320:, 0] > 10)[0]
    smear_near = (near.max() - near.min()) - 10
    smear_far = (far.max() - far.min()) - 10
    assert smear_near == pytest.approx(spec.FX * 6.0 * 0.01 / 2.0, abs=3)      # about 9.6 px at 2 m
    assert smear_far <= 3                                                     # about 0.4 px at 50 m


def test_auto_exposure_tracks_light():
    img = np.full((H, W, 3), 60, np.uint8)
    dark = CameraModel(spec.K, (W, H), None, CameraParams(scene_brightness=0.1, shot_noise=0, read_noise=0, vignetting=0))
    bright = CameraModel(spec.K, (W, H), None, CameraParams(scene_brightness=20.0, shot_noise=0, read_noise=0, vignetting=0))
    for _ in range(30):
        a, b = dark.apply(img), bright.apply(img)
    assert dark.p.exposure_s == pytest.approx(dark.p.exposure_max_s) and dark.p.gain > 1.5
    assert bright.p.exposure_s < 0.002 and bright.p.gain == 1.0
    assert abs(b.mean() - 118) < 5               # mid grey (linear 0.18) once exposure has settled
    assert 60 < a.mean() < b.mean()              # 200x less light, but gain maxed: dimmer, not black


def test_noise_grows_with_gain():
    img = np.full((H, W, 3), 90, np.uint8)
    lo = clean(shot_noise=0.001, read_noise=0.003, gain=1.0).apply(img)
    hi = clean(shot_noise=0.001, read_noise=0.003, gain=4.0, exposure_s=0.001).apply(img)
    assert hi.std() > 1.5 * lo.std() > 0


def test_vignetting_darkens_corners():
    img = np.full((H, W, 3), 128, np.uint8)
    out = clean(vignetting=0.4).apply(img)
    assert out[180, 320].mean() > out[2, 2].mean() + 20


def test_lens_distortion_leaves_center_bends_edges():
    img = np.zeros((H, W, 3), np.uint8)
    img[:, ::20] = 255
    out = clean(k1=-0.1).apply(img)
    assert np.abs(out[170:190, 300:340].astype(int) - img[170:190, 300:340]).mean() < 5
    assert np.abs(out[:, :40].astype(int) - img[:, :40]).mean() > 20


def test_mount_tilt_error_shifts_view():
    out = clean(mount_error_deg=(0.0, 2.0, 0.0)).apply(bar(y0=170, y1=190, x0=0, x1=W))
    ys = np.nonzero(out[:, 320, 0] > 128)[0]
    assert abs(ys.mean() - 179.5) == pytest.approx(spec.FY * math.tan(math.radians(2.0)), rel=0.1)


def test_randomize_draws_new_cameras():
    cam = CameraModel(spec.K, (W, H), spec.camera_to_body())
    a = cam.randomize(np.random.default_rng(0))
    b = cam.randomize(np.random.default_rng(1))
    assert a.readout_s != b.readout_s and 60 <= a.jpeg_quality <= 95
    with pytest.raises(KeyError):
        params_from({"no_such": 1})


def test_frame_delay_order_latency_drops():
    d = FrameDelay(latency_s=0.03, jitter_s=0.01, drop=0.2, seed=0)
    got = []
    t = 0.0
    for k in range(3000):
        if k % 17 == 0:
            d.push(t, k)
        got += [(t, tc, f) for tc, f in d.pop(t)]
        t += 0.002
    tcs = [g[1] for g in got]
    assert tcs == sorted(tcs)
    lat = np.array([g[0] - g[1] for g in got])
    assert lat.min() >= 0 and lat.mean() == pytest.approx(0.031, abs=0.006)
    assert d.dropped / (d.dropped + d.delivered) == pytest.approx(0.2, abs=0.07)


def test_race_env_with_camera_model():
    from aerosim.aigp.env import AigpRaceEnv
    env = AigpRaceEnv(camera=True, frame_delay={"latency_s": 0.04, "jitter_s": 0.0, "drop": 0.0},
                      randomize={"mass": 0, "motor": 0, "start_xy": 0, "start_yaw_deg": 0}, seed=1)
    env.randomize_sensors = False
    obs, _ = env.reset(seed=1)
    ages = []
    for _ in range(30):
        obs, *_rest, info = env.step(np.array([0, 0, 0, 0.1]))
        ages.append(float(obs["image_age"][0]))
    assert obs["image"].shape == (H, W, 3) and obs["image"].dtype == np.uint8
    assert min(ages[10:]) >= 0.04 - 1e-6                # every delivered frame is at least the latency old
    assert "exposure_s" in info["camera"]


def test_camera_only_racer_through_camera_model_and_delay():
    pytest.importorskip("cv2")
    import json
    import aerosim
    from aerosim import scoring
    from aerosim.aigp import links, racer, vision
    tr = json.load(open(os.path.join(aerosim.data_dir(), "tracks/aigp_pq_hall.json")))
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/racing_aigp_pq.json")
    rc = racer.Racer(tr, detector=vision.GateDetector())
    rec = scoring.RunRecorder(sim)
    rec.record()
    r = links.SimLink(sim, camera="render", camera_effects=True, frame_delay=True, seed=1, recorder=rec).run(rc, max_time=6.0)
    assert not r["dnf"] and r["gates_passed"] >= 1, r
    s = rec.summary()
    lat = s["latency"]["capture_to_use"]
    assert lat["p50"] == pytest.approx(0.03, abs=0.012)      # the default 30 ms delay shows up in the score
