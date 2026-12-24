"""Navigation sensors for GPS-denied flight: IMU, barometer, magnetometer, GPS, downward camera.

Each sensor reads the true state of an aerosim QuadplaneFDM and returns what a real part would:
white noise, a turn-on bias, a slowly wandering bias (random walk), quantisation where it matters,
and its own rate. Values are typical of small-drone hardware:

  IMU   ICM-42688-class MEMS, 200 Hz. Gyro noise 0.0028 deg/s/rtHz, accel noise 70 ug/rtHz.
        Turn-on bias after a level calibration on the ground: gyro ~0.05 deg/s, accel ~5 mg (1 sigma);
        bias random walk (instability ~5 deg/h gyro, ~0.05 mg accel); +-16 g, +-2000 deg/s ranges.
  Baro  MS5611-class, 50 Hz: 0.25 m noise; a weather drift of ~1 m per 10 min (random walk) and a
        dynamic-pressure error that grows with airspeed (static port error).
  Mag   50 Hz: the field in the valley (NED, uT), 0.3 uT noise, residual hard-iron offset after
        calibration, and interference from the pusher motor current.
  GPS   u-blox-class, 5 Hz, 0.1 s latency: 1.2 m horizontal / 2.5 m vertical noise with a slowly
        correlated error, 0.08 m/s velocity noise. Modes: ok, denied (no fixes) or spoofed
        (a smoothly growing false offset, which a careless filter follows).
  Pitot 25 Hz airspeed: 0.3 m/s noise, ~2 % scale error (installation), unusable below ~5 m/s.
  Camera nadir (straight down in the body frame), 320 x 240, 60 deg hfov, 10 Hz, rendered by the
        aerosim engine, with pixel noise and exposure jitter.

All sensors share one numpy Generator so a run is reproducible from its seed. Nothing here
uses the truth after measuring it: the estimator only ever sees the returned measurements.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "aerosim-lab", "python"))

G0 = 9.80665
D2R = math.pi / 180


def quat_to_R(q):
    """Body -> NED rotation matrix from a scalar-first quaternion."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# ---------------------------------------------------------------------------------------------- IMU
@dataclass
class ImuSpec:
    rate: float = 200.0
    gyro_nd: float = 0.0028 * D2R            # rad/s/rtHz
    accel_nd: float = 70e-6 * G0             # m/s^2/rtHz
    gyro_bias0: float = 0.05 * D2R           # rad/s, 1 sigma, after ground calibration
    accel_bias0: float = 5e-3 * G0           # m/s^2, 1 sigma
    gyro_rw: float = 5.0 * D2R / 3600 / 30   # rad/s/rts  (bias random walk)
    accel_rw: float = 0.05e-3 * G0 / 30      # m/s^2/rts
    gyro_range: float = 2000 * D2R
    accel_range: float = 16 * G0
    gyro_lsb: float = 2000 * D2R / 32768
    accel_lsb: float = 16 * G0 / 32768


class Imu:
    def __init__(self, rng, spec: ImuSpec = ImuSpec()):
        self.s, self.rng = spec, rng
        self.bg = rng.normal(0, spec.gyro_bias0, 3)
        self.ba = rng.normal(0, spec.accel_bias0, 3)

    def measure(self, fdm, dt):
        s, r = self.s, self.rng
        self.bg += r.normal(0, s.gyro_rw * math.sqrt(dt), 3)
        self.ba += r.normal(0, s.accel_rw * math.sqrt(dt), 3)
        gyro = np.asarray(fdm.w, float) + self.bg + r.normal(0, s.gyro_nd / math.sqrt(dt), 3)
        acc = np.asarray(fdm.accel_body, float) + self.ba + r.normal(0, s.accel_nd / math.sqrt(dt), 3)
        gyro = np.round(np.clip(gyro, -s.gyro_range, s.gyro_range) / s.gyro_lsb) * s.gyro_lsb
        acc = np.round(np.clip(acc, -s.accel_range, s.accel_range) / s.accel_lsb) * s.accel_lsb
        return gyro, acc


# --------------------------------------------------------------------------------------------- baro
@dataclass
class BaroSpec:
    rate: float = 50.0
    noise: float = 0.25          # m
    drift_rw: float = 0.04       # m/rts  (~1 m per 10 min)
    static_k: float = 0.004      # m per (m/s)^2 of airspeed: static-port error


class Baro:
    def __init__(self, rng, spec: BaroSpec = BaroSpec()):
        self.s, self.rng = spec, rng
        self.drift = 0.0

    def measure(self, fdm, dt):
        self.drift += self.rng.normal(0, self.s.drift_rw * math.sqrt(dt))
        h = -float(fdm.p[2])
        return h + self.drift - self.s.static_k * float(fdm.airspeed) ** 2 + self.rng.normal(0, self.s.noise)


# ---------------------------------------------------------------------------------------------- mag
@dataclass
class MagSpec:
    rate: float = 50.0
    field_ned: tuple = (21.0, 1.5, 43.0)     # uT: a mid-latitude northern field, ~4 deg east declination
    noise: float = 0.3                       # uT
    hard_iron: float = 0.8                   # uT residual after calibration, 1 sigma per axis
    motor_k: float = 1.5                     # uT at full throttle along body z


class Mag:
    def __init__(self, rng, spec: MagSpec = MagSpec()):
        self.s, self.rng = spec, rng
        self.offset = rng.normal(0, spec.hard_iron, 3)
        self.B = np.asarray(spec.field_ned, float)

    def measure(self, fdm, dt, throttle=0.0):
        R = quat_to_R(fdm.q)
        m = R.T @ self.B + self.offset + np.array([0.0, 0.0, self.s.motor_k * throttle])
        return m + self.rng.normal(0, self.s.noise, 3)


# ---------------------------------------------------------------------------------------------- GPS
@dataclass
class GpsSpec:
    rate: float = 5.0
    latency: float = 0.1
    h_noise: float = 1.2         # m, correlated part
    v_noise: float = 2.5
    white: float = 0.3           # m
    tau: float = 30.0            # s, correlation time of the slow error
    vel_noise: float = 0.08      # m/s


class Gps:
    """mode: 'ok' | 'denied' | 'spoofed'. A spoof drags the reported position away at spoof_rate m/s."""

    def __init__(self, rng, spec: GpsSpec = GpsSpec()):
        self.s, self.rng = spec, rng
        self.err = rng.normal(0, 1, 3) * np.array([spec.h_noise, spec.h_noise, spec.v_noise])
        self.mode = "ok"
        self.spoof = np.zeros(3)
        self.spoof_dir = np.array([1.0, 0.0, 0.0])
        self.spoof_rate = 2.0
        self.queue = []

    def set_mode(self, mode, direction_deg=None, rate=None):
        assert mode in ("ok", "denied", "spoofed")
        self.mode = mode
        if direction_deg is not None:
            a = direction_deg * D2R
            self.spoof_dir = np.array([math.cos(a), math.sin(a), 0.0])
        if rate is not None:
            self.spoof_rate = rate
        if mode != "spoofed":
            self.spoof[:] = 0.0

    def measure(self, fdm, t, dt):
        """Called at the GPS rate; returns a fix that is `latency` old, or None."""
        s, r = self.s, self.rng
        a = math.exp(-dt / s.tau)
        sig = np.array([s.h_noise, s.h_noise, s.v_noise])
        self.err = a * self.err + math.sqrt(1 - a * a) * sig * r.normal(0, 1, 3)
        if self.mode == "spoofed":
            self.spoof += self.spoof_dir * self.spoof_rate * dt
        pos = np.asarray(fdm.p, float) + self.err + r.normal(0, s.white, 3) + self.spoof
        vel = np.asarray(fdm.vel, float) + r.normal(0, s.vel_noise, 3) + (self.spoof_dir * self.spoof_rate if self.mode == "spoofed" else 0)
        self.queue.append((t + s.latency, t, pos, vel))
        out = None
        while self.queue and self.queue[0][0] <= t + 1e-9:
            _, t_meas, p, v = self.queue.pop(0)
            out = {"t": t_meas, "pos": p, "vel": v}
        if self.mode == "denied":
            return None
        return out


# -------------------------------------------------------------------------------------------- pitot
@dataclass
class PitotSpec:
    rate: float = 25.0
    noise: float = 0.3
    scale_sigma: float = 0.02


class Pitot:
    def __init__(self, rng, spec: PitotSpec = PitotSpec()):
        self.s, self.rng = spec, rng
        self.scale = 1.0 + rng.normal(0, spec.scale_sigma)

    def measure(self, fdm, dt):
        v = float(fdm.airspeed) * self.scale + self.rng.normal(0, self.s.noise)
        return max(v, 0.0) if v > 5.0 else 0.0


# ------------------------------------------------------------------------------------------- camera
@dataclass
class CamSpec:
    rate: float = 10.0
    width: int = 320
    height: int = 240
    hfov_deg: float = 60.0
    pixel_noise: float = 3.0     # grey levels, 1 sigma
    exposure_jitter: float = 0.06
    max_depth: float = 3000.0


class NadirCamera:
    """A camera fixed to the body looking straight down. Image right = body right, image up = body forward."""

    def __init__(self, sim, rng, spec: CamSpec = CamSpec()):
        from aerosim.surveillance.camera import Camera, CameraMount
        self.s, self.rng, self.sim = spec, rng, sim
        self.mount = CameraMount(azimuth_deg=0.0, depression_deg=90.0, hfov_deg=spec.hfov_deg,
                                 width=spec.width, height=spec.height, max_depth=spec.max_depth)
        self.cam = Camera(self.mount)

    @property
    def f(self):
        return self.mount.f

    def measure(self, fdm):
        r = self.cam.render(self.sim, np.asarray(fdm.p, float), np.asarray(fdm.q, float), cinematic=False)
        img = r["rgb"].astype(np.float32)
        img *= 1.0 + self.rng.normal(0, self.s.exposure_jitter)
        img += self.rng.normal(0, self.s.pixel_noise, img.shape)
        return {"rgb": np.clip(img, 0, 255).astype(np.uint8), "depth": r["depth"], "cam_q": r["cam_q"]}


# ------------------------------------------------------------------------------------------- bundle
@dataclass
class SensorSuite:
    sim: object
    seed: int = 0
    camera: bool = True
    imu_spec: ImuSpec = field(default_factory=ImuSpec)
    baro_spec: BaroSpec = field(default_factory=BaroSpec)
    mag_spec: MagSpec = field(default_factory=MagSpec)
    gps_spec: GpsSpec = field(default_factory=GpsSpec)
    pitot_spec: PitotSpec = field(default_factory=PitotSpec)
    cam_spec: CamSpec = field(default_factory=CamSpec)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.imu = Imu(self.rng, self.imu_spec)
        self.baro = Baro(self.rng, self.baro_spec)
        self.mag = Mag(self.rng, self.mag_spec)
        self.gps = Gps(self.rng, self.gps_spec)
        self.pitot = Pitot(self.rng, self.pitot_spec)
        self.cam = NadirCamera(self.sim, self.rng, self.cam_spec) if self.camera else None
