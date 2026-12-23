"""A camera sensor on top of the lab's renderer: what a real drone camera does to the picture.

The ray-cast renderer gives a perfect, instant, global-shutter image. A real camera on a
racing drone exposes for a few milliseconds while the drone moves, reads its rows out one
after another, adjusts exposure and gain to the light, adds sensor noise, darkens the corners,
bends straight lines through its lens, compresses the frame, and delivers it late or not at all.
Policies trained only on clean frames tend to fall apart on real ones. `CameraModel` adds those
effects to rendered frames, and `FrameDelay` delivers frames late and drops some.

    cam = CameraModel(K, size=(640, 360), cam_to_body=spec.camera_to_body())
    out = cam.apply(rgb, depth, body_rates, velocity_body, dt_since_last_frame)
    cam.randomize(rng)          # new sensor/lens/light per episode (domain randomization)

Geometry (rolling shutter, motion blur, lens distortion, mount error) is done in one resampling
pass: for every output pixel and every sub-exposure sample time, the ray is moved by the camera's
rotation and translation over that time (pure rotation is exact; translation uses the rendered
depth, so near objects smear more than far ones) and looked up in the rendered frame.

Photometry is done in linear light: scene brightness x exposure time x analog gain, vignetting,
Poisson-Gaussian sensor noise, white-balance error, then sRGB encoding and 8-bit quantisation,
and optionally a JPEG round trip, the way the AIGP stream sends frames.

Values that are guesses about a typical small global/rolling-shutter FPV/CMOS camera are
defaults, not measurements; all of them are parameters and can be randomized.
"""
import math
from dataclasses import dataclass, field, fields, replace

import numpy as np

try:
    import cv2
except Exception:  # noqa: BLE001
    cv2 = None


# ---------------------------------------------------------------------------- parameters
@dataclass
class CameraParams:
    # timing
    exposure_s: float = 0.004          # starting exposure; auto exposure moves it within the limits below
    exposure_min_s: float = 0.0002
    exposure_max_s: float = 0.012
    readout_s: float = 0.010           # top-to-bottom row readout; 0 = global shutter
    blur_samples: int = 7              # sub-exposure samples (more = smoother blur, slower)
    # exposure and light
    auto_exposure: bool = True
    ae_target: float = 0.18            # mean linear signal the auto exposure aims for
    ae_speed: float = 0.35             # fraction of the log-error corrected per frame
    gain: float = 1.0                  # analog gain (1..gain_max); auto exposure raises it once exposure is maxed
    gain_max: float = 8.0
    scene_brightness: float = 1.0      # light level relative to the renderer's (0.2 dim hall .. 3 bright)
    # sensor
    shot_noise: float = 0.0006         # Poisson part: variance = shot_noise * gain * signal
    read_noise: float = 0.0025         # Gaussian part (std) before gain
    white_balance: tuple = (1.0, 1.0, 1.0)
    # lens
    vignetting: float = 0.35           # light lost at the image corner (0 = none)
    k1: float = 0.0                    # radial distortion (OpenCV model); the AIGP camera is published as a pinhole
    k2: float = 0.0
    mount_error_deg: tuple = (0.0, 0.0, 0.0)   # camera roll, pitch (tilt), yaw error vs the nominal mount
    # stream
    jpeg_quality: int = 0              # 0 = no JPEG round trip, else 1..100


# Ranges `randomize()` draws from: (low, high) uniform, or a callable(rng) -> value.
DEFAULT_RANGES = {
    "readout_s": (0.004, 0.020),
    "exposure_max_s": (0.006, 0.016),
    "scene_brightness": (0.35, 2.5),
    "shot_noise": (0.0002, 0.0015),
    "read_noise": (0.001, 0.005),
    "vignetting": (0.1, 0.5),
    "k1": (-0.08, 0.04),
    "k2": (-0.02, 0.02),
    "white_balance": lambda rng: tuple(1.0 + rng.uniform(-0.06, 0.06, 3)),
    "mount_error_deg": lambda rng: tuple(rng.normal(0.0, [0.5, 1.5, 0.5])),
    "jpeg_quality": (60, 95),
}


def _srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


_DECODE = _srgb_to_linear(np.arange(256) / 255.0).astype(np.float32)          # uint8 sRGB -> linear
_ENCODE_N = 4096
_ENCODE = (_linear_to_srgb(np.arange(_ENCODE_N) / (_ENCODE_N - 1)) * 255.0 + 0.5).astype(np.uint8)   # linear -> uint8


def _rodrigues(w):
    """Rotation matrices for a stack of rotation vectors (..., 3)."""
    w = np.asarray(w, float)
    th = np.linalg.norm(w, axis=-1, keepdims=True)
    k = np.where(th > 1e-12, w / np.maximum(th, 1e-12), 0.0)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = np.zeros_like(kx)
    Kx = np.stack([np.stack([z, -kz, ky], -1), np.stack([kz, z, -kx], -1), np.stack([-ky, kx, z], -1)], -2)
    th = th[..., None]
    eye = np.broadcast_to(np.eye(3), Kx.shape)
    return eye + np.sin(th) * Kx + (1 - np.cos(th)) * (Kx @ Kx)


def _euler_deg_to_R(roll, pitch, yaw):
    # camera axes (OpenCV): x right, y down, z forward. roll about z, tilt (pitch) about x, pan about y
    r, p, y = np.radians([roll, pitch, yaw])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    return Ry @ Rx @ Rz


def _remap(img, mx, my):
    """Bilinear lookup of img at (mx, my), edges replicated."""
    if cv2 is not None:
        return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    h, w = img.shape[:2]
    x = np.clip(mx, 0, w - 1.001)
    y = np.clip(my, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    a, b = img[y0, x0], img[y0, x0 + 1]
    c, d = img[y0 + 1, x0], img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


# ---------------------------------------------------------------------------- the camera
class CameraModel:
    def __init__(self, K, size, cam_to_body=None, params=None, seed=None):
        """
        K:            3x3 intrinsics of the rendered (ideal pinhole) image
        size:         (width, height)
        cam_to_body:  3x3 rotation from camera axes (x right, y down, z forward) to body FRD;
                      body rates and velocity come in body axes
        """
        self.K = np.asarray(K, float)
        self.Kinv = np.linalg.inv(self.K)
        self.w, self.h = int(size[0]), int(size[1])
        self.R_cb = np.eye(3) if cam_to_body is None else np.asarray(cam_to_body, float)
        self.p = params or CameraParams()
        self.base = replace(self.p)
        self.rng = np.random.default_rng(seed)
        self.last = {}
        self._grid_cache = None

    # -------------------------------------------------------------- randomization
    def randomize(self, rng=None, ranges=None):
        """Draw a new camera from `ranges` (DEFAULT_RANGES by default) around the base parameters."""
        rng = rng or self.rng
        p = replace(self.base)
        for name, spec in (DEFAULT_RANGES if ranges is None else ranges).items():
            v = spec(rng) if callable(spec) else rng.uniform(*spec)
            cur = getattr(p, name)
            setattr(p, name, int(round(v)) if isinstance(cur, int) and not isinstance(cur, bool) else v)
        p.exposure_s = min(p.exposure_s, p.exposure_max_s)
        self.p = p
        self._grid_cache = None
        return p

    def reset(self):
        self.p.exposure_s = self.base.exposure_s if self.base.exposure_s <= self.p.exposure_max_s else self.p.exposure_max_s
        self.p.gain = self.base.gain

    # -------------------------------------------------------------- geometry
    def _rays(self, step=1):
        """Unit-z rays of the output pixels in the nominal camera frame (after undistortion and mount
        error), on every `step`-th pixel: grid cell k covers pixels k*step .. k*step+step-1 and its
        ray goes through the middle of them, which is where an image resize puts it."""
        key = (self.p.k1, self.p.k2, tuple(self.p.mount_error_deg), step)
        if self._grid_cache and self._grid_cache[0] == key:
            return self._grid_cache[1]
        off = (step - 1) / 2.0
        gu = np.arange(0, self.w, step, dtype=float) + off
        gv = np.arange(0, self.h, step, dtype=float) + off
        u, v = np.meshgrid(gu, gv)
        x = (u - self.K[0, 2]) / self.K[0, 0]
        y = (v - self.K[1, 2]) / self.K[1, 1]
        if self.p.k1 or self.p.k2:                         # undistort: invert r_d = r (1 + k1 r^2 + k2 r^4)
            xd, yd = x.copy(), y.copy()
            for _ in range(8):
                r2 = x * x + y * y
                f = 1 + self.p.k1 * r2 + self.p.k2 * r2 * r2
                x, y = xd / f, yd / f
        d = np.stack([x, y, np.ones_like(x)], -1)
        R_m = _euler_deg_to_R(*self.p.mount_error_deg)
        d = d @ R_m.T                                    # the real camera looks along R_m d in the nominal frame
        self._grid_cache = (key, d)
        return d

    def _resample(self, lin, depth, w_cam, v_cam):
        p = self.p
        # The lookup maps are smooth, so with OpenCV they are worked out on a grid 4x coarser and
        # scaled up; only depth edges lose a little sharpness in the translation part.
        step = 4 if cv2 is not None else 1
        d = self._rays(step)                             # (gh, gw, 3)
        Z = np.full((self.h, self.w), 1e4) if depth is None else np.where(np.isfinite(depth), depth, 1e4)
        Z = np.clip(Z, 0.05, 1e4)
        if step > 1:                                     # depth at the grid cells: nearest of the block (keeps edges)
            gh, gw = d.shape[:2]
            Zp = np.full((gh * step, gw * step), 1e4)
            Zp[: self.h, : self.w] = Z
            Z = Zp.reshape(gh, step, gw, step).min(axis=(1, 3))
        rows = ((np.arange(d.shape[0]) * step + (step - 1) / 2.0) / max(self.h - 1, 1) - 0.5) * p.readout_s
        t_exp = p.exposure_s
        n = max(1, int(p.blur_samples)) if t_exp * (np.linalg.norm(w_cam) + np.linalg.norm(v_cam) / 2.0) > 1e-4 else 1
        offs = (np.arange(n) + 0.5) / n * t_exp - t_exp / 2 if n > 1 else np.zeros(1)
        moving = np.linalg.norm(w_cam) > 1e-6 or np.linalg.norm(v_cam) > 1e-6
        if not moving and not (p.k1 or p.k2) and not any(p.mount_error_deg):
            return lin
        P = (d * Z[..., None]).astype(np.float32)
        Px, Py, Pz = P[..., 0], P[..., 1], P[..., 2]
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        acc = np.zeros_like(lin)
        for s in offs:
            tt = rows + s                                # time of this sample for each row
            R = _rodrigues(w_cam[None, :] * tt[:, None]).astype(np.float32)[:, None]   # (h, 1, 3, 3)
            tv = (v_cam[None, :] * tt[:, None]).astype(np.float32)[:, None]            # (h, 1, 3)
            # where that point sits in the camera frame at mid-frame (when the renderer took the picture)
            X = R[..., 0, 0] * Px + R[..., 0, 1] * Py + R[..., 0, 2] * Pz + tv[..., 0]
            Y = R[..., 1, 0] * Px + R[..., 1, 1] * Py + R[..., 1, 2] * Pz + tv[..., 1]
            Zc = np.maximum(R[..., 2, 0] * Px + R[..., 2, 1] * Py + R[..., 2, 2] * Pz + tv[..., 2], 1e-3)
            mx, my = fx * X / Zc + cx, fy * Y / Zc + cy
            if step > 1:
                gh, gw = mx.shape
                full = (gw * step, gh * step)
                mx = cv2.resize(mx, full, interpolation=cv2.INTER_LINEAR)[: self.h, : self.w]
                my = cv2.resize(my, full, interpolation=cv2.INTER_LINEAR)[: self.h, : self.w]
            acc += _remap(lin, mx, my)
        return acc / len(offs)

    # -------------------------------------------------------------- photometry
    def _auto_expose(self, mean_scene):
        p = self.p
        if not p.auto_exposure or mean_scene <= 1e-6:
            return
        signal = mean_scene * p.scene_brightness * (p.exposure_s / 0.004) * p.gain
        step = math.exp(p.ae_speed * math.log(p.ae_target / max(signal, 1e-6)))
        want = p.exposure_s * p.gain * step              # total "exposure x gain" product wanted
        p.exposure_s = float(np.clip(want, p.exposure_min_s, p.exposure_max_s))
        p.gain = float(np.clip(want / p.exposure_s, 1.0, p.gain_max))

    def apply(self, rgb, depth=None, body_rates=(0, 0, 0), velocity_body=(0, 0, 0)):
        """Rendered uint8 RGB (h, w, 3) + z-depth (m) + body rates (rad/s) and velocity (m/s), FRD,
        at the capture time -> what the camera delivers (uint8 RGB). Auto exposure carries over
        between calls, like a real camera's."""
        p = self.p
        lin = _DECODE[np.asarray(rgb, np.uint8)]
        self._auto_expose(float(lin.mean()))
        w_cam = self.R_cb.T @ np.asarray(body_rates, float)
        v_cam = self.R_cb.T @ np.asarray(velocity_body, float)
        lin = self._resample(lin, None if depth is None else np.asarray(depth, float), w_cam, v_cam)
        # light reaching the sensor
        sig = lin * np.float32(p.scene_brightness * (p.exposure_s / 0.004) * p.gain)
        if p.vignetting:
            x = (np.arange(self.w) - self.K[0, 2]) / self.K[0, 0]
            y = (np.arange(self.h) - self.K[1, 2]) / self.K[1, 1]
            r2 = x[None, :] ** 2 + y[:, None] ** 2
            c = 1.0 / (1.0 + r2) ** 2                     # cos^4 falloff
            corner = c.min()
            sig = sig * (1.0 - p.vignetting * (1.0 - c) / max(1.0 - corner, 1e-6)).astype(np.float32)[..., None]
        sig = sig * np.asarray(p.white_balance, np.float32)[None, None, :]
        var = np.float32(p.shot_noise * p.gain) * np.clip(sig, 0, None) + np.float32((p.read_noise * p.gain) ** 2)
        sig = sig + self.rng.standard_normal(sig.shape, dtype=np.float32) * np.sqrt(var)
        out = _ENCODE[(np.clip(sig, 0.0, 1.0) * (_ENCODE_N - 1) + 0.5).astype(np.int32)]
        if p.jpeg_quality and cv2 is not None:
            ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(out[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(p.jpeg_quality)])
            if ok:
                out = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        self.last = {"exposure_s": p.exposure_s, "gain": p.gain, "blur_px": self.blur_px(body_rates)}
        return out

    def blur_px(self, body_rates):
        """Rough blur length in pixels from rotation alone, for logging."""
        w_cam = self.R_cb.T @ np.asarray(body_rates, float)
        return float(np.hypot(w_cam[0], w_cam[1]) * self.K[0, 0] * self.p.exposure_s)


# ---------------------------------------------------------------------------- delivery
@dataclass
class FrameDelay:
    """Deliver frames late, with jitter, and drop some, in sim time.

    latency_s:  mean delay from capture to delivery (capture, encode, link, decode)
    jitter_s:   standard deviation of that delay (normal, kept >= 0 and in order)
    drop:       probability that a frame never arrives
    """
    latency_s: float = 0.030
    jitter_s: float = 0.005
    drop: float = 0.02
    seed: int = None
    queue: list = field(default_factory=list)
    dropped: int = 0
    delivered: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self._last_due = -1.0

    def randomize(self, rng=None, latency=(0.015, 0.060), jitter=(0.0, 0.010), drop=(0.0, 0.05)):
        rng = rng or self.rng
        self.latency_s = float(rng.uniform(*latency))
        self.jitter_s = float(rng.uniform(*jitter))
        self.drop = float(rng.uniform(*drop))

    def reset(self):
        self.queue.clear()
        self._last_due = -1.0

    def push(self, t_capture, frame):
        if self.drop and self.rng.random() < self.drop:
            self.dropped += 1
            return
        due = t_capture + max(0.0, self.latency_s + self.jitter_s * self.rng.standard_normal())
        due = max(due, self._last_due)                   # a stream delivers in order
        self._last_due = due
        self.queue.append((due, t_capture, frame))

    def pop(self, now):
        """All frames due by `now`, oldest first, as (t_capture, frame)."""
        out = []
        while self.queue and self.queue[0][0] <= now:
            _, tc, f = self.queue.pop(0)
            out.append((tc, f))
            self.delivered += 1
        return out


def params_from(arg, base=None):
    """True / dict / CameraParams -> CameraParams (None/False -> None)."""
    if arg is None or arg is False:
        return None
    if isinstance(arg, CameraParams):
        return arg
    p = replace(base) if base is not None else CameraParams()
    if isinstance(arg, dict):
        names = {f.name for f in fields(CameraParams)}
        for k, v in arg.items():
            if k not in names:
                raise KeyError(f"unknown camera parameter {k!r}")
            setattr(p, k, v)
    return p
