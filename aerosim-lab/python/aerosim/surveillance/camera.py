"""One body-fixed camera: render, project, auto-label from segmentation, geolocate pixels.

Frames: body FRD; camera FRD too (x along the optical axis, y right in the image, z down in the
image), so pixel u = W/2 + f*y/x, v = H/2 + f*z/x. The mount is an azimuth from the nose (+ right)
and a depression below the body x-y plane. On a fixed wing without a gimbal a side-looking oblique
camera is what keeps a target in view while circling it (left orbits for a left-looking camera).
"""
import math
from dataclasses import dataclass

import numpy as np


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def euler_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


@dataclass
class CameraMount:
    azimuth_deg: float = -90.0         # left side
    depression_deg: float = 35.0
    hfov_deg: float = 40.0             # a narrow lens: ~0.12 m/px at 110 m slant range
    width: int = 640
    height: int = 480
    max_depth: float = 2500.0

    @property
    def f(self):
        return self.width / 2 / math.tan(math.radians(self.hfov_deg) / 2)

    @property
    def vfov_deg(self):
        return math.degrees(2 * math.atan(self.height / 2 / self.f))

    def q_mount(self):
        return euler_quat(0.0, -math.radians(self.depression_deg), math.radians(self.azimuth_deg))

    def pose(self, pos, quat):
        """Camera position and quaternion (camera FRD -> NED) for a body pose."""
        return np.asarray(pos, float), qmul(np.asarray(quat, float), self.q_mount())

    def to_dict(self):
        return dict(azimuth_deg=self.azimuth_deg, depression_deg=self.depression_deg, hfov_deg=self.hfov_deg,
                    width=self.width, height=self.height)


class Gimbal:
    """Two-axis pan/tilt gimbal under the fuselage carrying the camera (with a zoom lens).

    pan  = azimuth from the nose (+ right), continuous; tilt = depression below the body x-y plane,
    -10..90 deg. Both axes are rate limited. The camera image rolls with the aircraft (no roll axis)."""

    def __init__(self, mount: CameraMount, rate_deg=90.0, tilt_lim=(-10.0, 90.0), zoom=(50.0, 18.0)):
        self.m = mount
        self.rate = math.radians(rate_deg)
        self.tilt_lim = tuple(math.radians(x) for x in tilt_lim)
        self.zoom = zoom                          # (wide, narrow) horizontal field of view, deg
        self.pan = math.radians(mount.azimuth_deg)
        self.tilt = math.radians(mount.depression_deg)

    @staticmethod
    def angles_for(direction_ned, quat):
        """Pan and tilt that point the optical axis along a world direction."""
        d = quat_to_R(quat).T @ (np.asarray(direction_ned, float) / np.linalg.norm(direction_ned))
        return math.atan2(d[1], d[0]), math.atan2(d[2], math.hypot(d[0], d[1]))

    def point(self, pan_c, tilt_c, dt):
        dp = (pan_c - self.pan + math.pi) % (2 * math.pi) - math.pi
        lim = self.rate * dt
        self.pan = (self.pan + float(np.clip(dp, -lim, lim)) + math.pi) % (2 * math.pi) - math.pi
        tilt_c = float(np.clip(tilt_c, *self.tilt_lim))
        self.tilt += float(np.clip(tilt_c - self.tilt, -lim, lim))
        self.m.azimuth_deg = math.degrees(self.pan)
        self.m.depression_deg = math.degrees(self.tilt)

    def look_at(self, target_ned, pos, quat, dt):
        self.point(*self.angles_for(np.asarray(target_ned, float) - np.asarray(pos, float), quat), dt)

    def set_zoom(self, hfov_deg, dt, rate_deg=15.0):
        self.m.hfov_deg += float(np.clip(hfov_deg - self.m.hfov_deg, -rate_deg * dt, rate_deg * dt))


class Camera:
    def __init__(self, mount: CameraMount = CameraMount()):
        self.m = mount

    def render(self, sim, pos, quat, cinematic=True):
        cp, cq = self.m.pose(pos, quat)
        r = sim.render_view(cp.tolist(), cq.tolist(), width=self.m.width, height=self.m.height,
                            hfov_deg=self.m.hfov_deg, max_depth=self.m.max_depth, cinematic=cinematic)
        return {"rgb": np.asarray(r["rgb"], np.uint8), "seg": np.asarray(r["segmentation"], np.int32),
                "depth": np.asarray(r["depth"], np.float32), "cam_p": cp, "cam_q": cq}

    def project(self, pts_ned, pos, quat):
        """World points -> (u, v, x_cam); x_cam <= 0 means behind the camera."""
        cp, cq = self.m.pose(pos, quat)
        Rc = quat_to_R(cq)
        pc = (np.atleast_2d(pts_ned) - cp) @ Rc
        x = pc[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.m.width / 2 + self.m.f * pc[:, 1] / x
            v = self.m.height / 2 + self.m.f * pc[:, 2] / x
        return u, v, x

    def in_view(self, pts_ned, pos, quat, margin=0):
        u, v, x = self.project(pts_ned, pos, quat)
        return (x > 1.0) & (u >= margin) & (u < self.m.width - margin) & (v >= margin) & (v < self.m.height - margin)

    def ray(self, u, v, pos, quat):
        cp, cq = self.m.pose(pos, quat)
        d = np.array([1.0, (u - self.m.width / 2) / self.m.f, (v - self.m.height / 2) / self.m.f])
        d = quat_to_R(cq) @ (d / np.linalg.norm(d))
        return cp, d

    def geolocate(self, sim, u, v, pos, quat, max_range=2500.0):
        """Ground point (NED) under a pixel: ray marched against the terrain, refined by bisection."""
        o, d = self.ray(u, v, pos, quat)
        if d[2] <= 1e-3:
            return None
        lo, hi = 0.0, None
        s = 5.0
        while s < max_range:
            p = o + s * d
            if -p[2] <= sim.terrain_height(float(p[0]), float(p[1])):
                hi = s
                break
            lo, s = s, s * 1.15 + 2.0
        if hi is None:
            return None
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            p = o + mid * d
            if -p[2] <= sim.terrain_height(float(p[0]), float(p[1])):
                hi = mid
            else:
                lo = mid
        return o + hi * d


def labels_from_seg(seg, world, min_pixels=5):
    """Boxes for every target visible in a segmentation frame: [(k, kind, x0, y0, x1, y1, npix)]."""
    ids = np.unique(seg)
    per = {}
    for i in ids:
        i = int(i)
        if i in world.class_of:
            kind, k = world.class_of[i]
            per.setdefault(k, (kind, []))[1].append(i)
    out = []
    for k, (kind, idl) in per.items():
        m = np.isin(seg, idl)
        n = int(m.sum())
        if n < min_pixels:
            continue
        ys, xs = np.nonzero(m)
        out.append((k, kind, int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, n))
    return out
