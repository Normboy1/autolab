"""A passenger car on the lab's scene: single-track (bicycle) dynamics with tyre slip, and the
sensors a self-driving test car carries.

Dynamics (all in SI units, body frame x forward, y right, z down):

  * steering follows the command through a rate limit and a short lag (steering motor);
  * drive force is limited by traction and by engine power at speed; brakes up to about 0.9 g;
    rolling resistance and aerodynamic drag; no reverse gear;
  * above walking pace the lateral motion is the dynamic bicycle model with linear tyres that
    saturate at the friction limit (so it understeers and can skid on a wet road); at walking
    pace it blends into the kinematic model, which is what a car does when slip is negligible.

Collision is checked with three spheres along the body against every collidable object in the
scene (buildings, poles, trees, other cars, pedestrians). The road surface comes from the
scene's ground paint (lanes, lines, crosswalks are drivable; sidewalks and grass are not).

Sensors:
  camera(name)   RGB + depth + segmentation from cameras on the roof (front, front-left/right,
                 rear) with the lab's CPU renderer
  lidar()        spinning 3D lidar: beams x columns, each column fired from where the car was
                 at that moment and reported in the sensor frame of that moment, so a scan taken
                 while moving is skewed like a real one; range noise, dropouts, intensity from
                 what was hit (lane paint is bright, asphalt dark)
  imu(), wheel_speed(), steering_angle(), gnss(), compass()

Spec values are typical of a mid-size sedan; they are estimates, not one model's data.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .city import DRIVABLE, PAINT

G = 9.80665


@dataclass
class CarSpec:
    length: float = 4.75
    width: float = 1.85
    height: float = 1.45
    wheelbase: float = 2.85
    lf: float = 1.25                    # CG to front axle
    mass: float = 1650.0
    yaw_inertia: float = 2700.0
    cf: float = 95000.0                 # front cornering stiffness, N/rad (both tyres)
    cr: float = 110000.0
    mu: float = 0.95                    # dry asphalt
    max_steer: float = math.radians(33.0)   # road-wheel angle
    steer_rate: float = math.radians(60.0)  # rad/s at the road wheels
    steer_tau: float = 0.08
    max_accel: float = 3.6              # m/s^2 at low speed
    power: float = 130e3                # W at the wheels
    max_brake: float = 8.8
    drag_area: float = 0.62             # Cd * A, m^2
    rolling: float = 0.012
    max_speed: float = 45.0
    sensors: dict = field(default_factory=lambda: {
        # name: (x forward, y right, z down) from the centre of gravity at ground level, yaw (deg), up-tilt (deg), hfov (deg)
        "front": ((1.9, 0.0, -1.45), 0.0, -4.0, 90.0),
        "front_left": ((1.6, -0.45, -1.45), -55.0, -4.0, 90.0),
        "front_right": ((1.6, 0.45, -1.45), 55.0, -4.0, 90.0),
        "rear": ((-0.9, 0.0, -1.35), 180.0, -8.0, 110.0),
    })
    lidar_mount: tuple = (0.0, 0.0, -1.95)   # on the roof

    @property
    def lr(self):
        return self.wheelbase - self.lf


@dataclass
class LidarSpec:
    beams: int = 32
    v_fov: tuple = (-25.0, 15.0)        # deg, lowest and highest beam
    h_res: float = 0.4                  # deg between columns
    rate: float = 10.0                  # Hz (one turn)
    max_range: float = 100.0
    min_range: float = 1.0
    noise: float = 0.02                 # m, 1 sigma
    dropout: float = 0.02               # share of returns lost at random
    sweep: bool = True                  # cast each column from where the car is at that moment

    @property
    def columns(self):
        return int(round(360.0 / self.h_res))

    def elevations(self):
        return np.radians(np.linspace(self.v_fov[0], self.v_fov[1], self.beams))


def yaw_quat(yaw, pitch=0.0, roll=0.0):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


def rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


class Car:
    def __init__(self, sim, spec=None, rng=None, ego_handles=None):
        self.sim = sim
        self.spec = spec or CarSpec()
        self.rng = rng or np.random.default_rng()
        self.ego_ids = set()
        self.handles = ego_handles or []
        self.reset(0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ state
    def reset(self, north, east, yaw, speed=0.0):
        """Pose of the centre of gravity (on the ground) and forward speed."""
        self.n, self.e, self.yaw = float(north), float(east), float(yaw)
        self.vx, self.vy, self.r = float(speed), 0.0, 0.0
        self.steer = 0.0
        self.steer_cmd = 0.0
        self.accel_cmd = 0.0
        self.ax = self.ay = 0.0
        self.t = 0.0
        self.collided = None
        self.impact_speed = 0.0
        self.odometer = 0.0
        self.wet = 0.0                  # 0 dry .. 1 standing water: grip falls to about 60 %

    @property
    def position(self):
        return np.array([self.n, self.e, 0.0])

    @property
    def speed(self):
        return math.hypot(self.vx, self.vy)

    def world_velocity(self):
        R = rot(self.yaw)
        return R @ np.array([self.vx, self.vy])

    def body_to_world(self, x, y):
        R = rot(self.yaw)
        return np.array([self.n, self.e]) + R @ np.array([x, y])

    def corners(self, margin=0.0):
        s = self.spec
        hl, hw = s.length / 2 + margin, s.width / 2 + margin
        # body centre sits a little ahead of the CG on most cars; keep it at the CG for simplicity
        return [self.body_to_world(x, y) for x, y in ((hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw))]

    # ------------------------------------------------------------------ dynamics
    def step(self, steer_cmd, accel_cmd, dt, substeps=5):
        """steer_cmd: road-wheel angle (rad); accel_cmd: m/s^2, + drive, - brake."""
        if self.collided:
            self.vx = self.vy = self.r = 0.0
            return
        s = self.spec
        self.steer_cmd = float(np.clip(steer_cmd, -s.max_steer, s.max_steer))
        self.accel_cmd = float(accel_cmd)
        h = dt / substeps
        mu = s.mu * (1.0 - 0.4 * self.wet)
        L, lf, lr = s.wheelbase, s.lf, s.lr
        fzf, fzr = s.mass * G * lr / L, s.mass * G * lf / L
        for _ in range(substeps):
            # steering actuator
            want = self.steer + (self.steer_cmd - self.steer) * min(1.0, h / s.steer_tau)
            self.steer += float(np.clip(want - self.steer, -s.steer_rate * h, s.steer_rate * h))
            d = self.steer
            v = max(self.vx, 0.0)
            # longitudinal force
            if self.accel_cmd >= 0:
                a_drive = min(self.accel_cmd, s.max_accel, s.power / (s.mass * max(v, 1.0)), mu * G * lr / L * 1.6)
            else:
                a_drive = max(self.accel_cmd, -s.max_brake, -mu * G)
                if v < 0.05:
                    a_drive = 0.0
            a_res = (s.rolling * G if v > 0.05 else 0.0) + 0.5 * 1.2 * s.drag_area * v * v / s.mass
            ax = a_drive - a_res
            # lateral: dynamic bicycle with saturating linear tyres
            if v > 0.5:
                af = d - math.atan2(self.vy + lf * self.r, v)
                ar = -math.atan2(self.vy - lr * self.r, v)
                fyf = float(np.clip(s.cf * af, -mu * fzf, mu * fzf))
                fyr = float(np.clip(s.cr * ar, -mu * fzr, mu * fzr))
                vy_dot = (fyf * math.cos(d) + fyr) / s.mass - v * self.r
                r_dot = (lf * fyf * math.cos(d) - lr * fyr) / s.yaw_inertia
                vy_dyn = self.vy + vy_dot * h
                r_dyn = self.r + r_dot * h
                ay_dyn = (fyf * math.cos(d) + fyr) / s.mass        # what an accelerometer feels sideways
            else:
                vy_dyn, r_dyn, fyf, ay_dyn = 0.0, 0.0, 0.0, 0.0
            # kinematic model (no slip) for walking pace, blended in below 3 m/s
            beta = math.atan(lr / L * math.tan(d))
            r_kin = v * math.cos(beta) * math.tan(d) / L
            vy_kin = v * math.tan(beta)
            w = float(np.clip((v - 1.5) / 3.0, 0.0, 1.0))
            self.vy = w * vy_dyn + (1 - w) * vy_kin
            self.r = w * r_dyn + (1 - w) * r_kin
            # the vy*r coupling belongs to the dynamic model; in the kinematic one vy is just geometry
            # (and so does the drag of the steered front tyres' side force)
            vx_new = max(0.0, min(s.max_speed, self.vx + (ax + w * (self.vy * self.r - fyf * math.sin(d) / s.mass)) * h))
            if self.accel_cmd < 0 and vx_new < 0.05:
                vx_new = 0.0                             # brakes hold the car once it has stopped
            self.ax = (vx_new - self.vx) / h
            self.ay = w * ay_dyn + (1 - w) * self.vx * self.r
            self.vx = vx_new
            vw = self.world_velocity()
            self.n += vw[0] * h
            self.e += vw[1] * h
            self.yaw = math.atan2(math.sin(self.yaw + self.r * h), math.cos(self.yaw + self.r * h))
            self.odometer += math.hypot(*vw) * h
            self.t += h
        hit = self.contact()
        if hit is not None:
            self.collided = hit
            self.impact_speed = self.speed
            self.vx = self.vy = self.r = 0.0

    def contact(self):
        """Name of what the body touches (scene object id >= 0), or None."""
        s = self.spec
        r = s.width / 2
        for x in (s.length / 2 - r, 0.0, -(s.length / 2 - r)):
            p = self.body_to_world(x, 0.0)
            oid = self.sim.sphere_collision([p[0], p[1], -max(r, 0.65)], r)
            if oid >= 0 and oid not in self.ego_ids:
                return oid
        return None

    def surface(self):
        """Paint kinds under the four corners (-1 = bare ground)."""
        return [self.sim.paint_at(float(c[0]), float(c[1])) for c in self.corners()]

    def on_road(self):
        return all(k in DRIVABLE for k in self.surface())

    def on_sidewalk(self):
        k = self.surface()
        return any(x in (PAINT["sidewalk"], PAINT["park"], -1) for x in k)

    # ------------------------------------------------------------------ sensors
    def camera(self, name="front", width=320, height=240, max_depth=150.0, *, cinematic=False):
        mount, yaw_off, tilt, hfov = self.spec.sensors[name]
        y = math.radians(yaw_off)
        # render_view has no camera yaw: turn the body frame instead and express the mount in it
        c, s_ = math.cos(y), math.sin(y)
        m = (c * mount[0] + s_ * mount[1], -s_ * mount[0] + c * mount[1], mount[2])
        return self.sim.render_view([self.n, self.e, 0.0], yaw_quat(self.yaw + y), width, height, hfov, tilt, max_depth,
                                    [float(v) for v in m], cinematic=cinematic)

    def lidar(self, spec=None, intensity_of=None):
        """One full turn ending now. Returns dict: points (N, 4: x, y, z, intensity) in the sensor frame
        (x forward, y right, z down), each as measured when it fired; ring (N,); range_image and
        intensity_image (beams, columns; 0 = no return); ids (N,) scene object ids for labels."""
        L = spec or LidarSpec()
        el = L.elevations()
        cols = L.columns
        az = np.radians(np.arange(cols) * L.h_res) - math.pi            # -180..180, 0 = forward
        ce, se = np.cos(el), np.sin(el)
        # direction in the sensor frame (x fwd, y right, z down): elevation up is -z
        d = np.stack([np.outer(ce, np.cos(az)), np.outer(ce, np.sin(az)), -np.outer(se, np.ones(cols))], -1)   # (B, C, 3)
        T = 1.0 / L.rate
        vw = self.world_velocity()
        t_col = (np.arange(cols) / cols - 1.0) * T if L.sweep else np.zeros(cols)   # each column's time before the scan end
        yaw_c = self.yaw + self.r * t_col
        pos_c = np.array([self.n, self.e])[None, :] + vw[None, :] * t_col[:, None]
        mx, my, mz = self.spec.lidar_mount
        cy, sy = np.cos(yaw_c), np.sin(yaw_c)
        org = np.stack([pos_c[:, 0] + cy * mx - sy * my, pos_c[:, 1] + sy * mx + cy * my, np.full(cols, mz)], -1)   # (C, 3)
        dw = np.stack([cy[None, :] * d[..., 0] - sy[None, :] * d[..., 1], sy[None, :] * d[..., 0] + cy[None, :] * d[..., 1], d[..., 2]], -1)
        O = np.broadcast_to(org[None], d.shape).reshape(-1, 3)
        rng_, ids = self.sim.raycast(np.ascontiguousarray(O), np.ascontiguousarray(dw.reshape(-1, 3)), L.max_range)
        rng_ = np.asarray(rng_).reshape(L.beams, cols)
        ids = np.asarray(ids).reshape(L.beams, cols)
        valid = (rng_ < L.max_range - 1e-6) & (rng_ > L.min_range)
        if self.ego_ids:
            valid &= ~np.isin(ids, list(self.ego_ids))
        valid &= self.rng.random(valid.shape) >= L.dropout
        rn = rng_ + self.rng.normal(0, L.noise, rng_.shape)
        # Like a real spinning lidar, each return is reported in the sensor frame at the moment it
        # fired, and the turn is put together as if it were one instant: so while the car moves, the
        # scan is skewed (motion compensation is the user's job, as on a real car).
        P = d * rn[..., None]
        inten = intensity_of(ids) if intensity_of else np.full(ids.shape, 0.3)
        inten = np.clip(inten * (1.0 - 0.3 * np.clip(rn / L.max_range, 0, 1)) + self.rng.normal(0, 0.02, ids.shape), 0, 1)
        ring = np.repeat(np.arange(L.beams)[:, None], cols, 1)
        rimg = np.where(valid, rn, 0.0).astype(np.float32)
        return {"points": np.concatenate([P[valid], inten[valid][:, None]], 1).astype(np.float32),
                "ring": ring[valid].astype(np.int16), "ids": ids[valid], "range_image": rimg,
                "intensity_image": np.where(valid, inten, 0.0).astype(np.float32)}

    def imu(self, accel_noise=0.04, gyro_noise=0.003):
        f = np.array([self.ax, self.ay, -G]) + self.rng.normal(0, accel_noise, 3)
        w = np.array([0.0, 0.0, self.r]) + self.rng.normal(0, gyro_noise, 3)
        return np.concatenate([f, w]).astype(np.float32)

    def wheel_speed(self, noise=0.02):
        return float(self.vx * (1.0 + self.rng.normal(0, 0.003)) + self.rng.normal(0, noise))

    def steering_angle(self):
        return float(self.steer)

    def gnss(self, sigma=0.8, bias=None):
        """Position fix, NED (m). Urban GNSS: about a metre of noise and a slowly drifting bias."""
        b = np.zeros(2) if bias is None else bias
        p = np.array([self.n, self.e]) + b + self.rng.normal(0, sigma, 2)
        return np.array([p[0], p[1], 0.0], np.float32)

    def compass(self, sigma_deg=2.0):
        return float(self.yaw + math.radians(self.rng.normal(0, sigma_deg)))
