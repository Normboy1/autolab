"""Skid-steer ground robot for the farm world, with the sensors field robots carry.

The core engine simulates aircraft; ground robots are simulated here, on top of
the core's terrain, scene collision and CPU ray-caster (render_view, raycast,
sphere_collision). Physics are kinematic with slip:

  wheel speeds follow commands through a first-order lag (motor + controller),
  traction depends on the surface (tilled soil slips more than a road) and on
  wet patches, skid-steer turns lose speed to scrubbing, cross-slopes push the
  robot sideways, the body pitches and rolls with the ground under its wheels
  (including the ridge-and-furrow relief between crop rows), and it tips over
  past its tip angle.

Contact with crop stalks slows the robot and counts as crop damage; anything else
solid (trunks, rocks, posts, buildings, machinery) is a collision.

Sensors (rates and noise are typical of the class, not a specific product):
  rgb/depth/segmentation camera, 2D lidar, IMU, wheel encoders (which do not see
  slip), and RTK GNSS that degrades under canopy.

Every preset number below is an ESTIMATE for a class of robot; see docs/farm.md.
"""
import math
from dataclasses import dataclass, field

import numpy as np

G = 9.80665

# traction (share of wheel speed that becomes motion) by terrain surface
TRACTION = {"soil": 0.82, "field": 0.86, "grass": 0.9, "road": 0.97, "paved": 0.98, "town": 0.98, "sand": 0.7,
            "rock": 0.92, "forest": 0.8, "snow": 0.6, "water": 0.3}


@dataclass
class RobotSpec:
    name: str
    length: float            # m
    width: float             # m (outside of the wheels)
    height: float            # m
    track: float             # m between left and right wheel centres
    wheelbase: float         # m between front and rear axles
    mass: float              # kg (informational; the model is kinematic)
    max_speed: float         # m/s
    wheel_tau: float         # s, wheel-speed response
    skid_efficiency: float   # share of the ideal yaw rate a skid-steer turn achieves
    tip_deg: float           # tip-over angle
    camera_mount: tuple      # body FRD (x forward, y right, z down) from the base centre at ground level
    camera_tilt_deg: float   # up positive
    camera_hfov: float
    lidar_mount: tuple
    description: str = ""
    extra: dict = field(default_factory=dict)


PRESETS = {
    # narrow robot that drives between 30-inch rows under the canopy (scouting, phenotyping, stand counts)
    "under_canopy": RobotSpec("under_canopy", 0.54, 0.32, 0.35, 0.26, 0.36, 15.0, 1.5, 0.15, 0.7, 35.0,
                              (0.22, 0.0, -0.30), 8.0, 90.0, (0.25, 0.0, -0.18),
                              "Class of 0.3 m wide under-canopy row robots. Size, mass and speed estimated."),
    # wider utility platform for orchards, headlands and carrying implements
    "utility": RobotSpec("utility", 1.4, 1.1, 0.9, 0.9, 0.9, 180.0, 2.2, 0.3, 0.6, 28.0,
                         (0.6, 0.0, -1.05), -12.0, 100.0, (0.72, 0.0, -0.55),
                         "Class of 1 m wide electric field and orchard platforms. Size, mass and speed estimated."),
}


def rot_zyx(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def quat_zyx(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy]


class GroundRobot:
    """A skid-steer robot driving on a lab Simulation's terrain and scene."""

    def __init__(self, sim, spec="under_canopy", micro_relief=None, rng=None):
        self.sim = sim
        self.spec = PRESETS[spec] if isinstance(spec, str) else spec
        self.relief = micro_relief or (lambda n, e: 0.0)
        self.rng = rng or np.random.default_rng()
        self._kind = {o["id"]: o["kind"] for o in sim.scene_objects()}
        self._name = {o["id"]: o["name"] for o in sim.scene_objects()}
        self.wet = None                  # optional callable (n, e) -> 0..1 wetness
        self.reset(0.0, 0.0, 0.0)

    # ---------------------------------------------------------------- state
    def reset(self, north, east, yaw):
        self.n, self.e, self.yaw = float(north), float(east), float(yaw)
        self.wl = self.wr = 0.0          # wheel surface speeds, m/s
        self.v = np.zeros(3)             # NED velocity
        self.yaw_rate = 0.0
        self.roll = self.pitch = 0.0
        self.z = -self.ground(self.n, self.e)
        self._settle()
        self.t = 0.0
        self.crop_contact = False
        self.crop_damage = 0.0           # metres driven while pushing through crop
        self.collided = None             # name of what it hit
        self.tipped = False
        self._prev_v = self.v.copy()
        self._prev_rp = (self.roll, self.pitch)
        self.accel_world = np.zeros(3)

    def ground(self, n, e):
        """Ground height (m above datum) under a point, with the field's micro-relief."""
        return float(self.sim.terrain_height(n, e)) + float(self.relief(n, e))

    def _settle(self):
        s = self.spec
        c, si = math.cos(self.yaw), math.sin(self.yaw)
        fx, ry = s.wheelbase / 2, s.track / 2
        pts = [(fx, -ry), (fx, ry), (-fx, -ry), (-fx, ry)]
        h = [self.ground(self.n + c * x - si * y, self.e + si * x + c * y) for x, y in pts]
        front, rear = (h[0] + h[1]) / 2, (h[2] + h[3]) / 2
        left, right = (h[0] + h[2]) / 2, (h[1] + h[3]) / 2
        self.pitch = math.atan2(front - rear, s.wheelbase)        # nose up positive
        self.roll = math.atan2(left - right, s.track)             # right side down positive
        self.z = -sum(h) / 4.0

    @property
    def position(self):
        return np.array([self.n, self.e, self.z])

    @property
    def R(self):
        return rot_zyx(self.roll, self.pitch, self.yaw)

    @property
    def quaternion(self):
        return quat_zyx(self.roll, self.pitch, self.yaw)

    def surface(self):
        return self.sim.terrain_surface(self.n, self.e)

    # ---------------------------------------------------------------- dynamics
    def step(self, v_cmd, w_cmd, dt):
        """Drive for dt seconds toward forward speed v_cmd (m/s) and yaw rate w_cmd (rad/s)."""
        s = self.spec
        if self.tipped or self.collided:
            self.wl = self.wr = 0.0
            self.v[:] = 0.0
            return
        v_cmd = float(np.clip(v_cmd, -s.max_speed, s.max_speed))
        # wheel set-points for the commanded twist (the skid losses are the robot's, not the controller's)
        wl_c = v_cmd - w_cmd * s.track / 2 / s.skid_efficiency
        wr_c = v_cmd + w_cmd * s.track / 2 / s.skid_efficiency
        lim = s.max_speed * 1.2
        wl_c, wr_c = float(np.clip(wl_c, -lim, lim)), float(np.clip(wr_c, -lim, lim))
        a = min(1.0, dt / s.wheel_tau)
        self.wl += (wl_c - self.wl) * a
        self.wr += (wr_c - self.wr) * a
        mu = TRACTION.get(self.surface(), 0.85)
        if self.wet is not None:
            mu *= 1.0 - 0.35 * float(self.wet(self.n, self.e))
        v_fwd = 0.5 * (self.wl + self.wr) * mu
        # skid-steer turning scrubs: the turn rate falls short, more on grippy ground
        self.yaw_rate = (self.wr - self.wl) / s.track * s.skid_efficiency * (0.75 + 0.25 * mu)
        # pitch: slower uphill, faster downhill; roll: slides sideways on cross-slopes
        v_fwd *= 1.0 - 0.6 * max(0.0, math.sin(self.pitch)) + 0.2 * max(0.0, -math.sin(self.pitch))
        v_lat = G * math.sin(self.roll) * (1.0 - mu) * 0.25     # slides downhill (right side down: to the right)
        if self.crop_contact:
            v_fwd *= 0.35
        c, si = math.cos(self.yaw), math.sin(self.yaw)
        vn, ve = c * v_fwd - si * v_lat, si * v_fwd + c * v_lat
        n2, e2 = self.n + vn * dt, self.e + ve * dt
        yaw2 = self.yaw + self.yaw_rate * dt
        # collisions at the new pose: two spheres along the body at half height
        hit, crop = self._contacts(n2, e2, yaw2)
        if hit is not None:
            self.collided = hit
            self.v[:] = 0.0
            return
        self.crop_contact = crop
        if crop:
            self.crop_damage += abs(v_fwd) * dt
        z_old = self.z
        self.n, self.e, self.yaw = n2, e2, math.atan2(math.sin(yaw2), math.cos(yaw2))
        self._settle()
        new_v = np.array([vn, ve, (self.z - z_old) / dt])
        self.accel_world = (new_v - self.v) / dt
        self.v = new_v
        self.roll_rate = (self.roll - self._prev_rp[0]) / dt
        self.pitch_rate = (self.pitch - self._prev_rp[1]) / dt
        self._prev_rp = (self.roll, self.pitch)
        self.t += dt
        if abs(math.degrees(self.roll)) > s.tip_deg or abs(math.degrees(self.pitch)) > s.tip_deg:
            self.tipped = True

    def _contacts(self, n, e, yaw):
        s = self.spec
        r = s.width / 2
        zc = -self.ground(n, e) - max(s.height / 2, r)        # sphere bottom just clears the ground
        crop = False
        c, si = math.cos(yaw), math.sin(yaw)
        for x in (s.length / 2 - r, -(s.length / 2 - r)) if s.length > s.width else (0.0,):
            oid = self.sim.sphere_collision([n + c * x, e + si * x, zc], r)
            if oid < 0:
                continue
            kind = self._kind.get(oid, "box")
            if kind == "crop":
                crop = True
                # check whether anything harder is there too
                continue
            return self._name.get(oid, "object"), crop
        return None, crop

    # ---------------------------------------------------------------- sensors
    def camera(self, width=320, height=240, *, cinematic=False):
        s = self.spec
        return self.sim.render_view(self.position.tolist(), self.quaternion, width, height, s.camera_hfov,
                                    s.camera_tilt_deg, 120.0, list(s.camera_mount), cinematic=cinematic)

    def lidar(self, fov_deg=270.0, step_deg=0.5, max_range=20.0, noise=0.01):
        """2D scanning lidar in the body's x-y plane (tilts with the body). Returns ranges, angles."""
        ang = np.radians(np.arange(-fov_deg / 2, fov_deg / 2 + 1e-9, step_deg))
        d_body = np.stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)], axis=1)
        R = self.R
        origin = self.position + R @ np.array(self.spec.lidar_mount)
        dirs = d_body @ R.T
        rng, _ = self.sim.raycast(np.repeat(origin[None, :], len(ang), axis=0), dirs, max_range)
        rng = np.where(rng < max_range, rng + self.rng.normal(0, noise, len(rng)), max_range)
        return np.clip(rng, 0.05, max_range).astype(np.float32), ang.astype(np.float32)

    def imu(self, accel_noise=0.05, gyro_noise=0.005):
        """Specific force and body rates, body FRD."""
        R = self.R
        f = R.T @ (self.accel_world - np.array([0.0, 0.0, G]))
        w = np.array([getattr(self, "roll_rate", 0.0), getattr(self, "pitch_rate", 0.0), self.yaw_rate])
        return (f + self.rng.normal(0, accel_noise, 3)).astype(np.float32), \
            (w + self.rng.normal(0, gyro_noise, 3)).astype(np.float32)

    def wheel_odometry(self, noise=0.01):
        """Left and right wheel surface speeds from the encoders (m/s): they do not see slip."""
        return np.array([self.wl, self.wr]) * (1.0 + self.rng.normal(0, noise, 2))

    def gnss(self, canopy=0.0):
        """RTK GNSS fix (NED, m) and fix quality: 2 = RTK fixed, 1 = float, 0 = none.

        canopy 0..1 says how much of the sky is blocked here (crop or tree cover)."""
        if canopy > 0.7 and self.rng.random() < 0.15:
            return np.full(3, np.nan, np.float32), 0
        if canopy > 0.3:
            sigma, q = 0.15 + 0.8 * canopy, 1
        else:
            sigma, q = 0.02, 2
        return (self.position + self.rng.normal(0, [sigma, sigma, 1.8 * sigma])).astype(np.float32), q
