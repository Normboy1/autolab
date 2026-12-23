"""Multirotor model for control design, read from a vehicle (data/vehicles/*.json, a spec sheet,
a URDF: anything aerosim.vehicles.load_vehicle takes).

Matches the engine (core/src/vehicle.cpp): the vehicle's rotors (positions from the centre of
mass, FRD, and spins), or quad-X at (+-d, +-d), d = arm / sqrt(2), M0 front-right, M1 rear-left,
M2 front-left, M3 rear-right, spins {+1, +1, -1, -1}, when it lists none; a motor
command u in [0, 1] sets rotor speed u * max_speed through a first-order lag (tau_up /
tau_down), and thrust = max_thrust * (speed / max_speed)^2 (measured: within ~5% up to 0.8),
yaw torque = spin * torque_ratio * thrust. Body frame FRD, world NED.
"""
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

G = 9.81
X = np.array([1, -1, 1, -1], float)
Y = np.array([1, -1, -1, 1], float)
SPIN = np.array([1, 1, -1, -1], float)


@dataclass
class QuadModel:
    mass: float = 1.745
    J: np.ndarray = field(default_factory=lambda: np.array([0.011, 0.012, 0.019]))
    arm: float = 0.165
    fmax: float = 15.0                  # N per rotor
    kq: float = 0.016                   # yaw torque per newton of thrust, m
    tau_up: float = 0.035
    tau_down: float = 0.05
    drag_lin: np.ndarray = field(default_factory=lambda: np.array([0.15, 0.15, 0.2]))
    drag_quad: float = 0.03
    thrust_scale: float = 0.98          # measured: hover needs u = 0.5395, not sqrt(mg / 4 fmax) = 0.534 (battery sag)
    rotors: np.ndarray = None           # N x 3 positions (FRD, from the centre of mass); None = quad-X from arm
    spins: np.ndarray = None            # N, +1 = counter-clockwise seen from above
    max_speed: float = 1300.0           # rad/s at command 1
    J_full: np.ndarray = None           # 3 x 3 when the vehicle gives products of inertia
    name: str = "aigp_archer"

    def __post_init__(self):
        if self.rotors is None:
            d = self.arm / math.sqrt(2)
            self.rotors = np.stack([X * d, Y * d, np.zeros(4)], 1)
            self.spins = SPIN.copy()
        self.rotors = np.asarray(self.rotors, float)
        self.spins = np.asarray(self.spins, float)
        J = np.asarray(self.J, float)
        if J.ndim == 2:
            self.J_full, self.J = J, np.diag(J).copy()
        elif self.J_full is None:
            self.J_full = np.diag(J)

    @classmethod
    def from_vehicle(cls, vehicle):
        """A vehicle file path, a name in data/vehicles, a spec sheet, a URDF or a vehicle dict."""
        if isinstance(vehicle, str) and vehicle.endswith(".json") and os.path.isfile(vehicle):
            d = json.load(open(vehicle))
            if {"frame", "mass_g", "urdf", "thrust_test", "wheelbase_mm"} & set(d):
                from aerosim.vehicles import load_vehicle
                d = load_vehicle(vehicle)
        else:
            from aerosim.vehicles import load_vehicle
            d = load_vehicle(vehicle)
        rot = d.get("rotors")
        return cls(mass=float(d["mass"]), J=np.array(d["inertia"], float), arm=float(d.get("arm_length", 0.225)),
                   fmax=float(d["prop"]["max_thrust"]), kq=float(d["prop"].get("torque_ratio", 0.016)),
                   tau_up=float(d["motor"].get("tau_up", 0.035)), tau_down=float(d["motor"].get("tau_down", 0.05)),
                   drag_lin=np.array(d.get("drag_linear", [0.15, 0.15, 0.2]), float),
                   drag_quad=float(d.get("drag_quadratic", 0.03)),
                   rotors=None if not rot else np.array([r["position"] for r in rot], float),
                   spins=None if not rot else np.array([r.get("spin", 1) for r in rot], float),
                   max_speed=float(d["motor"].get("max_speed", 1300.0)), name=d.get("name", "vehicle"))

    @classmethod
    def aigp(cls):
        root = os.environ.get("AEROSIM_DATA") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "data")
        return cls.from_vehicle(os.path.join(root, "vehicles", "aigp_archer.json"))

    @property
    def n(self):
        return len(self.rotors)

    @property
    def d(self):
        return self.arm / math.sqrt(2)

    @property
    def B(self):
        """[collective thrust, tau_x, tau_y, tau_z] = B @ rotor thrusts (4 x N)."""
        r = self.rotors
        return np.vstack([np.ones(self.n), -r[:, 1], r[:, 0], self.spins * self.kq])

    @property
    def B_inv(self):
        """N x 4 (the inverse for 4 rotors, the minimum-norm pseudo-inverse for more)."""
        return np.linalg.pinv(self.B)

    def hover_share(self, T=None):
        """Rotor thrusts for collective T (default: hover) and no torque."""
        return self.B_inv @ np.array([self.hover_thrust if T is None else T, 0.0, 0.0, 0.0])

    @property
    def tau_motor(self):
        return 0.5 * (self.tau_up + self.tau_down)

    @property
    def hover_thrust(self):
        return self.mass * G

    @property
    def max_total(self):
        return self.n * self.fmax

    def mix(self, T, tau):
        """Rotor thrusts for collective T and body torques tau, kept in [0, fmax].

        Saturation priority: roll/pitch first, then collective, yaw last (yaw is the weakest
        axis and the least urgent). The collective moves along the hover-share direction, so
        a centre of mass off the middle of the rotors is handled too."""
        Bi = self.B_inv
        c = Bi[:, 0]                                             # rotor thrust per newton of collective
        f_t = Bi @ np.array([T, 0.0, 0.0, 0.0])
        f_tau = Bi @ np.array([0.0, tau[0], tau[1], 0.0])
        f_y = Bi @ np.array([0.0, 0.0, 0.0, tau[2]])

        def shift_range(f):
            """Range of k so that f + k c stays in [0, fmax] (None if empty)."""
            pos = c > 1e-12
            lo = np.max(-f[pos] / c[pos]) if pos.any() else -np.inf
            hi = np.min((self.fmax - f[pos]) / c[pos]) if pos.any() else np.inf
            return (lo, hi) if lo <= hi + 1e-12 else None

        s_rp = 1.0
        if shift_range(f_t + f_tau) is None:                     # roll/pitch do not fit: scale them down
            a, b = 0.0, 1.0
            for _ in range(30):
                m = 0.5 * (a + b)
                a, b = (m, b) if shift_range(f_t + m * f_tau) is not None else (a, m)
            s_rp = a
        f_rp = f_t + s_rp * f_tau
        rng = shift_range(f_rp)
        if rng is not None:
            f_rp = f_rp + float(np.clip(0.0, rng[0], rng[1])) * c
        # add as much yaw as fits
        s = 1.0
        for i in range(self.n):
            if f_y[i] > 1e-12:
                s = min(s, (self.fmax - f_rp[i]) / f_y[i])
            elif f_y[i] < -1e-12:
                s = min(s, -f_rp[i] / f_y[i])
        return np.clip(f_rp + max(0.0, s) * f_y, 0.0, self.fmax)

    def command(self, f):
        """Motor commands (0..1) giving rotor thrusts f in steady state."""
        return np.sqrt(np.clip(np.asarray(f, float) / (self.fmax * self.thrust_scale), 0.0, 1.0))

    def thrust_from_rpm(self, rpm, max_speed_rad=None):
        max_speed_rad = max_speed_rad or self.max_speed
        w = np.asarray(rpm, float) * 2 * math.pi / 60.0
        return self.fmax * self.thrust_scale * (w / max_speed_rad) ** 2


# ----------------------------------------------------------------------------- rotations
def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def att_error(q, q_d):
    """Rotation (body frame, rad, small-angle vector) from the current attitude q to q_d."""
    qe = quat_mul(quat_conj(q), q_d)
    if qe[0] < 0:
        qe = -qe
    v = qe[1:]
    n = np.linalg.norm(v)
    if n < 1e-9:
        return 2.0 * v
    return 2.0 * math.atan2(n, qe[0]) * v / n


def euler_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def accel_to_attitude(a_world, yaw, model, max_tilt=math.radians(60)):
    """Desired world acceleration (NED) and heading -> (attitude quaternion, thrust 0..1 of max).

    The thrust points along -body z; the body z axis is chosen to deliver a_world - g, tilt
    limited to max_tilt (keeping the vertical part), at the given yaw."""
    f = np.asarray(a_world, float) - np.array([0.0, 0.0, G])    # specific force, NED
    if f[2] > -0.5:                                             # never ask to push down
        f[2] = -0.5
    h = math.hypot(f[0], f[1])
    hmax = -f[2] * math.tan(max_tilt)
    if h > hmax:
        f[:2] *= hmax / h
    T = float(np.linalg.norm(f)) * model.mass
    zb = -f / np.linalg.norm(f)
    xc = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    yb = np.cross(zb, xc)
    yb /= np.linalg.norm(yb)
    xb = np.cross(yb, zb)
    R = np.column_stack([xb, yb, zb])
    from aerosim.aigp.spec import R_to_quat
    q = np.asarray(R_to_quat(R), float)
    return (q if q[0] >= 0 else -q), float(np.clip(T / model.max_total, 0.0, 1.0))
