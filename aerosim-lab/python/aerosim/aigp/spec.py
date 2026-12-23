"""Published AI Grand Prix interface and geometry (VADR-TS-002 issue 00.02 and team reports).

Everything here is public; values that are guesses are marked ESTIMATE.
"""
import math

import numpy as np

# ---------------------------------------------------------------- camera (VADR-TS-002)
WIDTH, HEIGHT = 640, 360
FX = FY = 320.0
CX, CY = 320.0, 180.0
UPTILT_DEG = 20.0            # forward camera tilted up, mounted at the body origin
FRAME_RATE = 30.0
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])

# ---------------------------------------------------------------- gates (VADR-TS-002)
GATE_INNER = 1.5             # m, flyable opening
GATE_OUTER = 2.7             # m
GATE_DEPTH = 0.26            # m
GATE_RGB = (249, 61, 11)     # sRGB orange measured by a VQ2 team

# ---------------------------------------------------------------- interface (VADR-TS-002 + team reports)
MAVLINK_PORT = 14550         # MAVLink 2 over UDP (reported by teams)
VIDEO_PORT = 5600            # camera stream
VIDEO_HEADER = "<IHHIIQ"     # frame_id, chunk_id, total_chunks, jpeg_size, payload_size, sim_time_ns (24 bytes)
HEARTBEAT_MIN_HZ = 2.0       # client must send at least this often
COMMAND_MAX_HZ = 100.0
IMU_HZ = 200.0               # HIGHRES_IMU rate reported by a VQ2 team
PHYSICS_HZ = 120.0           # official sim physics rate (the lab runs 500 Hz)
MAX_RUN_S = 8 * 60

# ---------------------------------------------------------------- drone
MASS = 1.745                 # kg, Neros Archer B2 race weight (measured by a PQ team)
CHASSIS = (0.28, 0.28, 0.16) # m (VADR-TS-002)
THRUST_TO_WEIGHT = 3.5       # ESTIMATE, not published


def camera_to_body():
    """Rotation from OpenCV camera axes (x right, y down, z forward) to body FRD."""
    t = math.radians(UPTILT_DEG)
    return np.array([[0.0, math.sin(t), math.cos(t)],
                     [1.0, 0.0, 0.0],
                     [0.0, math.cos(t), -math.sin(t)]])


def euler_to_R(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                     [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                     [-sp, sr * cp, cr * cp]])


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_to_euler(q):
    """(roll, pitch, yaw) in radians from [w, x, y, z], aerospace ZYX order (what MAVLink ATTITUDE uses)."""
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float(roll), float(pitch), float(yaw)


def R_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


class Gate:
    """A gate from a track JSON entry: centre (NED), orientation, fly-through normal, corners."""

    def __init__(self, g, defaults=None):
        d = dict(defaults or {})
        d.update(g)
        self.name = d.get("name", "gate")
        self.center = np.array(d["position"], dtype=float)
        self.R = euler_to_R(math.radians(d.get("roll_deg", 0.0)), math.radians(d.get("pitch_deg", 0.0)),
                            math.radians(d.get("yaw_deg", 0.0)))
        self.normal = self.R[:, 0]
        self.inner = float(d.get("width", GATE_INNER))
        self.outer = self.inner + 2 * float(d.get("frame", (GATE_OUTER - GATE_INNER) / 2))

    def corners(self, outer=False):
        """World corners TL, TR, BR, BL as seen when flying through (y right, z down in the gate frame)."""
        h = (self.outer if outer else self.inner) / 2
        local = np.array([[0, -h, -h], [0, h, -h], [0, h, h], [0, -h, h]], dtype=float)
        return self.center + local @ self.R.T


def load_gates(track):
    """Gates of a track dict (the JSON format in data/tracks)."""
    return [Gate(g, track.get("gate_defaults")) for g in track["gates"]]


def lap_sequence(track):
    """Gate indices in flying order for the whole race (laps)."""
    n = len(track["gates"])
    return list(range(n)) * int(track.get("laps", 1))
