"""The AIGP racing stack: camera -> gate detector -> estimator -> pilot -> attitude/thrust command.

It only uses what the official simulator gives a team: ATTITUDE, HIGHRES_IMU
(specific force, body rates), camera frames, a gate coordinate table and a
rough start position. It never reads the simulator's true position.
"""
import numpy as np

from . import spec
from .estimator import GateMapEstimator
from .pilot import GatePilot


def race_sequence(track):
    n = len(track["gates"])
    if track.get("loop", True):
        return list(range(n)) * int(track.get("laps", 1)) + [0]
    return list(range(n))


class Racer:
    def __init__(self, track, start_position=None, detector=None, use_ctbr=False, **pilot_kw):
        self.track = track
        self.gates = spec.load_gates(track)
        p0 = np.array(start_position if start_position is not None else track["start"]["position"], dtype=float)
        self.est = GateMapEstimator(self.gates, p0)
        self.pilot = GatePilot(self.gates, race_sequence(track), **pilot_kw)
        self.detector = detector
        self.use_ctbr = use_ctbr
        self.q = np.array([1.0, 0, 0, 0])
        self.R = np.eye(3)
        self.last_cmd_t = None
        self.fixes = []
        # close to the target gate, steer on the latest sighting of that gate itself (gate-relative,
        # as accurate as PnP at short range) rather than on the map-frame estimate alone
        self.vis_off = np.zeros(3)
        self.vis_t = None
        self.servo_range = 10.0
        self.servo = False        # option; in testing it made camera-only runs worse, so it is off

    def on_attitude(self, t, q):
        self.q = np.asarray(q, dtype=float)
        self.R = spec.quat_to_R(self.q)

    def on_imu(self, t, accel_body, gyro_body):
        self.est.predict(t, accel_body, self.R)

    def on_frame(self, t, rgb=None, detections=None, q_capture=None):
        """New camera frame (or ready-made detections). q_capture: attitude when the frame was taken."""
        if detections is None:
            detections = self.detector.detect(rgb) if self.detector is not None else []
        R = spec.quat_to_R(q_capture) if q_capture is not None else self.R
        prefer = sorted(set(self.pilot.nearby(3, 1)))
        target = self.pilot.seq[min(self.pilot.i, len(self.pilot.seq) - 1)]
        for d in detections[:3]:
            p_then = self.est._position_at(t)              # estimate when the frame was taken
            k = self.est.update_detection(d, R, t=t, prefer=prefer)
            if k is not None:
                self.fixes.append((t, k))
                r_w = R @ (self.est.Rbc @ d.t_cam)
                if self.servo and k == target and float(np.linalg.norm(r_w)) < self.servo_range:
                    p_meas = self.gates[k].center - r_w
                    off = p_meas - p_then                  # where the gate says we are, minus the estimate
                    self.vis_off = 0.5 * self.vis_off + 0.5 * off if self.vis_t is not None else off
                    self.vis_t = t
        return detections

    def command(self, t):
        """(mode, payload, thrust): mode 'attitude' (payload = quaternion) or 'ctbr' (payload = body rates)."""
        dt = 0.01 if self.last_cmd_t is None else max(1e-3, t - self.last_cmd_t)
        self.last_cmd_t = t
        p = self.est.p.copy()
        if self.vis_t is not None:
            age = t - self.vis_t
            if age < 0.25:
                p = p + self.vis_off * min(1.0, 1.0 - (age - 0.1) / 0.15) if age > 0.1 else p + self.vis_off
            if age > 0.5:
                self.vis_t = None
        q_sp, thrust, _ = self.pilot.update(p, self.est.v.copy(), dt)
        if self.use_ctbr:
            return "ctbr", self.pilot.body_rates(self.q, q_sp), thrust
        return "attitude", q_sp, thrust

    @property
    def finished(self):
        return self.pilot.done
