"""Position / velocity estimator for AIGP: IMU propagation + gate sightings on a known gate map.

The official sim gives no position or GPS: only attitude, a 200 Hz IMU and the
camera. Like several VQ2 / PQ teams, this filter integrates the IMU between
frames and corrects position whenever a gate is seen, using the gate's map
position minus its measured offset from the camera. The organizers gave teams
a gate coordinate table at the physical qualifier and a rough start position
in the virtual one.
"""
import numpy as np

from . import spec

G = np.array([0.0, 0.0, 9.80665])


class GateMapEstimator:
    def __init__(self, gates, p0, accel_noise=0.5, p0_sigma=(1.0, 1.0, 0.5), v0_sigma=0.3):
        self.gates = gates
        self.x = np.zeros(6)
        self.x[:3] = p0
        self.P = np.diag([s * s for s in p0_sigma] + [v0_sigma ** 2] * 3)
        self.q_acc = accel_noise
        self.Rbc = spec.camera_to_body()
        self.t = None
        self.hist = []                      # (t, position) for latency-compensated updates
        self.reasons = {}
        self.log = []
        self.accepted = 0
        self.rejected = 0
        self.last_fix_t = None

    @property
    def p(self):
        return self.x[:3]

    @property
    def v(self):
        return self.x[3:]

    def predict(self, t, accel_body, R_wb):
        """IMU step: accel_body is the specific force (FRD, m/s^2), R_wb the attitude."""
        if self.t is None:
            self.t = t
            return
        dt = t - self.t
        self.t = t
        if dt <= 0 or dt > 0.5:
            return
        a = R_wb @ np.asarray(accel_body) + G
        self.x[:3] += self.x[3:] * dt + 0.5 * a * dt * dt
        self.x[3:] += a * dt
        self.hist.append((t, self.x[:3].copy()))
        if len(self.hist) > 120:
            del self.hist[:20]
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        q = self.q_acc ** 2
        Q = np.zeros((6, 6))
        Q[:3, :3] = np.eye(3) * q * dt ** 3 / 3
        Q[:3, 3:] = Q[3:, :3] = np.eye(3) * q * dt ** 2 / 2
        Q[3:, 3:] = np.eye(3) * q * dt
        self.P = F @ self.P @ F.T + Q

    def _position_at(self, t):
        """Estimated position at an earlier time (the frame's capture time)."""
        if t is None or not self.hist or t >= self.hist[-1][0]:
            return self.x[:3].copy()
        for tk, pk in reversed(self.hist):
            if tk <= t:
                return pk.copy()
        return self.hist[0][1].copy()

    max_range = 20.0          # m: farther sightings are too coarse to trust
    min_range = 3.0           # m: closer, the gate fills the frame and PnP gets jumpy
    min_view_cos = 0.7        # about 45 degrees off the gate's axis at most
    max_innov = 0.8           # m: largest believable miss while fixes keep coming
    vel_range = 10.0          # m: only nearer sightings correct velocity
    max_dv = 0.15             # m/s: most one sighting may change the velocity estimate

    def update_detection(self, det, R_wb, t=None, prefer=None):
        """Fuse one gate detection (vision.Detection) taken at time t with attitude R_wb.
        Returns the gate index used, or None."""
        r_w = R_wb @ (self.Rbc @ det.t_cam)
        n_w = R_wb @ (self.Rbc @ det.n_cam)
        rng = float(np.linalg.norm(r_w))
        if rng > self.max_range or rng < self.min_range or det.reproj_px > 2.5:
            self.rejected += 1
            key = "far" if rng > self.max_range else ("too close" if rng < self.min_range else "reprojection")
            self.reasons[key] = self.reasons.get(key, 0) + 1
            return None
        # Seen from the side, the 0.26 m deep frame hides part of the opening and PnP
        # reads it as a farther, narrower gate. Only trust sightings from in front.
        if abs(float(n_w @ r_w)) / max(rng, 1e-6) < self.min_view_cos:
            self.rejected += 1
            self.reasons["seen from the side"] = self.reasons.get("seen from the side", 0) + 1
            return None
        sigma = 0.08 + 0.02 * rng + 0.003 * rng * rng
        Rm = np.eye(3) * sigma * sigma
        S = self.P[:3, :3] + Rm
        Si = np.linalg.inv(S)
        best = None
        p_then = self._position_at(t)
        candidates = prefer if prefer else range(len(self.gates))
        for k in candidates:
            g = self.gates[k]
            # a gate looks the same from either side, so only the axis has to match
            if abs(float(n_w @ g.normal)) < 0.75:
                continue
            y = g.center - r_w - p_then
            d2 = float(y @ Si @ y)
            if best is None or d2 < best[0]:
                best = (d2, k, y)
        if best is None or best[0] > 16.0:
            self.rejected += 1
            key = "no gate facing that way" if best is None else "too far from the estimate"
            self.reasons[key] = self.reasons.get(key, 0) + 1
            return None
        _, k, y = best
        since = None if (t is None or self.last_fix_t is None) else t - self.last_fix_t
        if float(np.linalg.norm(y)) > self.max_innov + 0.06 * rng and (since is None or since < 3.0):
            # a recent good fix says we can't be this far off: it is a look-alike, not this gate
            self.rejected += 1
            self.reasons["too far from the estimate"] = self.reasons.get("too far from the estimate", 0) + 1
            return None
        self.log.append((t, k, rng, float(np.linalg.norm(y))))   # (time, gate, range, miss) for diagnostics
        if len(self.log) > 5000:
            del self.log[:1000]
        H = np.zeros((3, 6))
        H[:, :3] = np.eye(3)
        K = self.P @ H.T @ Si
        dx = K @ y
        step = float(np.linalg.norm(dx[:3]))
        if step > 0.8:                   # never jump far on one sighting
            dx *= 0.8 / step
        if rng > self.vel_range:         # far sightings are too coarse to say anything about speed
            dx[3:] = 0.0
        dv = float(np.linalg.norm(dx[3:]))
        if dv > self.max_dv:             # a sighting fixes position; velocity only nudges
            dx[3:] *= self.max_dv / dv
        self.x += dx
        for _, pk in self.hist:          # keep the history consistent with the corrected track
            pk += dx[:3]
        self.P = (np.eye(6) - K @ H) @ self.P
        self.accepted += 1
        self.last_fix_t = t
        return k
