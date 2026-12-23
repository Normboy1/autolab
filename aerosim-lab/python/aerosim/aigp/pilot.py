"""Gate-to-gate racing guidance for the AIGP drone.

Flies the gate sequence from the estimator's position and velocity: aims along
each gate's fly-through line, picks a speed from how sharp the next turn is and
how far the gate is, keeps the camera pointed at the gate, and turns the
commanded acceleration into an attitude + collective thrust (what
SET_ATTITUDE_TARGET carries) or into body rates + thrust (CTBR).
"""
import math

import numpy as np

from . import spec

G = np.array([0.0, 0.0, 9.80665])


class GatePilot:
    funnel = True               # approach along the gate's axis (False: pure pursuit of an aim point)
    target_repulsion = False    # treat the target's own frame as an obstacle when off its axis

    def __init__(self, gates, sequence, v_max=9.0, v_min=3.0, a_max=14.0, mass=spec.MASS,
                 thrust_to_weight=spec.THRUST_TO_WEIGHT, kv=2.6, max_tilt_deg=60.0, att_kp=7.0):
        self.gates = gates
        self.seq = list(sequence)
        self.i = 0
        self.v_max, self.v_min, self.a_max = v_max, v_min, a_max
        self.mass, self.tw = mass, thrust_to_weight
        self.kv = kv
        self.a_lat = 6.0                  # m/s^2 budget for lining up with a gate
        self.max_tan = math.tan(math.radians(max_tilt_deg))
        self.att_kp = att_kp
        self.thrust_scale = 1.0          # adapts to the real thrust-to-weight
        self.vz_int = 0.0
        self.passed = []
        self.reposition = False
        self.exit_depth = 0.9            # m past the plane before turning for the next gate
        self.done = False
        self.takeoff_alt = None

    @property
    def target(self):
        return self.gates[self.seq[min(self.i, len(self.seq) - 1)]]

    def upcoming(self, n=3):
        return [self.seq[k] for k in range(self.i, min(self.i + n, len(self.seq)))]

    def nearby(self, ahead=3, behind=1):
        """Gates the camera can plausibly see: the next few and the one just passed."""
        lo = max(0, self.i - behind)
        return [self.seq[k] for k in range(lo, min(self.i + ahead, len(self.seq)))]

    def _speed_at(self, k):
        """Speed through pass k from the turn to the next gate."""
        g = self.gates[self.seq[k]]
        if k + 1 >= len(self.seq):
            return self.v_max
        nxt = self.gates[self.seq[k + 1]]
        d = nxt.center - g.center
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            return self.v_min
        c = float(np.clip(g.normal @ (d / L), -1, 1))
        turn = math.acos(c)
        v = self.v_max * (1.0 - 0.75 * turn / math.pi) * min(1.0, L / 14.0) ** 0.5
        if nxt.center[2] < g.center[2] - 2.0 and turn > 2.0:     # split-S up to a stacked gate
            v = self.v_min
        return float(np.clip(v, self.v_min, self.v_max))

    def update(self, p, v, dt):
        """Returns (quaternion w,x,y,z, thrust 0..1, accel command) for the current estimate."""
        if self.done:
            return self._attitude(np.array([0.0, 0.0, 0.0]) - 1.5 * v, 0.0)
        g = self.target
        rel = g.center - p
        along = float(g.normal @ rel)                      # > 0 before the gate plane
        lat = rel - along * g.normal
        if along < -self.exit_depth:                        # through the gate and clear of its frame
            self.passed.append(self.seq[self.i])
            self.i += 1
            self.reposition = False
            if self.i >= len(self.seq):
                self.done = True
                return self.update(p, v, dt)
            g = self.target
            rel = g.center - p
            along = float(g.normal @ rel)
            lat = rel - along * g.normal
        dist = float(np.linalg.norm(rel))
        v_gate = self._speed_at(self.i)
        v_cmd = min(self.v_max, math.sqrt(v_gate ** 2 + 2.0 * 0.5 * self.a_max * max(dist - 1.5, 0.0)))
        lat_err = float(np.linalg.norm(lat))
        # if the offset from the gate's line cannot be removed before the plane at this speed,
        # slow down: lateral accel needed ~ 2 * offset / time_to_gate^2
        # too close and too far off the line to make the gate cleanly (e.g. the upper half of a
        # stacked double gate right after the lower half): back off to an approach point first
        if along < 3.0 and lat_err > 0.6:
            self.reposition = True
        if self.reposition and along > 4.0 and lat_err < 0.5:
            self.reposition = False
        if self.reposition:
            ap = g.center - g.normal * 5.0
            to_ap = ap - p
            d_ap = float(np.linalg.norm(to_ap))
            v_des = to_ap / (d_ap + 1e-6) * min(5.0, 1.2 * d_ap + 0.3)
            a = self.kv * (v_des - v)
            if p[2] > -0.6:
                a[2] = min(a[2], -3.0)
            a = a + self._frame_repulsion(p, v, include_target=self.target_repulsion)
            n = float(np.linalg.norm(a))
            if n > self.a_max:
                a *= self.a_max / n
            return self._attitude(a, math.atan2(g.center[1] - p[1], g.center[0] - p[0]))
        if along > 0.5:
            v_lat_ok = along * math.sqrt(self.a_lat / (2.0 * max(lat_err, 0.05)))
            v_cmd = min(v_cmd, max(self.v_min * 0.6, v_lat_ok))
        if along > 5.0 and not self.funnel:
            lead = np.clip(0.6 * along, 2.0, 8.0)
            aim = g.center - g.normal * lead
            to_aim = aim - p
            v_des = to_aim / (np.linalg.norm(to_aim) + 1e-6) * v_cmd
            if self.i == 0:
                v_des = v_des * min(1.0, 5.0 / max(np.linalg.norm(v_des), 1e-6))
            a = self.kv * (v_des - v)
        elif along > 5.0:
            # far: head for a point on the gate's fly-through line
            # funnel onto the gate's axis: fly along the axis and take out the sideways offset
            # so that it is gone about 3 m before the plane, so the drone arrives square-on
            # instead of cutting in at an angle (pure pursuit of an aim point did that)
            v_ax = v_cmd
            t_go = max((along - 3.0) / max(v_ax, 1.0), 0.35)
            v_side_des = lat / t_go
            ns = float(np.linalg.norm(v_side_des))
            if ns > 6.0:
                v_side_des *= 6.0 / ns
            v_des = v_ax * g.normal + v_side_des
            if self.i == 0:
                v_des = v_des * min(1.0, 5.0 / max(np.linalg.norm(v_des), 1e-6))
            a = self.kv * (v_des - v)
        else:
            # near: hold speed along the gate's normal and close the sideways offset with a
            # damped spring, so the drone arrives centred and not still sliding sideways
            if along < 3.0 and lat_err > 0.3:
                v_cmd = min(v_cmd, max(0.3, 2.5 * (along - 0.2)))     # wait for the line before the plane
            if self.i == 0:
                v_cmd = min(v_cmd, 4.0)
            v_along = float(g.normal @ v)
            v_side = v - v_along * g.normal
            a = self.kv * (v_cmd - v_along) * g.normal + 7.0 * lat - 5.0 * v_side
        # outside the opening's footprint, the target's own frame is an obstacle too
        a = a + self._frame_repulsion(p, v, include_target=self.target_repulsion and lat_err > 0.45 and along < 2.0)
        # stay off the floor
        if p[2] > -0.6:
            a[2] = min(a[2], -3.0)
        n = float(np.linalg.norm(a))
        if n > self.a_max:
            a *= self.a_max / n
        yaw = math.atan2(g.center[1] - p[1], g.center[0] - p[0]) if dist > 1.0 else math.atan2(g.normal[1], g.normal[0])
        return self._attitude(a, yaw)

    def _frame_repulsion(self, p, v, include_target=False):
        """Push away from gate frames (known from the map); the target's only when asked."""
        a = np.zeros(3)
        cur = self.seq[min(self.i, len(self.seq) - 1)]
        for k, g in enumerate(self.gates):
            if k == cur and not include_target:
                continue
            rel = p - g.center
            if float(rel @ rel) > 49.0:
                continue
            local = g.R.T @ rel                           # gate frame: x through, y right, z down
            hi, ho = g.inner / 2, g.outer / 2
            # closest point on the ring (|y|,|z| between the inner and outer squares, |x| < depth/2)
            qy, qz = np.clip(local[1], -ho, ho), np.clip(local[2], -ho, ho)
            if abs(qy) < hi and abs(qz) < hi:              # inside the opening: nearest bar edge
                if hi - abs(qy) < hi - abs(qz):
                    qy = np.sign(qy if qy != 0 else 1.0) * hi
                else:
                    qz = np.sign(qz if qz != 0 else 1.0) * hi
            qx = np.clip(local[0], -0.13, 0.13)
            d_vec = local - np.array([qx, qy, qz])
            d = float(np.linalg.norm(d_vec))
            if 1e-6 < d < 1.6:
                a += g.R @ (d_vec / d) * 9.0 * (1.6 - d) / 1.6
        return a

    def _attitude(self, a, yaw):
        f = self.mass * (a - G)                               # required thrust force, NED
        f[2] = min(f[2], -0.2 * self.mass * 9.80665)
        h = math.hypot(f[0], f[1])
        if h > -f[2] * self.max_tan:
            s = -f[2] * self.max_tan / h
            f[0] *= s
            f[1] *= s
        zb = -f / np.linalg.norm(f)
        xc = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        yb = np.cross(zb, xc)
        yb /= np.linalg.norm(yb)
        xb = np.cross(yb, zb)
        R = np.column_stack([xb, yb, zb])
        q = spec.R_to_quat(R)
        thrust = float(np.linalg.norm(f)) / (self.tw * self.mass * 9.80665) * (self.thrust_scale - self.vz_int)
        return q, float(np.clip(thrust, 0.0, 1.0)), a

    def body_rates(self, q_now, q_sp):
        """CTBR alternative: body rates that turn q_now into q_sp (same law as the lab's attitude loop)."""
        w0, x0, y0, z0 = q_now
        w1, x1, y1, z1 = q_sp
        # e = conj(q_now) * q_sp
        e = np.array([w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1,
                      w0 * x1 - x0 * w1 - y0 * z1 + z0 * y1,
                      w0 * y1 + x0 * z1 - y0 * w1 - z0 * x1,
                      w0 * z1 - x0 * y1 + y0 * x1 - z0 * w1])
        if e[0] < 0:
            e = -e
        return 2.0 * self.att_kp * e[1:]
