"""Racing controllers: state + racing line -> attitude target + collective thrust (100 Hz).

Each tracks `planner.RacingLine` (built from the track with the controller's own speed-profile
parameters, which the tuner optimises too) and outputs a desired acceleration, turned into an
attitude and thrust by `model.accel_to_attitude` with drag feed-forward. The heading points
along the line a little ahead (the camera looks where the drone is going).

  PID  a = ff * a_ref + Kp e_p + Kd e_v + Ki int(e_p)          (horizontal and vertical gains)
  LQR  per axis x = [e_p, e_v, int e_p], a = a_ref - K x, K from the discrete Riccati equation
  MPC  point-mass model over a horizon (OSQP): tracks the line's future positions and speeds,
       with the tilt limit (octagon) and thrust limits as constraints on the acceleration
"""
import math

import numpy as np

from aerosim.aigp import spec

from .model import G, QuadModel, accel_to_attitude
from .planner import RacingLine

LINE_DEFAULTS = {"v_max": 10.0, "a_lat": 10.0, "a_acc": 7.0, "a_brake": 8.0, "approach": 2.0, "exit": 2.0,
                 "max_tilt_deg": 55.0, "drag_ff": 1.0, "lead": 0.05, "yaw_ahead": 2.5}


class RaceController:
    name = "race"
    defaults = {}

    def __init__(self, track, model=None, **params):
        self.m = model or QuadModel.aigp()
        self.p = {**LINE_DEFAULTS, **self.defaults, **params}
        self.track = track
        self.gates = spec.load_gates(track)
        self.laps = int(track.get("laps", 1))
        self.line = None
        self.setup()

    def setup(self):
        pass

    def build_line(self, start):
        p = self.p
        self.line = RacingLine(self.gates, start, laps=self.laps, v_max=p["v_max"], a_lat=p["a_lat"], a_acc=p["a_acc"],
                               a_brake=p["a_brake"], approach=p["approach"], exit=p["exit"])

    def reset(self, st):
        pos = np.asarray(st["position"], float)
        if self.line is None or np.linalg.norm(self.line.p[0] - pos) > 0.5:
            self.build_line(pos)
        self.s = 0.0
        self.i_err = np.zeros(3)
        self.track_err = []
        self.reset_ctrl()

    def reset_ctrl(self):
        pass

    def update(self, p, v, q, dt):
        """True or estimated position / velocity (NED) and attitude -> (attitude target, thrust 0..1)."""
        p, v = np.asarray(p, float), np.asarray(v, float)
        self.s = self.line.project(p, self.s)
        ref = self.line.ref(min(self.s + self.p["lead"] * max(float(np.linalg.norm(v)), 1.0), self.line.length))
        self.track_err.append(float(np.linalg.norm(self.line.ref(self.s)["p"] - p)))
        a = self.accel(p, v, ref, dt)
        speed = float(np.linalg.norm(v))
        a = a + self.p["drag_ff"] * (self.m.drag_lin * v + self.m.drag_quad * speed * v) / self.m.mass
        look = self.line.ref(min(self.s + self.p["yaw_ahead"], self.line.length))["p"] - p
        yaw = math.atan2(look[1], look[0]) if np.linalg.norm(look[:2]) > 0.3 else spec.quat_to_euler(q)[2] \
            if hasattr(spec, "quat_to_euler") else 0.0
        return accel_to_attitude(a, yaw, self.m, math.radians(self.p["max_tilt_deg"]))

    def accel(self, p, v, ref, dt):
        raise NotImplementedError

    @property
    def progress(self):
        return self.s / self.line.length if self.line else 0.0


class RacePID(RaceController):
    name = "pid"
    defaults = {"kp_xy": 3.0, "kd_xy": 3.0, "ki_xy": 0.0, "kp_z": 5.0, "kd_z": 4.0, "ki_z": 1.0,
                "ff": 1.0, "i_limit": 2.0}

    def accel(self, p, v, ref, dt):
        P = self.p
        e_p, e_v = ref["p"] - p, ref["v"] - v
        self.i_err = np.clip(self.i_err + e_p * dt, -P["i_limit"], P["i_limit"])
        kp = np.array([P["kp_xy"], P["kp_xy"], P["kp_z"]])
        kd = np.array([P["kd_xy"], P["kd_xy"], P["kd_z"]])
        ki = np.array([P["ki_xy"], P["ki_xy"], P["ki_z"]])
        return P["ff"] * ref["a"] + kp * e_p + kd * e_v + ki * self.i_err


class RaceLQR(RaceController):
    name = "lqr"
    defaults = {"q_p_xy": 10.0, "q_v_xy": 2.0, "q_i_xy": 0.0, "r_xy": 1.0,
                "q_p_z": 30.0, "q_v_z": 3.0, "q_i_z": 3.0, "r_z": 1.0, "ff": 1.0, "i_limit": 2.0, "dt": 0.01}

    def setup(self):
        from .inner import _dlqr
        dt = self.p["dt"]
        A = np.array([[1.0, dt, 0.0], [0.0, 1.0, 0.0], [dt, 0.0, 1.0]])     # [e_p, e_v, int e_p]
        B = np.array([[0.5 * dt * dt], [dt], [0.0]])
        self.K = {}
        for ax in ("xy", "z"):
            Q = np.diag([self.p[f"q_p_{ax}"], self.p[f"q_v_{ax}"], self.p[f"q_i_{ax}"] + 1e-6])
            self.K[ax] = _dlqr(A, B, Q, np.array([[self.p[f"r_{ax}"]]]))[0]

    def accel(self, p, v, ref, dt):
        e_p, e_v = p - ref["p"], v - ref["v"]               # state error (x - x_ref)
        self.i_err = np.clip(self.i_err + e_p * dt, -self.p["i_limit"], self.p["i_limit"])
        a = np.empty(3)
        for i, ax in enumerate(("xy", "xy", "z")):
            a[i] = -self.K[ax] @ np.array([e_p[i], e_v[i], self.i_err[i]])
        return self.p["ff"] * ref["a"] + a


class RaceMPC(RaceController):
    """Linear MPC on the point-mass model (p, v; input a), solved with OSQP at 1 / (every * 10 ms)."""
    name = "mpc"
    defaults = {"N": 15, "dt_mpc": 0.05, "every": 2, "q_p": 20.0, "q_pz": 40.0, "q_v": 2.0, "r_a": 0.05,
                "r_da": 0.2, "terminal": 3.0}

    def setup(self):
        import osqp
        import scipy.sparse as sp
        P_, N, dt = self.p, int(self.p["N"]), self.p["dt_mpc"]
        nx, nu = 6, 3
        A = np.eye(nx)
        A[0:3, 3:6] = dt * np.eye(3)
        B = np.vstack([0.5 * dt * dt * np.eye(3), dt * np.eye(3)])
        self.A, self.Bm, self.N = A, B, N
        qx = np.r_[P_["q_p"], P_["q_p"], P_["q_pz"], P_["q_v"], P_["q_v"], P_["q_v"]]
        self.qx = qx
        Px = sp.block_diag([sp.diags(qx)] * (N - 1) + [sp.diags(qx * P_["terminal"])])
        # input cost r_a |a - a_ref|^2 + r_da |a_k - a_{k-1}|^2
        D = sp.eye(N) - sp.eye(N, k=-1)
        Pu = sp.kron(sp.eye(N) * P_["r_a"] + (D.T @ D) * P_["r_da"], sp.eye(nu))
        self.P = sp.block_diag([Px, Pu], format="csc") * 2.0
        Ax = sp.kron(sp.eye(N), -sp.eye(nx)) + sp.kron(sp.eye(N, k=-1), A)
        Aeq = sp.hstack([Ax, sp.kron(sp.eye(N), B)])
        # acceleration limits: octagon on the horizontal part, box on the vertical
        tilt = math.radians(P_["max_tilt_deg"])
        self.a_h = 0.92 * G * math.tan(tilt)
        rows = []
        for th in (0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4):
            rows.append([math.cos(th), math.sin(th), 0.0])
        rows.append([0.0, 0.0, 1.0])
        C = np.array(rows)
        self.nc = len(rows)
        Ain = sp.hstack([sp.csc_matrix((N * self.nc, N * nx)), sp.kron(sp.eye(N), sp.csc_matrix(C))])
        self.Acon = sp.vstack([Aeq, Ain], format="csc")
        az_up = -(0.9 * self.m.max_total / self.m.mass - G)              # NED: most upward
        lo = np.tile(np.r_[[-self.a_h] * 4, az_up], N)
        hi = np.tile(np.r_[[self.a_h] * 4, 0.85 * G], N)
        self.l = np.r_[np.zeros(N * nx), lo]
        self.u = np.r_[np.zeros(N * nx), hi]
        self.nx, self.nu = nx, nu
        self.solver = osqp.OSQP()
        self.solver.setup(self.P, np.zeros(N * (nx + nu)), self.Acon, self.l, self.u, verbose=False,
                          warm_starting=True, eps_abs=1e-3, eps_rel=1e-3, max_iter=300, polishing=False)

    def reset_ctrl(self):
        self.k = 0
        self.a_cmd = np.zeros(3)
        self.a_prev = np.zeros(3)

    def accel(self, p, v, ref, dt):
        if self.k % int(self.p["every"]) == 0:
            self._solve(p, v)
        self.k += 1
        return self.a_cmd

    def _solve(self, p, v):
        P_, N, nx, nu = self.p, self.N, self.nx, self.nu
        line = self.line
        s = self.s
        xr, ar = [], []
        for _ in range(N):                                   # where the line wants us next
            s = min(s + line.ref(s)["speed"] * P_["dt_mpc"], line.length)
            r = line.ref(s)
            xr.append(np.r_[r["p"], r["v"]])
            ar.append(r["a"])
        xr, ar = np.array(xr), np.array(ar)
        w = np.tile(self.qx, (N, 1))
        w[-1] *= P_["terminal"]
        qx = -2.0 * (w * xr).reshape(-1)
        qu = -2.0 * P_["r_a"] * ar.reshape(-1)
        qu[:nu] += -2.0 * P_["r_da"] * self.a_prev           # smoothness against the last command
        x0 = np.r_[p, v]
        beq = np.zeros(N * nx)
        beq[:nx] = -self.A @ x0
        self.l[:N * nx] = beq
        self.u[:N * nx] = beq
        self.solver.update(q=np.r_[qx, qu], l=self.l, u=self.u)
        res = self.solver.solve()
        z = res.x
        if z is not None and np.all(np.isfinite(z)):
            self.a_cmd = z[N * nx:N * nx + nu].copy()
            self.a_prev = self.a_cmd


RACE = {"pid": RacePID, "lqr": RaceLQR, "mpc": RaceMPC}


def make_race(name, track, model=None, **params):
    return RACE[name](track, model, **params)
