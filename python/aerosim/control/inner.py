"""Low-level controllers: attitude target + collective thrust -> four motor commands.

All three run at the physics rate (500 Hz) on the true state (attitude, body rates, rotor
speeds) and drive the motors directly (Simulation.set_actuators), replacing the engine's own
inner loops. `update(state, q_d, thrust_frac, dt)` -> motor commands 0..1.

  PID  cascade: attitude P -> body-rate PID -> torque (with gyroscopic feed-forward) -> mixer
  LQR  per axis, the model [attitude error, rate, angular acceleration produced by the motors]
       with the motor lag; gain from the discrete Riccati equation. Angular acceleration is
       measured from rotor speeds.
  MPC  rotor thrusts over a horizon (OSQP): attitude error, rates and the four motor states,
       with 0 <= thrust <= max per rotor and collective tracking in the cost. Handles motor
       saturation by optimisation instead of a fixed mixer priority.

Parameters are plain dicts (`params`), so `tools/tune_controllers.py` can search over them.
"""
import math

import numpy as np

from .model import QuadModel, att_error


class InnerController:
    name = "inner"
    defaults = {}

    def __init__(self, model=None, **params):
        self.m = model or QuadModel.aigp()
        self.p = {**self.defaults, **params}
        self.setup()
        self.reset()

    def setup(self):
        pass

    def reset(self):
        pass

    def update(self, st, q_d, thrust_frac, dt):
        raise NotImplementedError

    def _omega(self, st):
        return np.asarray(st["omega"], float)


class EngineInner:
    """The engine's own attitude controller (the AIGP sim's): attitude + thrust setpoints."""
    name = "engine"
    p = {}

    def reset(self):
        pass


# ----------------------------------------------------------------------------- PID
class PIDInner(InnerController):
    name = "pid"
    defaults = {"att_kp_rp": 8.0, "att_kp_y": 3.0,          # 1/s: attitude error -> rate setpoint
                "rate_kp_rp": 22.0, "rate_kp_y": 8.0,       # 1/s: rate error -> angular acceleration
                "rate_ki_rp": 10.0, "rate_ki_y": 2.0,
                "rate_kd_rp": 0.30, "rate_kd_y": 0.0,
                "d_lpf_hz": 60.0, "max_rate_rp": 12.0, "max_rate_y": 7.0, "i_limit": 4.0}

    def setup(self):
        p = self.p
        self.kp_att = np.array([p["att_kp_rp"], p["att_kp_rp"], p["att_kp_y"]])
        self.kp = np.array([p["rate_kp_rp"], p["rate_kp_rp"], p["rate_kp_y"]])
        self.ki = np.array([p["rate_ki_rp"], p["rate_ki_rp"], p["rate_ki_y"]])
        self.kd = np.array([p["rate_kd_rp"], p["rate_kd_rp"], p["rate_kd_y"]])
        self.wmax = np.array([p["max_rate_rp"], p["max_rate_rp"], p["max_rate_y"]])

    def reset(self):
        self.i = np.zeros(3)
        self.w_prev = None
        self.dw = np.zeros(3)

    def update(self, st, q_d, thrust_frac, dt):
        q = np.asarray(st["quaternion"], float)
        w = self._omega(st)
        w_sp = np.clip(self.kp_att * att_error(q, q_d), -self.wmax, self.wmax)
        err = w_sp - w
        self.i = np.clip(self.i + err * dt, -self.p["i_limit"], self.p["i_limit"])
        if self.w_prev is not None:                       # derivative on measurement, low-passed
            a = 1.0 - math.exp(-2 * math.pi * self.p["d_lpf_hz"] * dt)
            self.dw += a * ((w - self.w_prev) / dt - self.dw)
        self.w_prev = w
        alpha = self.kp * err + self.ki * self.i - self.kd * self.dw
        tau = self.m.J_full @ alpha + np.cross(w, self.m.J_full @ w)
        f = self.m.mix(thrust_frac * self.m.max_total, tau)
        return self.m.command(f)


# ----------------------------------------------------------------------------- LQR
def _dlqr(A, B, Q, R):
    from scipy.linalg import solve_discrete_are
    P = solve_discrete_are(A, B, Q, R)
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


def _c2d(A, B, dt):
    from scipy.linalg import expm
    n, m = A.shape[0], B.shape[1]
    M = np.zeros((n + m, n + m))
    M[:n, :n], M[:n, n:] = A, B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]


class LQRInner(InnerController):
    name = "lqr"
    defaults = {"q_att_rp": 400.0, "q_rate_rp": 4.0, "r_rp": 1e-4,
                "q_att_y": 60.0, "q_rate_y": 1.0, "r_y": 1e-3,
                "q_acc": 1e-4, "dt": 0.002}

    def setup(self):
        tau = self.m.tau_motor
        # x = [e, w, alpha]: e' = -w (target held), w' = alpha, alpha' = (alpha_cmd - alpha) / tau
        A = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0 / tau]])
        B = np.array([[0.0], [0.0], [1.0 / tau]])
        Ad, Bd = _c2d(A, B, self.p["dt"])
        self.K = []
        for ax in ("rp", "rp", "y"):
            Q = np.diag([self.p[f"q_att_{ax}"], self.p[f"q_rate_{ax}"], self.p["q_acc"]])
            R = np.array([[self.p[f"r_{ax}"]]])
            self.K.append(_dlqr(Ad, Bd, Q, R)[0])
        self.K = np.array(self.K)                         # 3 x 3: per axis [k_e, k_w, k_alpha]

    def update(self, st, q_d, thrust_frac, dt):
        q = np.asarray(st["quaternion"], float)
        w = self._omega(st)
        e = att_error(q, q_d)
        f_now = self.m.thrust_from_rpm(st["rotor_rpm"])
        tau_now = (self.m.B @ f_now)[1:]
        alpha = tau_now / self.m.J                        # angular acceleration the motors give now
        x = np.stack([e, w, alpha], 1)                    # 3 axes x 3 states
        alpha_cmd = -np.sum(self.K * x, 1)
        tau = self.m.J_full @ alpha_cmd + np.cross(w, self.m.J_full @ w)
        f = self.m.mix(thrust_frac * self.m.max_total, tau)
        return self.m.command(f)


# ----------------------------------------------------------------------------- MPC
class MPCInner(InnerController):
    """Linear MPC over rotor thrusts, solved with OSQP every `every` physics steps."""
    name = "mpc"
    defaults = {"N": 12, "dt_mpc": 0.006, "every": 3,
                "q_att_rp": 600.0, "q_att_y": 80.0, "q_rate_rp": 3.0, "q_rate_y": 1.0,
                "w_thrust": 0.05, "r_u": 2e-3, "terminal": 5.0}

    def setup(self):
        import osqp
        import scipy.sparse as sp
        p, m = self.p, self.m
        N, dt = int(p["N"]), p["dt_mpc"]
        nr = m.n
        nx, nu = 6 + nr, nr
        Mt = m.B[1:]                                      # 3 x N: torque per rotor thrust
        A = np.eye(nx)
        A[0:3, 3:6] = -dt * np.eye(3)
        A[3:6, 6:] = dt * (Mt / m.J[:, None])
        a = dt / m.tau_motor
        A[6:, 6:] = (1 - a) * np.eye(nr)
        B = np.zeros((nx, nu))
        B[6:, :] = a * np.eye(nr)
        self.A, self.B, self.N, self.nx, self.nu = A, B, N, nx, nu
        qx = np.r_[p["q_att_rp"], p["q_att_rp"], p["q_att_y"], p["q_rate_rp"], p["q_rate_rp"], p["q_rate_y"], np.zeros(nr)]
        Qf = np.diag(qx)
        Qf[6:, 6:] += p["w_thrust"] * np.ones((nr, nr))       # (sum f - T)^2
        blocks = [Qf] * (N - 1) + [p["terminal"] * Qf]
        Px = sp.block_diag(blocks)
        Pu = sp.identity(N * nu) * p["r_u"]
        self.P = sp.block_diag([Px, Pu], format="csc") * 2.0
        # dynamics: x1 = A x0 + B u0; x_{k+1} = A x_k + B u_k
        Ax = sp.kron(sp.eye(N), -sp.eye(nx)) + sp.kron(sp.eye(N, k=-1), A)
        Bu = sp.kron(sp.eye(N), B)
        Aeq = sp.hstack([Ax, Bu])
        Aineq = sp.hstack([sp.csc_matrix((N * nu, N * nx)), sp.eye(N * nu)])
        self.Acon = sp.vstack([Aeq, Aineq], format="csc")
        self.l = np.r_[np.zeros(N * nx), np.zeros(N * nu)]
        self.u = np.r_[np.zeros(N * nx), np.full(N * nu, m.fmax)]
        self.q = np.zeros(N * (nx + nu))
        self.solver = osqp.OSQP()
        self.solver.setup(self.P, self.q, self.Acon, self.l, self.u, verbose=False, warm_starting=True,
                          eps_abs=1e-4, eps_rel=1e-4, max_iter=200, polishing=False)

    def reset(self):
        self.k = 0
        self.f_cmd = self.m.hover_share()

    def update(self, st, q_d, thrust_frac, dt):
        if self.k % int(self.p["every"]) == 0:
            self._solve(st, q_d, thrust_frac)
        self.k += 1
        return self.m.command(self.f_cmd)

    def _solve(self, st, q_d, thrust_frac):
        p, N, nx, nu = self.p, self.N, self.nx, self.nu
        q = np.asarray(st["quaternion"], float)
        x0 = np.r_[att_error(q, q_d), self._omega(st), self.m.thrust_from_rpm(st["rotor_rpm"])]
        T = thrust_frac * self.m.max_total
        u_ref = self.m.hover_share(T)
        # linear cost: thrust tracking -2 w T 1'f on the f states, -2 r u_ref on the inputs
        qx = np.zeros(nx)
        qx[6:] = -2.0 * p["w_thrust"] * T
        qvec = np.r_[np.tile(qx, N - 1), p["terminal"] * qx, np.tile(-2.0 * p["r_u"] * u_ref, N)]
        beq = np.zeros(N * nx)
        beq[:nx] = -self.A @ x0
        self.l[:N * nx] = beq
        self.u[:N * nx] = beq
        self.solver.update(q=qvec, l=self.l, u=self.u)
        res = self.solver.solve()
        z = res.x
        if z is not None and np.all(np.isfinite(z)):
            self.f_cmd = np.clip(z[N * nx:N * nx + nu], 0.0, self.m.fmax)


INNER = {"engine": EngineInner, "pid": PIDInner, "lqr": LQRInner, "mpc": MPCInner}


def make_inner(name, model=None, **params):
    if name == "engine":
        return EngineInner()
    return INNER[name](model, **params)
