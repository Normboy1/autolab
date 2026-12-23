"""Six-degree-of-freedom flight-dynamics model of the Flightory Stork (fixed wing) and Stork VTOL (4+1 quadplane).

One rigid body carries everything at once: wing/tail/fuselage aerodynamics, the pusher, and (VTOL) the
four lift rotors. So a transition is simulated as it happens on the real aircraft: lift rotors and
wing share the weight while the pusher accelerates, with no model switching.

Inputs are servo PWMs in the real wiring (Flightory's sample wiring diagrams):
    S1 aileron left, S2 aileron right, S3 V-tail left, S4 V-tail right,
    Stork:      S6 throttle (pusher ESC)
    Stork VTOL: S5..S8 lift motors 1..4 (ArduPilot quad-X order: FR CCW, RL CCW, FL CW, RR CW), S9 pusher
Servo PWM 1100..1900 moves the surface -max..+max, positive = trailing edge down (reverse servos in the
autopilot, as on the real aircraft).

Sources of every number (see docs/flight_physics.md):
  mass, inertia, CG, geometry  CAD of the owner's STL/STEP pack, balanced to the manual's CG
  static aero (360 deg alpha)  AeroSandbox AeroBuildup + NeuralFoil on the measured airfoil, post-stall
                               normal force corrected for aspect ratio (Hoerner); tables in <name>_cad/aero_tables.json
  rate / lateral derivatives   vortex-lattice (stork.json), control derivatives vs alpha (AeroBuildup)
  props                        APC 10x6E (pusher), APC 7x4E (lift): Ct, Cp vs J and RPM
  motors                       BrotherHobby Avenger 2812 910 kV (87 mOhm, 0.9 A), T-Motor F90 1300 kV (76 mOhm, 0.95 A)
  battery                      4S3P 21700 (P45B-class): 13.5 Ah, OCV curve, R0 + RC
  servos                       9-10 g digital: ~360 deg/s under load, 15 ms lag, 0.25 deg deadband
  atmosphere / wind            ISA; power-law shear; MIL-F-8785C Dryden turbulence; 1-cos gusts
"""
import json
import math
import os

import numpy as np

from .components import DATA, G0, Battery, Motor, Prop, Servo, Wind, isa


def _cross(a, b):
    a0, a1, a2 = float(a[0]), float(a[1]), float(a[2])
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


def _q_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _euler_q(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2),
                              math.cos(yaw / 2), math.sin(yaw / 2))
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy])


def _q_to_euler(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def _load(name):
    return json.load(open(os.path.join(DATA, "vehicles", f"{name}.json")))


# post-stall: finite-aspect-ratio flat plate (Hoerner) instead of the 2-D value AeroBuildup uses
def _poststall_factor(alpha_deg, cd90_table, cd90_target):
    a = abs(alpha_deg)
    if a > 90:
        a = 180 - a
    k = cd90_target / cd90_table
    if a <= 20:
        return 1.0
    if a >= 45:
        return k
    return 1.0 + (k - 1.0) * (a - 20) / 25.0


DEFAULTS = {
    "pusher_prop": "10x6E", "lift_prop": "7x4E",
    "pusher_motor": {"kv": 910, "rm": 0.087, "i0": 0.9, "i0_volts": 10.0, "J_rotor": 1.05e-4},
    "lift_motor": {"kv": 1300, "rm": 0.076, "i0": 0.95, "i0_volts": 10.0, "J_rotor": 3.2e-5},
    "battery": {"cells_s": 4, "cells_p": 3, "cell_ah": 4.5, "cell_r0": 0.013, "cell_r1": 0.008, "cell_tau": 25.0,
                "wiring_r": 0.006},
    "avionics_w": 14.0,              # FC + GPS + receiver + VTX/camera gimbal + companion computer
    "servo": {"max_deg": 20.0, "rate_dps": 360.0, "tau": 0.015, "deadband_deg": 0.25},
    "servo_trim_deg": [0.0, 0.0, 0.0, 0.0],
    "pusher_spin": 1,                # prop rotation vector +x (clockwise seen from behind); reaction rolls left
    "rotor_drag": 0.02,              # rotor H-force: F = -k T v_edgewise (s/m)
    "translational_lift": 1.0,       # Ct x (1 + k mu^2) in edgewise flow
    "cd90_target": 1.9,              # body+wing+tail normal-force coefficient at 90 deg (Hoerner, AR 9.4 wing)
    "aero_scale": {"CL": 1.0, "CD": 1.0, "Cm": 1.0, "Cma_shift": 0.0, "lateral": 1.0, "damping": 1.0, "control": 1.0},
    "mass_scale": 1.0, "inertia_scale": 1.0, "cg_shift_m": [0.0, 0.0, 0.0],
    "dT": 0.0,                       # ISA temperature offset (K)
    "contact": {"k": 1200.0, "c": 40.0, "mu": 0.5},
}


class QuadplaneFDM:
    def __init__(self, airframe="stork_vtol", ground=None, pos=(0.0, 0.0), yaw_deg=0.0, wind=None, params=None,
                 seed=0):
        self.airframe = airframe
        self.vtol = airframe == "stork_vtol"
        P = json.loads(json.dumps(DEFAULTS))
        for k, v in (params or {}).items():
            if isinstance(v, dict) and isinstance(P.get(k), dict):
                P[k].update(v)
            else:
                P[k] = v
        self.P = P
        v = _load(airframe)
        self.v = v
        tab = json.load(open(os.path.join(DATA, "vehicles", f"{airframe}_cad", "aero_tables.json")))
        self.ground = ground or (lambda n, e: 0.0)
        self.wind = wind or Wind(0.0)
        self.rng = np.random.default_rng(seed)

        # mass properties
        self.mass = v["mass"] * P["mass_scale"]
        self.I = np.array(v["inertia"], float) * P["inertia_scale"] * P["mass_scale"]
        self.Iinv = np.linalg.inv(self.I)
        self.cg_shift = np.array(P["cg_shift_m"], float)          # CG moved by this (FRD): moments about the new CG
        g = v["geometry"]
        self.S, self.b, self.c = g["S"], g["b"], g["c"]
        a = v["aero"]
        sc = P["aero_scale"]
        self.der = {k: a[k] for k in ("CLq", "Cmq", "CYb", "CYp", "CYr", "Clb", "Clp", "Clr", "Cnb", "Cnp", "Cnr")}
        for k in ("CLq", "Cmq", "CYp", "CYr", "Clp", "Clr", "Cnp", "Cnr"):
            self.der[k] *= sc["damping"]
        for k in ("CYb", "Clb", "Cnb"):
            self.der[k] *= sc["lateral"]

        # static tables (alpha from -180 to 180), post-stall corrected
        al = np.array(tab["alpha_deg"])
        cd90 = float(np.interp(90.0, al, tab["CD"][1]))
        f = np.array([_poststall_factor(x, cd90, P["cd90_target"]) for x in al])
        self.t_alpha = np.radians(al)
        self.t_speeds = np.array(tab["speeds"])
        self.t_CL = np.array(tab["CL"]) * f * sc["CL"]
        self.t_CD = np.array(tab["CD"]) * np.where(f < 1, f, 1.0) * sc["CD"]
        self.t_Cm = np.array(tab["Cm"]) * sc["Cm"] + sc["Cma_shift"] * np.clip(self.t_alpha, -0.5, 0.5)
        # control derivatives vs alpha, signs normalised: +da rolls right, +de (TE down) pitches down, +dr yaws left
        ct = tab["control"]
        ca = np.array(ct["alpha_deg"])
        i2 = int(np.argmin(abs(ca - 2.0)))
        sa = 1.0 if ct["da"]["Cl"][i2] > 0 else -1.0
        se = 1.0 if ct["de"]["Cm"][i2] < 0 else -1.0
        sr = 1.0 if ct["dr"]["Cn"][i2] < 0 else -1.0
        k = sc["control"]
        self.c_alpha = np.radians(ca)
        self.c_tab = {
            "Clda": sa * np.array(ct["da"]["Cl"]) * k, "Cnda": sa * np.array(ct["da"]["Cn"]) * k,
            "CYda": sa * np.array(ct["da"]["CY"]) * k,
            "CLde": se * np.array(ct["de"]["CL"]) * k, "Cmde": se * np.array(ct["de"]["Cm"]) * k,
            "CDde": np.abs(np.array(ct["de"]["CD"])) * k,
            "Cndr": sr * np.array(ct["dr"]["Cn"]) * k, "CYdr": sr * np.array(ct["dr"]["CY"]) * k,
            "Cldr": sr * np.array(ct["dr"]["Cl"]) * k}

        # geometry of the thrusters about the CG (FRD), from the CAD (see tools/cad/stork_uav.py)
        cg = np.array(tab["cg_cad_m"])
        def frd(cad):
            d = np.asarray(cad) - cg
            return np.array([-d[0], d[1], -d[2]]) - self.cg_shift
        z_nose = -336.3
        self.r_pusher = frd([(708 - z_nose) / 1000, 0.0, -0.024])
        ps = (P.get("prop_thrust_scale", 0.93), P.get("prop_power_scale", 1.03))
        ms = P.get("motor_scale", {"kv": 1.0, "rm": 1.0})
        def motor(spec, prop, imax):
            sp = dict(spec)
            sp["kv"] *= ms["kv"]
            sp["rm"] *= ms["rm"]
            return Motor(prop=Prop(prop, *ps), max_current=imax, **sp)
        self.pusher = motor(P["pusher_motor"], P["pusher_prop"], 40.0)
        self.lift = []
        self.r_lift, self.spin = [], []
        if self.vtol:
            hv = _load("stork_vtol_hover")
            for r in hv["rotors"]:
                self.r_lift.append(np.array(r["position"]) - self.cg_shift)
                self.spin.append(r["spin"])
                self.lift.append(motor(P["lift_motor"], P["lift_prop"], 45.0))
                self.lift[-1].efficiency = P.get("lift_motor_efficiency", [1.0] * 4)[len(self.lift) - 1]
        self.battery = Battery(soc=P.get("battery_soc", 1.0), **P["battery"])
        self.servos = [Servo(trim_deg=P["servo_trim_deg"][i], **P["servo"]) for i in range(4)]
        # contact points (FRD about the CG)
        if self.vtol:
            zc = 0.146
            self.contacts = [np.array([x, y, zc]) for x in (0.27, -0.28) for y in (0.26, -0.26)]
        else:
            self.contacts = [np.array(p) for p in ([0.33, 0, 0.06], [0.0, 0, 0.065], [-0.45, 0, 0.05], [-0.02, 0.81, 0.02],
                                                   [-0.02, -0.81, 0.02], [-0.62, 0.2, -0.12], [-0.62, -0.2, -0.12])]
        self.contacts = [c - self.cg_shift for c in self.contacts]

        # state
        n, e = pos
        h0 = self.ground(n, e)
        rest = max(c[2] for c in self.contacts) if self.vtol else 0.065
        self.p = np.array([n, e, -(h0 + rest)], float)
        self.vel = np.zeros(3)
        self.q = _euler_q(0.0, 0.0, math.radians(yaw_deg))
        self.w = np.zeros(3)
        self.t = 0.0
        self.accel_body = np.array([0.0, 0.0, -G0])
        self.on_ground = True
        self.crashed = False
        self.crash_reason = ""
        self.alpha = self.beta = 0.0
        self.airspeed = 0.0
        self.eas = 0.0
        self.wind_ned = np.zeros(3)
        self.rho = 1.225
        self.surfaces = np.zeros(4)
        self.agl = rest
        self.loads = {}
        self._throw = None

    # ------------------------------------------------------------------ helpers
    def hand_launch(self, speed=12.0, pitch_deg=8.0, agl=1.9, duration=0.35):
        """Throw the fixed wing: held level-winged, nose up at shoulder height, then pushed along its nose to
        `speed` over `duration` s (~3.5 g; the IMU feels it, so the autopilot's throw detection works)."""
        r, p, y = _q_to_euler(self.q)
        self.q = _euler_q(0.0, math.radians(pitch_deg), y)
        self.p[2] = -(self.ground(self.p[0], self.p[1]) + agl)
        self.vel = np.zeros(3)
        self.w = np.zeros(3)
        self.on_ground = False
        self._throw = (self.t, duration, speed / duration)

    def euler(self):
        return _q_to_euler(self.q)

    def _ctab(self, key, alpha):
        a = max(self.c_alpha[0], min(self.c_alpha[-1], alpha))
        val = float(np.interp(a, self.c_alpha, self.c_tab[key]))
        if alpha != a:                                         # deep stall: surfaces in separated flow
            val *= 0.35
        return val

    def static(self, alpha, V):
        a = (alpha + math.pi) % (2 * math.pi) - math.pi
        Vc = min(max(V, self.t_speeds[0]), self.t_speeds[-1])
        j = 0 if Vc <= self.t_speeds[1] else 1
        f = (Vc - self.t_speeds[j]) / (self.t_speeds[j + 1] - self.t_speeds[j])
        out = []
        for T in (self.t_CL, self.t_CD, self.t_Cm):
            lo = np.interp(a, self.t_alpha, T[j])
            hi = np.interp(a, self.t_alpha, T[j + 1])
            out.append(float(lo + f * (hi - lo)))
        return out

    # ------------------------------------------------------------------ dynamics
    def step(self, pwm, dt):
        """Advance by dt with servo/ESC PWMs (list, index 0 = S1)."""
        R = _q_to_R(self.q)
        p, vel, w = self.p, self.vel, self.w
        h_msl = -p[2]
        gnd = self.ground(p[0], p[1])
        self.agl = h_msl - gnd
        self.rho, _, _ = isa(h_msl, self.P["dT"])
        rho = self.rho
        yaw = math.atan2(R[1, 0], R[0, 0])
        wind, pg = self.wind.step(dt, self.agl, self.airspeed, yaw, self.b)
        if self.agl < 0.5:
            wind = wind * max(self.agl, 0.0) / 0.5                  # no wind at the surface (sheltered on the ground)
        self.wind_ned = wind
        va = R.T @ (vel - wind)                                     # air-relative velocity, body
        u, v_, ww = va
        V = math.sqrt(u * u + v_ * v_ + ww * ww)
        self.airspeed = V
        F = np.zeros(3)
        M = np.zeros(3)

        # --- control surfaces
        ch = list(pwm) + [1000] * (16 - len(pwm))
        for i in range(4):
            self.surfaces[i] = self.servos[i].step(ch[i] if ch[i] > 0 else 1500, dt)
        dL, dR, vL, vR = self.surfaces
        da, de, dr = 0.5 * (dL - dR), 0.5 * (vL + vR), 0.5 * (vL - vR)

        # --- aerodynamics
        if V > 0.5:
            alpha = math.atan2(ww, u)
            beta = math.asin(max(-1.0, min(1.0, v_ / V)))
            self.alpha, self.beta = alpha, beta
            qbar = 0.5 * rho * V * V
            CL, CD, Cm = self.static(alpha, V)
            pp, qq, rr = w[0] + pg, w[1], w[2]
            cq, bq = self.c / (2 * V), self.b / (2 * V)
            d = self.der
            sb = math.sin(beta)
            CL += d["CLq"] * cq * qq + self._ctab("CLde", alpha) * de
            CD += self._ctab("CDde", alpha) * abs(de) + 0.3 * sb * sb + 0.02 * (abs(da) + abs(dr))
            Cm += d["Cmq"] * cq * qq + self._ctab("Cmde", alpha) * de
            CY = d["CYb"] * sb + d["CYp"] * bq * pp + d["CYr"] * bq * rr + self._ctab("CYda", alpha) * da + self._ctab("CYdr", alpha) * dr
            # through the stall, the wing's roll damping weakens (wing drop / autorotation tendency)
            stall = min(1.0, max(0.0, (abs(alpha) - 0.22) / 0.15))
            Cl = d["Clb"] * sb + d["Clp"] * (1 - 0.7 * stall) * bq * pp + d["Clr"] * bq * rr + \
                self._ctab("Clda", alpha) * da + self._ctab("Cldr", alpha) * dr
            Cn = d["Cnb"] * sb + d["Cnp"] * bq * pp + d["Cnr"] * bq * rr + self._ctab("Cnda", alpha) * da + \
                self._ctab("Cndr", alpha) * dr
            # wind axes -> body
            ca, sa = math.cos(alpha), math.sin(alpha)
            cb = math.cos(beta)
            Fx = -CD * ca * cb + CL * sa
            Fz = -CD * sa * cb - CL * ca
            F += qbar * self.S * np.array([Fx, CY - CD * sb * 0.0, Fz])
            M += qbar * self.S * np.array([self.b * Cl, self.c * Cm, self.b * Cn])
            # moments of the aero force about a shifted CG
            if self.cg_shift.any():
                M += _cross(-self.cg_shift, qbar * self.S * np.array([Fx, CY, Fz]))
            self.loads = {"CL": CL, "CD": CD, "qbar": qbar}
            # optional extra aero (e.g. battle damage): hook(fdm, alpha, beta, qbar, CL, CD, da, de, dr, V) -> (F, M) body
            hook = getattr(self, "aero_hook", None)
            if hook is not None:
                dF, dM = hook(self, alpha, beta, qbar, CL, CD, da, de, dr, V)
                F += dF
                M += dM
        else:
            self.alpha = self.beta = 0.0

        # --- propulsion
        vb = self.battery.voltage
        thr = (ch[8] if self.vtol else ch[5])
        tp, qp = self.pusher.step((thr - 1000) / 1000.0, vb, max(u, 0.0), rho, dt)
        F[0] += tp
        sp = self.P["pusher_spin"]
        M[0] += -sp * qp
        M += _cross(self.r_pusher, np.array([tp, 0.0, 0.0]))
        h_rot = np.array([sp * self.pusher.J * self.pusher.omega, 0.0, 0.0])
        current = self.pusher.current
        for k, mot in enumerate(self.lift):
            r = self.r_lift[k]
            vr = va + _cross(w, r)                                  # air velocity at the rotor (body)
            v_in = -vr[2]                                             # inflow through the disc (air coming from above)
            edge = math.hypot(vr[0], vr[1])
            T, Q = mot.step((ch[4 + k] - 1000) / 1000.0, vb, v_in, rho, dt)
            tip = max(mot.omega * mot.prop.D / 2, 1.0)
            mu = edge / tip
            T *= 1.0 + self.P["translational_lift"] * mu * mu
            # ground effect (Cheeseman-Bennett), on the rotor height above ground
            hr = max(self.agl - r[2] * 0.0, 0.05)
            Rr = mot.prop.D / 2
            if hr < 4 * Rr:
                T /= max(1.0 - (Rr / (4 * hr)) ** 2, 0.5)
            f = np.array([0.0, 0.0, -T])
            if edge > 0.1:
                f[:2] -= self.P["rotor_drag"] * T * np.array([vr[0], vr[1]])
            F += f
            M += _cross(r, f)
            M[2] += self.spin[k] * Q                                    # CCW rotor (spin +1) yaws the airframe right
            h_rot += np.array([0.0, 0.0, -self.spin[k] * mot.J * mot.omega])
            current += mot.current
        M -= _cross(w, h_rot)                                       # gyroscopic moments of the rotors
        current += self.P["avionics_w"] / max(vb, 1.0)
        self.battery.step(current, dt)

        # --- ground contact
        Fc = np.zeros(3)
        touching = False
        for c in self.contacts:
            pw = p + R @ c
            gz = self.ground(pw[0], pw[1]) if abs(c[0]) + abs(c[1]) > 0.3 else gnd
            pen = pw[2] + gz                                          # > 0: below the surface (NED z down)
            if pen > 0:
                touching = True
                vc = vel + R @ _cross(w, c)
                Kc = self.P["contact"]
                fn = max(0.0, Kc["k"] * self.mass / 2.3 * pen + Kc["c"] * self.mass / 2.3 * vc[2])
                vt = vc[:2]
                sp_ = math.hypot(*vt)
                ft = -Kc["mu"] * fn * vt / sp_ * math.tanh(sp_ / 0.05) if sp_ > 1e-6 else np.zeros(2)
                fw = np.array([ft[0], ft[1], -fn])
                Fc += fw
                M += _cross(c, R.T @ fw)
                if vc[2] > 3.0 and not self.crashed and self.t > 0.5:
                    self.crashed, self.crash_reason = True, f"hit the ground at {vc[2]:.1f} m/s"
        if touching:
            r_, p_, _ = _q_to_euler(self.q)
            if (abs(r_) > math.radians(70) or abs(p_) > math.radians(70)) and not self.crashed and self.t > 0.5:
                self.crashed, self.crash_reason = True, "on the ground upside down / on its side"
        self.on_ground = touching
        thr_ = getattr(self, "_throw", None)
        if thr_ is not None:                                          # the hand: supports the weight, pushes along the nose
            t0, dur, acc_ = thr_
            if self.t - t0 < dur:
                Fc = R @ np.array([self.mass * acc_, 0.0, 0.0]) + np.array([0.0, 0.0, -self.mass * G0]) - R @ F * 0.0
                M = M * 0.0 - 2.0 * self.I @ w                            # held: no rotation
            else:
                self._throw = None
        F_world = R @ F + Fc
        acc = F_world / self.mass + np.array([0.0, 0.0, G0])
        self.accel_body = R.T @ (acc - np.array([0.0, 0.0, G0]))        # specific force (what an IMU measures)

        # --- integrate (semi-implicit Euler)
        self.vel = vel + acc * dt
        self.p = p + self.vel * dt
        wdot = self.Iinv @ (M - _cross(w, self.I @ w))
        self.w = w + wdot * dt
        wx, wy, wz = self.w
        th = math.sqrt(wx * wx + wy * wy + wz * wz) * dt
        if th > 1e-12:
            ax = self.w * dt / th
            s = math.sin(th / 2)
            dq = np.array([math.cos(th / 2), ax[0] * s, ax[1] * s, ax[2] * s])
            a0, a1, a2, a3 = self.q
            b0, b1, b2, b3 = dq
            self.q = np.array([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3, a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                               a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1, a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0])
            self.q /= np.linalg.norm(self.q)
        self.eas = max(0.0, u) * math.sqrt(rho / 1.225)                # pitot: dynamic pressure along the axis
        self.t += dt

    # ------------------------------------------------------------------ outputs
    def state(self):
        r, p, y = _q_to_euler(self.q)
        return {"t": self.t, "position": self.p.copy(), "velocity": self.vel.copy(), "quaternion": self.q.copy(),
                "euler": np.array([r, p, y]), "omega": self.w.copy(), "accel_body": self.accel_body.copy(),
                "airspeed": self.eas, "tas": self.airspeed, "alpha": self.alpha, "beta": self.beta, "agl": self.agl,
                "on_ground": self.on_ground, "crashed": self.crashed, "wind": self.wind_ned.copy(),
                "battery_v": self.battery.voltage, "battery_a": self.battery.current, "battery_soc": self.battery.soc,
                "battery_used_ah": self.battery.used_ah,
                "rpm": [self.pusher.omega * 60 / (2 * math.pi)] + [m.omega * 60 / (2 * math.pi) for m in self.lift],
                "thrust": [self.pusher.thrust] + [m.thrust for m in self.lift],
                "surfaces_deg": np.degrees(self.surfaces).tolist()}
