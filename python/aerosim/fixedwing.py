"""Fixed-wing autonomy for aerosim: gains designed from the airframe, takeoff, missions, landing.

The engine's built-in fixed-wing autopilot has gains tuned for the 13.5 kg Aerosonde. A
custom airframe (e.g. one designed in CAD, tools/cad/kestrel_uav.py) can have 20x the
control power per degree of surface, so this module designs its own loops from the
vehicle file instead, by successive loop closure (Beard & McLain, Small Unmanned
Aircraft, ch. 6): each loop's gains follow from the aerodynamic and inertia
coefficients and a chosen natural frequency/damping, and are re-scheduled with
airspeed every step. Surfaces are driven directly (sim.set_actuators).

    pilot = FixedWingPilot(vehicle_dict, mission)
    while not pilot.done:
        sim.set_actuators(0, pilot.update(sim.state(0), sim))
        sim.step(5)                                   # 500 Hz physics, 100 Hz control

Phases: takeoff roll -> rotate -> climb-out -> mission (straight-line path following,
altitude-hold / climb / descend zones, airspeed on throttle) -> approach (glide slope)
-> flare (sink-rate control) -> rollout -> stopped.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

G = 9.81
RHO = 1.225
DATA = Path(__file__).resolve().parents[2] / "data"


def load_fixed_wing(spec) -> dict:
    """A fixed-wing vehicle dict from a name ('kestrel'), a path, or a dict."""
    if isinstance(spec, dict):
        return spec
    p = Path(spec)
    if not p.suffix:
        p = DATA / "vehicles" / f"{spec}.json"
    v = json.loads(Path(p).read_text())
    if v.get("type") != "fixed_wing":
        raise ValueError(f"{spec} is not a fixed-wing vehicle")
    return v


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ----------------------------------------------------------------------------- gain design
@dataclass
class LoopSpec:
    """Closed-loop targets. Inner loops fast, outer loops separated by bandwidth ratios."""
    wn_roll: float = 7.0
    z_roll: float = 0.85
    wn_pitch: float = 6.0
    z_pitch: float = 0.80
    course_ratio: float = 10.0     # roll bandwidth / course bandwidth
    z_course: float = 0.9
    alt_ratio: float = 14.0        # pitch bandwidth / altitude bandwidth
    z_alt: float = 0.9
    wn_speed: float = 0.8          # airspeed on throttle
    z_speed: float = 1.0
    wn_speed_pitch: float = 0.45   # airspeed on pitch (climb/descend zones)
    z_speed_pitch: float = 1.0


def design_gains(v: dict, Va: float, spec: LoopSpec = LoopSpec()) -> dict:
    """Successive-loop-closure gains at airspeed Va (Beard & McLain sec. 6.1-6.4).

    Surface gains are in radians of deflection; the engine's sign convention is used
    (+aileron rolls right, +elevator pitches nose down, +rudder yaws nose left)."""
    a = v["aero"]
    g = v["geometry"]
    S, b, c = g["S"], g["b"], g["c"]
    m = v["mass"]
    I = np.asarray(v["inertia"], float)
    Jx, Jy, Jz, Jxz = I[0, 0], I[1, 1], I[2, 2], -I[0, 2]
    Va = max(Va, 6.0)
    qbar = 0.5 * RHO * Va ** 2
    Gm = Jx * Jz - Jxz ** 2
    G3, G4 = Jz / Gm, Jxz / Gm
    Cp_p = G3 * a["Clp"] + G4 * a["Cnp"]
    Cp_da = G3 * a["Clda"] + G4 * a["Cnda"]
    # roll: phi'' = -a1 phi' + a2 da
    a_phi1 = -qbar * S * b * Cp_p * b / (2 * Va)
    a_phi2 = qbar * S * b * Cp_da
    wn = spec.wn_roll
    kp_phi = wn ** 2 / a_phi2
    kd_phi = max(0.0, (2 * spec.z_roll * wn - a_phi1) / a_phi2)
    # course from roll
    wn_chi = wn / spec.course_ratio
    kp_chi = 2 * spec.z_course * wn_chi * Va / G
    ki_chi = wn_chi ** 2 * Va / G
    # pitch: theta'' = -a1 theta' - a2 theta + a3 de
    k = qbar * c * S / Jy
    a_th1 = -k * a["Cmq"] * c / (2 * Va)
    a_th2 = -k * a["Cma"]
    a_th3 = k * a["Cmde"]
    # a stiff airframe may already exceed the target: keep the loop's DC gain >= 0.5 (wn^2 >= 2 a_th2)
    wp = max(spec.wn_pitch, math.sqrt(2.0 * max(a_th2, 0.0)))
    kp_th = (wp ** 2 - a_th2) / a_th3
    kd_th = (2 * spec.z_pitch * wp - a_th1) / a_th3
    K_dc = kp_th * a_th3 / (a_th2 + kp_th * a_th3)
    # altitude from pitch
    wn_h = wp / spec.alt_ratio
    kp_h = 2 * spec.z_alt * wn_h / (K_dc * Va)
    ki_h = wn_h ** 2 / (K_dc * Va)
    # airspeed: Va' = -aV1 Va + aV2 dt (+ gravity terms)
    pr = v["propulsion"]
    Sp, Cp, km = pr["S_prop"], pr["C_prop"], pr["k_motor"]
    CL_t = m * G / (qbar * S)
    CD_t = a["CDp"] + CL_t ** 2 / (math.pi * g["e"] * b ** 2 / S)
    dt_trim = v.get("gains", {}).get("trim_throttle", 0.6)
    a_V1 = RHO * Va * S * CD_t / m + RHO * Sp * Cp * Va / m
    a_V2 = RHO * Sp * Cp * km ** 2 * dt_trim / m
    kp_V = (2 * spec.z_speed * spec.wn_speed - a_V1) / a_V2
    ki_V = spec.wn_speed ** 2 / a_V2
    kp_V2 = (a_V1 - 2 * spec.z_speed_pitch * spec.wn_speed_pitch) / (K_dc * G)
    ki_V2 = -spec.wn_speed_pitch ** 2 / (K_dc * G)
    # yaw damper: double the airframe's own yaw damping
    Cnr_dim = qbar * S * b * a["Cnr"] * b / (2 * Va)          # N m per rad/s
    Cndr_dim = qbar * S * b * a["Cndr"]                       # N m per rad
    k_r = abs(Cnr_dim / Cndr_dim)
    return {"Va": Va, "kp_phi": kp_phi, "kd_phi": kd_phi, "kp_chi": kp_chi, "ki_chi": ki_chi,
            "kp_th": kp_th, "kd_th": kd_th, "K_dc": K_dc, "kp_h": kp_h, "ki_h": ki_h,
            "kp_V": kp_V, "ki_V": ki_V, "kp_V2": kp_V2, "ki_V2": ki_V2, "k_r": k_r,
            "a_phi1": a_phi1, "a_phi2": a_phi2, "a_th1": a_th1, "a_th2": a_th2, "a_th3": a_th3,
            "a_V1": a_V1, "a_V2": a_V2}


# ----------------------------------------------------------------------------- mission
@dataclass
class Mission:
    """Runway, route and landing. NED; altitudes are metres above the datum."""
    runway_start: tuple            # (n, e) where the take-off roll starts
    runway_heading_deg: float      # take-off direction
    waypoints: list                # [(n, e, alt)]
    land_heading_deg: float        # landing direction
    touchdown: tuple               # (n, e) aim point
    ground_alt: float              # runway height above datum
    cruise: float = 16.0
    approach_speed: float = 11.5
    glide_deg: float = 4.5
    final_length: float = 650.0
    survey: list = field(default_factory=list)   # indices of waypoints that are survey legs (for plots)
    launch: str = "runway"         # "runway" (take-off roll), "hand" (thrown: starts in climb-out) or
                                   # "air" (already wing-borne, e.g. after a VTOL transition: starts on the route)

    def final_entry(self):
        h = math.radians(self.land_heading_deg)
        n, e = self.touchdown
        L = self.final_length
        return (n - L * math.cos(h), e - L * math.sin(h),
                self.ground_alt + L * math.tan(math.radians(self.glide_deg)))


# ----------------------------------------------------------------------------- pilot
class FixedWingPilot:
    PHASES = ("roll", "rotate", "climbout", "mission", "approach", "flare", "rollout", "stopped")

    def __init__(self, vehicle, mission: Mission, spec: LoopSpec = LoopSpec(), dt: float = 0.01):
        self.v = load_fixed_wing(vehicle)
        self.m = mission
        self.spec = spec
        self.dt = dt
        self.maxdef = math.radians(self.v.get("max_deflection_deg", 25))
        gains = self.v.get("gains", {})
        self.de_trim = gains.get("trim_elevator", 0.0) * self.maxdef
        self.dt_trim = gains.get("trim_throttle", 0.6)
        d = self.v.get("design", {})
        self.Vs = d.get("stall_speed") or math.sqrt(2 * self.v["mass"] * G / (RHO * self.v["geometry"]["S"] * 1.3))
        self.Vr = 1.45 * self.Vs
        self.max_ground_pitch = math.radians(self.v.get("contact", {}).get("max_ground_pitch_deg", 12))
        self.phase = {"hand": "climbout", "air": "mission"}.get(mission.launch, "roll")
        self._air_start = mission.launch == "air"
        self.t_phase = 0.0
        self.t = 0.0
        # route: [climb-out point] + mission waypoints + final-approach entry + touchdown; corners are
        # flown as fillets (circular arcs) sized to the turn radius at the bank limit
        n0, e0 = mission.runway_start
        self.route = ([np.array([n0, e0, mission.ground_alt])] + [np.array(w, float) for w in mission.waypoints] +
                      [np.array(mission.final_entry()), np.array([*mission.touchdown, mission.ground_alt])])
        self.k = 1                      # index of the waypoint the current segment leads to
        self.seg_state = "line"
        self.max_bank = math.radians(32)
        self.last_air_vz = 0.0
        self.zone = "hold"
        self.i_chi = self.i_h = self.i_V = self.i_V2 = 0.0
        self.cmd = {}
        self.done = False
        self.touchdown_vz = None
        # external guidance (e.g. a surveillance tracker): while set and in the mission phase the pilot
        # flies {"chi_c": course, "h_c": altitude above datum, "Va_c": airspeed, "phi_ff": bank
        # feed-forward, "max_bank_deg": limit} instead of the route; return_home() resumes the route
        self.guide = None

    def return_home(self, pos):
        """Leave external guidance: fly from here to the final-approach entry and land."""
        self.guide = None
        self.route = [np.asarray(pos, float).copy(), self.route[-2], self.route[-1]]
        self.k = 1
        self.seg_state = "line"
        if self.phase not in ("mission",):
            self._set_phase("mission")

    # -- helpers
    def _set_phase(self, p):
        if p != self.phase:
            self.phase = p
            self.t_phase = 0.0

    def _surfaces(self, da, de, dr, thr):
        md = self.maxdef
        return [float(np.clip(thr, 0, 1)), float(np.clip(da / md, -1, 1)), float(np.clip(de / md, -1, 1)),
                float(np.clip(dr / md, -1, 1))]

    def _roll_loop(self, g, phi_c, phi, p):
        return g["kp_phi"] * (phi_c - phi) - g["kd_phi"] * p

    def _pitch_loop(self, g, th_c, th, q):
        return g["kp_th"] * (th_c - th) - g["kd_th"] * q + self.de_trim

    def _course(self, g, chi_c, chi, max_bank_deg=35.0, integrate=True, phi_ff=0.0):
        err = wrap(chi_c - chi)
        if integrate and abs(err) < math.radians(15):
            self.i_chi = float(np.clip(self.i_chi + err * self.dt, -0.3, 0.3))
        lim = math.radians(max_bank_deg)
        return float(np.clip(phi_ff + g["kp_chi"] * err + g["ki_chi"] * self.i_chi, -lim, lim))

    def _orbit(self, c, R, lam, pos, chi, k_orbit=2.5):
        """Orbit following (Beard 10.2): lam = +1 clockwise (right turn), -1 counter-clockwise."""
        d = math.hypot(pos[0] - c[0], pos[1] - c[1])
        ph = math.atan2(pos[1] - c[1], pos[0] - c[0])
        while ph - chi < -math.pi:
            ph += 2 * math.pi
        while ph - chi > math.pi:
            ph -= 2 * math.pi
        return ph + lam * (math.pi / 2 + math.atan(k_orbit * (d - R) / R))

    def _fillet(self, i, Va):
        """Fillet geometry at route corner i: (R, centre, lam, z_in, z_out, q_in, q_out) or None if straight."""
        P = self.route
        a, w, b = P[i - 1][:2], P[i][:2], P[i + 1][:2]
        q_in = (w - a) / np.linalg.norm(w - a)
        q_out = (b - w) / np.linalg.norm(b - w)
        rho = math.acos(float(np.clip(-q_in @ q_out, -1, 1)))
        if rho > math.radians(175):
            return None
        R = Va ** 2 / (G * math.tan(self.max_bank * 0.85))
        lim = 0.48 * min(np.linalg.norm(w - a), np.linalg.norm(b - w)) * math.tan(rho / 2)
        R = min(R, lim)
        c = w - (R / math.sin(rho / 2)) * (q_in - q_out) / np.linalg.norm(q_in - q_out)
        lam = 1.0 if (q_in[0] * q_out[1] - q_in[1] * q_out[0]) > 0 else -1.0
        tdist = R / math.tan(rho / 2)
        return R, c, lam, w - tdist * q_in, w + tdist * q_out, q_in, q_out

    def _line(self, a, b, pos, chi_inf=math.radians(60), k_path=0.025):
        """Straight-line path following (Beard 10.1): commanded course toward line a->b."""
        q = b[:2] - a[:2]
        chi_q = math.atan2(q[1], q[0])
        e_py = -math.sin(chi_q) * (pos[0] - a[0]) + math.cos(chi_q) * (pos[1] - a[1])
        return chi_q - chi_inf * (2 / math.pi) * math.atan(k_path * e_py), e_py

    def _alt_speed(self, g, h_c, h, Va_c, Va, phi):
        """Altitude/airspeed with climb, hold and descend zones. Returns (theta_c, throttle)."""
        err = h_c - h
        turn = (1 / max(0.5, math.cos(phi)) - 1) * 0.12            # extra pitch to hold lift in banks
        th_now = self._theta
        # zone switches are bumpless: the new loop's integrator starts where the pitch command is now
        if self.zone == "hold" and abs(err) > 22:
            self.zone = "climb" if err > 0 else "descend"
            bias = math.radians(9 if self.zone == "climb" else -4)
            self.i_V2 = float(np.clip((th_now - bias - g["kp_V2"] * (Va_c - Va) - turn) / g["ki_V2"], -15, 15))
        elif self.zone == "climb" and err < 12 or self.zone == "descend" and err > -12:
            self.zone = "hold"
            self.i_h = float(np.clip((th_now - g["kp_h"] * err - turn) / g["ki_h"], -40, 40))
        if self.zone == "hold":
            self.i_h = float(np.clip(self.i_h + err * self.dt, -40, 40))
            th_c = g["kp_h"] * err + g["ki_h"] * self.i_h + turn
            self.i_V = float(np.clip(self.i_V + (Va_c - Va) * self.dt, -10, 10))
            thr = self.dt_trim + g["kp_V"] * (Va_c - Va) + g["ki_V"] * self.i_V
        else:
            bias = math.radians(9 if self.zone == "climb" else -4)
            self.i_V2 = float(np.clip(self.i_V2 + (Va_c - Va) * self.dt, -15, 15))
            th_c = bias + g["kp_V2"] * (Va_c - Va) + g["ki_V2"] * self.i_V2 + turn
            thr = 1.0 if self.zone == "climb" else 0.15
        return float(np.clip(th_c, math.radians(-12), math.radians(12))), thr

    # -- main step
    def update(self, st, sim=None):
        self.t += self.dt
        self.t_phase += self.dt
        pos = np.asarray(st["position"], float)
        vel = np.asarray(st["velocity"], float)
        phi, th, psi = (float(x) for x in st["euler"])
        p, q, r = (float(x) for x in st["omega"])
        Va = float(st["airspeed"])
        self._theta = th
        h = -pos[2]
        agl = float(st["agl"])
        chi = math.atan2(vel[1], vel[0]) if np.hypot(vel[0], vel[1]) > 3 else psi
        g = design_gains(self.v, max(Va, self.Vr), self.spec)
        m = self.m
        if self._air_start:                                     # start the first leg where the hand-over happened
            self._air_start = False
            self.route[0] = pos.copy()
        hdg_to = math.radians(m.runway_heading_deg)
        da = de = dr = 0.0
        thr = 0.0
        th_c = phi_c = 0.0
        chi_c = chi

        if self.phase in ("roll", "rotate"):
            thr = min(1.0, self.t_phase / 1.5) if self.phase == "roll" else 1.0
            # hold the centreline with rudder (heading + cross-track), wings level
            chi_c, e_py = self._line(self.route[0], self.route[0] + 100 * np.array([math.cos(hdg_to), math.sin(hdg_to), 0]), pos,
                                     chi_inf=math.radians(10), k_path=0.1)
            dr = -1.5 * wrap(chi_c - psi) + g["k_r"] * r
            da = self._roll_loop(g, 0.0, phi, p)
            if self.phase == "roll":
                de = self.de_trim
                if Va >= self.Vr:
                    self._set_phase("rotate")
            else:
                th_c = min(self.max_ground_pitch - math.radians(2), math.radians(10))
                de = self._pitch_loop(g, th_c, th, q)
                if not st["on_ground"] and agl > 1.0:
                    self._set_phase("climbout")
        elif self.phase == "climbout":
            thr = 1.0
            chi_c = hdg_to
            phi_c = self._course(g, chi_c, chi, max_bank_deg=10)
            self.i_V2 = float(np.clip(self.i_V2 + (m.cruise - Va) * self.dt, -15, 15))
            th_c = float(np.clip(math.radians(10) + g["kp_V2"] * (m.cruise - Va) + g["ki_V2"] * self.i_V2,
                                 math.radians(4), math.radians(15)))
            da = self._roll_loop(g, phi_c, phi, p)
            de = self._pitch_loop(g, th_c, th, q)
            dr = g["k_r"] * r
            if agl > 25:
                self.zone = "climb"
                bias = math.radians(9)
                self.i_V2 = float(np.clip((th - bias - g["kp_V2"] * (m.cruise - Va)) / g["ki_V2"], -15, 15))
                self.route[0] = pos.copy()
                self._set_phase("mission")
        elif self.phase == "mission" and self.guide is not None:
            gd = self.guide
            chi_c = gd["chi_c"]
            phi_c = self._course(g, chi_c, chi, max_bank_deg=gd.get("max_bank_deg", math.degrees(self.max_bank)),
                                 phi_ff=gd.get("phi_ff", 0.0), integrate=gd.get("integrate", True))
            if "phi_c" in gd:                                    # direct bank command (learned policies)
                phi_c = float(np.clip(gd["phi_c"], -self.max_bank, self.max_bank))
            th_c, thr = self._alt_speed(g, gd["h_c"], h, gd.get("Va_c", m.cruise), Va, phi)
            da = self._roll_loop(g, phi_c, phi, p)
            de = self._pitch_loop(g, th_c, th, q)
            dr = g["k_r"] * r
        elif self.phase == "mission":
            P = self.route
            i = self.k
            tgt = P[i]
            phi_ff = 0.0
            fil = self._fillet(i, max(Va, m.cruise)) if i + 1 < len(P) else None
            if self.seg_state == "line":
                chi_c, e_py = self._line(P[i - 1], tgt, pos)
                if fil is None:
                    seg = tgt[:2] - P[i - 1][:2]
                    if np.dot(pos[:2] - tgt[:2], seg) >= 0:
                        self.k += 1
                elif np.dot(pos[:2] - fil[3], fil[5]) >= 0:
                    self.seg_state = "orbit"
            if self.seg_state == "orbit":
                R, c, lam, z_in, z_out, q_in, q_out = fil
                chi_c = self._orbit(c, R, lam, pos, chi)
                phi_ff = lam * math.atan(Va ** 2 / (G * R))
                tgt = P[i + 1]                                   # already aim for the next leg's height
                if np.dot(pos[:2] - z_out, q_out) >= 0:
                    self.seg_state = "line"
                    self.k += 1
            phi_c = self._course(g, chi_c, chi, max_bank_deg=math.degrees(self.max_bank), phi_ff=phi_ff,
                                 integrate=self.seg_state == "line")
            th_c, thr = self._alt_speed(g, tgt[2], h, m.cruise, Va, phi)
            da = self._roll_loop(g, phi_c, phi, p)
            de = self._pitch_loop(g, th_c, th, q)
            dr = g["k_r"] * r
            if self.k >= len(P) - 1:                             # on the final-approach line
                self._set_phase("approach")
        elif self.phase == "approach":
            hl = math.radians(m.land_heading_deg)
            td = np.array([m.touchdown[0], m.touchdown[1], m.ground_alt])
            fe = np.array(m.final_entry())
            chi_c, e_py = self._line(fe, td, pos, chi_inf=math.radians(45), k_path=0.04)
            along = np.dot(td[:2] - pos[:2], [math.cos(hl), math.sin(hl)])        # distance to go
            h_gs = m.ground_alt + max(0.0, along) * math.tan(math.radians(m.glide_deg))
            phi_c = self._course(g, chi_c, chi, max_bank_deg=20 if agl > 15 else 6)
            self.zone = "hold"
            th_c, thr = self._alt_speed(g, h_gs, h, m.approach_speed, Va, phi)
            da = self._roll_loop(g, phi_c, phi, p)
            de = self._pitch_loop(g, th_c, th, q)
            dr = g["k_r"] * r
            if agl < 3.5:
                self._set_phase("flare")
                self.th_flare0 = th
        elif self.phase == "flare":
            hl = math.radians(m.land_heading_deg)
            td = np.array([m.touchdown[0], m.touchdown[1]])
            chi_c, e_py = self._line(td - 50 * np.array([math.cos(hl), math.sin(hl)]), td, pos,
                                     chi_inf=math.radians(10), k_path=0.05)
            phi_c = self._course(g, chi_c, chi, max_bank_deg=4, integrate=False)
            hdot = -vel[2]
            hdot_des = -max(0.25, 0.35 * agl)
            th_c = float(np.clip(math.radians(1.5) + math.radians(7) * (hdot_des - hdot),
                                 math.radians(-2), self.max_ground_pitch - math.radians(2)))
            thr = 0.0
            da = self._roll_loop(g, phi_c, phi, p)
            de = self._pitch_loop(g, th_c, th, q)
            dr = g["k_r"] * r - 0.8 * wrap(hl - psi)
            if st["on_ground"]:
                self.touchdown_vz = self.last_air_vz
                self._set_phase("rollout")
            else:
                self.last_air_vz = float(vel[2])
        elif self.phase == "rollout":
            hl = math.radians(m.land_heading_deg)
            thr = 0.0
            da = self._roll_loop(g, 0.0, phi, p)
            de = self._pitch_loop(g, math.radians(2), th, q) if Va > 6 else self.de_trim
            dr = -1.5 * wrap(hl - psi) + g["k_r"] * r
            if np.hypot(vel[0], vel[1]) < 0.6 or self.t_phase > 60:
                self._set_phase("stopped")
                self.done = True
        else:
            self.done = True

        u = self._surfaces(da, de, dr, thr)
        self.cmd = {"phase": self.phase, "zone": self.zone, "wp": self.k, "seg": self.seg_state, "chi_c": chi_c, "phi_c": phi_c,
                    "theta_c": th_c, "throttle": u[0], "aileron": u[1], "elevator": u[2], "rudder": u[3]}
        return u


# ----------------------------------------------------------------------------- mesh renderer
def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def euler_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


def _rodrigues(axis, ang):
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


class AirframeMesh:
    """Draws the CAD mesh (body FRD, about the CG) into a camera image, with live control
    surfaces and a spinning-prop disc. Painter's algorithm with flat sun shading."""

    def __init__(self, npz_path, max_deflection_deg=25.0):
        d = np.load(npz_path)
        self.V = d["vertices"].astype(float)
        self.F = d["faces"]
        self.C = d["colors"].astype(float)
        self.P = d["part"]
        self.names = [str(n) for n in d["part_names"]]
        self.hinges = {k: np.array(v) for k, v in json.loads(str(d["hinges"])).items()}
        self.maxdef = math.radians(max_deflection_deg)
        self.vmask = {}
        for i, n in enumerate(self.names):
            fs = self.F[self.P == i]
            if len(fs):
                self.vmask[n] = np.unique(fs)
        # which way each surface turns for a positive command (engine convention)
        # a part moves about the hinge of its group: "aileron2_R" -> "aileron_R"
        self.group = {n: re.sub(r"\d", "", n) for n in self.vmask if re.sub(r"\d", "", n) in self.hinges}
        self.sense = {}
        for n, gk in self.group.items():
            h0, h1 = self.hinges[gk]
            te = self.V[self.vmask[n]].mean(0)
            Rp = _rodrigues(h1 - h0, 0.1)
            moved = (Rp @ (te - h0)) + h0 - te
            if n.startswith("ruddervator"):      # V-tail mixer: elevator (TE down, +z) and rudder (TE right, +y)
                self.sense[n] = (1 if moved[2] > 0 else -1, 1 if moved[1] > 0 else -1)
            elif n.startswith("aileron"):          # +cmd rolls right: right TE up (-z), left TE down
                want = -1 if n.endswith("R") else 1
                self.sense[n] = 1 if np.sign(moved[2]) == want else -1
            elif n.startswith("elevator"):       # +cmd nose down: TE down (+z)
                self.sense[n] = 1 if moved[2] > 0 else -1
            else:                                # rudder: +cmd yaws left: TE to the right (+y)
                self.sense[n] = 1 if moved[1] > 0 else -1
        # quadplane lift rotors (parts "lift_prop_*"): drawn as discs when spinning, as a parked
        # two-blade prop along the boom when stopped
        self.lift = []
        for n in self.vmask:
            if n.startswith("lift_prop"):
                pv = self.V[self.vmask[n]]
                c = pv.mean(0)
                self.lift.append((self.names.index(n), c, float(np.max(np.linalg.norm(pv[:, :2] - c[:2], axis=1)))))
        self.prop_r = None
        if "prop" in self.vmask:
            pv = self.V[self.vmask["prop"]]
            self.prop_c = pv.mean(0)
            self.prop_r = float(np.max(np.linalg.norm(pv[:, 1:] - self.prop_c[1:], axis=1)))

    def posed_vertices(self, act):
        V = self.V.copy()
        cmds = {"aileron": act[1], "elevator": act[2], "rudder": act[3]}
        for n, gk in self.group.items():
            idx = self.vmask[n]
            h0, h1 = self.hinges[gk]
            kind = re.sub(r"\d", "", n.split("_")[0])
            if kind == "ruddervator":
                se, sr = self.sense[n]
                ang = float(np.clip(se * act[2] + sr * act[3], -1, 1)) * self.maxdef
            else:
                ang = self.sense[n] * cmds[kind] * self.maxdef
            R = _rodrigues(h1 - h0, ang)
            V[idx] = (V[idx] - h0) @ R.T + h0
        return V

    def draw(self, img, cam_p, cam_q, W, H, hfov_deg, pos, quat, act, sun=(-0.35, 0.45, -0.82), lift=0.0):
        import cv2
        f = W / 2 / math.tan(math.radians(hfov_deg) / 2)
        Rb = quat_to_R(quat)                # body -> NED
        Rc = quat_to_R(cam_q)               # camera(FRD) -> NED
        Vb = self.posed_vertices(act)
        Vw = Vb @ Rb.T + pos
        Vc = (Vw - cam_p) @ Rc               # NED -> camera
        x = Vc[:, 0]
        if np.max(x) < 0.3:
            return
        skip = self.names.index("prop") if (act[0] > 0.05 and "prop" in self.names) else -1
        hide = np.isin(self.P, [skip] + [i for i, _, _ in self.lift])
        F, C = self.F[~hide], self.C[~hide]
        tri = Vc[F]                                       # (n, 3, 3)
        depth = tri[:, :, 0].mean(1)
        keep = np.all(tri[:, :, 0] > 0.2, axis=1)
        nrm = np.cross(Vw[F[:, 1]] - Vw[F[:, 0]], Vw[F[:, 2]] - Vw[F[:, 0]])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        cen = Vw[F].mean(1)
        facing = np.einsum("ij,ij->i", nrm, cen - cam_p) < 0
        keep &= facing
        s = np.asarray(sun, float)
        s /= np.linalg.norm(s)
        lam = np.clip(-(nrm @ s), 0, 1)
        shade = 0.42 + 0.58 * lam
        u = W / 2 + f * tri[:, :, 1] / tri[:, :, 0]
        v = H / 2 + f * tri[:, :, 2] / tri[:, :, 0]
        order = np.argsort(-depth[keep])
        uv = np.stack([u, v], -1)[keep][order]
        col = (C[keep][order] * shade[keep][order, None])[:, ::-1]      # RGB -> BGR
        pts = np.round(uv * 4).astype(np.int32)
        for k in range(len(pts)):
            cv2.fillConvexPoly(img, pts[k], tuple(float(c) for c in col[k]), cv2.LINE_AA, shift=2)
        for _, c, r in self.lift:                        # lift rotors
            if lift > 0.05:
                ang = np.linspace(0, 2 * math.pi, 32)
                ring = np.c_[c[0] + r * np.cos(ang), c[1] + r * np.sin(ang), np.full_like(ang, c[2])]
            else:
                w = 0.09 * r
                ring = np.array([[c[0] + r, c[1] - w, c[2]], [c[0] + r, c[1] + w, c[2]],
                                 [c[0] - r, c[1] + w, c[2]], [c[0] - r, c[1] - w, c[2]]])
            rc = ((ring @ Rb.T + pos) - cam_p) @ Rc
            if np.all(rc[:, 0] > 0.2):
                poly = np.c_[W / 2 + f * rc[:, 1] / rc[:, 0], H / 2 + f * rc[:, 2] / rc[:, 0]].astype(np.int32)
                if lift > 0.05:
                    over = img.copy()
                    cv2.fillPoly(over, [poly], (40, 40, 40), cv2.LINE_AA)
                    cv2.addWeighted(over, 0.3, img, 0.7, 0, img)
                else:
                    cv2.fillPoly(img, [poly], (30, 30, 30), cv2.LINE_AA)
        if skip >= 0 and self.prop_r:                    # translucent prop disc
            ang = np.linspace(0, 2 * math.pi, 40)
            ring = np.c_[np.full_like(ang, self.prop_c[0]), self.prop_c[1] + self.prop_r * np.cos(ang),
                         self.prop_c[2] + self.prop_r * np.sin(ang)]
            rc = ((ring @ Rb.T + pos) - cam_p) @ Rc
            if np.all(rc[:, 0] > 0.2):
                poly = np.c_[W / 2 + f * rc[:, 1] / rc[:, 0], H / 2 + f * rc[:, 2] / rc[:, 0]].astype(np.int32)
                over = img.copy()
                cv2.fillPoly(over, [poly], (40, 40, 40), cv2.LINE_AA)
                cv2.addWeighted(over, 0.28, img, 0.72, 0, img)
