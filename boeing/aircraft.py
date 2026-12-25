"""Boeing 767-200 flight model: rigid body, 6 degrees of freedom, over a flat, still Earth.

What is real and what is estimated
  Published: wing, tail and overall dimensions, engine thrust class (CF6-80A, 48 000 lbf), weights, ceiling and speed limits.
  Estimated here: every aerodynamic coefficient and the inertias. Boeing does not publish them. Lift slopes use the standard
  swept-wing formula with compressibility, tail terms use tail volumes, inertias use typical jet-transport radii of gyration.
  It flies like a large twin jet. It is not a certified or Boeing-validated model: never use it for a real aeroplane.
Not modelled: landing gear and ground roll, icing, flexible structure, individual spoilers, hydraulics, stick feel.

Body axes: x forward, y right, z down. World: north, east, down. SI units and radians inside.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from aerostudio.atmosphere import isa

G = 9.80665
KT, FT = 0.514444, 0.3048
# published geometry (767-200)
S, B, TAPER, SWEEP = 283.3, 47.57, 0.207, math.radians(31.5)
SH, AH, SV = 77.7, 4.46, 46.1
LH, LV = 22.0, 20.5                              # tail arms (estimated from the 3-view and the 3D model)
AR = B * B / S
CBAR = 2 / 3 * (2 * S / (B * (1 + TAPER))) * (1 + TAPER + TAPER ** 2) / (1 + TAPER)
OEW, MTOW, FUEL_MAX = 80_100.0, 142_900.0, 50_000.0
T_SL = 213_500.0                                 # N per engine, sea level static
Y_ENG, Z_ENG = 7.9, 1.9
VMO_KT, MMO = 360.0, 0.86
FLAPS = (0, 1, 5, 15, 20, 25, 30)
# control travel (rad) and actuator rates (rad/s)
AIL_MAX, ELE_MAX, RUD_MAX = math.radians(20), math.radians(25), math.radians(26)
STAB_MIN, STAB_MAX = math.radians(-11), math.radians(2)            # leading edge up positive
AIL_RATE, ELE_RATE, RUD_RATE = math.radians(45), math.radians(40), math.radians(40)
STAB_RATE, FLAP_RATE, SPEEDBRAKE_RATE = math.radians(0.4), 1.5, 0.5

VH, VV = SH * LH / (S * CBAR), SV * LV / (S * B)
TAN_HALF = math.tan(SWEEP) - (1 - TAPER) / (AR * (1 + TAPER))


def lift_slope(ar, tan_half, mach):
    m = min(mach, 0.88)
    return 2 * math.pi * ar / (2 + math.sqrt(4 + (ar / 0.95) ** 2 * (1 - m * m + tan_half ** 2)))


def cas_from(p, qc):
    """Calibrated airspeed (m/s) from impact pressure."""
    return 340.294 * math.sqrt(5 * ((max(qc, 0.0) / 101325 + 1) ** (2 / 7) - 1))


def tas_from_cas(cas, air):
    qc = 101325 * ((1 + 0.2 * (cas / 340.294) ** 2) ** 3.5 - 1)
    return air.a * math.sqrt(5 * ((qc / air.p + 1) ** (2 / 7) - 1))


def _toward(x, target, step):
    return x + max(-step, min(step, target - x))


def _finite(x, lo, hi):
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("flight software sent a command that is not a finite number")
    return max(lo, min(hi, x))


@dataclass
class Commands:
    """What flight software sends, 50 times a second. Positive aileron rolls right, elevator pitches up, rudder yaws right."""
    aileron: float = 0.0                         # -1 .. 1 of full travel
    elevator: float = 0.0
    rudder: float = 0.0
    trim: float = 0.0                            # -1 .. 1 of the stabilizer motor's rate; positive trims nose up
    throttle: tuple = (0.5, 0.5)                 # left, right: 0 .. 1
    flaps: float = 0.0                           # degrees: 0, 1, 5, 15, 20, 25, 30
    speedbrake: float = 0.0                      # 0 .. 1


@dataclass
class B767:
    alt_ft: float = 35000.0
    cas_kt: float = 270.0
    heading_deg: float = 0.0
    mass: float = 120_000.0
    turbulence: float = 0.0                      # rms gust, m/s
    wind: tuple = (0.0, 0.0)                     # m/s toward north, east
    seed: int = 1
    faults: set = field(default_factory=set)     # see FAULTS

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self.t, self.fuel = 0.0, min(20_000.0, max(self.mass - OEW, 1000.0))
        self.pos = [0.0, 0.0, -self.alt_ft * FT]
        self.w = [0.0, 0.0, 0.0]
        self.ail = self.ele = self.rud = self.speedbrake = self.flaps = 0.0
        self.stab, self.gust = 0.0, [0.0, 0.0, 0.0]
        self.crashed, self.ny, self.nz, self.alpha, self.beta = "", 0.0, 1.0, 0.0, 0.0
        self._frozen = {}
        self._trim()

    def _trim(self):
        """Start in balance: find the angle of attack, stabilizer and thrust for level flight."""
        air = isa(-self.pos[2])
        V = tas_from_cas(self.cas_kt * KT, air)
        a, st, T = 0.04, 0.0, 60_000.0
        yaw = math.radians(self.heading_deg)
        for _ in range(60):
            self.stab = st
            self.vel = [V * math.cos(a), 0.0, V * math.sin(a)]
            F, M = self._aero(air, V, a, 0.0)
            fx, fz = F[0] + T, F[2]
            up = -fz * math.cos(a) + fx * math.sin(a)
            along = fx * math.cos(a) + fz * math.sin(a)
            q = 0.5 * air.rho * V * V
            a += (self.mass * G - up) / (q * S * 5.0)
            T -= along
            st += (M[1] + T * Z_ENG) / (q * S * CBAR * 3.2)
        if not (STAB_MIN < st < STAB_MAX and 0 < T < 2 * self.max_thrust(air, V / air.a)):
            raise ValueError(f"cannot fly level at {self.alt_ft:.0f} ft, {self.cas_kt:.0f} kt, {self.mass:.0f} kg")
        self.n1 = [T / 2 / self.max_thrust(air, V / air.a)] * 2
        cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(a / 2), math.sin(a / 2)
        self.q = [cy * cp, -sy * sp, cy * sp, sy * cp]
        self.vel = [V * math.cos(a), 0.0, V * math.sin(a)]
        R = self.R()
        for i in range(3):                                      # vel is relative to the ground: add the wind
            self.vel[i] += R[0][i] * self.wind[0] + R[1][i] * self.wind[1]
        self.trim_throttle, self.alpha = self.n1[0], a

    # ------------------------------------------------------------------ physics
    def R(self):
        w, x, y, z = self.q
        return ((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
                (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
                (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))

    @staticmethod
    def max_thrust(air, mach):
        return T_SL * (air.rho / 1.225) ** 0.75 * (1 - 0.5 * min(mach, 0.9))

    def _aero(self, air, V, a, b):
        M = V / air.a
        q = 0.5 * air.rho * V * V
        p_, q_, r_ = self.w[0] * B / (2 * V), self.w[1] * CBAR / (2 * V), self.w[2] * B / (2 * V)
        aw, ah = lift_slope(AR, TAN_HALF, M), 0.95 * lift_slope(AH, 0.5, M)
        down = 2 * aw / (math.pi * AR)                          # tail downwash per rad
        f = (self.flaps / 30) ** 0.7 if self.flaps > 0 else 0.0
        cla = aw + ah * SH / S * (1 - down)
        cl0, clmax = 0.15 + 0.95 * f, 1.45 + 1.1 * f - 0.6 * max(M - 0.4, 0.0) - 0.25 * self.speedbrake
        lin = cl0 + cla * a
        amax = (clmax - cl0) / cla
        stalled = max(a - amax, 0.0)
        CL = max(lin, -0.9) if not stalled else clmax * max(1 - 1.5 * stalled, 0.5)
        CL += ah * SH / S * (self.stab - 0.45 * self.ele) - 0.12 * self.speedbrake
        mcr = 0.72 - 0.1 * (CL - 0.5)
        CD = (0.0165 + 0.0486 * CL * CL + 20 * max(M - mcr, 0.0) ** 4 + 0.075 * f + 0.045 * self.speedbrake
              + 1.5 * stalled + 0.3 * b * b)
        # the q term includes the lag of the downwash (Cm alpha-dot), which acts almost like pitch damping
        Cm = (0.02 - 0.12 * f + (0.75 - ah * (1 - down) * VH) * a - ah * VH * (self.stab - 0.45 * self.ele)
              - 2.2 * ah * VH * LH / CBAR * (1 + down) * q_ - 0.8 * stalled)
        CY = -0.75 * b - 0.20 * self.rud
        soft = 1 / (1 + q / 15_000)                             # wing twist and outboard-aileron lock-out at speed
        Cl = -(0.10 + 0.12 * CL) * b - 0.42 * p_ + (0.07 + 0.25 * CL) * r_ + 0.07 * soft * self.ail * (1 - min(3 * stalled, 0.7)) - 0.01 * self.rud
        Cn = 0.13 * b - (0.02 + 0.05 * CL) * p_ - 0.17 * r_ - 0.005 * self.ail + 0.087 * self.rud
        ca, sa = math.cos(a), math.sin(a)
        qS = q * S
        return ((-CD * ca + CL * sa) * qS, CY * qS, (-CD * sa - CL * ca) * qS), (Cl * qS * B, Cm * qS * CBAR, Cn * qS * B)

    def step(self, c: Commands, dt=0.01):
        if self.crashed:
            return
        # actuators
        self.ail = _toward(self.ail, _finite(c.aileron, -1, 1) * AIL_MAX, AIL_RATE * dt)
        self.ele = _toward(self.ele, _finite(c.elevator, -1, 1) * ELE_MAX, ELE_RATE * dt)
        self.rud = _toward(self.rud, _finite(c.rudder, -1, 1) * RUD_MAX, RUD_RATE * dt)
        self.stab = max(STAB_MIN, min(STAB_MAX, self.stab - _finite(c.trim, -1, 1) * STAB_RATE * dt))
        self.flaps = _toward(self.flaps, _finite(c.flaps, 0, 30), FLAP_RATE * dt)
        self.speedbrake = _toward(self.speedbrake, _finite(c.speedbrake, 0, 1), SPEEDBRAKE_RATE * dt)
        R, air = self.R(), isa(max(-self.pos[2], -500.0))
        # air-relative velocity with wind and first-order gusts
        Vg = max(math.sqrt(sum(v * v for v in self.vel)), 1.0)
        k = Vg / 530.0 * dt
        for i in range(3):
            self.gust[i] += -k * self.gust[i] + self.turbulence * math.sqrt(2 * k) * self.rng.gauss(0, 1)
        u, v, w = (self.vel[i] - R[0][i] * self.wind[0] - R[1][i] * self.wind[1] - self.gust[i] for i in range(3))
        V = max(math.sqrt(u * u + v * v + w * w), 20.0)
        a, b = math.atan2(w, u), math.asin(max(-1, min(1, v / V)))
        F, M = self._aero(air, V, a, b)
        # engines: thrust follows the lever slowly, slower still near idle
        T, tmax = [0.0, 0.0], self.max_thrust(air, V / air.a)
        for i, name in enumerate(("engine_left", "engine_right")):
            dead = name in self.faults or self.fuel <= 0
            want = 0.0 if dead else 0.05 + 0.95 * _finite(c.throttle[i], 0, 1)
            self.n1[i] += (want - self.n1[i]) * dt / (1.2 + 2.5 * max(0.4 - self.n1[i], 0.0))
            T[i] = self.n1[i] * tmax - (0.02 * 0.5 * air.rho * V * V * 4.0 if dead else 0.0)
        burn = sum(max(x, 0.0) for x in T) * 1.7e-5 * dt        # kg: 0.6 lb/lbf/h
        self.fuel, self.mass = max(self.fuel - burn, 0.0), self.mass - min(burn, self.fuel)
        m = self.mass
        Ix, Iy, Iz = m * (B * 0.248 / 2) ** 2, m * (48.5 * 0.338 / 2) ** 2, m * ((B + 48.5) / 2 * 0.458 / 2) ** 2
        X, Y, Z = F[0] + T[0] + T[1], F[1], F[2]
        L, Mm, N = M[0], M[1] + (T[0] + T[1]) * Z_ENG, M[2] + (T[0] - T[1]) * Y_ENG
        p, q, r = self.w
        ax, ay, az = X / m, Y / m, Z / m
        self.ny, self.nz, self.alpha, self.beta = ay / G, -az / G, a, b
        self.w = [p + (L + (Iy - Iz) * q * r) / Ix * dt, q + (Mm + (Iz - Ix) * p * r) / Iy * dt, r + (N + (Ix - Iy) * p * q) / Iz * dt]
        p, q, r = self.w
        U, Vb, W = self.vel
        self.vel = [U + (ax + R[2][0] * G + r * Vb - q * W) * dt, Vb + (ay + R[2][1] * G + p * W - r * U) * dt,
                    W + (az + R[2][2] * G + q * U - p * Vb) * dt]
        q0, q1, q2, q3 = self.q
        h = dt / 2
        Q = [q0 - h * (p * q1 + q * q2 + r * q3), q1 + h * (p * q0 + r * q2 - q * q3),
             q2 + h * (q * q0 - r * q1 + p * q3), q3 + h * (r * q0 + q * q1 - p * q2)]
        n = math.sqrt(sum(x * x for x in Q))
        self.q = [x / n for x in Q]
        R = self.R()
        for i in range(3):
            self.pos[i] += sum(R[i][j] * self.vel[j] for j in range(3)) * dt
        self.t += dt
        self._air = (air, V)
        if -self.pos[2] <= 0:
            self.crashed = "hit the ground"
        elif not -2.5 < self.nz < 4.5:
            self.crashed = f"broke up at {self.nz:.1f} g"

    # ------------------------------------------------------------------ outputs
    def euler(self):
        R = self.R()
        return math.atan2(R[2][1], R[2][2]), -math.asin(max(-1, min(1, R[2][0]))), math.atan2(R[1][0], R[0][0])

    def truth(self):
        """The exact state, for the display and the checks. Flight software only gets sensors()."""
        air, V = getattr(self, "_air", None) or (isa(-self.pos[2]), tas_from_cas(self.cas_kt * KT, isa(-self.pos[2])))
        roll, pitch, yaw = self.euler()
        R = self.R()
        vn, ve, vd = (sum(R[i][j] * self.vel[j] for j in range(3)) for i in range(3))
        cas = cas_from(air.p, air.p * ((1 + 0.2 * (V / air.a) ** 2) ** 3.5 - 1))
        return {"t": self.t, "alt_ft": -self.pos[2] / FT, "cas_kt": cas / KT, "tas_kt": V / KT, "mach": V / air.a,
                "vs_fpm": -vd / FT * 60, "roll_deg": math.degrees(roll), "pitch_deg": math.degrees(pitch),
                "heading_deg": math.degrees(yaw) % 360, "aoa_deg": math.degrees(self.alpha), "beta_deg": math.degrees(self.beta),
                "ny": self.ny, "nz": self.nz, "n1": list(self.n1), "north_m": self.pos[0], "east_m": self.pos[1],
                "groundspeed_kt": math.hypot(vn, ve) / KT, "track_deg": math.degrees(math.atan2(ve, vn)) % 360,
                "mass_kg": self.mass, "fuel_kg": self.fuel, "stab_deg": math.degrees(self.stab), "flaps_deg": self.flaps,
                "speedbrake": self.speedbrake, "aileron_deg": math.degrees(self.ail), "elevator_deg": math.degrees(self.ele),
                "rudder_deg": math.degrees(self.rud), "crashed": self.crashed}

    def sensors(self):
        """What flight software sees: noisy, and wrong when a sensor has failed. Three airspeeds and two AoA vanes, to compare."""
        s, g = self.truth(), self.rng.gauss
        ias, aoa = [], []
        for i in range(3):
            key = f"airspeed_{i + 1}"
            x = s["cas_kt"] + g(0, 0.5)
            ias.append(self._frozen.setdefault(key, x) if key in self.faults else x)      # blocked: stuck at the last value
            if key not in self.faults:
                self._frozen.pop(key, None)
        for i in range(2):
            aoa.append(22.0 if f"aoa_{i + 1}" in self.faults else s["aoa_deg"] + g(0, 0.15))
        return {"t": s["t"], "airspeed_kt": ias, "aoa_deg": aoa, "mach": s["mach"], "tas_kt": s["tas_kt"],
                "alt_ft": s["alt_ft"] + g(0, 3), "vs_fpm": s["vs_fpm"] + g(0, 20),
                "roll_deg": s["roll_deg"] + g(0, 0.03), "pitch_deg": s["pitch_deg"] + g(0, 0.03), "heading_deg": (s["heading_deg"] + g(0, 0.05)) % 360,
                "roll_rate": math.degrees(self.w[0]) + g(0, 0.03), "pitch_rate": math.degrees(self.w[1]) + g(0, 0.03),
                "yaw_rate": math.degrees(self.w[2]) + g(0, 0.03), "ny": s["ny"] + g(0, 0.002), "nz": s["nz"] + g(0, 0.005),
                "n1": list(self.n1), "north_m": s["north_m"], "east_m": s["east_m"], "track_deg": s["track_deg"],
                "groundspeed_kt": s["groundspeed_kt"], "flaps_deg": s["flaps_deg"], "stab_deg": s["stab_deg"], "fuel_kg": s["fuel_kg"]}


FAULTS = {"engine_left": "Left engine out", "engine_right": "Right engine out", "airspeed_1": "Airspeed 1 stuck",
          "airspeed_2": "Airspeed 2 stuck", "airspeed_3": "Airspeed 3 stuck", "aoa_1": "AoA vane 1 stuck high", "aoa_2": "AoA vane 2 stuck high"}
