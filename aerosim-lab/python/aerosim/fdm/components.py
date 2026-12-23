"""Component models for the flight-dynamics model, each from measured or published data.

  Atmosphere   ICAO standard atmosphere (+ temperature offset)
  Prop         APC performance tables: Ct, Cp vs advance ratio J and RPM (Reynolds/Mach effects)
  Motor        brushless DC: Kv, winding resistance Rm, no-load current I0, rotor inertia; driven by the
               ESC's average voltage (throttle x battery voltage), so battery sag lowers top speed
  Battery      Li-ion pack: OCV(SOC) per cell, ohmic R0 + one RC polarisation branch, capacity in Ah
  Servo        rate limit, first-order lag, deadband, PWM -> angle (positive = trailing edge down)
  Wind         mean wind with power-law shear near the ground + MIL-F-8785C (MIL-HDBK-1797) low-altitude
               Dryden turbulence (u: first order; v, w: second order; roll-rate gust p_g) + 1-cos gusts

Every model has the uncertain parameters exposed so a randomiser can perturb them (see randomize.py).
"""
import json
import math
import os

import numpy as np

G0 = 9.80665
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "data")


# ----------------------------------------------------------------------------- atmosphere
def isa(h_m, dT=0.0):
    """Density (kg/m^3), pressure (Pa), temperature (K) at geometric altitude h (troposphere)."""
    T0 = 288.15 + dT
    T = T0 - 0.0065 * h_m
    p = 101325.0 * (1.0 - 0.0065 * h_m / 288.15) ** 5.25588
    return p / (287.053 * T), p, T


# ----------------------------------------------------------------------------- propellers
class Prop:
    """Thrust/torque of a propeller from APC Ct(J, rpm), Cp(J, rpm) tables.

    J < 0 (inflow against the thrust, e.g. a lift rotor descending) uses the J = 0 values: vortex-ring
    state is not modelled. Beyond the table's windmill end, Ct and Cp are extrapolated linearly.
    thrust_scale / power_scale: APC's numbers are computed (blade-element), and wind-tunnel tests of
    APC electric props typically measure 5-10 % less thrust; the defaults apply that.
    """

    def __init__(self, name, thrust_scale=0.93, power_scale=1.03):
        d = json.load(open(os.path.join(DATA, "props", f"apc_{name.lower()}.json")))
        self.name, self.D = d["name"], d["diameter_m"]
        self.rpms = np.array([t["rpm"] for t in d["tables"]], float)
        Jg = np.linspace(0.0, 1.2, 61)
        self.Jg = Jg
        ct, cp = [], []
        for t in d["tables"]:
            J, Ct, Cp = (np.array(t[k]) for k in ("J", "Ct", "Cp"))
            ct.append(self._extrap(J, Ct, Jg))
            cp.append(self._extrap(J, Cp, Jg))
        self.Ct, self.Cp = np.array(ct), np.array(cp)
        self.thrust_scale, self.power_scale = thrust_scale, power_scale
        self.dJ = Jg[1] - Jg[0]

    @staticmethod
    def _extrap(J, y, Jg):
        out = np.interp(Jg, J, y)
        hi = Jg > J[-1]
        if hi.any():
            k = (y[-1] - y[-3]) / (J[-1] - J[-3])
            out[hi] = y[-1] + k * (Jg[hi] - J[-1])
        return out

    def coeffs(self, rpm, J):
        rpm = min(max(rpm, self.rpms[0]), self.rpms[-1])
        i = int(np.searchsorted(self.rpms, rpm)) - 1
        i = min(max(i, 0), len(self.rpms) - 2)
        fr = (rpm - self.rpms[i]) / (self.rpms[i + 1] - self.rpms[i])
        x = min(max(J, 0.0), self.Jg[-1]) / self.dJ
        j = min(int(x), len(self.Jg) - 2)
        fj = x - j
        def lerp(T):
            a = T[i, j] + fj * (T[i, j + 1] - T[i, j])
            b = T[i + 1, j] + fj * (T[i + 1, j + 1] - T[i + 1, j])
            return a + fr * (b - a)
        return lerp(self.Ct) * self.thrust_scale, lerp(self.Cp) * self.power_scale

    def forces(self, omega, v_axial, rho):
        """Thrust (N, along the axis), shaft torque (N m) at rotor speed omega (rad/s), axial inflow v (m/s)."""
        n = omega / (2 * math.pi)
        if n < 1.0:
            return 0.0, 0.0
        J = v_axial / (n * self.D)
        Ct, Cp = self.coeffs(n * 60.0, J)
        T = Ct * rho * n * n * self.D ** 4
        Q = Cp * rho * n * n * self.D ** 5 / (2 * math.pi)
        return T, Q


# ----------------------------------------------------------------------------- motor + ESC
class Motor:
    """Brushless motor on an ESC. State: rotor speed. Electrical time constant neglected (~0.1 ms)."""

    def __init__(self, kv, rm, i0, i0_volts, J_rotor, prop, esc_min=0.04, max_current=60.0):
        self.kv, self.rm, self.J, self.prop = kv, rm, J_rotor, prop
        self.ke = 60.0 / (2 * math.pi * kv)                 # V per rad/s (= Kt, N m/A)
        self.i0 = i0
        self.i0_volts = i0_volts
        self.esc_min = esc_min
        self.max_current = max_current
        self.omega = 0.0
        self.current = 0.0
        self.thrust = 0.0
        self.torque = 0.0
        self.efficiency = 1.0                               # < 1: a damaged motor/prop (fault injection)

    def step(self, throttle, v_batt, v_axial, rho, dt):
        d = 0.0 if throttle < self.esc_min else min(1.0, throttle)
        vm = d * v_batt
        i = (vm - self.ke * self.omega) / self.rm
        if d == 0.0:
            i = 0.0                                          # ESC off: free-wheeling, no regen
        i = min(max(i, -5.0), self.max_current)              # ESC current limit / limited active braking
        # no-load (iron + friction) current, measured at i0_volts; grows ~ with sqrt(speed)
        i0 = self.i0 * math.sqrt(max(self.omega * self.ke, 0.0) / self.i0_volts)
        q_motor = 0.0 if d == 0.0 else (self.ke * (i - min(i0, i)) if i > 0 else self.ke * i)
        T, Q = self.prop.forces(self.omega, v_axial, rho)
        T *= self.efficiency
        q_fric = 2e-6 * self.omega                           # bearings
        self.omega = max(0.0, self.omega + dt * (q_motor - Q - q_fric) / self.J)
        self.current = max(0.0, i) * d                       # battery-side current ~ duty x phase current
        self.thrust, self.torque = T, Q
        return T, Q


# ----------------------------------------------------------------------------- battery
# typical NMC 21700 (Molicel P45B-class) open-circuit voltage vs state of charge, per cell
OCV_SOC = np.array([0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])
OCV_V = np.array([2.80, 3.15, 3.30, 3.40, 3.47, 3.53, 3.60, 3.66, 3.72, 3.80, 3.89, 3.98, 4.07, 4.12, 4.19])


class Battery:
    def __init__(self, cells_s=4, cells_p=3, cell_ah=4.5, cell_r0=0.013, cell_r1=0.008, cell_tau=25.0, wiring_r=0.006,
                 soc=1.0):
        self.s, self.p = cells_s, cells_p
        self.capacity_ah = cell_ah * cells_p
        self.r0 = cells_s * cell_r0 / cells_p + wiring_r
        self.r1 = cells_s * cell_r1 / cells_p
        self.c1 = cell_tau / self.r1
        self.soc = soc
        self.v_rc = 0.0
        self.used_ah = 0.0
        self.current = 0.0
        self.voltage = self.ocv()

    def ocv(self):
        return self.s * float(np.interp(self.soc, OCV_SOC, OCV_V))

    def step(self, current, dt):
        self.current = current
        self.v_rc += dt * (current - self.v_rc / self.r1) / self.c1
        self.used_ah += current * dt / 3600.0
        self.soc = max(0.0, self.soc - current * dt / 3600.0 / self.capacity_ah)
        self.voltage = max(0.0, self.ocv() - current * self.r0 - self.v_rc)
        return self.voltage


# ----------------------------------------------------------------------------- servos
class Servo:
    """PWM -> control-surface angle with rate limit, lag and deadband (positive = trailing edge down)."""

    def __init__(self, max_deg=20.0, rate_dps=360.0, tau=0.015, deadband_deg=0.25, trim_deg=0.0, reversed_=False):
        self.max = math.radians(max_deg)
        self.rate = math.radians(rate_dps)
        self.tau = tau
        self.deadband = math.radians(deadband_deg)
        self.trim = math.radians(trim_deg)                 # mechanical trim error (linkage set-up)
        self.sign = -1.0 if reversed_ else 1.0
        self.angle = 0.0
        self._target = 0.0

    def step(self, pwm, dt):
        cmd = self.sign * max(-1.0, min(1.0, (pwm - 1500.0) / 400.0)) * self.max + self.trim
        if abs(cmd - self._target) > self.deadband:
            self._target = cmd
        want = self.angle + (self._target - self.angle) * min(1.0, dt / self.tau)
        lim = self.rate * dt
        self.angle += max(-lim, min(lim, want - self.angle))
        return self.angle


# ----------------------------------------------------------------------------- wind
class Wind:
    """Mean wind (NED, at 6.1 m AGL) with power-law shear, Dryden turbulence and discrete gusts.

    w20: wind speed at 20 ft (m/s); direction_deg: where the wind comes FROM (meteorological).
    intensity: multiplies the MIL-spec turbulence sigma (0 = smooth air, 1 = spec 'moderate' for the wind).
    """

    def __init__(self, w20=0.0, direction_deg=270.0, intensity=1.0, gust_rate_per_min=0.0, gust_max=0.0, seed=0,
                 shear_exponent=0.143):
        self.w20, self.dir = w20, math.radians(direction_deg)
        self.intensity = intensity
        self.rng = np.random.default_rng(seed)
        self.shear = shear_exponent
        self.gust_rate = gust_rate_per_min / 60.0
        self.gust_max = gust_max
        self.xu = 0.0
        self.xv = np.zeros(2)
        self.xw = np.zeros(2)
        self.xp = 0.0
        self.gust = None
        self.t = 0.0

    def mean(self, agl):
        h = max(agl, 0.3)
        s = self.w20 * (h / 6.1) ** self.shear
        # blowing FROM dir -> moving TO dir + 180
        return np.array([-s * math.cos(self.dir), -s * math.sin(self.dir), 0.0])

    def _dryden(self, x, sigma, L, V, dt, white):
        """Second-order Dryden (v, w): H(s) = sigma sqrt(L/(pi V)) (1 + sqrt(3) L/V s) / (1 + L/V s)^2."""
        a = V / L
        # controllable canonical form of K (1 + b s)/(1 + s/a)^2 = K a^2 (1 + b s)/(s + a)^2
        K = sigma * math.sqrt(L / (math.pi * V))
        b = math.sqrt(3.0) * L / V
        x0, x1 = x
        u = white / math.sqrt(dt)                           # unit-intensity white noise
        dx0 = x1
        dx1 = -a * a * x0 - 2 * a * x1 + u
        x[0] = x0 + dt * dx0
        x[1] = x1 + dt * dx1
        return K * a * a * (x[0] + b * x[1])

    def step(self, dt, agl, airspeed, heading, span):
        """Wind velocity (NED, m/s) and roll-rate gust p_g (rad/s) at this altitude."""
        self.t += dt
        wm = self.mean(agl)
        V = max(airspeed, 3.0)
        h_ft = max(min(agl, 304.8), 3.0) / 0.3048
        W20_fps = self.w20 / 0.3048
        sw = 0.1 * W20_fps * self.intensity
        su = sw / (0.177 + 0.000823 * h_ft) ** 0.4
        Lu = h_ft / (0.177 + 0.000823 * h_ft) ** 1.2
        Lw = h_ft
        V_fps = V / 0.3048
        if sw > 0:
            # u: first order, tau = L/V
            a = V_fps / Lu
            self.xu += dt * (-a * self.xu) + su * math.sqrt(2 * a * dt) * self.rng.standard_normal()
            ug = self.xu
            vg = self._dryden(self.xv, su, Lu, V_fps, dt, self.rng.standard_normal())
            wg = self._dryden(self.xw, sw, Lw, V_fps, dt, self.rng.standard_normal())
            b_ft = span / 0.3048
            sp = sw * math.sqrt(0.8 / V_fps) * (math.pi / (4 * b_ft)) ** (1 / 6) / Lw ** (1 / 3)
            ap = math.pi * V_fps / (4 * b_ft)
            self.xp += dt * (-ap * self.xp) + sp * math.sqrt(2 * ap * dt) * self.rng.standard_normal()
            ch, sh = math.cos(heading), math.sin(heading)
            turb = np.array([ug * ch - vg * sh, ug * sh + vg * ch, wg]) * 0.3048
            pg = self.xp
        else:
            turb, pg = np.zeros(3), 0.0
        # discrete 1-cos gusts
        g = np.zeros(3)
        if self.gust is None and self.gust_rate > 0 and self.rng.random() < self.gust_rate * dt:
            d = self.rng.standard_normal(3) * np.array([1.0, 1.0, 0.4])
            self.gust = (self.t, self.rng.uniform(1.0, 3.0), d / np.linalg.norm(d) * self.rng.uniform(0.3, 1.0) * self.gust_max)
        if self.gust is not None:
            t0, T, amp = self.gust
            x = (self.t - t0) / T
            if x >= 1.0:
                self.gust = None
            else:
                g = amp * 0.5 * (1 - math.cos(2 * math.pi * x))
        return wm + turb + g, pg
