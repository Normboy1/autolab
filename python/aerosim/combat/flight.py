"""Low-level autopilot for the game's AI pilots: commanded bank, g-load and airspeed -> servo/ESC PWMs.

Like a fly-by-wire inner loop: roll-angle -> roll-rate -> aileron, normal-load (g) -> pitch-rate ->
elevator (with an angle-of-attack limiter), a sideslip damper on the rudder (V-tail mixing), and a
PI on airspeed for the throttle. The outputs are PWMs in the Flightory wiring the FDM expects
(S1/S2 ailerons, S3/S4 ruddervators, S6 throttle; PWM high = trailing edge down).
"""
import math

import numpy as np

G = 9.80665


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class InnerLoop:
    def __init__(self, g_max=4.0, alpha_max_deg=12.0, roll_rate_max_dps=200.0):
        self.g_max = g_max
        self.alpha_max = math.radians(alpha_max_deg)
        self.p_max = math.radians(roll_rate_max_dps)
        self.iq = 0.0
        self.iv = 0.0
        self.throttle = 0.5
        self.frozen = None                  # avionics destroyed: last outputs, stuck
        self.v_stall = 9.3                  # Stork, 1 g, sea level (CLmax 1.32)
        self.g_cmd = 1.0

    def pwm(self, ail, ele, rud, thr):
        """Normalised commands (-1..1; +ail roll right, +ele nose DOWN, +rud yaw left; thr 0..1) -> PWMs."""
        ail, ele, rud = (float(np.clip(x, -1, 1)) for x in (ail, ele, rud))
        thr = float(np.clip(thr, 0, 1))
        return [1500 + 400 * ail, 1500 - 400 * ail, 1500 + 400 * np.clip(ele + rud, -1, 1),
                1500 + 400 * np.clip(ele - rud, -1, 1), 1000, 1000 + 1000 * thr]

    def step(self, fdm, bank_cmd, g_cmd, v_cmd, dt, throttle=None):
        """One control update. bank_cmd (rad), g_cmd (normal load factor, g), v_cmd (m/s) or throttle (0..1)."""
        if self.frozen is not None:
            return self.frozen

        roll, pitch, _ = _euler(fdm.q)
        p, q, r = fdm.w
        V = max(fdm.airspeed, 3.0)
        # --- roll: angle -> rate -> aileron
        p_cmd = float(np.clip(3.0 * _wrap(bank_cmd - roll), -self.p_max, self.p_max))
        ks = float(np.clip((16.0 / V) ** 2, 0.3, 1.6))     # gain schedule: surfaces get stronger with dynamic pressure
        ail = ks * (0.40 * (p_cmd - p) + 0.05 * p_cmd)
        # --- pitch: g -> pitch rate -> elevator, alpha-limited
        # the wing can only give so much: available load ~ (V / Vstall)^2, kept a margin below CLmax
        g_avail = 0.85 * (V / self.v_stall) ** 2
        g_cmd = float(np.clip(g_cmd, -1.0, min(self.g_max, g_avail)))
        self.g_cmd = g_cmd
        n_meas = -fdm.accel_body[2] / G
        # pitch rate for the commanded load in the current bank (turn kinematics) + load error feedback
        q_cmd = (g_cmd - math.cos(pitch) * math.cos(roll)) * G / V
        q_cmd += 0.25 * (g_cmd - n_meas)
        e = q_cmd - q
        self.iq = float(np.clip(self.iq + 0.6 * e * dt, -0.4, 0.4))
        ele = -ks * (0.55 * e + self.iq + 0.25 * q_cmd)   # nose-up needs trailing edge UP (negative)
        if n_meas > self.g_max + 0.3:                     # g limiter
            ele += 0.15 * (n_meas - self.g_max - 0.3)
        if fdm.alpha > self.alpha_max:                    # alpha limiter: push
            ele += 4.0 * (fdm.alpha - self.alpha_max)
        # --- yaw: sideslip damper + turn coordination
        rud = -1.2 * fdm.beta                             # +rud yaws left; +beta = air from the right
        # --- speed
        if throttle is None:
            ev = v_cmd - V
            self.iv = float(np.clip(self.iv + 0.04 * ev * dt, -0.3, 0.6))
            thr = 0.45 + 0.12 * ev + self.iv
        else:
            thr = throttle
        self.throttle = float(np.clip(thr, 0, 1))
        return self.pwm(ail, ele, rud, self.throttle)


def _euler(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw
