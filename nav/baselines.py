"""Baselines: what a drone does today when GPS goes away. Step 2+ has to beat these.

Ahrs            attitude from gyro + accelerometer + magnetometer (Mahony complementary filter), with
                centripetal compensation from airspeed so steady turns don't tilt the horizon.
InsOnly         strapdown inertial navigation: integrate the IMU, reset to GPS while it's up.
                After GPS loss a MEMS IMU alone diverges within a minute or two (bias^2 growth).
AirspeedDR      ArduPilot-style dead reckoning: airspeed along the heading plus the wind the filter
                learned while GPS was up, height from the baro. Good for minutes, but any change of wind
                and the pitot's scale error turn straight into position drift.
"""
from __future__ import annotations

import math

import numpy as np

from .sensors import G0, quat_to_R


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def q_integrate(q, w, dt):
    th = np.linalg.norm(w) * dt
    if th < 1e-12:
        return q
    ax = w / np.linalg.norm(w)
    dq = np.array([math.cos(th / 2), *(ax * math.sin(th / 2))])
    q = _qmul(q, dq)
    return q / np.linalg.norm(q)


class Ahrs:
    def __init__(self, kp_acc=0.6, kp_mag=0.4, ki=0.02, field_ned=(21.0, 1.5, 43.0)):
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.bias = np.zeros(3)
        self.kp_acc, self.kp_mag, self.ki = kp_acc, kp_mag, ki
        self.mag_ref = np.asarray(field_ned, float)
        self.mag = None
        self.airspeed = 0.0

    def start(self, t, init):
        self.q = np.asarray(init["q"], float).copy()

    def on_pitot(self, t, v):
        self.airspeed = v

    def on_mag(self, t, m):
        self.mag = np.asarray(m, float)

    def on_imu(self, t, gyro, acc, dt):
        w = gyro - self.bias
        R = quat_to_R(self.q)
        err = np.zeros(3)
        # accelerometer: gravity direction, minus centripetal acceleration w x (V along body x)
        a = acc - np.cross(w, np.array([self.airspeed, 0.0, 0.0]))
        na = np.linalg.norm(a)
        if 0.5 * G0 < na < 1.5 * G0:
            g_meas = -a / na
            g_est = R.T @ np.array([0.0, 0.0, 1.0])
            err += self.kp_acc * np.cross(g_meas, g_est)
        if self.mag is not None:
            # heading only: compare the horizontal projections in the world frame
            m_w = R @ self.mag
            h_meas = np.array([m_w[0], m_w[1], 0.0])
            h_ref = np.array([self.mag_ref[0], self.mag_ref[1], 0.0])
            if np.linalg.norm(h_meas) > 1e-6:
                c = np.cross(h_meas / np.linalg.norm(h_meas), h_ref / np.linalg.norm(h_ref))
                err += self.kp_mag * (R.T @ c)
        self.bias -= self.ki * err * dt
        self.q = q_integrate(self.q, w + err, dt)

    @property
    def R(self):
        return quat_to_R(self.q)

    @property
    def yaw(self):
        R = self.R
        return math.atan2(R[1, 0], R[0, 0])


class InsOnly:
    name = "INS only"

    def __init__(self):
        self.ahrs_init = None
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.gps_up = True
        self.last_gps = -1e9
        self.att = Ahrs()                    # attitude held by the AHRS while GPS is up

    def start(self, t, init):
        self.p, self.v = np.asarray(init["p"], float).copy(), np.asarray(init["v"], float).copy()
        self.att.start(t, init)
        self.q = self.att.q.copy()

    def on_mag(self, t, m):
        self.att.on_mag(t, m)

    def on_pitot(self, t, v):
        self.att.on_pitot(t, v)

    def on_gps(self, t, pos, vel):
        self.p, self.v = np.asarray(pos, float).copy(), np.asarray(vel, float).copy()
        self.last_gps = t

    def on_imu(self, t, gyro, acc, dt):
        aided = t - self.last_gps < 1.0
        if aided:
            self.att.on_imu(t, gyro, acc, dt)
            self.q = self.att.q.copy()
        else:
            self.q = q_integrate(self.q, gyro - self.att.bias, dt)       # free inertial from here
        a = quat_to_R(self.q) @ acc + np.array([0.0, 0.0, G0])
        self.p += self.v * dt + 0.5 * a * dt * dt
        self.v += a * dt

    def estimate(self):
        return {"p": self.p, "v": self.v}


class AirspeedDR:
    name = "airspeed dead reckoning"

    def __init__(self, wind_tau=20.0):
        self.ahrs = Ahrs()
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.wind = np.zeros(2)
        self.tau = wind_tau
        self.airspeed = 0.0
        self.last_gps = -1e9
        self.baro0 = None
        self.h = 0.0

    def start(self, t, init):
        self.ahrs.start(t, init)
        self.p = np.asarray(init["p"], float).copy()
        self.h0 = -self.p[2]

    def on_imu(self, t, gyro, acc, dt):
        self.ahrs.on_imu(t, gyro, acc, dt)
        if t - self.last_gps < 1.0:
            return
        yaw = self.ahrs.yaw
        R = self.ahrs.R
        pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
        va = self.airspeed * math.cos(pitch)
        vn = va * math.cos(yaw) + self.wind[0]
        ve = va * math.sin(yaw) + self.wind[1]
        self.v = np.array([vn, ve, 0.0])
        self.p[0] += vn * dt
        self.p[1] += ve * dt

    def on_pitot(self, t, v):
        self.airspeed = v
        self.ahrs.on_pitot(t, v)

    def on_mag(self, t, m):
        self.ahrs.on_mag(t, m)

    def on_baro(self, t, h):
        if self.baro0 is None:
            self.baro0 = h - self.h0          # baro offset found at the start (QNH set on the ground)
        self.p[2] = -(h - self.baro0)

    def on_gps(self, t, pos, vel):
        self.p[:2] = pos[:2]
        self.v = np.asarray(vel, float).copy()
        self.last_gps = t
        if self.airspeed > 8:
            yaw, R = self.ahrs.yaw, self.ahrs.R
            pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
            va = self.airspeed * math.cos(pitch)
            w = np.array([vel[0] - va * math.cos(yaw), vel[1] - va * math.sin(yaw)])
            k = 0.2 / self.tau * 5
            self.wind += k * (w - self.wind)

    def estimate(self):
        return {"p": self.p, "v": self.v}
