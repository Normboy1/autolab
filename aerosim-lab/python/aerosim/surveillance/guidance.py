"""Guidance for camera surveillance with one gimballed camera (pan/tilt, zoom).

These laws take a target's ground position and velocity. Fed with the true target state they
are the experts the learned policies imitate; fed with the camera tracker's estimate they are the
classical camera-only baseline.

  WingTracker        fixed-wing: left orbit about slow targets, parallel offset track for moving
                     ones (with a left loop to fall back when the target is slower than the
                     aircraft can fly); outputs {chi_c, phi_ff, h_c, Va_c} for FixedWingPilot.guide
  HoverTracker       multirotor (quadplane on its lift rotors): hold a standoff point beside the
                     target and yaw so it sits in the camera; outputs velocity + yaw setpoints
  lawnmower          search legs over a box, spaced by the camera's ground swath
"""
import math

import numpy as np

G = 9.81


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class WingTracker:
    """Fixed-wing standoff tracking for a gimballed camera: a left orbit about the target, flown in the
    target's frame when it moves (a trochoid on the ground), or a parallel track beside it when it is
    faster than the aircraft can circle. The gimbal keeps the target in the picture."""

    def __init__(self, V=15.0, R=85.0, h=80.0, Va_min=12.5, Va_max=20.0):
        self.V, self.R, self.h = V, R, h
        self.phi_orbit = math.atan(V * V / (G * R))
        self.Va_min, self.Va_max = Va_min, Va_max
        self.mode = "orbit"
        self.loop = False

    def command(self, pos, chi, Va, tgt, tgt_vel, tgt_ground):
        p = np.asarray(pos[:2], float)
        t = np.asarray(tgt[:2], float)
        vt = np.asarray(tgt_vel[:2], float)
        speed_t = float(np.linalg.norm(vt))
        if self.mode == "orbit" and speed_t > self.V + 1.0:
            self.mode = "track"
        elif self.mode == "track" and speed_t < self.V - 1.0:
            self.mode = "orbit"
        h_c = tgt_ground + self.h
        if self.mode == "orbit":
            moving = speed_t > 2.0
            V_orb = self.V + (3.0 if moving else 0.0)
            d = p - t
            r = float(np.linalg.norm(d))
            vg = np.array([math.cos(chi), math.sin(chi)]) * Va
            vr = vg - vt
            chi_r = math.atan2(vr[1], vr[0]) if np.linalg.norm(vr) > 1.0 else chi
            ph = chi_r + wrap(math.atan2(d[1], d[0]) - chi_r)
            chi_rel = ph - (math.pi / 2 + math.atan(2.5 * (r - self.R) / self.R))   # counter-clockwise = left orbit
            e = np.array([math.cos(chi_rel), math.sin(chi_rel)])
            b = float(vt @ e)                                     # ground velocity vt + s e with |.| = V_orb
            s_ = -b + math.sqrt(max(0.0, b * b - speed_t ** 2 + V_orb ** 2))
            vgd = vt + s_ * e
            chi_c = chi + wrap(math.atan2(vgd[1], vgd[0]) - chi)
            phi_ff = -self.phi_orbit if (abs(r - self.R) < 0.5 * self.R and not moving) else 0.0
            return {"chi_c": chi_c, "phi_ff": phi_ff, "h_c": h_c, "Va_c": V_orb, "max_bank_deg": 35.0,
                    "integrate": False}
        psi_t = math.atan2(vt[1], vt[0])
        dvec = np.array([math.cos(psi_t), math.sin(psi_t)])
        right = np.array([-dvec[1], dvec[0]])
        P = t + self.R * right                                    # beside the target
        e_along = float((P - p) @ dvec)
        e_cross = float((p - P) @ right)
        if self.loop and e_along > -5.0:
            self.loop = False
        elif not self.loop and e_along < -60.0:
            self.loop = True
        if self.loop:
            return {"chi_c": chi - math.radians(70), "phi_ff": -math.radians(28), "h_c": h_c, "Va_c": self.Va_min,
                    "max_bank_deg": 35.0, "integrate": False}
        chi_c = psi_t - math.radians(60) * (2 / math.pi) * math.atan(0.03 * e_cross)
        Va_c = float(np.clip(speed_t + 0.12 * e_along, self.Va_min, self.Va_max))
        return {"chi_c": chi_c, "phi_ff": 0.0, "h_c": h_c, "Va_c": Va_c, "max_bank_deg": 32.0, "integrate": True}


class HoverTracker:
    """Quadplane on its rotors: hold a standoff point beside/behind the target; the gimbal points the
    camera, the nose points along the target's motion (or at the target when it stands still)."""

    def __init__(self, h=35.0, R=45.0, v_max=14.0):
        self.h, self.R, self.v_max = h, R, v_max
        self.psi = None

    def command(self, pos, psi, tgt, tgt_vel, tgt_ground):
        p = np.asarray(pos[:2], float)
        t = np.asarray(tgt[:2], float)
        vt = np.asarray(tgt_vel[:2], float)
        if np.linalg.norm(vt) > 1.5:
            hd = math.atan2(vt[1], vt[0])
            off = np.array([math.cos(hd + 2.4), math.sin(hd + 2.4)])          # behind and to the right
        else:
            d = p - t
            off = d / max(1e-6, np.linalg.norm(d))
            hd = math.atan2(-d[1], -d[0])
        self.psi = hd if self.psi is None else self.psi + float(np.clip(wrap(hd - self.psi), -0.015, 0.015))
        P = t + self.R * off
        v = vt + 0.5 * (P - p)
        n = float(np.linalg.norm(v))
        if n > self.v_max:
            v *= self.v_max / n
        return {"vel_ne": v, "h_c": tgt_ground + self.h, "yaw": self.psi}


def lawnmower(box, spacing, alt, heading="ns"):
    """Search legs over box ((n0, n1), (e0, e1)) at a fixed altitude above the datum."""
    (n0, n1), (e0, e1) = box
    wps = []
    k = 0
    e = e0
    while e <= e1 + 1e-6:
        a, b = (n0, n1) if k % 2 == 0 else (n1, n0)
        wps += [(a, e, alt), (b, e, alt)]
        e += spacing
        k += 1
    return wps
