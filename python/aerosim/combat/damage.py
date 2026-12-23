"""Part-by-part battle damage for the Stork, and how it changes the flight physics.

Each aircraft has hit volumes (spheres in body FRD about the CG, sized from the Stork CAD) for its parts.
A round that passes through a sphere takes 1 HP from that part. Damage feeds into the FDM through its
aero hook and the motor model, so a damaged aircraft really flies worse:

  wing      lift lost on that side -> rolling moment, extra drag, a less effective aileron; at 0 HP the wing
            fails (most of that side's lift gone: the aircraft rolls off and spins in)
  tail      the V-tail loses authority (elevator/rudder) and stability (Cm_alpha, Cn_beta)
  motor     less thrust (prop/motor efficiency); 0 HP = engine out, glider
  battery   0 HP = power lost: motor stops and the servos freeze where they were
  avionics  0 HP = flight controller gone: surfaces freeze, throttle cuts
  fuselage  0 HP = the airframe breaks up

The aircraft is out of the fight (killed) when a wing, the fuselage, the battery or the avionics reach 0 HP,
or when it hits the ground.
"""
import math

import numpy as np

# name: (centre FRD m, radius m, HP)
PARTS = {
    "avionics": ((0.30, 0.0, 0.0), 0.07, 2),
    "battery": ((0.10, 0.0, 0.0), 0.07, 3),
    "fuselage": ((-0.15, 0.0, 0.0), 0.07, 6),
    "motor": ((-0.42, 0.0, -0.02), 0.06, 3),
    "tail": ((-0.62, 0.0, -0.08), 0.13, 3),
    "wing_L": (None, 0.09, 4),
    "wing_R": (None, 0.09, 4),
}
WING_STATIONS = np.linspace(0.08, 0.78, 6)          # spanwise sphere centres along each half wing (m)
FATAL = ("wing_L", "wing_R", "fuselage", "battery", "avionics")


def hit_spheres():
    """(centres Nx3, radii N, part names N) in body FRD."""
    C, R, N = [], [], []
    for name, (c, r, _) in PARTS.items():
        if c is not None:
            C.append(c); R.append(r); N.append(name)
    for side, s in (("wing_L", -1), ("wing_R", 1)):
        for y in WING_STATIONS:
            C.append((0.0, s * y, -0.02)); R.append(PARTS[side][1]); N.append(side)
    return np.array(C, float), np.array(R, float), N


class Damage:
    """Damage state of one aircraft and the aero hook that applies it to a QuadplaneFDM."""

    def __init__(self, fdm):
        self.hp = {k: float(v[2]) for k, v in PARTS.items()}
        self.hp_max = dict(self.hp)
        self.fdm = fdm
        # the airframe's own static stability, to know how much the tail contributes
        Cm_p = fdm.static(0.05, 16.0)[2]
        Cm_m = fdm.static(-0.05, 16.0)[2]
        self.Cma = (Cm_p - Cm_m) / 0.10                     # per rad (negative = stable)
        self.Cnb = fdm.der["Cnb"]
        self.frozen = False
        fdm.aero_hook = self.hook

    def k(self, part):
        """Damage fraction 0 (intact) .. 1 (destroyed)."""
        return 1.0 - self.hp[part] / self.hp_max[part]

    def destroyed(self, part):
        return self.hp[part] <= 0

    @property
    def dead(self):
        return any(self.hp[p] <= 0 for p in FATAL)

    def cause(self):
        for p in FATAL:
            if self.hp[p] <= 0:
                return {"wing_L": "left wing failed", "wing_R": "right wing failed", "fuselage": "airframe broke up",
                        "battery": "battery destroyed", "avionics": "flight controller destroyed"}[p]
        return ""

    def apply_hit(self, part, dmg=1.0):
        self.hp[part] = max(0.0, self.hp[part] - dmg)
        # motor/power effects act through the motor model
        km = self.k("motor")
        self.fdm.pusher.efficiency = 0.0 if (self.destroyed("motor") or self.destroyed("battery")) else 1.0 - 0.6 * km
        self.frozen = self.destroyed("avionics") or self.destroyed("battery")

    def lift_loss(self, side):
        if self.destroyed("fuselage"):
            return 1.0                                     # the airframe broke up
        k = self.k(side)
        return 0.9 if k >= 1.0 else 0.35 * k              # holes lose some lift; a failed wing loses nearly all

    def hook(self, fdm, alpha, beta, qbar, CL, CD, da, de, dr, V):
        lL, lR = self.lift_loss("wing_L"), self.lift_loss("wing_R")
        kt = self.k("tail")
        if self.destroyed("fuselage"):
            kt = 1.0
        if lL == 0 and lR == 0 and kt == 0:
            return np.zeros(3), np.zeros(3)
        # each half wing carries half the lift, its centroid at ~0.42 semispan = 0.21 b from the centreline
        dCL = -0.5 * (lL + lR) * CL
        dCD = 0.04 * (self.k("wing_L") + self.k("wing_R")) + 0.03 * kt
        dCl = -0.5 * CL * 0.21 * (lL - lR)                  # lift lost on the left -> left wing drops (roll < 0)
        # aileron on a damaged wing works less (half the aileron power lives on each side)
        dCl -= fdm._ctab("Clda", alpha) * da * 0.5 * (lL + lR) / 0.9
        # tail: lost authority and lost stability
        dCm = -kt * 0.8 * fdm._ctab("Cmde", alpha) * de - kt * 0.6 * self.Cma * alpha
        dCn = -kt * 0.8 * fdm._ctab("Cndr", alpha) * dr - kt * 0.7 * self.Cnb * math.sin(beta)
        ca, sa = math.cos(alpha), math.sin(alpha)
        Fx = dCL * sa - dCD * ca
        Fz = -dCL * ca - dCD * sa
        qS = qbar * fdm.S
        return qS * np.array([Fx, 0.0, Fz]), qS * np.array([fdm.b * dCl, fdm.c * dCm, fdm.b * dCn])

    def summary(self):
        return {k: round(v, 2) for k, v in self.hp.items()}
