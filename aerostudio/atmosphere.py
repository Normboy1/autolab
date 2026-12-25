"""US Standard Atmosphere 1976 (identical to ICAO ISA below 32 km), geopotential altitude.

    isa(h_m) -> T [K], p [Pa], rho [kg/m^3], a [m/s], mu [Pa s]

Layers to 32 km (troposphere, tropopause, lower stratosphere). Viscosity from Sutherland's law
(mu_ref 1.716e-5 Pa s at 273.15 K, S = 110.4 K). Validated against the standard table (V-ISA-1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

R_AIR = 287.05287          # J/(kg K)
GAMMA = 1.4
G0 = 9.80665
T0, P0 = 288.15, 101325.0
# (base geopotential altitude m, base temperature K, lapse rate K/m)
LAYERS = [(0.0, 288.15, -0.0065), (11000.0, 216.65, 0.0), (20000.0, 216.65, 0.001), (32000.0, 228.65, None)]


@dataclass(frozen=True)
class Air:
    h: float
    T: float
    p: float
    rho: float
    a: float
    mu: float

    @property
    def nu(self):
        return self.mu / self.rho


def sutherland(T):
    return 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)


def isa(h: float, dT: float = 0.0) -> Air:
    """Standard atmosphere at geopotential altitude h (m), optionally with a temperature offset dT (K)."""
    if not -1000.0 <= h <= 32000.0:
        raise ValueError("ISA implemented for -1 km .. 32 km")
    p, T = P0, T0
    for (hb, Tb, L), (hn, _, _) in zip(LAYERS[:-1], LAYERS[1:]):
        top = min(h, hn)
        if L == 0.0:
            p *= math.exp(-G0 * (top - hb) / (R_AIR * Tb))
            T = Tb
        else:
            T = Tb + L * (top - hb)
            p *= (T / Tb) ** (-G0 / (L * R_AIR))
        if h <= hn:
            break
    T += dT
    rho = p / (R_AIR * T)
    return Air(h, T, p, rho, math.sqrt(GAMMA * R_AIR * T), sutherland(T))


def condition(h=0.0, V=None, mach=None, length=1.0, dT=0.0):
    """Freestream: speed (or Mach) at altitude -> dict with V, Mach, Re per `length`, q."""
    air = isa(h, dT)
    if V is None:
        V = mach * air.a
    return {"h": h, "V": V, "mach": V / air.a, "Re": air.rho * V * length / air.mu, "q": 0.5 * air.rho * V * V,
            "rho": air.rho, "T": air.T, "p": air.p, "mu": air.mu}
