"""The simulated Earth: WGS84 geometry and a global elevation model.

Positions on the globe are geodetic (lat, lon in degrees, height above mean sea level in metres).
Each aircraft flies its physics in a local north-east-down frame tangent to the ellipsoid at an
anchor point, and is re-anchored when it strays far from it. Over the tens of kilometres between
re-anchors the flat-frame error is a few metres, smaller than the elevation model's own error.

Elevation comes from a global grid, NASA/GEBCO public-domain data, downloaded once by
`tools/fetch_earth.py`. Ocean is clamped to sea level (aircraft can't fly below the surface). Where
there is no data file, a coarse procedural stand-in keeps everything working.
"""
from __future__ import annotations

import math
import os

import numpy as np

A = 6378137.0                    # WGS84 semi-major axis, m
F = 1 / 298.257223563
E2 = F * (2 - F)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def radii(lat_deg):
    """Meridian (north) and prime-vertical (east) radii of curvature at a latitude."""
    s = math.sin(math.radians(lat_deg))
    w = math.sqrt(1 - E2 * s * s)
    return A * (1 - E2) / w ** 3, A / w


def geodetic_to_ecef(lat, lon, h):
    la, lo = math.radians(lat), math.radians(lon)
    _, N = radii(lat)
    return np.array([(N + h) * math.cos(la) * math.cos(lo), (N + h) * math.cos(la) * math.sin(lo),
                     (N * (1 - E2) + h) * math.sin(la)])


def offset(lat, lon, north, east):
    """Geodetic position north/east metres from (lat, lon), on the ellipsoid (good to < 1 m at 50 km)."""
    M, N = radii(lat)
    lat2 = lat + math.degrees(north / M)
    lon2 = lon + math.degrees(east / (N * max(math.cos(math.radians(lat)), 1e-6)))
    lon2 = (lon2 + 180.0) % 360.0 - 180.0
    return max(-89.999, min(89.999, lat2)), lon2


def local(lat0, lon0, lat, lon):
    """North/east metres of (lat, lon) from the anchor (lat0, lon0)."""
    M, N = radii(lat0)
    dlon = (lon - lon0 + 180.0) % 360.0 - 180.0
    return math.radians(lat - lat0) * M, math.radians(dlon) * N * math.cos(math.radians(lat0))


def distance(lat1, lon1, lat2, lon2):
    """Great-circle distance, m (mean radius)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * math.asin(min(1.0, math.sqrt(a)))


def bearing(lat1, lon1, lat2, lon2):
    """Initial great-circle bearing from 1 to 2, radians clockwise from north."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    return math.atan2(math.sin(dl) * math.cos(p2), math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl))


class Elevation:
    """Global elevation grid (equirectangular, row 0 = 90 N, column 0 = 180 W), bilinear lookup."""

    def __init__(self, path=None):
        path = path or os.path.join(DATA, "elevation.npy")
        self.source = "procedural"
        if os.path.exists(path):
            self.z = np.load(path, mmap_mode="r")
            self.source = os.path.basename(path)
        else:
            self.z = self._procedural()
        self.h, self.w = self.z.shape

    @staticmethod
    def _procedural(w=720, h=360):
        rng = np.random.default_rng(42)
        lat = np.linspace(90, -90, h)[:, None]
        lon = np.linspace(-180, 180, w)[None, :]
        z = np.zeros((h, w))
        for k in range(1, 7):
            ph = rng.uniform(0, 2 * np.pi, 2)
            z += (1500 / k) * np.sin(np.radians(lon) * k + ph[0]) * np.cos(np.radians(lat) * k + ph[1])
        return z.astype(np.float32)

    def raw(self, lat, lon):
        """Elevation (m), negative over the ocean."""
        x = (lon + 180.0) / 360.0 * self.w - 0.5
        y = (90.0 - lat) / 180.0 * self.h - 0.5
        x0, y0 = math.floor(x), math.floor(y)
        fx, fy = x - x0, y - y0
        y0c, y1c = min(max(y0, 0), self.h - 1), min(max(y0 + 1, 0), self.h - 1)
        x0w, x1w = x0 % self.w, (x0 + 1) % self.w
        z = self.z
        return float((z[y0c, x0w] * (1 - fx) + z[y0c, x1w] * fx) * (1 - fy) + (z[y1c, x0w] * (1 - fx) + z[y1c, x1w] * fx) * fy)

    def ground(self, lat, lon):
        """Height of the surface an aircraft can hit: terrain, or sea level over water."""
        return max(0.0, self.raw(lat, lon))
