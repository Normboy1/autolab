"""The radar's world: a flight, terrain, buildings and traffic from aerosim, and the raw echoes they return.

All vectors are north, east, down in metres. Heights are metres above the datum.
"""
import json
import os
import sys

import numpy as np

from .gmti.array import calibrate, chamber_measurement, make_array
from .gmti.params import C0, Radar
from .gmti.sim import chirp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AEROSIM = os.path.join(ROOT, "aerosim-lab")
ARENA = os.path.join(AEROSIM, "data", "arenas", "open_world.json")

# A small X-band radar for a 13.5 kg aircraft. The PRF follows from v_platform, which is the design speed.
RADAR = Radar(v_platform=30.0, pulse_len=4.8e-6, r_min=800.0, n_gate=300)
PEAK_W, LOSS_DB, EL_APERTURE, TILT = 20.0, 8.0, 0.12, np.deg2rad(7)     # LOSS_DB: noise figure plus losses
BEAMS = np.linspace(-0.44, 0.44, 9)
DEAD = (5,)

# Constant-gamma clutter, sigma0 = gamma * sin(grazing). Representative X-band values in dB, not measurements.
GAMMA_DB = dict(grass=-15, field=-14, forest=-10, rock=-9, snow=-18, water=-40, sand=-18, road=-25, paved=-25, town=-7, soil=-15)
CAR_RCS, BUILDING_RCS_DB, BUILDING_SPREAD_DB = 10.0, 23.0, 5.0          # m2, dBsm, dB
TRAFFIC = {"highway": (7, 17, 26), "airfield_road": (3, 9, 14), "lake_road": (3, 9, 14)}     # cars, slowest, fastest (m/s)


def engine():
    sys.path.insert(0, os.path.join(AEROSIM, "python"))
    import aerosim
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/general_open_world.json")
    return aerosim, sim


def fly(seconds, settle=15.0, start=(-1000.0, -2450.0), height=430.0, speed=29.0):
    """Fly the scenario's Aerosonde north along the valley. Returns 1 Hz position, velocity and body axes."""
    aerosim, sim = engine()
    pilot = aerosim.WaypointPilot([[3500.0, start[1], -height]], airspeed=speed, loop=False)
    sim.teleport(0, [start[0], start[1], -height], yaw=0.0)
    rate, out = 50, []
    for k in range(int((settle + seconds) * rate)):
        pilot.update(sim, 0)
        sim.step(500 // rate)
        if k >= settle * rate and k % rate == 0:
            s = sim.state(0)
            out.append((s["position"], s["velocity"], rotation(s["quaternion"])))
    return [dict(p=np.array(p), v=np.array(v), R=R) for p, v, R in out]


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Valley:
    """Plain numpy copy of the terrain, so worker processes do not need the engine."""

    def __init__(self, seed=3):
        _, sim = engine()
        g, info = sim.terrain_grid(1), sim.terrain_info()
        water = g["surface"] == info["surface_names"].index("water")
        self.ground = np.where(water, np.maximum(g["ground"], g["water_level"]), g["ground"])
        self.canopy, self.surface, self.names = g["canopy"], g["surface"], info["surface_names"]
        self.variant, self.step, self.half = g["variant"], info["resolution"], info["size"] / 2
        self.top = self.ground + self.canopy
        gn, ge = np.gradient(self.top, self.step)
        self.slope = np.stack([gn, ge])
        self.gamma = 10 ** (np.array([GAMMA_DB[n] for n in self.names]) / 10)[self.surface]
        rng = np.random.default_rng(seed)
        b = [o for o in sim.scene_objects() if o["size"][2] > 3 and min(o["size"][:2]) > 3]
        c, s = np.array([o["center"] for o in b]), np.array([o["size"] for o in b])
        self.buildings = np.column_stack([c[:, :2], c[:, 2] - s[:, 2] / 2])        # roof, NED
        self.building_size = s
        self.building_rcs = 10 ** ((BUILDING_RCS_DB + rng.normal(0, BUILDING_SPREAD_DB, len(b))) / 10)
        self.cars = self._traffic(rng)

    def _traffic(self, rng):
        roads = {r["name"]: np.array(r["points"], float) for r in json.load(open(ARENA))["terrain"]["roads"]}
        cars = []
        for name, (n, lo, hi) in TRAFFIC.items():
            pts = roads[name]
            at = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
            for i in range(n):
                cars.append(dict(road=name, pts=pts, at=at, s0=(i + rng.uniform(0.2, 0.8)) / n * at[-1],
                                 v=rng.uniform(lo, hi) * rng.choice([-1, 1])))
        return cars

    def _sample(self, f, n, e):
        i = np.clip((np.asarray(n) + self.half) / self.step, 0, f.shape[0] - 1.001)
        j = np.clip((np.asarray(e) + self.half) / self.step, 0, f.shape[1] - 1.001)
        a, b = i.astype(int), j.astype(int)
        x, y = i - a, j - b
        return (f[a, b] * (1 - x) + f[a + 1, b] * x) * (1 - y) + (f[a, b + 1] * (1 - x) + f[a + 1, b + 1] * x) * y

    def height(self, n, e):
        return self._sample(self.ground, n, e)

    def cars_at(self, t):
        """(position NED, velocity NED) of every car. At the end of its road a car turns round."""
        out = []
        for c in self.cars:
            total = c["at"][-1]
            s = (c["s0"] + c["v"] * t) % (2 * total)
            way = np.sign(c["v"])
            if s > total:
                s, way = 2 * total - s, -way
            k = int(np.clip(np.searchsorted(c["at"], s) - 1, 0, len(c["pts"]) - 2))
            d = (c["pts"][k + 1] - c["pts"][k]) / (c["at"][k + 1] - c["at"][k])
            p = c["pts"][k] + d * (s - c["at"][k])
            out.append((np.array([*p, -self.height(*p) - 1.0]), np.array([*(way * abs(c["v"]) * d), 0.0])))
        return out

    def visible(self, p, q, clearance=0.5):
        """Line of sight from p to q over ground, trees and hills."""
        n = max(2, int(np.hypot(*(q - p)[:2]) / self.step))
        x = p + (q - p) * np.linspace(0, 1, n)[1:-2, None]
        return bool(np.all(-x[:, 2] > self._sample(self.top, x[:, 0], x[:, 1]) - clearance))


def antenna(R):
    """Array axis (nose), boresight (right wing, tilted down) and the elevation axis."""
    nose, right, down = R.T
    return nose, np.cos(TILT) * right + np.sin(TILT) * down, np.cos(TILT) * down - np.sin(TILT) * right


def gain(los, R, u0):
    """Two-way amplitude pattern and direction cosine for unit vectors los (..., 3)."""
    nose, bore, down = antenna(R)
    u, front = los @ nose, los @ bore
    n = np.arange(RADAR.n_chan) - (RADAR.n_chan - 1) / 2
    af = np.abs(np.exp(1j * np.pi * (u - u0)[..., None] * n).mean(-1))
    return u, np.where(front > 0, af * np.sinc(EL_APERTURE / RADAR.lam * (los @ down)) ** 2 * np.maximum(front, 0), 0)


def snr_factor():
    """Single-channel, single-pulse SNR after pulse compression = factor * rcs / range^4."""
    g_ch = 4 * np.pi * RADAR.d * EL_APERTURE / RADAR.lam**2
    g_tx = g_ch * RADAR.n_chan
    noise = 1.38e-23 * 290 * RADAR.fs * 10 ** (LOSS_DB / 10)
    return PEAK_W * g_tx * g_ch * RADAR.lam**2 / ((4 * np.pi) ** 3 * noise) * RADAR.n_chirp


def clutter_scene(valley, pose, n_az=220):
    """Ground patches on a gate x azimuth grid: direction, closing speed and RCS, with shadowed patches at zero."""
    p, v, R = pose["p"], pose["v"], pose["R"]
    az = np.arctan2(R[1, 1], R[0, 1]) + np.deg2rad(np.linspace(-80, 80, n_az))
    way = np.stack([np.cos(az), np.sin(az)])
    alt, r = -p[2], RADAR.ranges[:, None]
    # start close in, so that near hills also cast shadows
    rr = np.arange(100.0, RADAR.ranges[-1] + 1, RADAR.dr)[:, None]
    g = np.sqrt(np.maximum(rr**2 - alt**2, 1.0))
    for _ in range(4):
        n, e = p[0] + g * way[0], p[1] + g * way[1]
        h = valley._sample(valley.top, n, e)
        g = np.sqrt(np.maximum(rr**2 - (alt - h) ** 2, 1.0))
    tan = (h - alt) / g
    clear = tan >= np.maximum.accumulate(tan, 0) - 1e-9
    k = len(rr) - RADAR.n_gate
    n, e, h, g, clear = n[k:], e[k:], h[k:], g[k:], clear[k:]
    los = np.stack([g * way[0], g * way[1], alt - h], -1)
    los /= np.linalg.norm(los, axis=-1, keepdims=True)
    gn, ge = valley._sample(valley.slope[0], n, e), valley._sample(valley.slope[1], n, e)
    sin_graze = np.maximum((los[..., 0] * gn + los[..., 1] * ge + los[..., 2]) / np.sqrt(1 + gn**2 + ge**2), 0)
    inside = (np.abs(n) < valley.half) & (np.abs(e) < valley.half)
    i = np.clip(((n + valley.half) / valley.step).round().astype(int), 0, valley.gamma.shape[0] - 1)
    j = np.clip(((e + valley.half) / valley.step).round().astype(int), 0, valley.gamma.shape[1] - 1)
    area = RADAR.dr * r * (az[1] - az[0])
    return los, valley.gamma[i, j] * sin_graze * area * clear * inside, los @ v


def raw_echo(valley, pose, t, u0, array, rng, cars=True):
    """Raw cube (samples, channels, pulses) for one dwell, in units of thermal noise."""
    L, N, M = RADAR.n_raw, RADAR.n_chan, RADAR.n_pulse
    cn = lambda *s: ((rng.standard_normal(s, np.float32) + 1j * rng.standard_normal(s, np.float32)) / np.sqrt(2)).astype(np.complex64)
    k0, r = snr_factor(), RADAR.ranges[:, None]
    los, rcs, close = pose["clutter"]
    u, g = gain(los, pose["R"], u0)
    amp = (np.sqrt(k0 * rcs / r**4) * g).astype(np.float32) * cn(*rcs.shape)
    S = np.exp(1j * np.pi * (np.arange(N)[:, None] * u[:, None, :])).astype(np.complex64)
    S = np.einsum("ij,ljk->lik", array.T.astype(np.complex64), S, optimize=True)
    w = 4 * np.pi / RADAR.lam / RADAR.prf
    B = np.exp(1j * w * close[:, None, :] * np.arange(M)[:, None]).astype(np.complex64)
    echo = (S * amp[:, None, :]) @ B.transpose(0, 2, 1)
    h = np.fft.fft(chirp(RADAR, np.arange(RADAR.n_chirp) / RADAR.fs), 512).astype(np.complex64)
    cube = np.fft.ifft(np.fft.fft(echo, 512, axis=0) * h[:, None, None], axis=0)[:L] + cn(L, N, M)

    points = [(q, np.zeros(3), a) for q, a in zip(valley.buildings, valley.building_rcs)]
    if cars:      # car echoes fluctuate from look to look (Swerling 1)
        points += [(q, vel, CAR_RCS * rng.exponential()) for q, vel in valley.cars_at(t)]
    ts = np.arange(L) / RADAR.fs
    for q, vel, a in points:
        d = q - pose["p"]
        R = np.linalg.norm(d)
        if not RADAR.ranges[0] - 200 < R < RADAR.ranges[-1]:
            continue
        x = d / R
        uq, gq = gain(x[None], pose["R"], u0)
        power = k0 * a / R**4 * gq[0] ** 2
        if power < 1e-5 or not valley.visible(pose["p"], q):
            continue
        s = chirp(RADAR, ts - 2 * (R - RADAR.r_min) / C0)
        on = np.nonzero(s)[0]
        b = np.exp(1j * w * ((pose["v"] - vel) @ x) * np.arange(M))
        cube[on] += (np.sqrt(power) * np.exp(2j * np.pi * rng.random()) * s[on][:, None, None]
                     * array.response(RADAR, uq[0]) * b[None, None, :])
    return cube


def receive_array():
    """The same imperfect, one-channel-dead array as the radar project, with its chamber calibration."""
    array = make_array(RADAR, np.random.default_rng(1), failed=DEAD)
    return array, calibrate(RADAR, *chamber_measurement(RADAR, array, np.random.default_rng(2)))
