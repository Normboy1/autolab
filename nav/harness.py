"""Fly a Stork mission over Ridgeview and stream its sensor data to estimators, as it happens.

    run = Run(world, mission=["airfield", "town", "lake", "south_peak", "airfield"], seed=1,
              gps_off_at=60.0, duration=600.0)
    run.add(MyEstimator())          # any object with on_imu / on_baro / ... methods (all optional)
    result = run.go()               # truth and every estimator's track, sampled at 10 Hz

The drone is flown by the Matrix autopilot on its *true* state (the estimators are passengers):
this measures how well each estimator knows where the aircraft is, without the extra feedback
that closing the loop on the estimate adds. Flying on the estimate is a later step.

Estimator hooks (all optional; t in seconds of sim time):
    on_imu(t, gyro, accel, dt)    200 Hz, rad/s and m/s^2 (specific force), body FRD
    on_baro(t, h)                 50 Hz, metres up (with drift and static error)
    on_mag(t, m)                  50 Hz, uT, body FRD
    on_pitot(t, v)                25 Hz, m/s (0 below 5 m/s)
    on_gps(t_meas, pos, vel)      5 Hz while GPS is up, NED; t_meas is when it was measured (latency)
    on_camera(t, frame, cam)      10 Hz if the estimator has `wants_camera = True`
    start(t, init)                once, at the start: init = rough initial pose (what a pre-flight alignment gives)
    estimate() -> {"p": (n, e, d), "v": ..., optional "sigma": (sn, se, sd)}
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from matrix.fleet import DT, Fleet  # noqa: E402

from .sensors import SensorSuite  # noqa: E402

LOG_HZ = 10


class Run:
    def __init__(self, world, mission=("airfield", "town", "lake", "south_peak", "airfield"), seed=0,
                 gps_off_at=60.0, gps_mode="denied", duration=600.0, wind=(4.0, 250.0, 0.6), alt=120.0,
                 start="airfield", heading=60.0, loop=True, camera=True, speed=16.0):
        self.world, self.seed, self.duration = world, seed, duration
        self.gps_off_at, self.gps_mode = gps_off_at, gps_mode
        self.fleet = Fleet(world, wind_ms=wind[0], wind_from=wind[1], turbulence=wind[2])
        self.fleet._seed = seed * 7
        self.fleet.spawn("nav", at=start, alt=alt, heading=heading)
        self.fleet.command("nav", "mission", waypoints=list(mission), loop=loop)
        self.fleet.command("nav", "speed", speed=speed)
        self.drone = self.fleet.drones["nav"]
        self.sensors = SensorSuite(world.sim, seed=seed, camera=camera)
        self.estimators = []
        self.wall = 0.0

    def add(self, est, name=None):
        est.name = name or getattr(est, "name", type(est).__name__)
        self.estimators.append(est)
        return est

    def _call(self, hook, *args):
        for e in self.estimators:
            fn = getattr(e, hook, None)
            if fn is not None:
                fn(*args)

    def go(self, progress=False):
        f, d, s = self.fleet, self.drone, self.sensors
        fdm = d.fdm
        every = lambda hz: max(1, round(1.0 / (hz * DT)))  # noqa: E731
        k_baro, k_mag, k_pit = every(s.baro.s.rate), every(s.mag.s.rate), every(s.pitot.s.rate)
        k_gps, k_cam, k_log = every(s.gps.s.rate), every(s.cam.s.rate) if s.cam else 0, every(LOG_HZ)
        cam_users = [e for e in self.estimators if getattr(e, "wants_camera", False)]
        init = {"p": fdm.p.copy() + s.rng.normal(0, [2.0, 2.0, 1.0]), "v": fdm.vel.copy() + s.rng.normal(0, 0.3, 3),
                "q": fdm.q.copy(), "yaw_sigma_deg": 3.0}
        self._call("start", 0.0, init)
        log = {"t": [], "p": [], "v": [], "q": [], "gps": [], "agl": [], "surface": []}
        tracks = {e.name: {"p": [], "v": [], "sigma": []} for e in self.estimators}
        n = int(self.duration / DT)
        w0 = time.time()
        for k in range(n):
            f.step()
            t = f.t
            if d.status != "flying":
                break
            if self.gps_off_at is not None and abs(t - self.gps_off_at) < DT / 2:
                s.gps.set_mode(self.gps_mode)
            gyro, acc = s.imu.measure(fdm, DT)
            self._call("on_imu", t, gyro, acc, DT)
            if k % k_baro == 0:
                self._call("on_baro", t, s.baro.measure(fdm, DT * k_baro))
            if k % k_mag == 0:
                thr = (d.pwm[5] - 1000) / 1000 if len(d.pwm) > 5 else 0.5
                self._call("on_mag", t, s.mag.measure(fdm, DT * k_mag, thr))
            if k % k_pit == 0:
                self._call("on_pitot", t, s.pitot.measure(fdm, DT * k_pit))
            if k % k_gps == 0:
                fix = s.gps.measure(fdm, t, DT * k_gps)
                if fix is not None:
                    self._call("on_gps", fix["t"], fix["pos"], fix["vel"])
            if cam_users and k % k_cam == 0:
                frame = s.cam.measure(fdm)
                for e in cam_users:
                    e.on_camera(t, frame, s.cam)
            if k % k_log == 0:
                log["t"].append(t); log["p"].append(fdm.p.copy()); log["v"].append(fdm.vel.copy())
                log["q"].append(fdm.q.copy()); log["gps"].append(s.gps.mode)
                pn, pe = float(fdm.p[0]), float(fdm.p[1])
                log["agl"].append(-float(fdm.p[2]) - self.world.top(pn, pe)); log["surface"].append(self.world.surface(pn, pe))
                for e in self.estimators:
                    est = e.estimate()
                    tracks[e.name]["p"].append(np.array(est["p"], float))
                    tracks[e.name]["v"].append(np.array(est.get("v", (np.nan,) * 3), float))
                    tracks[e.name]["sigma"].append(np.array(est.get("sigma", (np.nan,) * 3), float))
            if progress and k % int(60 / DT) == 0 and k:
                print(f"  t={t:5.0f} s  wall {time.time() - w0:5.1f} s", flush=True)
        self.wall = time.time() - w0
        out = {k: np.array(v) if k not in ("gps", "surface") else v for k, v in log.items()}
        out["tracks"] = {nm: {k: np.array(v) for k, v in tr.items()} for nm, tr in tracks.items()}
        out["crashed"] = d.status != "flying"
        out["gps_off_at"] = self.gps_off_at
        out["wall"] = self.wall
        return out


def errors(result, name):
    """Horizontal and vertical position error of one estimator over time."""
    p, e = result["p"], result["tracks"][name]["p"]
    m = min(len(p), len(e))
    dh = np.hypot(e[:m, 0] - p[:m, 0], e[:m, 1] - p[:m, 1])
    dv = np.abs(e[:m, 2] - p[:m, 2])
    return result["t"][:m], dh, dv


def distance_flown(result, since=None):
    t, p = result["t"], result["p"]
    i0 = 0 if since is None else int(np.searchsorted(t, since))
    return float(np.sum(np.hypot(np.diff(p[i0:, 0]), np.diff(p[i0:, 1]))))
