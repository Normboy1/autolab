"""Ways to connect the racing stack to a simulator.

``SimLink`` runs the lab's physics in-process and feeds the stack the same data
the official simulator sends (ATTITUDE, HIGHRES_IMU at 200 Hz, 640x360 camera
at 30 Hz with a frame of latency), so experiments are fast and repeatable.
The MAVLink front end in ``server.py`` serves the same data over UDP for code
that talks to the DCL simulator.
"""
import numpy as np

from . import spec
from .vision import Detection, project_gate


class OracleDetector:
    """Stand-in for the vision pipeline when you want speed: projects the true gates
    with range-dependent noise and dropout instead of rendering and detecting."""

    def __init__(self, gates, noise=0.03, dropout=0.15, max_range=30.0, seed=0):
        self.gates, self.noise, self.dropout, self.max_range = gates, noise, dropout, max_range
        self.rng = np.random.default_rng(seed)
        self.Rbc = spec.camera_to_body()

    def detect_from_pose(self, p, R_wb):
        out = []
        for g in self.gates:
            rel = g.center - p
            r = float(np.linalg.norm(rel))
            if r > self.max_range or float(g.normal @ rel) <= 0.3:
                continue
            uv = project_gate(g, p, R_wb)
            if uv is None or np.any(uv < 2) or np.any(uv[:, 0] > spec.WIDTH - 2) or np.any(uv[:, 1] > spec.HEIGHT - 2):
                continue
            if self.rng.random() < self.dropout:
                continue
            t_cam = (R_wb @ self.Rbc).T @ rel
            t_cam = t_cam + self.rng.normal(0, self.noise * (1 + 0.1 * r) * max(r, 1.0) * 0.3, 3)
            n_cam = (R_wb @ self.Rbc).T @ g.normal
            a, b = uv[2] - uv[0], uv[3] - uv[1]
            area = float(abs(a[0] * b[1] - a[1] * b[0]) / 2)
            out.append(Detection(corners=uv, center_px=uv.mean(axis=0), area=area, t_cam=t_cam, n_cam=n_cam))
        out.sort(key=lambda d: -d.area)
        return out


class SimLink:
    def __init__(self, sim, vehicle=0, camera="render", frame_latency=1, imu_hz=spec.IMU_HZ, cmd_hz=100.0,
                 frame_hz=spec.FRAME_RATE, seed=0, on_frame=None):
        self.sim, self.i = sim, vehicle
        self.camera = camera
        self.frame_latency = frame_latency
        self.imu_dt, self.cmd_dt, self.frame_dt = 1.0 / imu_hz, 1.0 / cmd_hz, 1.0 / frame_hz
        self.seed = seed
        self.on_frame_cb = on_frame
        self.frames = 0

    def run(self, racer, max_time=240.0):
        sim, i = self.sim, self.i
        oracle = OracleDetector(racer.gates, seed=self.seed) if self.camera == "oracle" else None
        dt = sim.dt
        t_imu = t_cmd = t_frame = 0.0
        queue = []                                     # frames waiting out their latency
        sim.set_mode(i, "attitude_thrust")
        sim.set_setpoint(i, attitude=[1, 0, 0, 0], thrust=0.0)
        while sim.time < max_time:
            t = sim.time
            st = sim.state(i)
            q = st["quaternion"]
            if t >= t_imu:
                t_imu += self.imu_dt
                racer.on_attitude(t, q)
                racer.on_imu(t, st["imu_accel"], st["imu_gyro"])
            if t >= t_frame:
                t_frame += self.frame_dt
                if oracle is not None:
                    dets = oracle.detect_from_pose(np.array(st["position"]), spec.quat_to_R(q))
                    queue.append((t, None, dets, q))
                else:
                    rgb = sim.camera(i)["rgb"]
                    queue.append((t, rgb, None, q))
                self.frames += 1
                if len(queue) > self.frame_latency:
                    tf, rgb, dets, qf = queue.pop(0)
                    d = racer.on_frame(tf, rgb=rgb, detections=dets, q_capture=qf)
                    if self.on_frame_cb:
                        self.on_frame_cb(tf, rgb, d, st)
            if t >= t_cmd:
                t_cmd += self.cmd_dt
                mode, payload, thrust = racer.command(t)
                if mode == "ctbr":
                    sim.set_mode(i, "ctbr")
                    sim.set_setpoint(i, body_rates=list(map(float, payload)), thrust=thrust)
                else:
                    sim.set_setpoint(i, attitude=list(map(float, payload)), thrust=thrust)
            sim.step(1)
            rs = sim.race_stats(i)
            if rs["finished"] or rs["dnf"] or st["crashed"]:
                break
            if racer.finished and sim.time > t + 2.0:
                break
        return sim.race_stats(i)
