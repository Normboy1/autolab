"""Camera-only perception: detect people and vehicles in frames, geolocate them, keep tracks.

Detectors return [(cls, conf, x0, y0, x1, y1)] in pixels, cls in CLASSES.
  YoloDetector    an Ultralytics model trained on onboard frames (tools/surveil.py train-detector)
  OracleDetector  boxes from the renderer's segmentation, with misses and jitter (for tests / fast data)
The Tracker geolocates each box (bottom centre = where it stands on the ground) with the camera
pose and the terrain, then runs a constant-velocity Kalman filter per target with gated
nearest-neighbour association. Nothing in here looks at simulator truth except OracleDetector.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .camera import labels_from_seg
from .targets import CLASSES


class OracleDetector:
    def __init__(self, world, p_miss=0.08, jitter_px=1.5, seed=0):
        self.world = world
        self.p_miss, self.jitter = p_miss, jitter_px
        self.rng = np.random.default_rng(seed)

    def __call__(self, rgb, seg=None):
        out = []
        for k, kind, x0, y0, x1, y1, n in labels_from_seg(seg, self.world, min_pixels=8):
            if self.rng.random() < self.p_miss:
                continue
            j = self.rng.normal(0, self.jitter, 4)
            out.append((kind, float(np.clip(0.6 + n / 400.0, 0.6, 0.98)), x0 + j[0], y0 + j[1], x1 + j[2], y1 + j[3]))
        return out


class YoloDetector:
    def __init__(self, weights, conf=0.35, device=None, imgsz=640):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz
        if device is None:
            try:
                import torch
                device = "mps" if torch.backends.mps.is_available() else "cpu"
            except Exception:  # noqa: BLE001
                device = "cpu"
        self.device = device

    def __call__(self, rgb, seg=None):
        r = self.model.predict(rgb[:, :, ::-1], imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        out = []
        for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            out.append((CLASSES[int(c)], float(s), *map(float, b)))
        return out


@dataclass
class Track:
    id: int
    cls: str
    x: np.ndarray                     # n, e, vn, ve
    P: np.ndarray
    ground: float
    t_first: float
    t_last: float
    hits: int = 1
    conf: float = 0.0
    votes: dict = field(default_factory=dict)
    first_pos: tuple = (0.0, 0.0)
    pix: tuple = None                 # last box centre, normalised -1..1
    box_h: float = 0.0

    @property
    def confirmed(self):
        return self.hits >= 3

    def summary(self, t):
        return {"id": self.id, "cls": self.cls, "n": round(float(self.x[0]), 1), "e": round(float(self.x[1]), 1),
                "vn": round(float(self.x[2]), 2), "ve": round(float(self.x[3]), 2),
                "speed": round(float(np.hypot(self.x[2], self.x[3])), 2), "conf": round(self.conf, 2),
                "hits": self.hits, "age_s": round(t - self.t_last, 1), "first_seen_s": round(self.t_first, 1),
                "sigma_m": round(float(math.sqrt(max(self.P[0, 0], self.P[1, 1]))), 1)}


class Tracker:
    def __init__(self, cam, gate=(9.0, 18.0), drop_s=12.0, q=(0.6, 2.5), meas_sigma=(2.5, 3.5)):
        self.cam = cam
        self.gate = dict(zip(CLASSES, gate))
        self.drop_s = drop_s
        self.q = dict(zip(CLASSES, q))
        self.r = dict(zip(CLASSES, meas_sigma))
        self.tracks = []
        self.next_id = 1
        self.t = 0.0

    def predict(self, t):
        dt = t - self.t
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        for tr in self.tracks:
            qa = self.q[tr.cls]
            Q = qa ** 2 * np.array([[dt ** 3 / 3, 0, dt ** 2 / 2, 0], [0, dt ** 3 / 3, 0, dt ** 2 / 2],
                                    [dt ** 2 / 2, 0, dt, 0], [0, dt ** 2 / 2, 0, dt]])
            tr.x = F @ tr.x
            tr.P = F @ tr.P @ F.T + Q
        self.t = t
        self.tracks = [tr for tr in self.tracks if t - tr.t_last < (self.drop_s if tr.confirmed else 2.5)]

    def update(self, sim, dets, pos, quat, t):
        """Fold one frame's detections in; returns [(det, track)] for this frame."""
        self.predict(t)
        W, H = self.cam.m.width, self.cam.m.height
        meas = []
        for d in dets:
            cls, conf, x0, y0, x1, y1 = d
            gp = self.cam.geolocate(sim, 0.5 * (x0 + x1), y1 - 0.15 * (y1 - y0), pos, quat)
            if gp is None:
                continue
            slant = float(np.linalg.norm(gp - np.asarray(pos)))
            meas.append((d, gp, slant))
        used = set()
        pairs = []
        for d, gp, slant in sorted(meas, key=lambda m: -m[0][1]):
            cls = d[0]
            best, bd = None, None
            for tr in self.tracks:
                if tr.id in used or (tr.cls != cls and tr.confirmed):
                    continue
                dist = float(np.hypot(gp[0] - tr.x[0], gp[1] - tr.x[1]))
                g = self.gate[cls] + 2.0 * math.sqrt(max(tr.P[0, 0], tr.P[1, 1]))
                if dist < g and (bd is None or dist < bd):
                    best, bd = tr, dist
            r = self.r[cls] * (1.0 + slant / 150.0)            # geolocation error grows with range
            R = np.eye(2) * r * r
            if best is None:
                tr = Track(self.next_id, cls, np.array([gp[0], gp[1], 0.0, 0.0]), np.diag([r * r, r * r, 9.0, 9.0]),
                           float(-gp[2]), t, t, conf=d[1], first_pos=(float(gp[0]), float(gp[1])))
                tr.votes = {cls: d[1]}
                self.next_id += 1
                self.tracks.append(tr)
            else:
                tr = best
                Hm = np.zeros((2, 4)); Hm[0, 0] = Hm[1, 1] = 1.0
                y = gp[:2] - Hm @ tr.x
                S = Hm @ tr.P @ Hm.T + R
                K = tr.P @ Hm.T @ np.linalg.inv(S)
                tr.x = tr.x + K @ y
                tr.P = (np.eye(4) - K @ Hm) @ tr.P
                tr.hits += 1
                tr.t_last = t
                tr.ground = 0.8 * tr.ground + 0.2 * float(-gp[2])
                tr.conf = 0.7 * tr.conf + 0.3 * d[1]
                tr.votes[cls] = tr.votes.get(cls, 0.0) + d[1]
                tr.cls = max(tr.votes, key=tr.votes.get)
            used.add(tr.id)
            _, _, x0, y0, x1, y1 = d
            tr.pix = ((x0 + x1) / W - 1.0, (y0 + y1) / H - 1.0)
            tr.box_h = (y1 - y0)
            pairs.append((d, tr))
        return pairs

    def get(self, tid):
        for tr in self.tracks:
            if tr.id == tid:
                return tr
        return None

    def confirmed(self):
        return [tr for tr in self.tracks if tr.confirmed]
