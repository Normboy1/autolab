"""Load your own gate detectors: YOLO (Ultralytics .pt or ONNX) for boxes, masks or keypoints.

    from aerosim.aigp.detectors import load_detector
    det = load_detector("models/gates-pose.pt")      # or .onnx, or a .json/.yaml config, or "classic"
    detections = det.detect(rgb)                     # list of vision.Detection, nearest first

Every detector returns `vision.Detection`s: the four corners of the gate *opening* (TL, TR, BR,
BL) and the gate's pose in the camera frame from PnP, which is what the racer's estimator
(GateMapEstimator) fuses. How the corners are found depends on the model's task:

  pose     keypoints. The first 4 keypoints (or "keypoints": [i, j, k, l]) are the opening's
           corners, in any order; set "corners": "outer" if they mark the outer frame.
  segment  instance mask. A ring-shaped mask (the frame) gives the opening as its hole, fitted
           like the classic detector; a filled mask gives the outer frame's quad.
  detect   box. The box is taken as the outer frame ("box": "outer", default) or the opening
           ("box": "inner"). A box can't show the gate's angle, so the pose assumes the gate
           faces the camera: good for range and bearing only.

The task, class names and keypoint shape are read from the model (Ultralytics metadata, in
.pt files and in its ONNX exports). Config keys (JSON/YAML, all optional but "model"):

    {"model": "gates.onnx", "task": "auto", "conf": 0.35, "iou": 0.5, "imgsz": 640,
     "classes": null,            # class ids to keep (default: all)
     "keypoints": [0, 1, 2, 3], "corners": "inner", "box": "outer", "max_det": 10,
     "inner_m": 1.5, "outer_m": 2.7}       # gate opening / outer size for PnP

"classic" (or no detector) is the lab's colour-based GateDetector.
"""
import ast
import json
import os

import cv2
import numpy as np

from . import spec
from .vision import Detection, GateDetector, _order, _quad

TASKS = ("detect", "segment", "pose")


def _sq(size):
    h = size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


class YoloGateDetector:
    """Shared post-processing: model outputs -> gate Detections with PnP poses."""

    def __init__(self, cfg, K=None):
        self.cfg = cfg
        self.conf = float(cfg.get("conf", 0.35))
        self.iou = float(cfg.get("iou", 0.5))
        self.max_det = int(cfg.get("max_det", 10))
        self.classes = cfg.get("classes")
        self.kpt_idx = list(cfg.get("keypoints", [0, 1, 2, 3]))
        self.kpt_corners = cfg.get("corners", "inner")
        self.box_corners = cfg.get("box", "outer")
        self.K = spec.K if K is None else np.asarray(K, float)
        self.obj_inner = _sq(float(cfg.get("inner_m", spec.GATE_INNER)))
        self.obj_outer = _sq(float(cfg.get("outer_m", spec.GATE_OUTER)))
        self.classic = GateDetector(K=self.K)          # its hole-in-ring fitter, for masks
        self.task = None
        self.last_raw = []                              # (kind, data) of the last frame, for drawing

    # each backend fills these: list of dicts {"box": xyxy, "score", "cls", "kpts": (n,3)?, "mask": HxW?}
    def _predict(self, rgb):
        raise NotImplementedError

    def detect(self, rgb):
        H, W = rgb.shape[:2]
        raw = self._predict(rgb)
        if self.classes is not None:
            raw = [r for r in raw if int(r["cls"]) in self.classes]
        raw = sorted(raw, key=lambda r: -r["score"])[: self.max_det]
        self.last_raw = raw
        out = []
        for r in raw:
            d = None
            if self.task == "pose" and r.get("kpts") is not None:
                d = self._from_keypoints(r, W, H)
            elif self.task == "segment" and r.get("mask") is not None:
                d = self._from_mask(r)
            if d is None and self.task in ("detect", "segment", "pose"):
                d = self._from_box(r, W, H)
            if d is not None:
                d.score, d.kind = float(r["score"]), self.task
                out.append(d)
        out.sort(key=lambda d: -d.area)
        return out

    def _solve(self, corners, obj, kind_area):
        d = Detection(corners=corners, center_px=corners.mean(axis=0), area=float(kind_area))
        ok, rvec, tvec = cv2.solvePnP(obj, corners.astype(np.float64), self.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        R, _ = cv2.Rodrigues(rvec)
        t = tvec.reshape(3)
        if t[2] <= 0.3:
            return None
        n = R[:, 2]
        if n[2] < 0:
            n = -n
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, None)
        d.reproj_px = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners) ** 2, axis=1))))
        d.t_cam, d.n_cam = t, n
        return d

    def _border(self, xyxy, W, H):
        x1, y1, x2, y2 = xyxy
        return x1 <= 1 or y1 <= 1 or x2 >= W - 1 or y2 >= H - 1

    def _from_keypoints(self, r, W, H):
        k = np.asarray(r["kpts"], float)
        if len(k) < max(self.kpt_idx) + 1:
            return None
        pts = k[self.kpt_idx]
        if pts.shape[1] > 2 and np.any(pts[:, 2] < 0.3):        # a corner not visible
            return None
        corners = _order(pts[:, :2])
        obj = self.obj_outer if self.kpt_corners == "outer" else self.obj_inner
        d = self._solve(corners, obj, cv2.contourArea(corners.astype(np.float32)))
        if d is not None:
            d.touches_border = self._border(r["box"], W, H)
        return d

    def _from_mask(self, r):
        m = (np.asarray(r["mask"]) > 0.5).astype(np.uint8) * 255
        dets = self.classic._detect_mask(m)                      # ring -> opening (with PnP)
        if dets:
            return dets[0]
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            return None
        q = _quad(max(cs, key=cv2.contourArea))
        if q is None:
            return None
        corners = _order(q)
        return self._solve(corners, self.obj_outer, cv2.contourArea(corners.astype(np.float32)))

    def _from_box(self, r, W, H):
        x1, y1, x2, y2 = r["box"]
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)
        obj = self.obj_inner if self.box_corners == "inner" else self.obj_outer
        d = self._solve(corners, obj, (x2 - x1) * (y2 - y1))
        if d is not None:
            d.touches_border = self._border(r["box"], W, H)
        return d

    def describe(self):
        return f"{type(self).__name__}: task={self.task}, classes={getattr(self, 'names', None)}, conf={self.conf}"


class UltralyticsGateDetector(YoloGateDetector):
    """A YOLO .pt (v5u/v8/v11/YOLO26...) through the ultralytics package."""

    def __init__(self, cfg, K=None):
        super().__init__(cfg, K)
        from ultralytics import YOLO
        self.model = YOLO(cfg["model_path"], task=None if cfg.get("task", "auto") == "auto" else cfg["task"])
        self.task = self.model.task if cfg.get("task", "auto") == "auto" else cfg["task"]
        if self.task not in TASKS:
            raise ValueError(f"YOLO task {self.task!r} not supported: use a detect, segment or pose model")
        self.names = getattr(self.model, "names", None)
        self.imgsz = cfg.get("imgsz")

    def _predict(self, rgb):
        kw = dict(conf=self.conf, iou=self.iou, verbose=False, max_det=self.max_det)
        if self.imgsz:
            kw["imgsz"] = self.imgsz
        res = self.model.predict(rgb[..., ::-1].copy(), retina_masks=True, **kw)[0]   # ultralytics wants BGR
        out = []
        if res.boxes is None:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy()
        kp = res.keypoints.data.cpu().numpy() if getattr(res, "keypoints", None) is not None else None
        ms = res.masks.data.cpu().numpy() if getattr(res, "masks", None) is not None else None
        for i in range(len(xyxy)):
            r = {"box": xyxy[i], "score": float(conf[i]), "cls": int(cls[i])}
            if kp is not None:
                r["kpts"] = kp[i]
            if ms is not None:
                m = ms[i]
                if m.shape != rgb.shape[:2]:
                    m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
                r["mask"] = m
            out.append(r)
        return out


class OnnxGateDetector(YoloGateDetector):
    """A YOLO exported to ONNX (Ultralytics `export(format="onnx")`), run with onnxruntime.

    Handles both raw heads, (1, 4 + nc [+ 32 | + nk*3], N) needing NMS, and end-to-end
    (NMS-free) heads, (1, N, 6 [+ 32 | + nk*3]) as boxes xyxy, score, class."""

    def __init__(self, cfg, K=None):
        super().__init__(cfg, K)
        import onnxruntime as ort
        self.sess = ort.InferenceSession(cfg["model_path"], providers=["CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map or {}
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        hw = inp.shape[2:4]
        imgsz = cfg.get("imgsz") or (meta.get("imgsz") and ast.literal_eval(meta["imgsz"]))
        if isinstance(imgsz, int):
            imgsz = [imgsz, imgsz]
        if not imgsz:
            imgsz = [d if isinstance(d, int) else 640 for d in hw]
        self.imgsz = [int(imgsz[0]), int(imgsz[1])]
        self.task = cfg.get("task", "auto")
        if self.task == "auto":
            self.task = meta.get("task") or ("segment" if len(self.sess.get_outputs()) > 1 else "detect")
        if self.task not in TASKS:
            raise ValueError(f"YOLO task {self.task!r} not supported: use a detect, segment or pose model")
        kpt = meta.get("kpt_shape")
        self.kpt_shape = list(ast.literal_eval(kpt)) if kpt else ([4, 3] if self.task == "pose" else None)
        names = meta.get("names")
        try:
            self.names = ast.literal_eval(names) if names else None      # "{0: 'gate'}" from ultralytics
        except Exception:
            self.names = names
        self.nc = len(self.names) if isinstance(self.names, dict) else int(cfg.get("nc", 1))
        self.end2end = cfg.get("end2end")
        if self.end2end is None:
            self.end2end = str(meta.get("end2end", "")).lower() == "true"

    def _letterbox(self, rgb):
        h, w = rgb.shape[:2]
        th, tw = self.imgsz
        s = min(th / h, tw / w)
        nh, nw = int(round(h * s)), int(round(w * s))
        top, left = (th - nh) // 2, (tw - nw) // 2
        img = np.full((th, tw, 3), 114, np.uint8)
        img[top:top + nh, left:left + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = img.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        return x, s, left, top

    def _predict(self, rgb):
        H, W = rgb.shape[:2]
        x, s, left, top = self._letterbox(rgb)
        outs = self.sess.run(None, {self.in_name: x})
        pred = outs[0][0]
        protos = outs[1][0] if len(outs) > 1 and self.task == "segment" else None
        nk = int(np.prod(self.kpt_shape)) if self.task == "pose" else 0
        nm = protos.shape[0] if protos is not None else 0
        rows = []
        if self.end2end or (pred.ndim == 2 and pred.shape[1] == 6 + nm + nk and pred.shape[0] > pred.shape[1]):
            for p in pred:                                  # x1 y1 x2 y2 score cls [mask coeffs] [kpts]
                if p[4] < self.conf:
                    continue
                rows.append((p[:4].copy(), float(p[4]), int(p[5]), p[6:6 + nm], p[6 + nm:6 + nm + nk]))
        else:
            P = pred.T                                      # N x (4 + nc + nm + nk), boxes cx cy w h
            sc = P[:, 4:4 + self.nc]
            cls = sc.argmax(1)
            conf = sc.max(1)
            keep = conf >= self.conf
            P, cls, conf = P[keep], cls[keep], conf[keep]
            if len(P):
                b = P[:, :4]
                xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
                idx = cv2.dnn.NMSBoxes([[float(a), float(b_), float(c - a), float(d - b_)] for a, b_, c, d in xyxy],
                                       conf.tolist(), self.conf, self.iou)
                for i in np.asarray(idx).reshape(-1)[: self.max_det]:
                    o = 4 + self.nc
                    rows.append((xyxy[i], float(conf[i]), int(cls[i]), P[i, o:o + nm], P[i, o + nm:o + nm + nk]))
        out = []
        for box, score, c, mc, kp in rows:
            bx = (box - np.array([left, top, left, top])) / s
            bx = np.clip(bx, 0, [W, H, W, H])
            r = {"box": bx, "score": score, "cls": c}
            if nk:
                k = np.asarray(kp, float).reshape(self.kpt_shape)
                k[:, 0] = (k[:, 0] - left) / s
                k[:, 1] = (k[:, 1] - top) / s
                if k.shape[1] == 2:
                    k = np.concatenate([k, np.ones((len(k), 1))], 1)
                r["kpts"] = k
            if protos is not None and nm:
                r["mask"] = self._mask(mc, protos, box, s, left, top, W, H)
            out.append(r)
        return out

    def _mask(self, coeffs, protos, box_in, s, left, top, W, H):
        c, mh, mw = protos.shape
        m = 1.0 / (1.0 + np.exp(-(coeffs @ protos.reshape(c, -1)))).reshape(mh, mw)
        th, tw = self.imgsz
        m = cv2.resize(m, (tw, th), interpolation=cv2.INTER_LINEAR)
        x1, y1, x2, y2 = box_in.astype(int)
        crop = np.zeros_like(m)
        crop[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 1
        m = m * crop
        nh, nw = int(round(H * s)), int(round(W * s))
        m = m[top:top + nh, left:left + nw]
        return cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)


class ClassicGateDetector(GateDetector):
    """The lab's colour + geometry detector, with the same describe()/last_raw as the YOLO ones."""
    task = "classic"
    last_raw = []

    def describe(self):
        return "classic colour detector (orange frame, hole fit, PnP)"


def _read_config(path):
    with open(path) as f:
        if path.endswith((".yaml", ".yml")):
            import yaml
            return yaml.safe_load(f) or {}
        return json.load(f)


def load_detector(spec_=None, K=None, **overrides):
    """A detector from None / "classic", a model (.pt .onnx) or a config (.json .yaml)."""
    if spec_ in (None, "", "classic"):
        return ClassicGateDetector(K=K)
    p = os.path.abspath(spec_)
    if p.endswith((".json", ".yaml", ".yml")):
        cfg = _read_config(p)
        cfg["model_path"] = os.path.join(os.path.dirname(p), cfg["model"])
    else:
        cfg = {"model": os.path.basename(p), "model_path": p}
        stem = os.path.splitext(p)[0]
        for ext in (".json", ".yaml", ".yml"):          # gates.onnx + gates.json
            if os.path.exists(stem + ext):
                cfg = {**_read_config(stem + ext), "model_path": p}
                break
    cfg.update(overrides)
    ext = os.path.splitext(cfg["model_path"])[1].lower()
    if ext == ".onnx":
        return OnnxGateDetector(cfg, K)
    if ext in (".pt", ".pth"):
        return UltralyticsGateDetector(cfg, K)
    raise ValueError(f"unknown detector model type {ext!r}: use .pt (Ultralytics) or .onnx")


def draw(img_bgr, detector, detections, color=(0, 255, 255)):
    """Overlay what the detector saw: raw boxes / keypoints / masks and the fitted openings."""
    for r in getattr(detector, "last_raw", []) or []:
        x1, y1, x2, y2 = map(int, r["box"])
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (255, 160, 40), 1, cv2.LINE_AA)
        cv2.putText(img_bgr, f"{r['score']:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 160, 40), 1, cv2.LINE_AA)
        if r.get("mask") is not None:
            m = r["mask"] > 0.5
            img_bgr[m] = (0.6 * img_bgr[m] + 0.4 * np.array([255, 80, 200])).astype(np.uint8)
        if r.get("kpts") is not None:
            for kx, ky, *_ in r["kpts"]:
                cv2.circle(img_bgr, (int(kx), int(ky)), 4, (0, 255, 0), -1, cv2.LINE_AA)
    for d in detections:
        c = d.corners.astype(np.int32)
        cv2.polylines(img_bgr, [c], True, color, 2, cv2.LINE_AA)
        if d.t_cam is not None:
            cx, cy = d.center_px.astype(int)
            cv2.putText(img_bgr, f"{d.range:.1f} m", (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img_bgr
