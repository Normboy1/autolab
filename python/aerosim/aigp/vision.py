"""Orange-gate detector and pose estimate for the AIGP onboard camera (needs OpenCV).

Approach (the one VQ2 teams reported working): colour mask for the gate orange,
then keep only blobs that have a HOLE (a ring), because the walls, banners and
floor markings near the course share the gate colour; the hole's four corners
give the 1.5 m opening, and PnP on them gives the gate's position and normal in
the camera frame.
"""
from dataclasses import dataclass, field

import numpy as np

from . import spec

try:
    import cv2
except ImportError as e:  # pragma: no cover
    cv2 = None
    _err = e


@dataclass
class Detection:
    corners: np.ndarray            # 4x2 image points of the opening, TL TR BR BL
    center_px: np.ndarray
    area: float                    # hole area, px
    t_cam: np.ndarray = field(default=None)        # gate centre in the camera frame (OpenCV axes), m
    n_cam: np.ndarray = field(default=None)        # fly-through normal in the camera frame
    reproj_px: float = 0.0
    touches_border: bool = False

    @property
    def range(self):
        return float(np.linalg.norm(self.t_cam)) if self.t_cam is not None else float("nan")


def orange_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((h <= 16) | (h >= 172)) & (s >= 140) & (v >= 45)
    m = m.astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _order(c):
    c = c.reshape(-1, 2).astype(float)
    ctr = c.mean(axis=0)
    ang = np.arctan2(c[:, 1] - ctr[1], c[:, 0] - ctr[0])        # image y down: TL ~ -135 deg
    c = c[np.argsort(ang)]
    k = int(np.argmin(c.sum(axis=1)))                           # top-left has the smallest x + y
    return np.roll(c, -k, axis=0)                               # TL, TR, BR, BL (clockwise on screen)


def _quad(contour):
    peri = cv2.arcLength(contour, True)
    for eps in (0.02, 0.035, 0.05, 0.08):
        a = cv2.approxPolyDP(contour, eps * peri, True)
        if len(a) == 4 and cv2.isContourConvex(a):
            return a
    return None


class GateDetector:
    two_pass = True
    def __init__(self, min_hole_px=60, hole_ratio=0.12, K=None, inner=spec.GATE_INNER):
        if cv2 is None:
            raise ImportError(f"aerosim.aigp.vision needs OpenCV: pip install opencv-python-headless ({_err})")
        self.min_hole_px = min_hole_px
        self.hole_ratio = hole_ratio
        self.K = spec.K if K is None else K
        h = inner / 2
        # OpenCV's IPPE_SQUARE order for image corners TL, TR, BR, BL: X right, Y up, Z toward the camera
        self.obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)

    def detect(self, rgb):
        """Detections sorted nearest first (largest opening first).

        Farther gates and orange panels seen through a near gate's opening can touch its
        inner edge and break up the hole. Thin far structures vanish under a morphological
        opening while the near gate's thick bars stay, so the mask is searched twice, as is
        and opened, and the better fit of each gate is kept."""
        mask = orange_mask(rgb)
        dets = self._detect_mask(mask)
        if not self.two_pass:
            dets.sort(key=lambda d: -d.area)
            return dets
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        for d in self._detect_mask(opened):
            same = [k for k, e in enumerate(dets) if np.linalg.norm(e.center_px - d.center_px) < 20.0]
            if not same:
                dets.append(d)
            elif d.reproj_px < dets[same[0]].reproj_px:
                dets[same[0]] = d
        dets.sort(key=lambda d: -d.area)
        return dets

    def _detect_mask(self, mask):
        H, W = mask.shape
        contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        if hier is None:
            return out
        hier = hier[0]
        holes = {}
        for i, c in enumerate(contours):
            parent = hier[i][3]
            if parent >= 0 and cv2.contourArea(c) >= 0.25 * self.min_hole_px:
                holes.setdefault(parent, []).append(c)
        for parent, hs in holes.items():
            # a farther gate seen through the opening splits or dents the hole: the convex hull of
            # all of a ring's holes is the opening
            hull = cv2.convexHull(np.vstack(hs))
            area = cv2.contourArea(hull)
            parea = cv2.contourArea(contours[parent])
            if area < self.min_hole_px or parea <= 0 or area / parea < self.hole_ratio or area / parea > 0.6:
                continue
            hx, hy, hw, hh = cv2.boundingRect(hull)
            if hx <= 1 or hy <= 1 or hx + hw >= W - 1 or hy + hh >= H - 1:
                continue                      # the opening itself is cut by the image edge
            q = _quad(hull)
            if q is None:
                continue
            corners = _order(q)
            x, y, w, h = cv2.boundingRect(contours[parent])
            border = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
            d = Detection(corners=corners, center_px=corners.mean(axis=0), area=float(area), touches_border=border)
            self._pose(d)
            if d.t_cam is not None and d.reproj_px < 3.0:
                out.append(d)
        out.sort(key=lambda d: -d.area)
        return out

    def _pose(self, d):
        ok, rvec, tvec = cv2.solvePnP(self.obj, d.corners.astype(np.float64), self.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return
        R, _ = cv2.Rodrigues(rvec)
        t = tvec.reshape(3)
        if t[2] <= 0.3:
            return
        n = R[:, 2]
        if n[2] < 0:            # the fly-through normal points away from the camera when approaching
            n = -n
        proj, _ = cv2.projectPoints(self.obj, rvec, tvec, self.K, None)
        d.reproj_px = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - d.corners) ** 2, axis=1))))
        d.t_cam = t
        d.n_cam = n


def project_gate(gate, p_world, R_wb, outer=False):
    """Image corners (4x2) of a gate for a drone at p_world with attitude R_wb, or None if behind the camera."""
    Rbc = spec.camera_to_body()
    P = gate.corners(outer)
    cam = (P - p_world) @ R_wb @ Rbc            # world -> body -> camera (row vectors)
    if np.any(cam[:, 2] <= 0.1):
        return None
    uv = cam[:, :2] / cam[:, 2:3]
    return np.column_stack([spec.FX * uv[:, 0] + spec.CX, spec.FY * uv[:, 1] + spec.CY])
