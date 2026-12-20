"""AI Grand Prix style random courses.

Built from the published format: orange 1.5 m gates (2.7 m outside), start gate,
gates in order, finish; closest gates about 7.5 m apart; hall courses with a
stacked double gate. Spacing, turn and height ranges are ESTIMATES chosen to
cover both published courses (VQ2: 15 gates over about 243 m; PQ: ten gates).
Use them for training and as unseen test courses.
"""
import json
import math

import numpy as np

from . import spec

ORANGE_LINEAR = [round(((c / 255 + 0.055) / 1.055) ** 2.4, 4) for c in spec.GATE_RGB]
GATE_DEFAULTS = {"width": spec.GATE_INNER, "height": spec.GATE_INNER, "frame": (spec.GATE_OUTER - spec.GATE_INNER) / 2,
                 "depth": spec.GATE_DEPTH, "color": ORANGE_LINEAR, "illuminated": False}


def _seg_dist(c, a, b):
    ab = b - a
    t = float(np.clip((c - a) @ ab / (ab @ ab + 1e-9), 0.0, 1.0))
    return float(np.linalg.norm(c - (a + t * ab)))


def _bisector_yaws(P, closed):
    n = len(P)
    yaws = []
    for i in range(n):
        v = np.zeros(2)
        if i > 0 or closed:
            d = P[i, :2] - P[i - 1, :2]
            v += d / (np.linalg.norm(d) + 1e-9)
        if i < n - 1 or closed:
            d = P[(i + 1) % n, :2] - P[i, :2]
            v += d / (np.linalg.norm(d) + 1e-9)
        yaws.append(math.degrees(math.atan2(v[1], v[0])))
    return yaws


def random_course(seed, n_gates=None, closed=None, bounds=(45.0, 24.0), spacing=(8.0, 20.0), max_turn_deg=110.0,
                  height=(1.6, 4.8), min_sep=7.5, double_gate_prob=0.3, avoid=(), name=None):
    """Random course as a track dict (data/tracks JSON format). Deterministic in `seed`."""
    rng = np.random.default_rng(seed)
    if closed is None:
        closed = bool(rng.random() < 0.5)
    if n_gates is None:
        n_gates = int(rng.integers(7, 14 if closed else 16))
    for attempt in range(400):
        P = []
        start = np.array([rng.uniform(-bounds[0] + 8, -bounds[0] + 20), rng.uniform(-bounds[1] + 5, bounds[1] - 5)])
        heading = rng.uniform(-0.6, 0.6)
        p = start + np.array([math.cos(heading), math.sin(heading)]) * rng.uniform(4.0, 7.0)
        P.append([p[0], p[1], rng.uniform(*height)])
        ok = True
        for k in range(1, n_gates):
            placed = False
            for _ in range(60):
                turn = math.radians(rng.uniform(-max_turn_deg, max_turn_deg))
                if closed and k > n_gates // 2:      # steer back toward the start
                    back = math.atan2(start[1] - p[1], start[0] - p[0])
                    err = (back - heading + math.pi) % (2 * math.pi) - math.pi
                    turn = 0.6 * turn * 0.5 + np.clip(err, -math.radians(max_turn_deg), math.radians(max_turn_deg)) * 0.7
                h = heading + turn
                d = rng.uniform(*spacing)
                q = p + d * np.array([math.cos(h), math.sin(h)])
                if abs(q[0]) > bounds[0] - 4 or abs(q[1]) > bounds[1] - 4:
                    continue
                if any(math.hypot(q[0] - g[0], q[1] - g[1]) < min_sep for g in P):
                    continue
                if any(_seg_dist(np.array(g[:2]), p, q) < 3.5 for g in P[:-1]):
                    continue          # the new leg would fly through another gate's frame
                if any(_seg_dist(np.asarray(o, float), p, q) < 3.0 or math.hypot(q[0] - o[0], q[1] - o[1]) < 4.0 for o in avoid):
                    continue          # hall pillars
                P.append([q[0], q[1], rng.uniform(*height)])
                heading, p = h, q
                placed = True
                break
            if not placed:
                ok = False
                break
        if not ok:
            continue
        P = np.array(P)
        if closed:
            close = math.hypot(*(P[0, :2] - P[-1, :2]))
            if any(_seg_dist(P[k, :2], P[-1, :2], P[0, :2]) < 3.5 for k in range(1, len(P) - 1)):
                continue
            if not (min_sep <= close <= spacing[1] * 1.4):
                continue
            # no sharp reversal at the start / finish gate
            a = P[0, :2] - P[-1, :2]
            b = P[1, :2] - P[0, :2]
            cosang = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
            if cosang < math.cos(math.radians(max_turn_deg)):
                continue
        break
    else:
        raise RuntimeError("could not place a course; loosen the limits")
    yaws = _bisector_yaws(P, closed)
    gates = [{"name": f"gate_{i + 1:02d}", "position": [round(P[i, 0], 2), round(P[i, 1], 2), round(-P[i, 2], 2)],
              "yaw_deg": round(yaws[i], 1)} for i in range(len(P))]
    # a stacked double gate (fly the lower opening, then back through the upper after a split-S)
    # only where the course turns back after the gate (the upper half is flown in reverse)
    cand = [k for k in range(2, len(gates) - 2)
            if np.dot(P[k + 1, :2] - P[k, :2], [math.cos(math.radians(yaws[k])), math.sin(math.radians(yaws[k]))]) < 0]
    if closed and cand and rng.random() < double_gate_prob:
        k = int(cand[rng.integers(len(cand))])
        g = gates[k]
        lower = dict(g, name=g["name"] + "_lower", position=[g["position"][0], g["position"][1], -1.75], ground_posts=True)
        upper = dict(g, name=g["name"] + "_upper", position=[g["position"][0], g["position"][1], -1.75 - spec.GATE_OUTER],
                     yaw_deg=round((g["yaw_deg"] + 180.0 + 180.0) % 360.0 - 180.0, 1), ground_posts=False)
        gates[k:k + 1] = [lower, upper]
    d0 = np.array([math.cos(math.radians(gates[0]["yaw_deg"])), math.sin(math.radians(gates[0]["yaw_deg"]))])
    sp = P[0, :2] - d0 * rng.uniform(4.0, 6.0)
    sp = np.clip(sp, [-bounds[0] + 1.5, -bounds[1] + 1.5], [bounds[0] - 1.5, bounds[1] - 1.5])
    return {"name": name or f"random_{seed}", "description": "AI Grand Prix style random course (generated)",
            "laps": 2 if closed else 1, "loop": closed, "crash_on_collision": True,
            "start": {"position": [round(sp[0], 2), round(sp[1], 2), -0.05], "yaw_deg": gates[0]["yaw_deg"]},
            "gate_defaults": GATE_DEFAULTS, "gates": gates}


def course_length(track):
    P = np.array([g["position"] for g in track["gates"]])
    L = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
    if track.get("loop", True):
        L += float(np.linalg.norm(P[0] - P[-1]))
    return L


def to_json(track):
    return json.dumps(track)
