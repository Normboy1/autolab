"""Formation shapes: where each wingman sits relative to the leader.

Slots are (metres behind, metres right) in the leader's track frame. `slots(shape, n, spacing)` returns one
for each of the n wingmen.
"""
from __future__ import annotations

import math

SHAPES = ("v", "echelon", "line", "column", "diamond", "ring")


def slots(shape, n, spacing=20.0):
    s = float(spacing)
    out = []
    for i in range(1, n + 1):
        k, side = (i + 1) // 2, (-1 if i % 2 else 1)       # pairs, left then right
        if shape == "v":
            out.append((k * s, side * k * s))
        elif shape == "echelon":
            out.append((i * s, i * s))
        elif shape == "line":
            out.append((0.0, side * k * s))
        elif shape == "column":
            out.append((i * 1.3 * s, 0.0))
        elif shape == "diamond":                           # diamonds of four, one behind the other
            b, r = ((0, 0), (1, -1), (1, 1), (2, 0))[i % 4]
            out.append(((b + 3 * (i // 4)) * s, r * s))
        elif shape == "ring":                              # evenly round a circle, the leader at the front
            R = max(s, s / (2 * math.sin(math.pi / (n + 1))))
            a = 2 * math.pi * i / (n + 1)
            out.append((R * (1 - math.cos(a)), R * math.sin(a)))
        else:
            raise ValueError(f"unknown formation {shape!r}; formations: {', '.join(SHAPES)}")
    return out
