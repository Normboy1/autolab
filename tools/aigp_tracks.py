"""Writes the AI Grand Prix style tracks and halls in data/ (run from the repository root).

Gate size, colour, counts and the course format follow what the organizers and
teams published (see docs/aigp.md). Gate POSITIONS are not public: the layouts
below are designed to match the published facts (15 gates and about 243 m for
the second virtual qualifier; ten gates with a stacked double gate, closest
gates 7.54 m apart and two laps for the physical qualifier) and are otherwise
guesses.
"""
import json
import math
import os

# sRGB (249, 61, 11), the gate orange a VQ2 team measured, converted to linear RGB
ORANGE = [round(((c / 255 + 0.055) / 1.055) ** 2.4, 4) for c in (249, 61, 11)]
GATE = {"width": 1.5, "height": 1.5, "frame": 0.6, "depth": 0.26, "color": ORANGE, "illuminated": False}


def headings(pts, closed):
    """Fly-through yaw at each gate: bisector of the incoming and outgoing legs."""
    out = []
    n = len(pts)
    for i in range(n):
        p = pts[i]
        a = pts[i - 1] if (i > 0 or closed) else None
        b = pts[(i + 1) % n] if (i < n - 1 or closed) else None
        v = [0.0, 0.0]
        for q, s in ((a, 1), (b, 1)):
            if q is None:
                continue
            d = [(p[0] - q[0]) if q is a else (q[0] - p[0]), (p[1] - q[1]) if q is a else (q[1] - p[1])]
            L = math.hypot(*d) or 1.0
            v = [v[0] + d[0] / L, v[1] + d[1] / L]
        out.append(math.degrees(math.atan2(v[1], v[0])))
    return out


def length(pts, closed):
    L = sum(math.dist(pts[i][:3], pts[i + 1][:3]) for i in range(len(pts) - 1))
    return L + (math.dist(pts[-1][:3], pts[0][:3]) if closed else 0.0)


def track(name, desc, pts, laps, start, closed, yaw_override=None):
    yaws = headings(pts, closed)
    if yaw_override:
        for k, v in yaw_override.items():
            yaws[k] = v
    gates = []
    for i, (p, y) in enumerate(zip(pts, yaws)):
        g = {"name": p[3] if len(p) > 3 else f"gate_{i + 1:02d}", "position": [round(p[0], 2), round(p[1], 2), round(-p[2], 2)],
             "yaw_deg": round(y, 1)}
        gates.append(g)
    return {"name": name, "description": desc, "laps": laps, "loop": closed, "crash_on_collision": True,
            "start": {"position": start, "yaw_deg": round(yaws[0], 1)},
            "gate_defaults": GATE, "gates": gates}


def main():
    os.makedirs("data/tracks", exist_ok=True)
    # ---------------------------------------------------------------- VQ2-style: 15 gates, ~243 m, start -> finish
    vq = [(-34, -16, 2.0, "start"), (-20, -16, 2.6), (-3, -15, 3.2), (14, -12, 3.0), (28, -4, 2.4),
          (34, 9, 3.4), (26, 18, 4.4), (12, 15, 2.2), (0, 7, 1.8), (-12, 12, 3.4), (-24, 18, 4.6),
          (-32, 8, 3.0), (-26, -2, 2.0), (-12, 2, 2.8), (2, 0, 2.2, "finish")]
    vq = [(1.2 * p[0], 1.2 * p[1]) + tuple(p[2:]) for p in vq]      # stretch to about 243 m
    L = length(vq, closed=False) + math.dist((-44.0, -19.2, 0.2), vq[0][:3])
    vqt = track("aigp_vq2_style", f"AI Grand Prix virtual-qualifier-2 style course: 15 gates, start to finish, about {L:.0f} m "
                "(the published VQ2 course has 15 gates and about 243 m). Gate size and colour as published; "
                "positions are a guess.", vq, 1, [-44.0, -19.2, -0.05], closed=False)
    json.dump(vqt, open("data/tracks/aigp_vq2_style.json", "w"), indent=1)
    print("vq2 length", round(L, 1))
    # ---------------------------------------------------------------- PQ-style: ten gates, gate 9 stacked double, two laps
    # the lap is 11 crossings: through the lower half of gate 9 heading east, a climbing turn,
    # and back through the upper half heading west (a split-S over the top), then on to gate 10.
    pq = [(-16, -6, 2.0, "gate_01_start_finish"), (-4, -9, 2.4, "gate_02"), (8, -8, 2.0, "gate_03"),
          (15.5, -3, 2.8, "gate_04"), (14, 6, 2.2, "gate_05"), (6.46, 6.0, 2.2, "gate_06"),   # 7.54 m from gate 5
          (-4, 9, 3.0, "gate_07"), (-13, 5, 2.0, "gate_08"),
          (-7, -1, 1.75, "gate_09_lower"), (-7, -1, 4.45, "gate_09_upper"), (-20, 1, 2.4, "gate_10")]
    yaw = {8: 30.0, 9: 210.0}
    L = length(pq, closed=True)
    pqt = track("aigp_pq_hall", "AI Grand Prix physical-qualifier style hall course: ten gates, gate 9 a stacked double "
                "gate flown twice (lower heading north-east, upper heading back after a split-S), so 11 crossings a lap, "
                f"two laps, closest separate gates 7.54 m apart, about {L:.0f} m a lap. Positions are a guess.",
                pq, 2, [-20.0, -6.0, -0.05], closed=True, yaw_override=yaw)
    for g in pqt["gates"][8:10]:
        g["ground_posts"] = g["name"].endswith("lower")
    json.dump(pqt, open("data/tracks/aigp_pq_hall.json", "w"), indent=1)
    print("pq lap", round(L, 1))


if __name__ == "__main__":
    main()
