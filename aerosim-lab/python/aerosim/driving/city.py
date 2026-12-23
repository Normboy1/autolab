"""A generated city for driving: a grid of two-way streets and avenues with lanes, signalised
intersections, sidewalks, crosswalks, buildings, parks and street trees.

Everything is laid out from a seed, so every episode can drive a different city:

    city = City(seed=3)
    arena = city.arena()          # environment dict for Simulation.load_scenario_json
    city.lanes, city.connectors   # the lane graph (driving on the right)

Coordinates are NED like the rest of the lab: north (x), east (y), metres; down is z.
Road paint (asphalt, sidewalks, lane lines, crosswalks, stop lines) goes into the scene's
ground paint, so camera and lidar both see it; segmentation and lidar report painted ground as
object id -10 - kind (see PAINT).

Sizes follow common US urban practice (3.5 m lanes, 3 to 4 m sidewalks, signal heads on the far
side of the intersection); the layout itself is invented.
"""
import math
from dataclasses import dataclass, field

import numpy as np

LANE_W = 3.5
SIDEWALK_W = 4.0
CROSSWALK = (0.6, 3.6)          # crosswalk band, metres back from the intersection box edge
STOP_LINE = (4.1, 4.55)         # stop line band behind it
LANE_START = 4.7                # lanes start and end this far from the box edge (just behind the stop line)
CURB_RADIUS = 5.0               # kerb radius at block corners

PAINT = {"road": 0, "sidewalk": 1, "line_white": 2, "line_yellow": 3, "crosswalk": 4, "stop_line": 5, "park": 6}
PAINT_COLOR = {"road": (0.045, 0.045, 0.05), "sidewalk": (0.30, 0.30, 0.28), "line_white": (0.72, 0.72, 0.68),
               "line_yellow": (0.62, 0.42, 0.04), "crosswalk": (0.70, 0.70, 0.66), "stop_line": (0.72, 0.72, 0.68),
               "park": (0.10, 0.22, 0.07)}
PAINT_LAYER = {"sidewalk": 0, "park": 1, "road": 2, "crosswalk": 3, "stop_line": 3, "line_white": 3, "line_yellow": 3}
DRIVABLE = {PAINT[k] for k in ("road", "line_white", "line_yellow", "crosswalk", "stop_line")}

HEADINGS = {"N": np.array([1.0, 0.0]), "E": np.array([0.0, 1.0]), "S": np.array([-1.0, 0.0]), "W": np.array([0.0, -1.0])}
RIGHT_OF = {"N": "E", "E": "S", "S": "W", "W": "N"}
LEFT_OF = {v: k for k, v in RIGHT_OF.items()}
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}


def right_vec(h):
    d = HEADINGS[h]
    return np.array([-d[1], d[0]])      # facing north, right is east


# ---------------------------------------------------------------------------- polylines
class Path:
    """A polyline with arc length: position, heading and projection."""

    def __init__(self, pts):
        self.p = np.asarray(pts, float)
        seg = np.diff(self.p, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.s[-1])
        self.dir = seg / np.maximum(self.seg_len[:, None], 1e-9)

    def at(self, s):
        s = float(np.clip(s, 0.0, self.length))
        k = int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.seg_len) - 1))
        return self.p[k] + self.dir[k] * (s - self.s[k]), math.atan2(self.dir[k][1], self.dir[k][0])

    def project(self, q):
        """(arc length, signed lateral offset: + to the right) of the closest point to q."""
        q = np.asarray(q, float)[:2]
        a = self.p[:-1]
        t = np.clip(((q - a) * self.dir).sum(1), 0, self.seg_len)
        c = a + self.dir * t[:, None]
        d = np.linalg.norm(c - q, axis=1)
        k = int(np.argmin(d))
        r = q - c[k]
        lat = float(-self.dir[k][1] * r[0] + self.dir[k][0] * r[1])     # + right of travel
        return float(self.s[k] + t[k]), lat, float(d[k])


def bezier(p0, c, p1, n=10):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1


# ---------------------------------------------------------------------------- layout pieces
@dataclass
class Lane:
    id: int
    heading: str                 # N E S W
    street: str
    index: int                   # 0 = next to the centre line (fast/left lane) .. lanes-1 = kerb lane
    lanes: int
    path: Path
    start_node: tuple            # intersection the lane leaves
    end_node: tuple              # intersection it arrives at
    speed_limit: float
    out: list = field(default_factory=list)   # connector ids leaving the end


@dataclass
class Connector:
    id: int
    node: tuple
    turn: str                    # straight / left / right
    from_lane: int
    to_lane: int
    path: Path


@dataclass
class Intersection:
    node: tuple
    center: np.ndarray
    half_ns: float               # half size of the box along north (= half width of the east-west street)
    half_ew: float
    approaches: list             # headings that arrive here
    signal: bool
    offset: float = 0.0          # phase offset (s)


class SignalPlan:
    """Two-phase fixed-time plan: north-south green, yellow, all red, then east-west."""

    def __init__(self, green=18.0, yellow=3.0, all_red=2.0):
        self.g, self.y, self.r = green, yellow, all_red
        self.cycle = 2 * (green + yellow + all_red)

    def state(self, heading, t):
        ph = t % self.cycle
        half = self.g + self.y + self.r
        mine = 0 if heading in ("N", "S") else 1
        k = 0 if ph < half else 1
        u = ph - k * half
        if k != mine:
            return "red"
        return "green" if u < self.g else ("yellow" if u < self.g + self.y else "red")

    def time_to_change(self, heading, t):
        ph = t % self.cycle
        for dt in np.arange(0.1, self.cycle, 0.1):
            if self.state(heading, t + dt) != self.state(heading, t):
                return float(dt)
        return self.cycle

    def walk(self, crossing_heading, t):
        """Pedestrians may start crossing with the parallel vehicle green, not in its last 6 s."""
        return self.state(crossing_heading, t) == "green" and self.state(crossing_heading, t + 6.0) == "green"


class City:
    def __init__(self, seed=0, blocks=(3, 3), block=(110.0, 110.0), avenues=None, park_share=0.2, street_trees=True,
                 outer_ring=True):
        """
        blocks:   blocks north x east inside the perimeter streets (4 x 4 intersections by default)
        block:    spacing between street centre lines (m), jittered per street
        avenues:  which east-west streets (by index) have two lanes each way; default: the inner ones
        """
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        rng = self.rng
        nb, eb = blocks
        ys = np.cumsum([0.0] + [block[0] + rng.uniform(-15, 15) for _ in range(nb)])
        xs = np.cumsum([0.0] + [block[1] + rng.uniform(-15, 15) for _ in range(eb)])
        self.ns_coord = xs - xs.mean()         # east positions of north-south streets
        self.ew_coord = ys - ys.mean()         # north positions of east-west streets
        if avenues is None:
            avenues = list(range(1, len(self.ew_coord) - 1))
        self.ew_lanes = [2 if i in avenues else 1 for i in range(len(self.ew_coord))]
        mid = len(self.ns_coord) // 2
        self.ns_lanes = [2 if j == mid else 1 for j in range(len(self.ns_coord))]
        self.plan = SignalPlan()
        self.park_share = park_share
        self.street_trees = street_trees
        self.outer_ring = outer_ring
        self._build()

    # ------------------------------------------------------------------ geometry
    def hw_ew(self, i):
        return self.ew_lanes[i] * LANE_W

    def hw_ns(self, j):
        return self.ns_lanes[j] * LANE_W

    def node_center(self, node):
        i, j = node
        return np.array([self.ew_coord[i], self.ns_coord[j]])

    def _build(self):
        ni, nj = len(self.ew_coord), len(self.ns_coord)
        self.nodes = {}
        for i in range(ni):
            for j in range(nj):
                app = []
                if i > 0:
                    app.append("N")        # arrives heading north, from the south
                if i < ni - 1:
                    app.append("S")
                if j > 0:
                    app.append("E")
                if j < nj - 1:
                    app.append("W")
                self.nodes[(i, j)] = Intersection((i, j), self.node_center((i, j)), self.hw_ew(i), self.hw_ns(j), app,
                                                  signal=len(app) >= 3, offset=float(self.rng.uniform(0, self.plan.cycle)))
        self.lanes, self.connectors = [], []
        # north-south streets: lanes along north
        for j in range(nj):
            e0 = self.ns_coord[j]
            n = self.ns_lanes[j]
            limit = 13.4 if n > 1 else 11.2          # 30 / 25 mph
            for i in range(ni - 1):
                a, b = (i, j), (i + 1, j)
                n0 = self.ew_coord[i] + self.hw_ew(i) + LANE_START
                n1 = self.ew_coord[i + 1] - self.hw_ew(i + 1) - LANE_START
                for k in range(n):
                    off = LANE_W * (k + 0.5)
                    self._lane("N", f"ns{j}", k, n, [[n0, e0 + off], [n1, e0 + off]], a, b, limit)
                    self._lane("S", f"ns{j}", k, n, [[n1, e0 - off], [n0, e0 - off]], b, a, limit)
        for i in range(ni):
            n0c = self.ew_coord[i]
            n = self.ew_lanes[i]
            limit = 13.4 if n > 1 else 11.2
            for j in range(nj - 1):
                a, b = (i, j), (i, j + 1)
                e0 = self.ns_coord[j] + self.hw_ns(j) + LANE_START
                e1 = self.ns_coord[j + 1] - self.hw_ns(j + 1) - LANE_START
                for k in range(n):
                    off = LANE_W * (k + 0.5)
                    self._lane("E", f"ew{i}", k, n, [[n0c - off, e0], [n0c - off, e1]], a, b, limit)
                    self._lane("W", f"ew{i}", k, n, [[n0c + off, e1], [n0c + off, e0]], b, a, limit)
        # connectors through each intersection
        by_start = {}
        for L in self.lanes:
            by_start.setdefault(L.start_node, []).append(L)
        for L in self.lanes:
            outs = by_start.get(L.end_node, [])
            for M in outs:
                if M.heading == OPPOSITE[L.heading]:
                    continue                                       # no U-turns
                turn = "straight" if M.heading == L.heading else ("right" if M.heading == RIGHT_OF[L.heading] else "left")
                if turn == "straight" and M.index != min(L.index, M.lanes - 1):
                    continue
                if turn == "right" and (L.index != L.lanes - 1 or M.index != M.lanes - 1):
                    continue
                if turn == "left" and (L.index != 0 or M.index != 0):
                    continue
                p0, p1 = L.path.p[-1], M.path.p[0]
                if turn == "straight":
                    pts = np.linspace(p0, p1, 6)
                else:
                    d0, d1 = HEADINGS[L.heading], HEADINGS[M.heading]
                    # corner: where the two lane lines cross
                    A = np.array([d0, -d1]).T
                    s = np.linalg.solve(A, p1 - p0)
                    pts = bezier(p0, p0 + d0 * s[0], p1, 12)
                c = Connector(len(self.connectors), L.end_node, turn, L.id, M.id, Path(pts))
                self.connectors.append(c)
                L.out.append(c.id)
        self._paint_and_objects()

    def _lane(self, h, street, k, n, pts, a, b, limit):
        self.lanes.append(Lane(len(self.lanes), h, street, k, n, Path(pts), a, b, limit))

    # ------------------------------------------------------------------ queries
    def signal_state(self, node, heading, t):
        I = self.nodes[node]
        if not I.signal:
            return "green"
        return self.plan.state(heading, t + I.offset)

    def lane_successors(self, lane_id):
        return [(self.connectors[c].id, self.connectors[c].to_lane) for c in self.lanes[lane_id].out]

    def random_route(self, rng, min_length=250.0, max_length=700.0, start_lane=None):
        """Random lane-level route: list of ("lane", id) and ("conn", id) with a polyline."""
        for _ in range(200):
            L = self.lanes[int(rng.integers(len(self.lanes)))] if start_lane is None else self.lanes[start_lane]
            seq = [("lane", L.id)]
            length = L.path.length
            cur = L
            while length < min_length or (length < max_length and rng.random() < 0.3):
                outs = cur.out
                if not outs:
                    break
                c = self.connectors[int(rng.choice(outs))]
                seq += [("conn", c.id), ("lane", c.to_lane)]
                cur = self.lanes[c.to_lane]
                length += c.path.length + cur.path.length
            if length >= min_length:
                return seq
        return seq

    def element_path(self, el):
        kind, i = el
        return self.lanes[i].path if kind == "lane" else self.connectors[i].path

    def route_polyline(self, seq):
        pts = []
        for el in seq:
            p = self.element_path(el).p
            pts.extend(p if not pts else p[1:] if np.allclose(p[0], pts[-1]) else p)
        return Path(np.array(pts))

    def paint_kind_at(self, n, e):
        """Python twin of the scene's paint lookup (for code that runs without a Simulation)."""
        best, layer = -1, -1
        for poly, kind, lay in self._paint_index:
            if lay < layer:
                continue
            (n0, e0), (n1, e1) = poly.min(0), poly.max(0)
            if not (n0 <= n <= n1 and e0 <= e <= e1):
                continue
            a, b = poly, np.roll(poly, 1, axis=0)
            cross = (a[:, 1] > e) != (b[:, 1] > e)
            with np.errstate(divide="ignore", invalid="ignore"):
                xn = (b[:, 0] - a[:, 0]) * (e - a[:, 1]) / (b[:, 1] - a[:, 1]) + a[:, 0]
            if np.count_nonzero(cross & (n < xn)) % 2 == 1:
                best, layer = kind, lay
        return best

    # ------------------------------------------------------------------ paint and objects
    def _paint(self, kind, poly):
        poly = np.asarray(poly, float)
        self.paint.append({"kind": PAINT[kind], "color": list(PAINT_COLOR[kind]), "layer": PAINT_LAYER[kind],
                           "polygon": poly.round(3).tolist()})
        self._paint_index.append((poly, PAINT[kind], PAINT_LAYER[kind]))

    @staticmethod
    def _rect(c, along, half_len, half_wid):
        """Rectangle centred at c, long axis along unit vector `along`."""
        a = np.asarray(along, float)
        r = np.array([-a[1], a[0]])
        c = np.asarray(c, float)
        return [c - a * half_len - r * half_wid, c + a * half_len - r * half_wid,
                c + a * half_len + r * half_wid, c - a * half_len + r * half_wid]

    def _box(self, name, group, n, e, size, color, yaw=0.0, z0=0.0, collidable=True, kind="box", emissive=0.0):
        self.objects.append({"name": name, "group": group, "kind": kind, "position": [float(n), float(e), float(-(z0 + size[2] / 2))],
                             "size": [float(s) for s in size], "yaw_deg": math.degrees(yaw), "color": [float(c) for c in color],
                             "collidable": collidable, "emissive": emissive})

    def _paint_and_objects(self):
        rng = self.rng
        self.paint, self.objects, self._paint_index = [], [], []
        ni, nj = len(self.ew_coord), len(self.ns_coord)
        N0, N1 = self.ew_coord[0] - self.hw_ew(0), self.ew_coord[-1] + self.hw_ew(-1)
        E0, E1 = self.ns_coord[0] - self.hw_ns(0), self.ns_coord[-1] + self.hw_ns(-1)
        # sidewalk band around and inside the whole grid
        sw = SIDEWALK_W
        self._paint("sidewalk", [[N0 - sw, E0 - sw], [N1 + sw, E0 - sw], [N1 + sw, E1 + sw], [N0 - sw, E1 + sw]])
        # asphalt: streets end to end, intersections included
        for j, e0 in enumerate(self.ns_coord):
            self._paint("road", [[N0, e0 - self.hw_ns(j)], [N1, e0 - self.hw_ns(j)], [N1, e0 + self.hw_ns(j)], [N0, e0 + self.hw_ns(j)]])
        for i, n0 in enumerate(self.ew_coord):
            self._paint("road", [[n0 - self.hw_ew(i), E0], [n0 + self.hw_ew(i), E0], [n0 + self.hw_ew(i), E1], [n0 - self.hw_ew(i), E1]])
        # rounded kerbs: fill the corner of every block with asphalt up to a kerb radius
        R = CURB_RADIUS
        for (i, j), I in self.nodes.items():
            for sn in (-1, 1):
                for se in (-1, 1):
                    if not (0 <= i + (1 if sn > 0 else -1) < ni) or not (0 <= j + (1 if se > 0 else -1) < nj):
                        continue                                    # no block in that quadrant
                    C = I.center + np.array([sn * I.half_ns, se * I.half_ew])
                    ctr = C + np.array([sn * R, se * R])
                    ang = np.linspace(0, math.pi / 2, 9)
                    arc = [ctr + np.array([-sn * R * math.cos(t), -se * R * math.sin(t)]) for t in ang]
                    # arc runs from (C.n + sn R ... ) to (...): build the region corner -> edge -> arc -> edge
                    poly = [C, C + np.array([sn * R, 0.0])] + arc[::-1][1:-1] + [C + np.array([0.0, se * R])]
                    self._paint("road", poly)
        # markings on each street segment, crosswalks and stop lines at each end
        segs = []
        for j, e0 in enumerate(self.ns_coord):
            for i in range(ni - 1):
                segs.append((np.array([self.ew_coord[i] + self.hw_ew(i), e0]), np.array([self.ew_coord[i + 1] - self.hw_ew(i + 1), e0]),
                             "N", self.ns_lanes[j], (i, j), (i + 1, j)))
        for i, n0 in enumerate(self.ew_coord):
            for j in range(nj - 1):
                segs.append((np.array([n0, self.ns_coord[j] + self.hw_ns(j)]), np.array([n0, self.ns_coord[j + 1] - self.hw_ns(j + 1)]),
                             "E", self.ew_lanes[i], (i, j), (i, j + 1)))
        for a, b, h, n, na, nb in segs:
            d = HEADINGS[h]
            r = right_vec(h)
            L = float(np.linalg.norm(b - a))
            hw = n * LANE_W
            # crosswalks (zebra) at both ends; stop lines on the arriving lanes
            for end, sgn, node in ((a, 1.0, na), (b, -1.0, nb)):
                c0 = end + sgn * d * (CROSSWALK[0] + CROSSWALK[1]) / 2
                for x in np.arange(-hw + 0.5, hw - 0.2, 1.1):
                    self._paint("crosswalk", self._rect(c0 + r * (x + 0.3), d, (CROSSWALK[1] - CROSSWALK[0]) / 2, 0.3))
                sl = end + sgn * d * (STOP_LINE[0] + STOP_LINE[1]) / 2
                side = -sgn                                     # lanes arriving at this end are on the right of
                self._paint("stop_line", self._rect(sl + r * side * hw / 2, r, hw / 2, (STOP_LINE[1] - STOP_LINE[0]) / 2))
            m0, m1 = a + d * STOP_LINE[1], b - d * STOP_LINE[1]
            mid, half = (m0 + m1) / 2, float(np.linalg.norm(m1 - m0)) / 2
            for o in (-0.15, 0.15):                             # double yellow centre line
                self._paint("line_yellow", self._rect(mid + r * o, d, half, 0.06))
            for o in (-(hw - 0.25), hw - 0.25):                 # edge lines
                self._paint("line_white", self._rect(mid + r * o, d, half, 0.075))
            for k in range(1, n):                               # dashed lane dividers, 3 m dash every 9 m
                for side in (-1, 1):
                    for x in np.arange(-half + 2.0, half - 1.5, 9.0):
                        self._paint("line_white", self._rect(mid + d * x + r * side * k * LANE_W, d, 1.5, 0.075))
        # blocks: buildings or parks, street trees and lamp posts on the sidewalks
        self.blocks = []
        for i in range(ni - 1):
            for j in range(nj - 1):
                n0 = self.ew_coord[i] + self.hw_ew(i)
                n1 = self.ew_coord[i + 1] - self.hw_ew(i + 1)
                e0 = self.ns_coord[j] + self.hw_ns(j)
                e1 = self.ns_coord[j + 1] - self.hw_ns(j + 1)
                self.blocks.append((n0, n1, e0, e1))
                self._paint("sidewalk", [[n0, e0], [n1, e0], [n1, e1], [n0, e1]])
                park = rng.random() < self.park_share
                in0, in1, ie0, ie1 = n0 + sw, n1 - sw, e0 + sw, e1 - sw
                if park:
                    self._paint("park", [[in0, ie0], [in1, ie0], [in1, ie1], [in0, ie1]])
                    for _ in range(int(rng.integers(8, 16))):
                        self._tree(rng.uniform(in0 + 3, in1 - 3), rng.uniform(ie0 + 3, ie1 - 3), "park")
                else:
                    self._buildings(in0, in1, ie0, ie1, f"block_{i}_{j}")
        if self.outer_ring:
            depth = 26.0
            for (n0, n1, e0, e1) in ((N0 - sw - depth, N0 - sw, E0 - sw, E1 + sw), (N1 + sw, N1 + sw + depth, E0 - sw, E1 + sw),
                                     (N0 - sw, N1 + sw, E0 - sw - depth, E0 - sw), (N0 - sw, N1 + sw, E1 + sw, E1 + sw + depth)):
                self._buildings(n0, n1, e0, e1, "outer", min_lot=18.0)
        if self.street_trees:
            for j, e0 in enumerate(self.ns_coord):
                for side in (-1, 1):
                    e = e0 + side * (self.hw_ns(j) + 1.2)
                    for n in np.arange(N0 + 8, N1 - 8, 14.0):
                        if self._near_intersection(n, e, 14.0) or rng.random() < 0.35 or not (E0 - sw < e < E1 + sw):
                            continue
                        self._tree(n, e, "street")
            for i, n0 in enumerate(self.ew_coord):
                for side in (-1, 1):
                    n = n0 + side * (self.hw_ew(i) + 1.2)
                    for e in np.arange(E0 + 8, E1 - 8, 14.0):
                        if self._near_intersection(n, e, 14.0) or rng.random() < 0.35 or not (N0 - sw < n < N1 + sw):
                            continue
                        self._tree(n, e, "street")
        # signal poles (the heads and lamps are dynamic objects so their colour can change)
        self.signal_heads = []
        for node, I in self.nodes.items():
            if not I.signal:
                continue
            for h in I.approaches:
                d, r = HEADINGS[h], right_vec(h)
                half_cross = I.half_ns if h in ("N", "S") else I.half_ew      # box half size along travel
                half_own = I.half_ew if h in ("N", "S") else I.half_ns
                far = I.center + d * (half_cross + 2.0) + r * (half_own + 1.0)
                self._box(f"signal_pole_{node[0]}_{node[1]}_{h}", "signals", far[0], far[1], (0.25, 0.25, 5.6), (0.08, 0.08, 0.08))
                arm_c = far - r * (half_own / 2 + 0.5)
                arm_yaw = math.atan2(r[1], r[0])
                self._box(f"signal_arm_{node[0]}_{node[1]}_{h}", "signals", arm_c[0], arm_c[1], (half_own + 1.0, 0.15, 0.15),
                          (0.08, 0.08, 0.08), yaw=arm_yaw, z0=5.45, collidable=False)
                head = far - r * (half_own * 0.55 + 0.3)
                self.signal_heads.append({"node": node, "heading": h, "head": head, "lamp": head - d * 0.22, "yaw": math.atan2(d[1], d[0])})

    def _near_intersection(self, n, e, dist):
        for I in self.nodes.values():
            if abs(n - I.center[0]) < I.half_ns + dist and abs(e - I.center[1]) < I.half_ew + dist:
                return True
        return False

    def _tree(self, n, e, group):
        rng = self.rng
        h = rng.uniform(5, 9)
        self._box("tree_trunk", f"trees/{group}", n, e, (0.35, 0.35, h * 0.45), (0.16, 0.10, 0.05))
        w = rng.uniform(2.6, 4.2)
        g = rng.uniform(0.6, 1.0)
        self._box("tree_crown", f"trees/{group}", n, e, (w, w, h * 0.6), (0.06 * g, 0.20 * g, 0.05 * g), z0=h * 0.4,
                  collidable=False)

    def _buildings(self, n0, n1, e0, e1, group, min_lot=22.0):
        rng = self.rng
        kn = max(1, int((n1 - n0) // min_lot))
        ke = max(1, int((e1 - e0) // min_lot))
        bn = np.linspace(n0, n1, kn + 1)
        be = np.linspace(e0, e1, ke + 1)
        for a in range(kn):
            for b in range(ke):
                if rng.random() < 0.12:
                    continue                                    # empty lot / plaza
                g = 1.0
                cn, ce = (bn[a] + bn[a + 1]) / 2, (be[b] + be[b + 1]) / 2
                ln, le = bn[a + 1] - bn[a] - g * 2, be[b + 1] - be[b] - g * 2
                hgt = float(rng.choice([rng.uniform(7, 14), rng.uniform(14, 30), rng.uniform(30, 60)], p=[0.5, 0.35, 0.15]))
                tone = rng.uniform(0.25, 0.6)
                tint = rng.uniform(-0.05, 0.05, 3)
                col = np.clip(np.array([tone, tone * 0.95, tone * 0.9]) + tint, 0.05, 0.9)
                self._box(f"building_{group}", f"buildings/{group}", cn, ce, (ln, le, hgt), col)

    def arena(self, weather="clear"):
        return {"name": f"city {self.seed}", "description": "Generated city for driving (aerosim.driving.city)",
                "weather": weather, "ground": True, "ground_color": [0.16, 0.24, 0.10], "ground_color2": [0.15, 0.22, 0.09],
                "ground_tile": 3.0, "paint": self.paint, "objects": self.objects}

    def bounds(self):
        return (self.ew_coord[0] - 60, self.ew_coord[-1] + 60, self.ns_coord[0] - 60, self.ns_coord[-1] + 60)
