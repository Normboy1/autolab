"""Lane-level road map built from OpenStreetMap.

OSM gives road centrelines with tags (lanes, oneway, maxspeed), traffic-signal and stop-sign nodes,
crossings and building footprints. From these this module builds what a driving stack needs:

- directed lanes (right-hand traffic, LANE_W wide) offset from each centreline, trimmed back from every
  junction;
- junction connectors: a cubic Hermite curve from each incoming lane to each outgoing lane it may turn
  into (straight / left / right; no U-turns), with the pairs of connectors whose paths cross;
- traffic control per approach: signal (two-phase, grouped by approach axis), stop sign, or none;
- crosswalks on drivable roads, and building footprints with heights for the sensors.

Local coordinates: x east, y north in metres from the centre of the area.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from . import osm

LANE_W = 3.3
MAX_LANES = 6             # per direction
DRIVABLE = {"primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link",
            "residential", "unclassified", "living_street"}
RANK = {"primary": 5, "primary_link": 4, "secondary": 4, "secondary_link": 3, "tertiary": 3,
        "tertiary_link": 2, "unclassified": 2, "residential": 1, "living_street": 0}
MPH = 0.44704
DEFAULT_LIMIT = 25 * MPH
EARTH_R = 6371008.8


@dataclass
class Lane:
    id: int
    pts: np.ndarray                 # (n, 2) centreline
    speed_limit: float
    kind: str                       # "lane" or "connector"
    edge: int = -1                  # directed edge id (lanes only)
    index: int = 0                  # 0 = leftmost lane of its directed edge
    node: int = -1                  # junction (connectors) or the junction a lane ends at
    turn: str = "S"                 # connectors: S, L, R
    succ: list = field(default_factory=list)
    pred: list = field(default_factory=list)
    left: int = -1                  # neighbouring lane, same direction
    right: int = -1
    control: str = "none"           # lanes: control at the junction they end at: signal, stop, none
    phase: int = 0                  # signal phase group of this approach
    conflicts: list = field(default_factory=list)    # connectors whose paths cross this one
    stop_back: float = 0.0          # lanes: the stop line is this far before the lane end (crosswalk)
    s: np.ndarray = None            # cumulative arc length
    length: float = 0.0
    turn_speed: float = 1e9         # connectors: what a driver takes this turn at (3 m/s^2 sideways)

    def __post_init__(self):
        d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(self.pts, axis=0).T))]
        self.s, self.length = d, float(d[-1])
        if self.kind == "connector" and len(self.pts) > 2:
            e = np.diff(self.pts, axis=0)
            h = np.unwrap(np.arctan2(e[:, 1], e[:, 0]))
            angle = abs(float(h[-1] - h[0]))
            if angle > 0.35:
                self.turn_speed = max(2.5, math.sqrt(3.0 * self.length / angle))

    def at(self, s):
        """Position and heading at arc length s (clamped)."""
        if isinstance(s, float):                       # one point: the common case, without array overhead
            s = min(max(s, 0.0), self.length)
            i = min(max(int(self.s.searchsorted(s, side="right")) - 1, 0), len(self.s) - 2)
            seg = self.pts[i + 1] - self.pts[i]
            f = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
            return self.pts[i] + seg * f, np.float64(math.atan2(seg[1], seg[0]))
        s = np.clip(s, 0.0, self.length)
        i = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.s) - 2)
        seg = self.pts[i + 1] - self.pts[i]
        ds = np.maximum(self.s[i + 1] - self.s[i], 1e-9)
        f = (s - self.s[i]) / ds
        p = self.pts[i] + seg * np.asarray(f)[..., None]
        return p, np.arctan2(seg[..., 1], seg[..., 0])


@dataclass
class Junction:
    id: int
    xy: np.ndarray
    control: str                    # signal, stop, none
    offset: float = 0.0             # signal timing offset [s]


@dataclass
class Crosswalk:
    xy: np.ndarray                  # centre on the road
    heading: float                  # road direction there
    half_width: float               # half the carriageway width
    lanes: list                     # lane ids that pass over it


@dataclass
class Building:
    poly: np.ndarray                # (n, 2), closed (first != last)
    height: float


def _parse_speed(v):
    if not v:
        return None
    m = re.match(r"\s*([\d.]+)\s*(mph)?", v)
    if not m:
        return None
    x = float(m.group(1))
    return x * MPH if m.group(2) else x / 3.6


def _offset(pts, d):
    """Polyline offset by d to the right (d > 0) using averaged vertex normals."""
    t = np.diff(pts, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    tv = np.vstack([t[:1], t[:-1] + t[1:], t[-1:]])
    tv /= np.maximum(np.linalg.norm(tv, axis=1, keepdims=True), 1e-9)
    nr = np.c_[tv[:, 1], -tv[:, 0]]                          # right normal
    cosh = np.ones(len(pts))
    if len(t) > 1:
        cosh[1:-1] = np.clip(np.einsum("ij,ij->i", t[:-1], tv[1:-1]), 0.5, 1.0)  # mitre
    return pts + nr * (d / cosh)[:, None]


def _cut(pts, s0, s1, step=1.0):
    """The part of a polyline between arc lengths s0 and s1, resampled every ~step metres."""
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    n = max(2, int(math.ceil((s1 - s0) / step)) + 1)
    s = np.linspace(s0, s1, n)
    return np.c_[np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])]


def _peak_curvature(pts):
    d = np.diff(pts, axis=0)
    L = np.maximum(np.hypot(*d.T), 1e-9)
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return float(np.max(np.abs(np.diff(h)) / (0.5 * (L[1:] + L[:-1])), initial=0.0))


def _turn_curve(p0, h0, p1, h1):
    """The way through a junction. Where the plain curve would have a kink, the gentlest of a few others."""
    if _peak_curvature(_hermite(p0, h0, p1, h1, step=0.3)) < 0.5:
        return _hermite(p0, h0, p1, h1)
    ks = (0.5, 0.75, 1.0, 1.3, 1.6, 2.0)
    a, b = min(((a, b) for a in ks for b in ks),
               key=lambda q: _peak_curvature(_hermite(p0, h0, p1, h1, 0.3, *q)))
    return _hermite(p0, h0, p1, h1, 0.5, a, b)


def _hermite(p0, h0, p1, h1, step=1.0, k0=1.0, k1=1.0):
    chord = float(np.hypot(*(p1 - p0)))
    t0 = np.array([math.cos(h0), math.sin(h0)]) * chord * k0
    t1 = np.array([math.cos(h1), math.sin(h1)]) * chord * k1
    n = max(3, int(math.ceil(chord * 1.3 / step)) + 1)
    u = np.linspace(0.0, 1.0, n)[:, None]
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
    return h00 * p0 + h10 * t0 + h01 * p1 + h11 * t1


def _segments_cross(a, b):
    """True if polylines a and b intersect (excluding shared end points)."""
    a0, a1 = a[:-1], a[1:]
    b0, b1 = b[:-1], b[1:]
    lo = np.minimum(a0, a1)[:, None, :], np.maximum(a0, a1)[:, None, :]
    blo, bhi = np.minimum(b0, b1)[None], np.maximum(b0, b1)[None]
    box = np.all((lo[0] <= bhi + 0.3) & (blo - 0.3 <= lo[1]), axis=2)
    if not box.any():
        return False
    i, j = np.nonzero(box)
    p, r = a0[i], a1[i] - a0[i]
    q, s = b0[j], b1[j] - b0[j]
    rxs = r[:, 0] * s[:, 1] - r[:, 1] * s[:, 0]
    qp = q - p
    ok = np.abs(rxs) > 1e-12
    t = np.where(ok, (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / np.where(ok, rxs, 1), -1)
    w = np.where(ok, (qp[:, 0] * r[:, 1] - qp[:, 1] * r[:, 0]) / np.where(ok, rxs, 1), -1)
    hit = ok & (t >= 0) & (t <= 1) & (w >= 0) & (w <= 1)
    # crossings within 1.5 m of a start point (lanes diverging from the same lane) do not count
    if hit.any():
        x = p[hit] + r[hit] * t[hit, None]
        far = (np.hypot(*(x - a[0]).T) > 1.5) & (np.hypot(*(x - b[0]).T) > 1.5) \
            & (np.hypot(*(x - a[-1]).T) > 1.5) & (np.hypot(*(x - b[-1]).T) > 1.5)
        return bool(far.any())
    return False


class RoadMap:
    def __init__(self, data: dict, bbox=None, seed: int = 0):
        rng = np.random.default_rng(seed)
        el = data["elements"]
        nodes = {}
        for e in el:                      # Overpass repeats tagged nodes untagged ("out skel"): keep tags
            if e["type"] == "node" and ("tags" in e or e["id"] not in nodes):
                nodes[e["id"]] = e
        if bbox is None:
            lat = [n["lat"] for n in nodes.values()]
            lon = [n["lon"] for n in nodes.values()]
            bbox = (min(lat), min(lon), max(lat), max(lon))
        self.bbox = bbox
        self.lat0, self.lon0 = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        xy = {i: self.project(n["lat"], n["lon"]) for i, n in nodes.items()}
        inside = {i for i, n in nodes.items()
                  if bbox[0] <= n["lat"] <= bbox[2] and bbox[1] <= n["lon"] <= bbox[3]}
        ways = [e for e in el if e["type"] == "way" and "tags" in e]
        roads = []
        for w in ways:                    # drivable ways, clipped to the area (split into inside runs)
            if w["tags"].get("highway") not in DRIVABLE or w["tags"].get("area") == "yes":
                continue
            run = []
            for nid in w["nodes"] + [None]:
                if nid is not None and nid in inside:
                    run.append(nid)
                    continue
                if len(run) >= 2:
                    roads.append(dict(w, nodes=run))
                run = []

        # --- graph nodes: way ends and nodes shared between drivable ways
        use = {}
        for w in roads:
            for k, nid in enumerate(w["nodes"]):
                use[nid] = use.get(nid, 0) + (2 if k in (0, len(w["nodes"]) - 1) else 1)
        gnodes = {nid for nid, c in use.items() if c >= 2}

        # --- undirected edges
        edges = []          # dict(u, v, pts, tags, fwd, bwd, rank, limit)
        for w in roads:
            t = w["tags"]
            ns = w["nodes"]
            cuts = [0] + [k for k in range(1, len(ns) - 1) if ns[k] in gnodes] + [len(ns) - 1]
            ow = t.get("oneway", "no")
            lanes = int(re.match(r"\d+", t.get("lanes", "2") or "2").group()) if re.match(
                r"\d+", t.get("lanes", "2") or "2") else 2
            if ow in ("yes", "true", "1", "-1"):
                fwd, bwd = min(max(lanes, 1), MAX_LANES), 0
            else:
                fwd = int(t["lanes:forward"]) if t.get("lanes:forward", "").isdigit() else max(1, lanes // 2)
                bwd = int(t["lanes:backward"]) if t.get("lanes:backward", "").isdigit() else max(1, lanes // 2)
                fwd, bwd = min(fwd, MAX_LANES), min(bwd, MAX_LANES)
            limit = _parse_speed(t.get("maxspeed")) or DEFAULT_LIMIT
            for a, b in zip(cuts[:-1], cuts[1:]):
                seg = ns[a:b + 1]
                pts = np.array([xy[n] for n in seg])
                keep = np.r_[True, np.hypot(*np.diff(pts, axis=0).T) > 0.05]
                pts = pts[keep]
                if len(pts) < 2:
                    continue
                if ow == "-1":
                    seg, pts = seg[::-1], pts[::-1]
                edges.append(dict(u=seg[0], v=seg[-1], pts=pts, tags=t, fwd=fwd, bwd=bwd,
                                  rank=RANK[t["highway"]], limit=limit, osm=seg))

        # --- junctions
        jid = {}
        for e in edges:
            for n in (e["u"], e["v"]):
                jid.setdefault(n, len(jid))
        deg = np.zeros(len(jid), int)
        for e in edges:
            deg[jid[e["u"]]] += 1
            deg[jid[e["v"]]] += 1
        jxy = np.array([xy[n] for n in jid])
        sig_nodes = [xy[i] for i, n in nodes.items() if n.get("tags", {}).get("highway") == "traffic_signals"]
        stop_nodes = {i for i, n in nodes.items() if n.get("tags", {}).get("highway") == "stop"}
        jtree = cKDTree(jxy)
        signal_j = set()
        for p in sig_nodes:
            for j in jtree.query_ball_point(p, 22.0):
                if deg[j] >= 3:
                    signal_j.add(j)
        self.junctions = [Junction(j, jxy[j], "signal" if j in signal_j else "none",
                                   float(rng.uniform(0, 60))) for j in range(len(jid))]
        # neighbouring signal nodes of one big crossing (divided roads, offset legs) run on one controller
        group = {j: j for j in signal_j}
        for a in sorted(signal_j):
            for b in jtree.query_ball_point(jxy[a], 30.0):
                if b in group and group[b] != group[a]:
                    old, new = max(group[a], group[b]), min(group[a], group[b])
                    group = {j: new if g == old else g for j, g in group.items()}
        for j, g in group.items():
            self.junctions[j].offset = self.junctions[g].offset
        axes = {}

        # trim distance per junction: half the widest road there + margin
        half = np.zeros(len(jid))
        for e in edges:
            w = (e["fwd"] + e["bwd"]) * LANE_W / 2
            for n in (e["u"], e["v"]):
                half[jid[n]] = max(half[jid[n]], w)
        trim = np.where(deg >= 3, half + 2.5, 1.0)
        # where a road continues with a different lane layout, give the lanes room to shift sideways
        layout = {}
        for e in edges:
            for n in (e["u"], e["v"]):
                layout.setdefault(jid[n], set()).add((max(e["fwd"], e["bwd"]), min(e["fwd"], e["bwd"])))
        for j, lay in layout.items():
            if deg[j] == 2 and len(lay) > 1:
                trim[j] = 12.0

        for i, e in enumerate(edges):
            for f in edges[i + 1:]:
                self._spread_fork(e, f, trim, jid)

        # --- directed edges and their lanes
        self.lanes: list[Lane] = []
        dedges = []         # (lane ids left->right, from junction, to junction, rank, undirected idx)
        for ei, e in enumerate(edges):
            L = float(np.hypot(*np.diff(e["pts"], axis=0).T).sum())
            for direction, n_l in (("f", e["fwd"]), ("b", e["bwd"])):
                if n_l == 0:
                    continue
                pts = e["pts"] if direction == "f" else e["pts"][::-1]
                a, b = (e["u"], e["v"]) if direction == "f" else (e["v"], e["u"])
                ja, jb = jid[a], jid[b]
                k = min(1.0, 0.85 * L / max(trim[ja] + trim[jb], 1e-6))     # short block: shared in proportion
                t0, t1 = k * trim[ja], k * trim[jb]
                two_way = e["fwd"] > 0 and e["bwd"] > 0
                ids = []
                for k in range(n_l):          # k = 0 innermost (left)
                    off = (k + 0.5) * LANE_W if two_way else (k + 0.5) * LANE_W - n_l * LANE_W / 2
                    lp = _offset(pts, off)
                    Lk = float(np.hypot(*np.diff(lp, axis=0).T).sum())
                    lp = _cut(lp, t0 * Lk / L, Lk - t1 * Lk / L)
                    lane = Lane(len(self.lanes), lp, e["limit"], "lane", edge=len(dedges), index=k, node=jb)
                    self.lanes.append(lane)
                    ids.append(lane.id)
                for k in range(n_l):
                    if k > 0:
                        self.lanes[ids[k]].left = ids[k - 1]
                    if k < n_l - 1:
                        self.lanes[ids[k]].right = ids[k + 1]
                # stop sign: an OSM stop node on this edge, nearer its end junction than its start
                ctl = "none"
                osm_seg = e["osm"] if direction == "f" else e["osm"][::-1]
                for q, nid in enumerate(osm_seg[1:-1], 1):
                    if nid in stop_nodes and q >= len(osm_seg) / 2 - 0.5:
                        ctl = "stop"
                if osm_seg[-1] in stop_nodes:
                    ctl = "stop"
                for i in ids:
                    self.lanes[i].control = ctl
                dedges.append(dict(lanes=ids, a=ja, b=jb, rank=e["rank"], und=ei, end_h=None))

        # --- connectors
        into = {j: [] for j in range(len(jid))}
        outof = {j: [] for j in range(len(jid))}
        for di, d in enumerate(dedges):
            into[d["b"]].append(di)
            outof[d["a"]].append(di)
        self.connectors_at = {j: [] for j in range(len(jid))}
        for j in range(len(jid)):
            junction = self.junctions[j]
            heads_in = {}
            for di in into[j]:
                ln = self.lanes[dedges[di]["lanes"][-1]]
                heads_in[di] = math.atan2(*(ln.pts[-1] - ln.pts[-2])[::-1])
            # signal phases: approaches grouped by axis
            if junction.control == "signal" and heads_in:
                axis = axes.setdefault(group[j], next(iter(heads_in.values())))
                for di, h in heads_in.items():
                    dd = abs(((h - axis) + math.pi / 2) % math.pi - math.pi / 2)
                    for i in dedges[di]["lanes"]:
                        self.lanes[i].control, self.lanes[i].phase = "signal", int(dd > math.pi / 4)
            # uncontrolled junctions: the lower-ranked approaches give way (treated as a stop)
            if junction.control == "none" and deg[j] >= 3:
                rmax = max(dedges[di]["rank"] for di in into[j] + outof[j])
                for di in into[j]:
                    if dedges[di]["rank"] < rmax:
                        for i in dedges[di]["lanes"]:
                            if self.lanes[i].control == "none":
                                self.lanes[i].control = "yield"
            def turn_of(di, do):
                if dedges[do]["und"] == dedges[di]["und"] and deg[j] > 1:
                    return None
                p, q = self.lanes[dedges[di]["lanes"][0]].pts, self.lanes[dedges[do]["lanes"][0]].pts
                dh = math.atan2(*(q[1] - q[0])[::-1]) - math.atan2(*(p[-1] - p[-2])[::-1])
                dh = (dh + math.pi) % (2 * math.pi) - math.pi
                return None if abs(dh) > math.radians(160) else (
                    "S" if abs(dh) < math.radians(35) else ("L" if dh > 0 else "R"))

            def spare(di):
                """Lanes of an approach that do not continue across a real junction, and which way they turn."""
                nin = len(dedges[di]["lanes"])
                turns = [(turn_of(di, do), len(dedges[do]["lanes"])) for do in outof[j]]
                on = [k for t, k in turns if t == "S"]
                if deg[j] < 3 or len(on) != 1 or on[0] >= nin:
                    return 0, ""
                side = "L" if any(t == "L" for t, _ in turns) else ("R" if any(t == "R" for t, _ in turns) else "")
                return (nin - on[0], side) if side else (0, "")

            for di in into[j]:
                din = dedges[di]
                for do in outof[j]:
                    dout = dedges[do]
                    if dout["und"] == din["und"] and deg[j] > 1:
                        continue                          # no U-turns
                    lin0 = self.lanes[din["lanes"][0]]
                    lout0 = self.lanes[dout["lanes"][0]]
                    h0 = math.atan2(*(lin0.pts[-1] - lin0.pts[-2])[::-1])
                    h1 = math.atan2(*(lout0.pts[1] - lout0.pts[0])[::-1])
                    dh = (h1 - h0 + math.pi) % (2 * math.pi) - math.pi
                    turn = "S" if abs(dh) < math.radians(35) else ("L" if dh > 0 else "R")
                    if abs(dh) > math.radians(160):
                        continue
                    nin, nout = len(din["lanes"]), len(dout["lanes"])
                    extra, side = spare(di)
                    if turn == "R":                   # surplus lanes are turn-only lanes
                        pairs = [(nin - 1 - q, max(0, nout - 1 - q)) for q in range(extra if side == "R" else 1)]
                    elif turn == "L":
                        pairs = [(q, min(q, nout - 1)) for q in range(extra if side == "L" else 1)]
                    elif extra and side == "R":
                        pairs = [(i, i) for i in range(nout)]
                    elif extra and side == "L":
                        pairs = [(i, i - extra) for i in range(extra, nin)]
                    else:
                        pairs = [(i, min(max(i + nout - nin, 0), nout - 1)) for i in range(nin)]
                        if nout > nin:                    # extra (left) outgoing lanes fed from the left lane
                            pairs += [(0, k) for k in range(nout - nin)]
                        pairs = sorted(set(pairs))
                    for i, k in pairs:
                        a, b = self.lanes[din["lanes"][i]], self.lanes[dout["lanes"][k]]
                        pa, pb = a.pts[-1], b.pts[0]
                        ha = math.atan2(*(a.pts[-1] - a.pts[-2])[::-1])
                        hb = math.atan2(*(b.pts[1] - b.pts[0])[::-1])
                        if np.hypot(*(pb - pa)) < 0.3:
                            pts = np.vstack([pa, pb + 1e-3 * np.array([math.cos(hb), math.sin(hb)])])
                        else:
                            pts = _turn_curve(pa, ha, pb, hb)
                        c = Lane(len(self.lanes), pts, min(a.speed_limit, b.speed_limit), "connector",
                                 node=j, turn=turn)
                        self.lanes.append(c)
                        a.succ.append(c.id)
                        c.pred.append(a.id)
                        c.succ.append(b.id)
                        b.pred.append(c.id)
                        self.connectors_at[j].append(c.id)
            cs = self.connectors_at[j]
            for x in range(len(cs)):
                for y in range(x + 1, len(cs)):
                    ca, cb = self.lanes[cs[x]], self.lanes[cs[y]]
                    if ca.pred == cb.pred:
                        continue
                    same_out = ca.succ == cb.succ
                    if same_out or _segments_cross(ca.pts, cb.pts):
                        ca.conflicts.append(cb.id)
                        cb.conflicts.append(ca.id)
        self.dedges = dedges
        self.edges = edges

        # --- crosswalks on drivable edges
        cross = [i for i, n in nodes.items() if n.get("tags", {}).get("highway") == "crossing"]
        lane_pts = np.vstack([ln.pts for ln in self.lanes if ln.kind == "lane"])
        lane_ids = np.concatenate([[ln.id] * len(ln.pts) for ln in self.lanes if ln.kind == "lane"])
        ltree = cKDTree(lane_pts)
        self.crosswalks = []
        on_road = {}
        for ei, e in enumerate(edges):
            for k, nid in enumerate(e["osm"]):
                if nid in cross and 0 < k < len(e["osm"]) - 1:
                    on_road[nid] = ei
        for nid, ei in on_road.items():
            e = edges[ei]
            p = np.array(xy[nid])
            k = int(np.argmin(np.hypot(*(e["pts"] - p).T)))
            k2 = min(k + 1, len(e["pts"]) - 1)
            k1 = k2 - 1
            h = math.atan2(*(e["pts"][k2] - e["pts"][k1])[::-1])
            hw = (e["fwd"] + e["bwd"]) * LANE_W / 2
            near = ltree.query_ball_point(p, hw + 1.0)
            ids = sorted({int(lane_ids[i]) for i in near})
            if ids:
                self.crosswalks.append(Crosswalk(p, h, hw, ids))
                for lid in ids:                  # stop lines go before a crosswalk at the end of a lane
                    ln = self.lanes[lid]
                    s_cw = float(ln.s[int(np.argmin(np.hypot(*(ln.pts - p).T)))])
                    if ln.length - s_cw < 15.0:
                        ln.stop_back = max(ln.stop_back, min(ln.length - s_cw + 2.5, ln.length - 1.0))

        # --- buildings
        self.buildings = []
        # streets that pass through a building (OSM tunnel=building_passage), as segments
        passages = [(np.array(xy[i]), np.array(xy[j])) for w in ways
                    if w["tags"].get("tunnel") == "building_passage" and "highway" in w["tags"]
                    for i, j in zip(w["nodes"], w["nodes"][1:]) if i in xy and j in xy]
        lane_pts = np.vstack([ln.pts for ln in self.lanes])
        passages = [(a, b) for a, b in passages           # only those that carry a lane, not footpaths
                    if np.min(np.hypot(*(lane_pts - (a + b) / 2).T)) < 4.0]
        for w in ways:
            t = w["tags"]
            if "building" not in t or len(w["nodes"]) < 4 or not any(n in inside for n in w["nodes"]):
                continue
            poly = np.array([xy[n] for n in w["nodes"] if n in xy])
            if len(poly) < 4:
                continue
            if np.allclose(poly[0], poly[-1]):
                poly = poly[:-1]
            try:
                hgt = float(re.match(r"[\d.]+", t.get("height", "")).group())
            except (AttributeError, ValueError):
                try:
                    hgt = float(t["building:levels"]) * 3.3 + 1.0
                except (KeyError, ValueError):
                    hgt = 9.0
            self.buildings += [Building(q, hgt) for q in self._open_passages(poly, passages)]

        # spatial index over lane points
        self._pts = np.vstack([ln.pts for ln in self.lanes])
        self._pid = np.concatenate([[ln.id] * len(ln.pts) for ln in self.lanes])
        self._ps = np.concatenate([ln.s for ln in self.lanes])
        self._ph = np.concatenate([ln.at(ln.s)[1] for ln in self.lanes])       # heading at each point
        self._tree = cKDTree(self._pts)
        self.extent = np.r_[self._pts.min(0), self._pts.max(0)]

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, area: str = osm.DEFAULT, seed: int = 0) -> "RoadMap":
        m = cls(osm.fetch(area), bbox=osm.AREAS.get(area), seed=seed)
        m.area = area
        return m

    @staticmethod
    def _spread_fork(e, f, trim, jid):
        """The two one-way halves of a divided road meet at a sharp angle where the divider ends. Offsetting lanes from
        such centrelines puts oncoming lanes on top of each other: there, move each half over to its own right."""
        if e["bwd"] or f["bwd"]:
            return
        if e["v"] == f["u"]:
            out, inn, n = f, e, e["v"]
        elif f["v"] == e["u"]:
            out, inn, n = e, f, f["v"]
        else:
            return
        fine = []
        for g in (inn, out):
            s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(g["pts"], axis=0).T))]
            q = np.linspace(0.0, s[-1], max(2, int(s[-1] / 2.0) + 1))
            fine.append(np.c_[np.interp(q, s, g["pts"][:, 0]), np.interp(q, s, g["pts"][:, 1])])
        a, b = fine[0][::-1], fine[1]                       # both away from the junction
        k = min(len(a), len(b), 6) - 1
        ha, hb = (math.atan2(*(p[k] - p[0])[::-1]) for p in (a, b))
        need = (inn["fwd"] + out["fwd"]) * LANE_W / 2
        turn = (hb - ha + math.pi) % (2 * math.pi) - math.pi        # traffic keeps right: "out" lies left of "inn" seen
        apart = np.sin(turn) * trim[jid[n]]                         # from the junction, i.e. it turns off clockwise
        if abs(turn) > math.radians(35) or abs(apart) > need - 1.0:
            return
        for g, p, other, rev in ((inn, a, b, True), (out, b, a, False)):
            d = cKDTree(other).query(p)[0]
            move = np.maximum(need - d, 0.0) / 2
            t = np.gradient(p, axis=0)
            t /= np.maximum(np.hypot(*t.T), 1e-6)[:, None]
            t = -t if rev else t                                    # direction of travel
            q = p + move[:, None] * np.c_[t[:, 1], -t[:, 0]]        # to its right
            g["pts"] = q[::-1] if rev else q

    def _open_passages(self, poly, passages):
        """Split a footprint where a mapped passage carries one of our lanes through it: the storeys above
        the street are out of the way, only the parts on either side reach the ground."""
        from matplotlib.path import Path
        parts = [poly]
        for a, b in passages:
            if not Path(poly).contains_point((a + b) / 2):
                continue
            u = (b - a) / max(np.hypot(*(b - a)), 1e-6)
            n = np.array([-u[1], u[0]])
            inside = [ln.pts[Path(poly).contains_points(ln.pts)] for ln in self.lanes]
            lat = np.concatenate([(q - a) @ n for q in inside] or [np.zeros(0)])
            near = lat[np.abs(lat) < 6.0]
            if not len(near):
                continue                                # a footpath or alley we do not drive
            cut = []
            for q in parts:
                for side, edge in ((1, near.max() + 1.9), (-1, near.min() - 1.9)):
                    d = side * ((q - a) @ n - edge)     # keep the points with d >= 0 (Sutherland-Hodgman)
                    out = []
                    for i in range(len(q)):
                        j = (i + 1) % len(q)
                        if d[i] >= 0:
                            out.append(q[i])
                        if (d[i] >= 0) != (d[j] >= 0):
                            out.append(q[i] + (q[j] - q[i]) * d[i] / (d[i] - d[j]))
                    if len(out) >= 3:
                        cut.append(np.array(out))
            parts = cut
        return parts

    def project(self, lat, lon):
        x = math.radians(lon - self.lon0) * EARTH_R * math.cos(math.radians(self.lat0))
        y = math.radians(lat - self.lat0) * EARTH_R
        return (x, y)

    def nearest_lane(self, p, heading=None, kind="lane", radius=6.0):
        """(lane id, s) of the closest lane point, preferring lanes whose direction matches heading."""
        idx = self._tree.query_ball_point(p, radius)
        if not idx:
            _, i = self._tree.query(p)
            idx = [i]
        best, bs = None, 1e18
        for i in idx:
            ln = self.lanes[self._pid[i]]
            if kind and ln.kind != kind:
                continue
            d = float(np.hypot(*(self._pts[i] - p)))
            if heading is not None:
                _, h = ln.at(self._ps[i])
                d += 8.0 * (1 - math.cos(float(h) - heading))
            if d < bs:
                best, bs = (ln.id, float(self._ps[i])), d
        if best is None:
            _, i = self._tree.query(p)
            best = (int(self._pid[i]), float(self._ps[i]))
        return best

    def wall_segments(self):
        """(n, 4) building wall segments x0 y0 x1 y1, and (n,) heights."""
        seg, hgt = [], []
        for b in self.buildings:
            p = b.poly
            q = np.roll(p, -1, axis=0)
            seg.append(np.c_[p, q])
            hgt.append(np.full(len(p), b.height))
        return np.vstack(seg), np.concatenate(hgt)

    def summary(self):
        lanes = [ln for ln in self.lanes if ln.kind == "lane"]
        conns = [ln for ln in self.lanes if ln.kind == "connector"]
        return dict(lanes=len(lanes), connectors=len(conns),
                    lane_km=round(sum(ln.length for ln in lanes) / 1000, 2),
                    junctions=sum(1 for j in self.junctions if len(self.connectors_at[j.id]) > 0),
                    signals=sum(1 for j in self.junctions if j.control == "signal"),
                    stop_approaches=sum(1 for ln in lanes if ln.control == "stop"),
                    crosswalks=len(self.crosswalks), buildings=len(self.buildings))
