"""Score a flight, not just whether it finished: how close each gate was, how well a path was
followed, how wrong the flyer's own position estimate was, whether anything froze, and how old
the picture was when each command went out.

    rec = RunRecorder(sim, vehicle=0, reference=path_xyz)       # reference is optional
    while flying:
        ...                                                     # your flyer, any controller
        rec.on_frame(t_capture)                                 # optional: a camera frame was used
        rec.on_command(t, based_on_frame=t_capture)             # optional: a command went out
        sim.step(1)
        rec.record(est_position=my_estimate)                    # est_position optional
    summary = rec.summary()                                     # dict, also rec.save("summary.json")

    agg = run_trials(lambda seed: one_run(seed), seeds=range(20))   # repeat and aggregate

Every number in a summary is in SI units (m, s, m/s, deg). Thresholds that turn numbers into
strikes are in `Limits`; strikes are listed with the time and what happened, so a summary says
why a run was marked down, not just that it was.
"""
import json
import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Limits:
    close_call_m: float = 0.15       # gate crossing closer than this to the inner frame: a strike
    frame_m: float = 0.6             # width of the gate frame around the inner opening (AIGP: 2.7 m outer, 1.5 m inner)
    near_gate_m: float = 3.0         # estimator error "near gates" means within this distance of a gate centre
    estimator_rms_m: float = 0.5     # estimator RMS error over this: a strike
    tracking_rms_m: float = 1.0      # reference-path RMS error over this: a strike
    freeze_s: float = 0.5            # no command for this long while flying: a strike
    frame_gap_s: float = 0.25        # no camera frame used for this long while flying: a strike
    stall_s: float = 3.0             # airborne and under stall_speed for this long before the finish: a strike
    stall_speed: float = 0.3
    latency_budget_s: float = 0.100  # frame capture to command: p95 over this is a strike


def gate_frame(g):
    """Gate dict from Simulation.gates() -> (centre, R) with R[:,0] the fly-through normal,
    R[:,1] across (width) and R[:,2] down (height), NED."""
    cr, sr = math.cos(g.get("roll", 0.0)), math.sin(g.get("roll", 0.0))
    cp, sp = math.cos(g.get("pitch", 0.0)), math.sin(g.get("pitch", 0.0))
    cy, sy = math.cos(g.get("yaw", 0.0)), math.sin(g.get("yaw", 0.0))
    R = np.array([[cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                  [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                  [-sp, sr * cp, cr * cp]])
    return np.asarray(g["center"], float), R


def _stats(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return None
    return {"n": int(x.size), "mean": float(x.mean()), "rms": float(np.sqrt(np.mean(x * x))),
            "p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def _round(o, nd=4):
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, nd) for v in o]
    if isinstance(o, (np.floating,)):
        return round(float(o), nd)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


class RunRecorder:
    def __init__(self, sim, vehicle=0, reference=None, limits=None, meta=None):
        """
        sim:        aerosim.Simulation with a track loaded (gates come from sim.gates())
        reference:  optional path to follow, (N, 3) NED points; tracking error is the distance
                    from the drone to the nearest point of the polyline
        meta:       anything to copy into the summary (track name, seed, settings)
        """
        self.sim, self.i = sim, vehicle
        self.lim = limits or Limits()
        self.meta = dict(meta or {})
        self.gates = [gate_frame(g) for g in sim.gates()]
        self.gate_names = [g["name"] for g in sim.gates()]
        self.gate_size = [(float(g.get("width", 1.5)), float(g.get("height", 1.5))) for g in sim.gates()]
        self.ref = None if reference is None else np.asarray(reference, float)
        self.t, self.p, self.v, self.est, self.airborne = [], [], [], [], []
        self.crossings = []
        self.frames, self.commands = [], []
        self._prev = None
        self._prev_next = None
        self._prev_passed = 0
        self.result = None

    # ---------------------------------------------------------------- recording
    def on_frame(self, t_capture, t_used=None):
        self.frames.append((float(t_capture), float(self.sim.time if t_used is None else t_used)))

    def on_command(self, t=None, based_on_frame=None):
        self.commands.append((float(self.sim.time if t is None else t),
                              None if based_on_frame is None else float(based_on_frame)))

    def record(self, est_position=None):
        st = self.sim.state(self.i)
        rs = self.sim.race_stats(self.i)
        t = float(self.sim.time)
        p = np.asarray(st["position"], float)
        v = np.asarray(st["velocity"], float)
        if self._prev is not None:
            self._check_crossings(self._prev[0], self._prev[1], t, p, v, rs)
        self._prev = (t, p)
        self._prev_next = rs["next_gate"]
        self._prev_passed = rs["gates_passed"]
        self.t.append(t)
        self.p.append(p)
        self.v.append(v)
        self.est.append(None if est_position is None else np.array(est_position, float))   # copy: flyers update in place
        self.airborne.append(not st["on_ground"])
        self.result = rs
        self._crashed = bool(st["crashed"])

    def _check_crossings(self, t0, p0, t1, p1, v, rs):
        for k, (c, R) in enumerate(self.gates):
            n = R[:, 0]
            s0, s1 = float((p0 - c) @ n), float((p1 - c) @ n)
            if s0 == s1 or ((s0 > 0) == (s1 > 0) and s1 != 0):
                continue                                  # did not cross this gate's plane
            a = s0 / (s0 - s1)
            x = p0 + a * (p1 - p0)
            u, w = float((x - c) @ R[:, 1]), float((x - c) @ R[:, 2])
            half_w, half_h = self.gate_size[k][0] / 2, self.gate_size[k][1] / 2
            if abs(u) > half_w + self.lim.frame_m + 2.0 or abs(w) > half_h + self.lim.frame_m + 2.0:
                continue                                  # crossed the gate's plane far from the gate
            margin = min(half_w - abs(u), half_h - abs(w))
            inside = margin >= 0
            on_frame = not inside and abs(u) <= half_w + self.lim.frame_m and abs(w) <= half_h + self.lim.frame_m
            speed = float(np.linalg.norm(v))
            ang = math.degrees(math.acos(min(1.0, abs(float(v @ n)) / max(speed, 1e-9))))
            self.crossings.append({
                "t": t0 + a * (t1 - t0), "gate": k, "name": self.gate_names[k],
                "direction": "forward" if s1 > s0 else "backward",
                "expected": k == self._prev_next, "offset_across_m": u, "offset_down_m": w, "margin_m": margin,
                "through_opening": inside, "hit_frame": on_frame, "speed_mps": speed, "angle_deg": ang,
                "counted": rs["gates_passed"] > self._prev_passed})

    # ---------------------------------------------------------------- scoring
    def summary(self):
        lim = self.lim
        strikes = []
        t = np.array(self.t)
        P = np.array(self.p) if self.p else np.zeros((0, 3))
        rs = self.result or {}

        # gates
        through = [c for c in self.crossings if c["through_opening"] and c["direction"] == "forward"]
        for c in self.crossings:
            if c["hit_frame"]:
                strikes.append({"kind": "gate_frame_hit", "t": c["t"], "gate": c["name"], "detail": f"crossed the frame {-c['margin_m']:.2f} m outside the opening"})
            elif c["through_opening"] and c["margin_m"] < lim.close_call_m:
                strikes.append({"kind": "close_call", "t": c["t"], "gate": c["name"], "detail": f"{c['margin_m']:.2f} m from the frame"})
            if c["through_opening"] and c["direction"] == "backward":
                strikes.append({"kind": "wrong_direction", "t": c["t"], "gate": c["name"], "detail": "flew through backwards"})
            if c["through_opening"] and c["direction"] == "forward" and not c["expected"]:
                strikes.append({"kind": "out_of_sequence", "t": c["t"], "gate": c["name"], "detail": "not the next gate"})
        missed = int(rs.get("missed_gates", 0))
        if missed:
            strikes.append({"kind": "missed_gates", "t": float(t[-1]) if t.size else 0.0, "detail": f"{missed} gate(s) missed"})
        margins = [c["margin_m"] for c in through]
        gates = {"crossings": self.crossings, "through": len(through), "counted_by_sim": int(rs.get("gates_passed", 0)),
                 "min_margin_m": min(margins) if margins else None, "margin": _stats(margins),
                 "speed_at_gate": _stats([c["speed_mps"] for c in through]),
                 "angle_at_gate_deg": _stats([c["angle_deg"] for c in through])}

        # reference tracking
        tracking = None
        if self.ref is not None and len(self.ref) >= 2 and P.size:
            d = _dist_to_polyline(P, self.ref)
            tracking = _stats(d)
            if tracking["rms"] > lim.tracking_rms_m:
                strikes.append({"kind": "tracking", "t": float(t[int(np.argmax(d))]), "detail": f"RMS {tracking['rms']:.2f} m off the reference"})

        # estimator
        estimator = None
        have = [k for k, e in enumerate(self.est) if e is not None]
        if have:
            err = np.array([np.linalg.norm(self.est[k] - P[k]) for k in have])
            centers = np.array([c for c, _ in self.gates]) if self.gates else np.zeros((0, 3))
            near = np.array([centers.size > 0 and np.min(np.linalg.norm(centers - P[k], axis=1)) < lim.near_gate_m for k in have])
            estimator = {"all": _stats(err), "near_gates": _stats(err[near]) if near.any() else None,
                         "away_from_gates": _stats(err[~near]) if (~near).any() else None}
            if estimator["all"]["rms"] > lim.estimator_rms_m:
                strikes.append({"kind": "estimator", "t": float(t[have[int(np.argmax(err))]]), "detail": f"position estimate RMS {estimator['all']['rms']:.2f} m off"})

        # freezes and stalls, only while airborne and racing
        air = np.array(self.airborne, bool)
        flying = (t[air].min(), t[air].max()) if air.any() else None
        freezes = []
        if flying and self.commands:
            ct = np.array([c[0] for c in self.commands])
            ct = ct[(ct >= flying[0]) & (ct <= flying[1])]
            gaps = np.diff(np.concatenate([[flying[0]], ct, [flying[1]]]))
            for k in np.nonzero(gaps > lim.freeze_s)[0]:
                start = float(np.concatenate([[flying[0]], ct])[k])
                freezes.append({"kind": "command_freeze", "t": start, "detail": f"no command for {gaps[k]:.2f} s"})
        if flying and self.frames:
            ft = np.array([f[1] for f in self.frames])
            ft = ft[(ft >= flying[0]) & (ft <= flying[1])]
            gaps = np.diff(np.concatenate([[flying[0]], ft, [flying[1]]]))
            for k in np.nonzero(gaps > lim.frame_gap_s)[0]:
                start = float(np.concatenate([[flying[0]], ft])[k])
                freezes.append({"kind": "frame_gap", "t": start, "detail": f"no camera frame for {gaps[k]:.2f} s"})
        if t.size > 1:
            speed = np.linalg.norm(np.array(self.v), axis=1)
            slow = air & (speed < lim.stall_speed)
            end_t = float(t[-1]) - (0.5 if rs.get("finished") else 0.0)
            start, flagged = None, False
            for k in range(len(t)):
                if slow[k] and t[k] < end_t:
                    if start is None:
                        start, flagged = float(t[k]), False
                    if not flagged and t[k] - start >= lim.stall_s:
                        freezes.append({"kind": "stall", "t": start, "detail": f"hovering in place for {lim.stall_s:.1f} s or more"})
                        flagged = True
                else:
                    start = None
        strikes += freezes

        # latency
        latency = None
        lat = [c[0] - c[1] for c in self.commands if c[1] is not None]
        flat = [f[1] - f[0] for f in self.frames]
        if lat or flat:
            latency = {"capture_to_command": _stats(lat), "capture_to_use": _stats(flat), "budget_s": lim.latency_budget_s}
            if lat and latency["capture_to_command"]["p95"] > lim.latency_budget_s:
                strikes.append({"kind": "latency", "t": 0.0, "detail": f"p95 capture-to-command {latency['capture_to_command']['p95'] * 1e3:.0f} ms over the {lim.latency_budget_s * 1e3:.0f} ms budget"})

        if getattr(self, "_crashed", False):
            strikes.append({"kind": "crash", "t": float(t[-1]), "detail": rs.get("dnf_reason") or "crashed"})
        strikes.sort(key=lambda s: s["t"])
        counts = {}
        for s in strikes:
            counts[s["kind"]] = counts.get(s["kind"], 0) + 1
        out = {
            "meta": self.meta,
            "result": {"finished": bool(rs.get("finished", False)), "dnf": bool(rs.get("dnf", False)),
                       "dnf_reason": rs.get("dnf_reason", ""), "race_time_s": float(rs.get("race_time", 0.0)),
                       "lap_times_s": list(rs.get("lap_times", [])), "gates_passed": int(rs.get("gates_passed", 0)),
                       "collisions": int(rs.get("collisions", 0)), "duration_s": float(t[-1] - t[0]) if t.size else 0.0},
            "gates": gates, "tracking": tracking, "estimator": estimator, "latency": latency,
            "strikes": strikes, "strike_counts": counts,
            "clean": bool(rs.get("finished", False)) and not strikes,
            "limits": asdict(lim),
        }
        return _round(out)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.summary(), f, indent=1)


def _dist_to_polyline(P, ref):
    a, b = ref[:-1], ref[1:]
    ab = b - a
    L2 = np.maximum((ab * ab).sum(1), 1e-12)
    out = np.empty(len(P))
    for k in range(0, len(P), 512):                      # chunks keep memory small for long runs
        q = P[k:k + 512, None, :]
        s = np.clip(((q - a[None]) * ab[None]).sum(-1) / L2[None], 0, 1)
        proj = a[None] + s[..., None] * ab[None]
        out[k:k + 512] = np.sqrt(((q - proj) ** 2).sum(-1)).min(1)
    return out


def aggregate(summaries):
    """Many run summaries -> one: finish rate, times, margins, strikes per run, estimator error."""
    n = len(summaries)
    fin = [s for s in summaries if s["result"]["finished"]]
    times = [s["result"]["race_time_s"] for s in fin]
    mins = [s["gates"]["min_margin_m"] for s in summaries if s["gates"]["min_margin_m"] is not None]
    kinds = {}
    for s in summaries:
        for k, c in s["strike_counts"].items():
            kinds[k] = kinds.get(k, 0) + c
    est = [s["estimator"]["all"]["rms"] for s in summaries if s.get("estimator")]
    out = {"runs": n, "finished": len(fin), "finish_rate": len(fin) / n if n else 0.0,
           "clean_runs": sum(bool(s["clean"]) for s in summaries),
           "race_time_s": _stats(times), "min_gate_margin_m": _stats(mins),
           "strikes_per_run": {k: v / n for k, v in sorted(kinds.items())},
           "dnf_reasons": {}, "estimator_rms_m": _stats(est)}
    for s in summaries:
        r = s["result"]["dnf_reason"] or ("finished" if s["result"]["finished"] else "timeout")
        out["dnf_reasons"][r] = out["dnf_reasons"].get(r, 0) + 1
    return _round(out)


def run_trials(run, seeds, on_result=None):
    """Call run(seed) -> summary for each seed; returns (summaries, aggregate)."""
    res = []
    for sd in seeds:
        s = run(sd)
        s.setdefault("meta", {}).setdefault("seed", sd)
        res.append(s)
        if on_result:
            on_result(s)
    return res, aggregate(res)


# ------------------------------------------------------------------------- Gymnasium wrapper
try:
    import gymnasium as _gym
    _Wrapper = _gym.Wrapper
except Exception:  # noqa: BLE001
    _gym = None
    _Wrapper = object


class ScoredEnv(_Wrapper):
    """Wrap AigpRaceEnv (or any env with a `.sim` and a track): records every step and puts the
    run's summary in info["score"] when the episode ends. The policy's own position estimate,
    if it has one, can be passed in with set_estimate() before each step."""

    def __init__(self, env, limits=None):
        if _gym is not None:
            super().__init__(env)
        else:
            self.env = env
        self.limits = limits
        self.rec = None
        self._est = None
        self.last_summary = None

    def set_estimate(self, position):
        self._est = position

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.rec = RunRecorder(self.env.sim, 0, limits=self.limits, meta={"course_seed": info.get("course_seed"),
                                                                          "track": info.get("track")})
        self.rec.record()
        return obs, info

    def step(self, action):
        self.rec.on_command(based_on_frame=getattr(self.env, "_img_t", None))
        obs, r, term, trunc, info = self.env.step(action)
        self.rec.record(est_position=self._est)
        self._est = None
        if term or trunc:
            self.last_summary = self.rec.summary()
            info["score"] = self.last_summary
        return obs, r, term, trunc, info
