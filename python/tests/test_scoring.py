"""Run scoring: gate margins and sequence from geometry, strikes, freezes, latency, aggregation."""
import json
import math
import os

import numpy as np
import pytest

import aerosim
from aerosim import scoring
from aerosim.aigp import courses, links, racer

DATA = os.environ.get("AEROSIM_DATA", os.path.join(os.path.dirname(__file__), "..", "..", "data"))


def _sim_with_gate(yaw_deg=0.0):
    tr = {"name": "one gate", "loop": False, "laps": 1, "start": {"position": [-10, 0, -2], "yaw_deg": yaw_deg},
          "gates": [{"name": "g1", "position": [0, 0, -2], "yaw_deg": yaw_deg, "width": 1.5, "height": 1.5},
                    {"name": "g2", "position": [12, 0, -2], "yaw_deg": yaw_deg, "width": 1.5, "height": 1.5}]}
    s = aerosim.Simulation()
    s.load_scenario("scenarios/racing_aigp_vq.json")
    s.load_track_json(json.dumps(tr))
    return s


def fly_line(sim, rec, y, z, speed=5.0, x0=-6.0, x1=4.0):
    """Teleport the drone along a straight line through the gate plane and record each point."""
    for x in np.arange(x0, x1, speed * sim.dt * 5):
        sim.teleport(0, [float(x), y, z], yaw=0.0)
        sim.step(1)
        rec.record()


def test_gate_crossing_margins_from_geometry():
    sim = _sim_with_gate()
    rec = scoring.RunRecorder(sim)
    rec.record()
    fly_line(sim, rec, y=0.5, z=-2.1)                  # 0.5 m right, 0.1 m up: 0.25 m from the right bar
    c = [c for c in rec.crossings if c["name"] == "g1"]
    assert len(c) == 1 and c[0]["through_opening"] and c[0]["direction"] == "forward"
    assert c[0]["offset_across_m"] == pytest.approx(0.5, abs=0.02)
    assert c[0]["offset_down_m"] == pytest.approx(-0.1, abs=0.02)
    assert c[0]["margin_m"] == pytest.approx(0.25, abs=0.02)
    s = rec.summary()
    assert s["gates"]["min_margin_m"] == pytest.approx(0.25, abs=0.02)
    assert "close_call" not in s["strike_counts"]


def test_close_call_frame_hit_and_backwards():
    sim = _sim_with_gate()
    rec = scoring.RunRecorder(sim)
    rec.record()
    fly_line(sim, rec, y=0.68, z=-2.0)                 # 0.07 m from the bar: close call
    s = rec.summary()
    assert s["strike_counts"].get("close_call") == 1
    sim2 = _sim_with_gate()
    rec2 = scoring.RunRecorder(sim2)
    rec2.record()
    fly_line(sim2, rec2, y=1.0, z=-2.0)                # through the frame, outside the opening
    assert rec2.summary()["strike_counts"].get("gate_frame_hit") == 1
    sim3 = _sim_with_gate()
    rec3 = scoring.RunRecorder(sim3)
    rec3.record()
    fly_line(sim3, rec3, y=0.0, z=-2.0, x0=3.0, x1=-4.0, speed=-5.0)   # through g1 the wrong way
    assert rec3.summary()["strike_counts"].get("wrong_direction") == 1


def test_rotated_gate_frame():
    sim = _sim_with_gate(yaw_deg=90.0)                 # gate faces east: fly-through along +y
    c, R = scoring.gate_frame(sim.gates()[0])
    assert R[:, 0] == pytest.approx([0, 1, 0], abs=1e-9)
    assert R[:, 1] == pytest.approx([-1, 0, 0], abs=1e-9)


def test_tracking_estimator_freeze_latency():
    sim = _sim_with_gate()
    lim = scoring.Limits(freeze_s=0.3, latency_budget_s=0.05, estimator_rms_m=0.2)
    ref = np.array([[-20.0, 0.0, -2.0], [20.0, 0.0, -2.0]])
    rec = scoring.RunRecorder(sim, reference=ref, limits=lim)
    sim.teleport(0, [-8.0, 0.4, -3.0], yaw=0.0)
    sim.set_mode(0, "position")
    sim.set_setpoint(0, position=[-8.0, 0.4, -3.0], yaw=0.0)
    for k in range(1000):                              # 2 s hover, 1 m off the reference
        if k < 300 or k > 700:                         # commands stop for 0.8 s
            rec.on_command(based_on_frame=sim.time - 0.08)
        if k % 15 == 0:
            rec.on_frame(sim.time - 0.03)
        sim.step(1)
        p = np.array(sim.state(0)["position"])
        rec.record(est_position=p + np.array([0.3, 0.0, 0.0]))
    s = rec.summary()
    assert s["tracking"]["rms"] == pytest.approx(math.hypot(0.4, 1.0), abs=0.1)
    assert s["estimator"]["all"]["rms"] == pytest.approx(0.3, abs=1e-6)
    assert s["latency"]["capture_to_command"]["p50"] == pytest.approx(0.08, abs=1e-6)
    kinds = s["strike_counts"]
    assert kinds.get("command_freeze") == 1 and kinds.get("latency") == 1
    assert kinds.get("estimator") == 1 and kinds.get("tracking") == 1


def test_reference_racer_scores_clean_and_aggregate():
    tr = courses.random_course(10000, avoid=[(-8, -6), (20, 6), (-30, 9), (-30, 17)])
    def run(seed):
        sim = aerosim.Simulation()
        sim.load_scenario("scenarios/racing_aigp_vq.json")
        sim.load_track_json(json.dumps(tr))
        rec = scoring.RunRecorder(sim, meta={"track": tr["name"]})
        rec.record()
        links.SimLink(sim, camera="oracle", seed=seed, recorder=rec).run(racer.Racer(tr), max_time=60)
        return rec.summary()
    runs, agg = scoring.run_trials(run, [0])
    s = runs[0]
    assert s["result"]["finished"], s["strikes"]
    assert s["gates"]["through"] >= s["result"]["gates_passed"]
    assert 0.2 < s["gates"]["min_margin_m"] <= 0.75
    assert s["estimator"]["all"]["rms"] < 0.5
    assert s["latency"]["capture_to_command"]["p95"] < 0.1
    assert agg["runs"] == 1 and agg["finish_rate"] == 1.0
    json.dumps(s)                                      # summaries are plain JSON
