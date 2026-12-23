"""Attitude step-response bench for the low-level controllers (and the engine's own).

The drone hovers 4 m up in the VQ2 hall and is given a fixed sequence of attitude targets
(roll and pitch steps of +-25 deg, yaw steps of +-45 deg, a combined 20/20 deg step), with the
collective from a simple altitude hold that every controller (the engine's too) gets, so a
randomised (heavier / weaker) drone does not just sink. Errors are split into tilt (roll /
pitch: what racing needs) and yaw. Scores: RMS and late peak error, how long the tilt error
stays over 5 deg after each step, motor saturation, altitude drift.
"""
import math
import os

import numpy as np

from .inner import EngineInner, make_inner
from .model import QuadModel, att_error, euler_to_quat

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# (duration s, roll deg, pitch deg, yaw deg)
SEQUENCE = [(0.6, 0, 0, 0), (0.5, 25, 0, 0), (0.5, -25, 0, 0), (0.5, 0, 0, 0), (0.5, 0, 25, 0), (0.5, 0, -25, 0),
            (0.5, 0, 0, 0), (0.8, 0, 0, 45), (0.8, 0, 0, -45), (0.5, 0, 0, 0), (0.5, 20, 20, 30), (0.6, 0, 0, 0)]


def _sim(seed=0, randomize=False, vehicle=None):
    os.environ.setdefault("AEROSIM_DATA", os.path.join(ROOT, "data"))
    from aerosim.aigp.env import AigpRaceEnv
    env = AigpRaceEnv(track=os.path.join(ROOT, "data", "tracks", "aigp_vq2_style.json"),
                      scenario="scenarios/racing_aigp_vq.json", image_mode="none", control="attitude",
                      randomize=randomize, seed=seed, vehicle=vehicle)
    env.reset(seed=seed)
    return env


def step_test(inner, seed=0, randomize=False, model=None, record=False, vehicle=None):
    model = model or (QuadModel.from_vehicle(vehicle) if vehicle is not None else QuadModel.aigp())
    env = _sim(seed, randomize, vehicle)
    sim = env.sim
    sim.teleport(0, [-30.0, -10.0, -4.0], 0.0)
    dt = sim.dt
    inner.reset()
    engine = isinstance(inner, EngineInner)
    t, errs, yerrs, sat, z0, trace = 0.0, [], [], [], None, []
    over5, zi = 0.0, 0.0
    for dur, r, p_, y in SEQUENCE:
        q_d = euler_to_quat(math.radians(r), math.radians(p_), math.radians(y))
        tilt = math.acos(max(0.2, math.cos(math.radians(r)) * math.cos(math.radians(p_))))
        for _ in range(int(round(dur / dt))):
            st = sim.state(0)
            if z0 is None:
                z0 = st["position"][2]
            ez, vz = st["position"][2] - z0, st["velocity"][2]          # NED: + is below the start
            zi = float(np.clip(zi + ez * dt, -2, 2))
            acc = 9.81 + 6.0 * ez + 4.0 * vz + 3.0 * zi
            thrust = float(np.clip(model.mass * acc / math.cos(tilt) / model.max_total, 0.05, 0.95))
            if engine:
                sim.set_setpoint(0, attitude=q_d.tolist(), thrust=float(thrust))
            else:
                u = inner.update(st, q_d, thrust, dt)
                sim.set_actuators(0, u.tolist())
                sat.append(float(np.mean((u < 0.02) | (u > 0.98))))
            sim.step(1)
            st = sim.state(0)
            ev = att_error(np.asarray(st["quaternion"]), q_d)
            e = float(np.linalg.norm(ev[:2]))
            errs.append(e)
            yerrs.append(abs(float(ev[2])))
            over5 += dt * (e > math.radians(5))
            if record:
                trace.append((t, *np.degrees(st["euler"]), r, p_, y, *st["actuators"]))
            t += dt
            if st["crashed"]:
                break
    st = sim.state(0)
    e, ey = np.degrees(np.array(errs)), np.degrees(np.array(yerrs))
    out = {"rms_deg": float(np.sqrt(np.mean(e ** 2))), "peak_after_0.25s_deg": _peak_late(e, dt),
           "yaw_rms_deg": float(np.sqrt(np.mean(ey ** 2))), "yaw_peak_after_0.5s_deg": _peak_late(ey, dt, 0.5),
           "time_over_5deg_s": round(over5, 3), "saturated": float(np.mean(sat)) if sat else 0.0,
           "alt_drift_m": float(abs(st["position"][2] - z0)), "crashed": bool(st["crashed"])}
    if record:
        out["trace"] = np.array(trace)
    return out


def _peak_late(e, dt, after=0.25):
    """Largest error more than `after` s after each target change (overshoot / steady error)."""
    k, worst = 0, 0.0
    for dur, *_ in SEQUENCE:
        n = int(round(dur / dt))
        seg = e[k + int(after / dt):k + n]
        if len(seg):
            worst = max(worst, float(seg.max()))
        k += n
    return worst


def score(res):
    """One number to minimise (tuning): tilt tracking and settling first, yaw, drift, saturation; crash = 1000."""
    if res["crashed"]:
        return 1000.0
    return res["rms_deg"] + 4.0 * res["time_over_5deg_s"] + 0.5 * res["peak_after_0.25s_deg"] \
        + 0.2 * res["yaw_rms_deg"] + 0.1 * res["yaw_peak_after_0.5s_deg"] + 2.0 * res["alt_drift_m"] + 5.0 * res["saturated"]


if __name__ == "__main__":
    import json
    import sys
    names = sys.argv[1:] or ["engine", "pid", "lqr", "mpc"]
    for n in names:
        import time
        t0 = time.time()
        r = step_test(make_inner(n))
        print(n, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}),
              f"score {score(r):.2f}", f"({time.time() - t0:.1f} s)")
