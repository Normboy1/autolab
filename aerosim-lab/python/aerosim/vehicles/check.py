"""Check a drone before you train on it: the numbers that decide whether it flies, and a flight.

check(v)          static: thrust-to-weight, hover throttle, whether every rotor can hold the hover
                  (centre-of-mass offset), roll / pitch / yaw authority, hover power and flight
                  time, the motor lag against the airframe's response, and warnings.
flight_check(v)   flies it in the open world with the engine's own controllers: take-off, hover,
                  a 40 m box, a dash at full speed, landing; reports what it measured.
"""
import math

import numpy as np

from .resolve import load_vehicle

G, RHO = 9.81, 1.225


def _rotors(v):
    if v.get("rotors"):
        return [(np.asarray(r["position"], float), int(r.get("spin", 1))) for r in v["rotors"]]
    from .builder import frame_rotors
    return [(np.asarray(r["position"], float), r["spin"]) for r in frame_rotors("quad_x", v.get("arm_length", 0.225),
                                                                                  v.get("rotor_z", 0.0))]


def allocation(v):
    """4 x N: per-rotor thrust (N) -> [collective thrust, roll, pitch, yaw torque] (FRD)."""
    kq = float(v.get("prop", {}).get("torque_ratio", 0.016))
    rs = _rotors(v)
    B = np.zeros((4, len(rs)))
    for i, (p, s) in enumerate(rs):
        B[:, i] = [1.0, -p[1], p[0], s * kq]
    return B


def _inertia(v):
    J = np.asarray(v.get("inertia", [0.02, 0.02, 0.04]), float)
    return np.diag(J) if J.ndim == 1 else J


def _max_torque(B, f_max, W, axis):
    """Largest torque about `axis` (0 roll, 1 pitch, 2 yaw) while holding the hover and zero on the others."""
    from scipy.optimize import linprog
    n = B.shape[1]
    c = -B[1 + axis]
    keep = [k for k in range(4) if k != 1 + axis]
    res = linprog(c, A_eq=B[keep], b_eq=np.array([W, 0, 0, 0])[keep], bounds=[(0, f_max)] * n, method="highs")
    return float(-res.fun) if res.status == 0 else 0.0


def check(vehicle):
    v = load_vehicle(vehicle)
    rep = {"name": v.get("name"), "warnings": [], "errors": []}
    if v.get("type", "multirotor") != "multirotor":
        rep["errors"].append("only multirotors are checked here")
        return rep
    m = float(v["mass"])
    rs = _rotors(v)
    n = len(rs)
    fmax = float(v.get("prop", {}).get("max_thrust", 8.0))
    W = m * G
    B = allocation(v)
    J = _inertia(v)
    rep.update(rotors=n, mass_kg=m, max_thrust_total_n=round(n * fmax, 2), thrust_to_weight=round(n * fmax / W, 2),
               hover_thrust_fraction=round(W / (n * fmax), 3), hover_command=round(math.sqrt(W / (n * fmax)), 3))
    if np.linalg.matrix_rank(B) < 4:
        rep["errors"].append("the rotors cannot control all of thrust, roll, pitch and yaw (check positions and spins: "
                             "a yaw-capable layout needs both spin directions, balanced)")
    f_h = np.linalg.pinv(B) @ np.array([W, 0, 0, 0])
    rep["hover_share_pct"] = [round(float(x / W * 100), 1) for x in f_h]
    if f_h.max() > fmax:
        rep["errors"].append(f"cannot hover: a rotor needs {f_h.max():.1f} N of {fmax:.1f} N (centre of mass too far off)")
    elif f_h.min() < 0:
        rep["errors"].append("cannot hover level: a rotor would have to push down (centre of mass outside the rotors)")
    if n * fmax / W < 1.2:
        rep["errors"].append(f"thrust-to-weight {n * fmax / W:.2f}: it will barely leave the ground")
    elif n * fmax / W < 1.7:
        rep["warnings"].append(f"thrust-to-weight {n * fmax / W:.2f}: little margin for control and wind (2+ is usual)")
    elif n * fmax / W > 8:
        rep["warnings"].append(f"thrust-to-weight {n * fmax / W:.1f}: unusually high, check the thrust or the mass")
    ev = np.linalg.eigvalsh(J)
    if ev.min() <= 0 or ev[0] + ev[1] < ev[2] - 1e-9:
        rep["errors"].append("inertia is not physical (needs positive values with Ixx + Iyy >= Izz etc.)")
    # authority: the torque left over at hover, as an angular acceleration
    try:
        tq = [_max_torque(B, fmax, W, a) for a in range(3)]
        acc = [float(tq[a] / J[a, a]) for a in range(3)]
        rep["max_angular_accel_rad_s2"] = [round(x, 1) for x in acc]
        if min(acc[:2]) < 15:
            rep["warnings"].append(f"low roll/pitch authority ({min(acc[:2]):.0f} rad/s^2 at hover): it will be sluggish and "
                                   "struggle in gusts (large inertia or little spare thrust)")
        if acc[2] < 2:
            rep["warnings"].append(f"weak yaw ({acc[2]:.1f} rad/s^2): yaw comes from rotor drag, so check torque_ratio")
    except Exception as e:                                    # scipy missing
        rep["warnings"].append(f"authority not computed: {e}")
    # hover power (momentum theory, figure of merit 0.6) and flight time
    D = float(v.get("prop", {}).get("diameter", 0.254))
    A = math.pi * D * D / 4
    p_rotor = sum((max(f, 0) ** 1.5) / math.sqrt(2 * RHO * A) for f in f_h) / 0.6
    b = v.get("battery", {})
    cells, cap = int(b.get("cells", 4)), float(b.get("capacity_mah", 5000))
    eff = float(b.get("electrical_efficiency", 0.82))
    p_el = p_rotor / eff + float(b.get("avionics_power", 5.0))
    i_h = p_el / (3.7 * cells)
    cc = v.get("thrust_test_fit", {}).get("current_curve")
    if cc:
        cc = np.array(sorted(cc))
        i_h = float(sum(np.interp(f, cc[:, 0], cc[:, 1]) for f in f_h)) + float(b.get("avionics_power", 5.0)) / (3.7 * cells)
        rep["hover_current_source"] = "thrust test"
    rep.update(hover_power_w=round(p_el, 1), hover_current_a=round(i_h, 1),
               hover_time_min=round(0.8 * cap / 1000 / i_h * 60, 1), disk_loading_n_m2=round(W / (n * A), 1))
    # motor lag against the airframe: the attitude loop needs to be several times slower than the motors
    tau = float(v.get("motor", {}).get("tau_up", 0.03))
    if "max_angular_accel_rad_s2" in rep:
        rep["motor_tau_ms"] = round(tau * 1000, 1)
        if tau > 0.08:
            rep["warnings"].append(f"slow motors ({tau * 1000:.0f} ms): keep the attitude gains low (big props)")
    rep["max_tilt_hover_deg"] = round(math.degrees(math.acos(min(1.0, W / (n * fmax)))), 1)
    for e in v.get("estimated", []):
        rep.setdefault("estimated", []).append(e)
    return rep


def format_report(rep, flight=None):
    lines = [f"== {rep.get('name')} =="]
    keys = [("rotors", "rotors"), ("mass_kg", "mass (kg)"), ("max_thrust_total_n", "max thrust, all rotors (N)"),
            ("thrust_to_weight", "thrust-to-weight"), ("hover_thrust_fraction", "hover thrust (fraction of max)"),
            ("hover_command", "hover motor command (0..1)"), ("hover_share_pct", "hover share per rotor (%)"),
            ("max_angular_accel_rad_s2", "spare roll / pitch / yaw accel (rad/s^2)"),
            ("max_tilt_hover_deg", "max tilt holding altitude (deg)"), ("motor_tau_ms", "motor time constant (ms)"),
            ("disk_loading_n_m2", "disk loading (N/m^2)"), ("hover_power_w", "hover power (W)"),
            ("hover_current_a", "hover current (A)"), ("hover_time_min", "hover time, 80% of the pack (min)")]
    for k, label in keys:
        if k in rep:
            lines.append(f"  {label:42s} {rep[k]}")
    for e in rep.get("estimated", []):
        lines.append(f"  estimated: {e}")
    for w in rep.get("warnings", []):
        lines.append(f"  WARNING: {w}")
    for e in rep.get("errors", []):
        lines.append(f"  ERROR: {e}")
    if flight:
        lines.append("  -- flight check (open world, engine controllers) --")
        for k, val in flight.items():
            if k != "trace":
                lines.append(f"  {k:42s} {val}")
    return "\n".join(lines)


AIRFIELD = (-560.0, -950.0)


def make_world_sim(vehicle, position=AIRFIELD, weather="calm", mode="position"):
    """A Simulation of the open world with your drone parked at `position` (north, east)."""
    import json

    import aerosim
    v = load_vehicle(vehicle)
    veh = {"vehicle": v, "name": v.get("name", "my_drone"), "position": [position[0], position[1], 0], "mode": mode,
           "setpoint": {"position": [position[0], position[1], 0]}}
    sc = {"name": "my drone: open world", "mode": "general", "physics_rate": 500, "seed": 1,
          "geo": {"lat": 40.0, "lon": -83.0, "alt": 250.0}, "environment": "arenas/open_world.json",
          "weather": {"preset": weather}, "vehicles": [veh]}
    sim = aerosim.Simulation()
    sim.load_scenario_json(json.dumps(sc))
    return sim


def flight_check(vehicle, weather="calm", record=False):
    """Take off to 15 m, hover, fly a 40 m box, dash, land, with the engine's controllers."""
    v = load_vehicle(vehicle)
    sim = make_world_sim(v, weather=weather)
    n0, e0 = AIRFIELD
    g = sim.terrain_height(n0, e0)
    z_air = -(g + 15.0)
    out, trace = {}, []
    t_step = sim.dt * 10

    def fly(sec, pos=None, vel=None, mode="position"):
        sim.set_mode(0, mode)
        if pos is not None:
            sim.set_setpoint(0, position=list(pos), yaw=0.0)
        if vel is not None:
            sim.set_setpoint(0, velocity=list(vel), yaw=0.0)
        rows = []
        for _ in range(int(sec / t_step)):
            sim.step(10)
            st = sim.state(0)
            rows.append(st)
            if record:
                trace.append([st["t"], *st["position"], *st["euler"], float(np.mean(st["actuators"]))])
            if st["crashed"]:
                break
        return rows

    r = fly(10, (n0, e0, z_air))
    st = r[-1]
    climbed = abs(st["position"][2] - z_air) < 1.0 and not st["crashed"]
    t_up = next((s["t"] - r[0]["t"] for s in r if abs(s["position"][2] - z_air) < 1.0), None)
    out["take-off to 15 m"] = f"{'ok' if climbed else 'FAILED'}" + (f" in {t_up:.1f} s" if t_up else "")
    if st["crashed"]:
        out["result"] = "crashed on take-off"
        return out
    r = fly(6, (n0, e0, z_air))
    u = np.array([s["actuators"] for s in r[len(r) // 3:]])
    gyro = np.array([s["omega"] for s in r[len(r) // 3:]])
    pos = np.array([s["position"] for s in r[len(r) // 3:]])
    out["hover motor command (measured)"] = f"{u.mean():.3f}  (per rotor {np.round(u.mean(0), 3).tolist()})"
    out["hover position hold (m, rms)"] = round(float(np.sqrt(np.mean(np.sum((pos - [n0, e0, z_air]) ** 2, 1)))), 3)
    wobble = float(np.degrees(np.sqrt(np.mean(gyro ** 2))))
    out["hover body-rate noise (deg/s rms)"] = round(wobble, 2) if wobble < 20 else f"{wobble:.1f}  OSCILLATING: lower the rate gains"
    out["hover current (A)"] = round(float(np.mean([s["battery_a"] for s in r[len(r) // 3:]])), 1)
    cap = float(v.get("battery", {}).get("capacity_mah", 5000))
    out["hover time at that current (min)"] = round(0.8 * cap / 1000 / max(out["hover current (A)"], 0.1) * 60, 1)
    # box
    errs, ok = [], True
    for dn, de in ((40, 0), (40, 40), (0, 40), (0, 0)):
        target = (n0 + dn, e0 + de, -(sim.terrain_height(n0 + dn, e0 + de) + 15.0))
        r = fly(9, target)
        p = np.asarray(r[-1]["position"])
        errs.append(float(np.linalg.norm(p - target)))
        ok &= not r[-1]["crashed"]
        if r[-1]["crashed"]:
            break
    out["40 m box (final error per corner, m)"] = [round(e, 2) for e in errs] if ok else "CRASHED"
    if not ok:
        return out
    # dash
    vmax = float(v.get("gains", {}).get("max_speed", 10))
    r = fly(7, vel=(vmax, 0, 0), mode="velocity")
    sp = [float(np.linalg.norm(s["velocity"][:2])) for s in r]
    out["dash: speed reached (m/s)"] = f"{max(sp):.1f} of {vmax:.0f} commanded" + ("" if not r[-1]["crashed"] else "  CRASHED")
    tilt = [math.degrees(math.acos(min(1, math.cos(s["euler"][0]) * math.cos(s["euler"][1])))) for s in r]
    out["dash: max tilt (deg)"] = round(max(tilt), 1)
    # come back and land
    p = sim.state(0)["position"]
    fly(10, (p[0], p[1], z_air))
    for _ in range(12):                                  # descend at 1.2 m/s until it sits on the ground
        r = fly(3, vel=(0, 0, 1.2), mode="velocity")
        st = sim.state(0)
        if st["on_ground"] or st["crashed"]:
            break
    vz = max((s["velocity"][2] for s in r), default=0.0)
    out["touchdown speed (m/s)"] = round(float(vz), 2)
    out["landing"] = "ok" if (st["on_ground"] and not st["crashed"]) else ("CRASHED" if st["crashed"] else "not down yet")
    out["result"] = "PASS" if (climbed and ok and not st["crashed"]) else "FAIL"
    if record:
        out["trace"] = np.array(trace)
    return out
