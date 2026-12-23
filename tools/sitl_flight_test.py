"""Flight test: ArduPlane SITL (real flight-controller firmware) flying the Stork physics model.

    PYTHONPATH=python .venv/bin/python tools/sitl_flight_test.py --airframe stork_vtol --weather breezy
    PYTHONPATH=python .venv/bin/python tools/sitl_flight_test.py --airframe stork --weather calm

VTOL: VTOL take-off to 30 m -> transition -> survey legs at 90 m -> back-transition -> VTOL landing on the pad.
Stork: hand launch (AUTO take-off) -> survey legs -> landing approach to the runway.
Writes runs/sitl_tests/<airframe>_<weather>/: summary.json, truth.jsonl, plot.png; prints the summary.
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("MAVLINK20", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from pymavlink import mavutil  # noqa: E402

from aerosim.fdm.sitl import START, StorkSITL, ned_to_ll  # noqa: E402

M = mavutil.mavlink
SURVEY = [(-700.0, -1000.0), (-300.0, -1000.0), (-300.0, -900.0), (-700.0, -900.0)]


def connect(url="tcp:127.0.0.1:5760"):
    for _ in range(60):
        try:
            return mavutil.mavlink_connection(url, source_system=250, source_component=191)
        except OSError:
            time.sleep(0.5)
    raise SystemExit("no SITL")


def upload(m, items):
    m.mav.mission_count_send(m.target_system, m.target_component, len(items))
    while True:
        r = m.recv_match(type=["MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"], blocking=True, timeout=5)
        if r is None:
            raise SystemExit("mission upload timed out")
        if r.get_type() == "MISSION_ACK":
            return r.type == M.MAV_MISSION_ACCEPTED
        c, lat, lon, z, p = items[r.seq]
        m.mav.mission_item_int_send(m.target_system, m.target_component, r.seq, M.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                                    c, 0, 1, *p, int(lat * 1e7), int(lon * 1e7), z)


FW_LAND = (-700.0, -900.0)          # touchdown point on the north-south strip (flat from n -1200 to -100)


def mission(airframe, alt=90.0, wind_from_deg=None):
    (n0, e0), _ = START[airframe]
    home = (M.MAV_CMD_NAV_WAYPOINT, *ned_to_ll(n0, e0), 0, (0, 0, 0, 0))
    wps = [(M.MAV_CMD_NAV_WAYPOINT, *ned_to_ll(n, e), alt, (0, 0, 0, 0)) for n, e in SURVEY]
    if airframe == "stork_vtol":
        return [home, (M.MAV_CMD_NAV_VTOL_TAKEOFF, *ned_to_ll(n0, e0), 30, (0, 0, 0, 0))] + wps + \
            [(M.MAV_CMD_NAV_VTOL_LAND, *ned_to_ll(n0, e0), 0, (0, 0, 0, 0))]
    # hand launch (into the wind, see sitl.launch_yaw), survey, then a straight-in approach along the strip,
    # landing INTO the wind: heading south when it blows from the south half, else heading north
    ln, le = FW_LAND
    south = wind_from_deg is None or math.cos(math.radians(wind_from_deg)) < 0
    k = 1.0 if south else -1.0                  # approach from the north (k=1) or from the south (k=-1)
    return [home, (M.MAV_CMD_NAV_TAKEOFF, *ned_to_ll(n0 + 150, e0), 40, (12, 0, 0, 0))] + wps + \
        [(M.MAV_CMD_NAV_WAYPOINT, *ned_to_ll(ln + k * 550.0, le), 40, (0, 0, 0, 0)),
         (M.MAV_CMD_NAV_WAYPOINT, *ned_to_ll(ln + k * 350.0, le), 20, (0, 0, 0, 0)),
         (M.MAV_CMD_NAV_LAND, *ned_to_ll(ln, le), 0, (0, 0, 0, 0))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--airframe", default="stork_vtol", choices=["stork_vtol", "stork"])
    ap.add_argument("--weather", default="calm")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--speedup", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(ROOT, "runs", "sitl_tests", f"{a.airframe}_{a.weather}")
    os.makedirs(out, exist_ok=True)
    sitl = StorkSITL(a.airframe, weather=a.weather, seed=a.seed, speedup=a.speedup).start()
    try:
        run(sitl, a, out)
    finally:
        sitl.stop()


def run(sitl, a, out):
    m = connect(getattr(sitl, "mavlink_url", "tcp:127.0.0.1:5760"))
    m.wait_heartbeat(timeout=60)
    m.mav.request_data_stream_send(m.target_system, m.target_component, M.MAV_DATA_STREAM_ALL, 10, 1)
    texts, truth, est = [], [], []
    t_start = time.time()

    def pump(secs):
        end = time.time() + secs
        while time.time() < end:
            msg = m.recv_match(blocking=True, timeout=0.05)
            tr = sitl.truth()
            if tr and (not truth or tr["t"] > truth[-1]["t"] + 0.05):
                truth.append(tr)
            if msg is None:
                continue
            t = msg.get_type()
            if t == "STATUSTEXT":
                texts.append((round(tr["t"], 1) if tr else 0, msg.text))
                print(f"  [{texts[-1][0]:7.1f}] {msg.text}", flush=True)
            elif t == "GLOBAL_POSITION_INT" and tr:
                est.append({"t": msg.time_boot_ms / 1000.0, "t_recv": tr["t"], "lat": msg.lat / 1e7, "lon": msg.lon / 1e7, "alt": msg.alt / 1000.0,
                            "rel": msg.relative_alt / 1000.0, "mode": m.flightmode})

    # wait for the EKF to use GPS
    t0 = time.time()
    while time.time() - t0 < 90 and not any("is using GPS" in x[1] for x in texts):
        pump(1.0)
    pump(8.0)
    from aerosim.fdm.sitl import surface_wind
    w, frm = surface_wind(getattr(sitl, "weather", "calm"), getattr(sitl, "wind", None))
    ok = upload(m, mission(a.airframe, wind_from_deg=frm if w > 1.0 else None))
    print("mission upload:", ok)
    m.set_mode(m.mode_mapping()["AUTO"])
    pump(1.0)
    for attempt in range(20):
        m.mav.command_long_send(m.target_system, m.target_component, M.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
        pump(2.0)
        if m.motors_armed():
            break
    print("armed:", m.motors_armed(), "mode", m.flightmode)
    if a.airframe == "stork":
        pump(2.0)
        print("throw!")
        sitl.throw()
    landed_t = None
    armed_seen = False
    while time.time() - t_start < a.timeout:
        pump(1.0)
        tr = truth[-1] if truth else None
        if m.motors_armed():
            armed_seen = True
        if tr and tr.get("crashed"):
            print("CRASH:", tr)
            break
        if sitl.proc is not None and sitl.proc.poll() is not None:
            print("ArduPilot exited (code %s)" % sitl.proc.returncode)
            break
        if tr and tr.get("battery_soc", 1.0) < 0.02:          # charge, not voltage: sag under 100+ A is normal
            print("battery flat:", round(tr["battery_v"], 2), "V", round(tr["battery_used_ah"] * 1000), "mAh")
            break
        if armed_seen and not m.motors_armed():
            landed_t = tr["t"] if tr else None
            pump(2.0)
            break
        if int(time.time()) % 20 == 0 and tr:
            p = tr["position"]
            print(f"  t {tr['t']:6.1f}  {m.flightmode:9s} n {p[0]:7.1f} e {p[1]:7.1f} agl {tr['agl']:5.1f} "
                  f"as {tr['airspeed']:4.1f} batt {tr['battery_v']:.2f} V {tr['battery_used_ah'] * 1000:.0f} mAh",
                  flush=True)
            time.sleep(1.0)
    summarize(a, out, truth, est, texts, landed_t)


def summarize(a, out, truth, est, texts, landed_t):
    import numpy as np
    from aerosim.fdm.sitl import ORIGIN
    T = np.array([x["t"] for x in truth])
    P = np.array([x["position"] for x in truth])
    E = np.degrees(np.array([x["euler"] for x in truth]))
    AS = np.array([x["airspeed"] for x in truth])
    with open(os.path.join(out, "truth.jsonl"), "w") as f:
        for x in truth:
            f.write(json.dumps(x) + "\n")
    # navigation error: EKF (ArduPilot's estimate) vs truth
    nav = []
    # ArduPilot's boot clock vs the physics clock differ by one constant (lock-step). Fit that constant (the
    # offset that best lines the tracks up), interpolate truth at each estimate's time, and skip samples from
    # before the EKF had a position (lat/lon 0).
    est = [e for e in est if abs(e["lat"]) > 1.0]
    if est and len(T) > 2:
        te = np.array([e["t"] for e in est])
        en = np.array([math.radians(e["lat"] - ORIGIN[0]) * 6378137.0 for e in est])
        ee = np.array([math.radians(e["lon"] - ORIGIN[1]) * 6378137.0 * math.cos(math.radians(ORIGIN[0])) for e in est])
        off0 = float(np.median([e["t_recv"] - e["t"] for e in est[:50]]))

        def errs(off):
            t = te + off
            ok = (t > T[0]) & (t < T[-1])
            return np.hypot(en[ok] - np.interp(t[ok], T, P[:, 0]), ee[ok] - np.interp(t[ok], T, P[:, 1]))
        offs = off0 + np.arange(-1.5, 1.5, 0.01)
        best = min(offs, key=lambda o: float(np.median(errs(o))) if len(errs(o)) else 1e9)
        nav = list(errs(best))
    (n0, e0), _ = START[a.airframe]
    last = truth[-1]
    airborne = np.array([x["agl"] > 1.0 for x in truth])
    s = {"airframe": a.airframe, "weather": a.weather, "flight_time_s": round(float(T[airborne][-1] - T[airborne][0]), 1)
         if airborne.any() else 0,
         "crashed": bool(last.get("crashed")), "landed_and_disarmed": landed_t is not None,
         "final_position_ne": [round(float(P[-1, 0]), 2), round(float(P[-1, 1]), 2)],
         "landing_error_m": round(float(math.hypot(P[-1, 0] - (n0 if a.airframe == "stork_vtol" else FW_LAND[0]),
                                                    P[-1, 1] - (e0 if a.airframe == "stork_vtol" else FW_LAND[1]))), 2),
         "max_bank_deg": round(float(np.max(np.abs(E[:, 0]))), 1), "max_pitch_deg": round(float(np.max(np.abs(E[:, 1]))), 1),
         "max_airspeed": round(float(AS.max()), 1), "max_agl": round(float(max(x["agl"] for x in truth)), 1),
         "battery_used_mAh": round(1000 * last["battery_used_ah"]), "battery_end_v": round(last["battery_v"], 2),
         "ekf_horizontal_error_m": {"median": round(float(np.median(nav)), 2), "p95": round(float(np.percentile(nav, 95)), 2)}
         if nav else None,
         "events": texts[-40:]}
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "events"}, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(13, 9))
        ax[0, 0].plot(P[:, 1], P[:, 0], lw=1)
        ax[0, 0].plot(e0, n0, "r^")
        ax[0, 0].set_aspect("equal")
        ax[0, 0].set_title("track (truth)")
        ax[0, 1].plot(T, -P[:, 2] - (-P[0, 2]), label="alt above start")
        ax[0, 1].plot(T, AS, label="airspeed (EAS)")
        ax[0, 1].legend()
        ax[1, 0].plot(T, E[:, 0], label="roll")
        ax[1, 0].plot(T, E[:, 1], label="pitch")
        ax[1, 0].legend()
        ax[1, 0].set_title("attitude (deg)")
        rpm = np.array([x["rpm"] for x in truth])
        for k in range(rpm.shape[1]):
            ax[1, 1].plot(T, rpm[:, k], lw=0.8, label="pusher" if k == 0 else f"lift {k}")
        ax[1, 1].legend()
        ax[1, 1].set_title("rotor rpm")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "plot.png"), dpi=90)
    except Exception as ex:
        print("plot failed:", ex)


if __name__ == "__main__":
    main()
