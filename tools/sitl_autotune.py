"""Run ArduPlane's autotuners on the simulated Stork, the same way you would on the field.

  --tune fw  AUTOTUNE: fixed-wing roll + pitch rate loops (Stork, or the VTOL in cruise).
             Takes off (hand launch / VTOL take-off) into a loiter at ~110 m and switches to AUTOTUNE.
             The script is the "pilot": it feeds full-stick roll and pitch doublets through RC override,
             circling gently and holding altitude between them. It finishes on "Roll: Finished" and
             "Pitch: Finished". On the VTOL, Q_ASSIST is off during the tune, so the lift motors don't
             stop the doublets.
  --tune q   QAUTOTUNE: VTOL hover rate/angle loops (Q_A_*). VTOL take-off to 40 m, then QAUTOTUNE with the
             sticks centred (mid throttle holds altitude) while ArduPilot twitches each axis itself. After
             "AutoTune: Success" it lands and disarms IN QAUTOTUNE, which is what saves the gains.

The tool prints the tuned gains as .parm lines. Use them as the starting gains on the real aircraft, then
autotune there too (real servo slop, flex and CG are never quite what the model has).

    PYTHONPATH=python .venv/bin/python tools/sitl_autotune.py --airframe stork_vtol --tune fw
    PYTHONPATH=python .venv/bin/python tools/sitl_autotune.py --airframe stork_vtol --tune q --speedup 3
"""
import argparse
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
os.environ.setdefault("MAVLINK20", "1")

from pymavlink import mavutil  # noqa: E402

M = mavutil.mavlink
AREA = (-500.0, -1100.0)        # tuning area centre: terrain within 400 m is flat (36-38 m MSL)
FW_GAINS = ["RLL_RATE_P", "RLL_RATE_I", "RLL_RATE_D", "RLL_RATE_FF", "RLL2SRV_TCONST", "RLL_RATE_IMAX",
            "PTCH_RATE_P", "PTCH_RATE_I", "PTCH_RATE_D", "PTCH_RATE_FF", "PTCH2SRV_TCONST", "PTCH_RATE_IMAX"]
Q_GAINS = [f"Q_A_RAT_{ax}_{k}" for ax in ("RLL", "PIT", "YAW") for k in ("P", "I", "D", "FLTT", "FLTD", "FLTE")] + \
          ["Q_A_ANG_RLL_P", "Q_A_ANG_PIT_P", "Q_A_ANG_YAW_P", "Q_A_ACC_R_MAX", "Q_A_ACC_P_MAX", "Q_A_ACC_Y_MAX"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--airframe", default="stork", choices=["stork", "stork_vtol"])
    ap.add_argument("--tune", default="fw", choices=["fw", "q"])
    ap.add_argument("--instance", type=int, default=5)
    ap.add_argument("--level", type=int, default=6, help="AUTOTUNE_LEVEL (fw)")
    ap.add_argument("--aggr", type=float, default=0.1, help="Q_AUTOTUNE_AGGR (q)")
    ap.add_argument("--speedup", type=float, default=1.0)
    ap.add_argument("--q-start-p", type=float, default=0.25, help="starting Q_A_RAT_RLL_P for QAUTOTUNE")
    ap.add_argument("--q-start-p-pitch", type=float, default=0.45,
                    help="starting Q_A_RAT_PIT_P (pitch inertia is larger: booms + tail)")
    ap.add_argument("--axes", type=int, default=7, help="Q_AUTOTUNE_AXES bitmask: 1 roll, 2 pitch, 4 yaw")
    ap.add_argument("--preset", action="append", default=[], metavar="NAME=VALUE",
                    help="set a parameter before the tune (e.g. gains of an axis already tuned)")
    ap.add_argument("--timeout", type=float, default=1800.0, help="wall seconds for the tune itself")
    a = ap.parse_args()
    if a.tune == "q" and a.airframe != "stork_vtol":
        raise SystemExit("--tune q is for the VTOL")
    from aerosim.fdm.sitl import ORIGIN, StorkSITL, START, ned_to_ll
    import sitl_flight_test as ft
    sitl = StorkSITL(a.airframe, weather="calm", seed=1, instance=a.instance, speedup=a.speedup,
                     workdir=os.path.join(ROOT, "runs", "autotune", f"{a.airframe}_{a.tune}")).start()
    texts = []
    vtol = a.airframe == "stork_vtol"
    try:
        m = None
        for _ in range(60):
            try:
                # sysid 255 = MAV_GCS_SYSID default: RC override is only accepted from the primary GCS
                m = mavutil.mavlink_connection(sitl.mavlink_url, source_system=255, source_component=190)
                break
            except OSError:
                time.sleep(0.5)
        m.wait_heartbeat(timeout=60)
        m.mav.request_data_stream_send(m.target_system, m.target_component, M.MAV_DATA_STREAM_ALL, 10, 1)
        st = {"rel": 0.0, "as": 0.0, "landed": None}

        def pump(secs):
            end = time.time() + secs / max(a.speedup, 1.0) if secs > 0.2 else time.time() + secs
            while time.time() < end:
                msg = m.recv_match(blocking=True, timeout=0.05)
                if msg is None:
                    continue
                t = msg.get_type()
                if t == "STATUSTEXT":
                    texts.append(msg.text)
                    print("  ", msg.text, flush=True)
                elif t == "GLOBAL_POSITION_INT":
                    st["rel"] = msg.relative_alt / 1000.0
                    st["n"] = math.radians(msg.lat / 1e7 - ORIGIN[0]) * 6378137.0
                    st["e"] = math.radians(msg.lon / 1e7 - ORIGIN[1]) * 6378137.0 * math.cos(math.radians(ORIGIN[0]))
                    st["hdg"] = msg.hdg / 100.0 if msg.hdg != 65535 else st.get("hdg", 0.0)
                elif t == "VFR_HUD":
                    st["as"] = msg.airspeed
                elif t == "EXTENDED_SYS_STATE":
                    st["landed"] = msg.landed_state

        def setp(name, val):
            m.mav.param_set_send(m.target_system, m.target_component, name.encode(), float(val),
                                 M.MAV_PARAM_TYPE_REAL32)
            pump(0.3)

        def rc(roll=1500, pitch=1500, thr=1500, yaw=1500):
            m.mav.rc_channels_override_send(m.target_system, m.target_component, int(roll), int(pitch), int(thr),
                                            int(yaw), 0, 0, 0, 0)

        def mode(name):
            m.set_mode(m.mode_mapping()[name])
            pump(1.0)

        def read(names):
            out = {}
            for g in names:
                m.mav.param_request_read_send(m.target_system, m.target_component, g.encode(), -1)
                r = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=3)
                while r is not None and r.param_id != g:
                    r = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=3)
                if r is not None:
                    out[g] = r.param_value
            return out

        def seen(prefix):
            return any(x.startswith(prefix) for x in texts)

        while not seen("EKF3 IMU0 is using GPS"):
            pump(1.0)
        pump(8.0)
        (n0, e0), _ = START[a.airframe]
        home = (M.MAV_CMD_NAV_WAYPOINT, *ned_to_ll(n0, e0), 0, (0, 0, 0, 0))
        if a.tune == "q":
            # the tune takes ~15-25 min of hovering: no low-battery RTL in the middle of it (sim only)
            setp("BATT_FS_LOW_ACT", 0)
            # QAUTOTUNE needs a starting tune that "bounces" a little after a rate step; too soft a start
            # (overdamped) and every twitch runs into the angle limit ("Twitch Size Determination Failed")
            for ax, p0 in (("RLL", a.q_start_p), ("PIT", a.q_start_p_pitch)):
                setp(f"Q_A_RAT_{ax}_P", p0)
                setp(f"Q_A_RAT_{ax}_I", p0)
                setp(f"Q_A_RAT_{ax}_D", p0 / 40.0)
            for kv in a.preset:
                k, val = kv.split("=")
                setp(k, float(val))
            items = [home, (M.MAV_CMD_NAV_VTOL_TAKEOFF, *ned_to_ll(n0, e0), 40, (0, 0, 0, 0)),
                     (M.MAV_CMD_NAV_LOITER_UNLIM, *ned_to_ll(n0, e0), 40, (0, 0, 0, 0))]
        elif vtol:
            setp("Q_ASSIST_SPEED", -1)
            setp("Q_GUIDED_MODE", 0)                                 # else AUTO flies the loiter as a VTOL hover
            items = [home, (M.MAV_CMD_NAV_VTOL_TAKEOFF, *ned_to_ll(n0, e0), 30, (0, 0, 0, 0)),
                     (M.MAV_CMD_NAV_LOITER_UNLIM, *ned_to_ll(*AREA), 120, (0, 0, 120, 0))]
        else:
            items = [home, (M.MAV_CMD_NAV_TAKEOFF, *ned_to_ll(n0 + 150, e0), 40, (12, 0, 0, 0)),
                     (M.MAV_CMD_NAV_LOITER_UNLIM, *ned_to_ll(*AREA), 120, (0, 0, 120, 0))]
        print("mission:", ft.upload(m, items))
        mode("AUTO")
        for _ in range(20):
            m.mav.command_long_send(m.target_system, m.target_component, M.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1,
                                    0, 0, 0, 0, 0, 0)
            pump(2.0)
            if m.motors_armed():
                break
        if not vtol:
            pump(2.0)
            sitl.throw()

        if a.tune == "q":
            t0 = time.time()
            while time.time() - t0 < 120 and st["rel"] < 37:
                pump(1.0)
            rc()                                                     # sticks centred: mid throttle holds height
            mode("QLOITER")
            pump(5.0)
            setp("Q_AUTOTUNE_AXES", a.axes)
            setp("Q_AUTOTUNE_AGGR", a.aggr)
            print(f"at {st['rel']:.0f} m: QAUTOTUNE", flush=True)
            mode("QAUTOTUNE")
            t_end = time.time() + a.timeout
            last = time.time()
            while time.time() < t_end and not seen("AutoTune: Success") and not seen("AutoTune: Failed") \
                    and not seen("AutoTune: Twitch Size Determination Failed"):
                rc()
                pump(1.0)
                if time.time() - last > 60:
                    last = time.time()
                    print(f"  alt {st['rel']:.0f} m", flush=True)
            ok = seen("AutoTune: Success")
            print("QAUTOTUNE", "succeeded" if ok else "did not finish", flush=True)
            # land IN QAUTOTUNE (low throttle), then disarm there: that is what saves the tuned gains
            t0 = time.time()
            while time.time() - t0 < 180 and not (st["rel"] < 0.5 and st["landed"] == M.MAV_LANDED_STATE_ON_GROUND):
                rc(thr=1150 if st["rel"] > 3 else 1000)
                pump(1.0)
            for _ in range(10):
                m.mav.command_long_send(m.target_system, m.target_component, M.MAV_CMD_COMPONENT_ARM_DISARM, 0, 0,
                                        0, 0, 0, 0, 0, 0)
                pump(2.0)
                if not m.motors_armed():
                    break
            pump(3.0)
            rc(0, 0, 0, 0)
            out = read(Q_GAINS)
        else:
            t0 = time.time()
            while time.time() - t0 < 180 and not (st["rel"] > 100 and st["as"] > 14):
                pump(1.0)
            print(f"at {st['rel']:.0f} m, {st['as']:.1f} m/s: AUTOTUNE", flush=True)
            setp("AUTOTUNE_LEVEL", a.level)
            setp("AUTOTUNE_AXES", 3)                                 # roll + pitch
            rc()
            mode("AUTOTUNE")
            t_end = time.time() + a.timeout
            cycle = 0
            while time.time() < t_end:
                done = {ax for ax in ("Roll", "Pitch") if seen(ax + ": Finished")}
                if done == {"Roll", "Pitch"}:
                    break
                # altitude guard through throttle and a pitch bias (TECS is not active in AUTOTUNE)
                thr = 1600 if st["rel"] < 110 else (1420 if st["rel"] > 160 else 1520)
                bias = 120 if st["rel"] < 95 else (-120 if st["rel"] > 175 else 0)
                if "Roll" not in done:
                    for s in (1, -1, 1, -1):
                        rc(roll=1500 + 500 * s, pitch=1500 + bias, thr=thr)
                        pump(1.2)
                if "Pitch" not in done:
                    for s in (1, -1, 1, -1):
                        rc(roll=1500, pitch=1500 + 450 * s + bias, thr=thr)
                        pump(0.9)
                # between bursts, fly like a pilot keeping it over the field: steer back toward the middle of
                # the (flat) tuning area when outside 250 m, else a gentle left circle
                for _ in range(4):
                    dn, de = AREA[0] - st.get("n", AREA[0]), AREA[1] - st.get("e", AREA[1])
                    if math.hypot(dn, de) > 250:
                        err = (math.degrees(math.atan2(de, dn)) - st.get("hdg", 0.0) + 540) % 360 - 180
                        roll = 1500 + max(-350, min(350, 8 * err))
                    else:
                        roll = 1350
                    rc(roll=roll, pitch=1500 + bias, thr=thr)
                    pump(1.0)
                cycle += 1
                if cycle % 5 == 0:
                    print(f"  cycle {cycle}: alt {st['rel']:.0f} m, {st['as']:.1f} m/s, done {sorted(done)}", flush=True)
            ok = {"Roll", "Pitch"} <= {ax for ax in ("Roll", "Pitch") if seen(ax + ": Finished")}
            rc(0, 0, 0, 0)
            mode("RTL")                                              # leaving AUTOTUNE keeps + saves the gains
            pump(3.0)
            out = read(FW_GAINS)
        print("\n# %s result, %s, nominal model, calm air" %
              ("QAUTOTUNE (aggr %.3f)" % a.aggr if a.tune == "q" else "AUTOTUNE (level %d)" % a.level, a.airframe))
        for g, v in out.items():
            print(f"{g} {v:.4f}")
        return 0 if ok else 1
    finally:
        sitl.stop()


if __name__ == "__main__":
    sys.exit(main())
