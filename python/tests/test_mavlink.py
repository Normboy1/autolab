"""MAVLink bridges exercised with pymavlink (the library MAVProxy and many GCS tools use).

A pymavlink "PX4" connects over TCP and flies the X500 in lockstep; a pymavlink
"ground station" receives telemetry and commands a takeoff over UDP.
Skipped when pymavlink is not installed (pip install pymavlink).
"""
import math
import os
import threading
import traceback

import pytest

import aerosim

os.environ.setdefault("MAVLINK20", "1")    # speak MAVLink 2 from the first frame
mavutil = pytest.importorskip("pymavlink.mavutil")


def _stand_in_px4(port, steps, target_alt, result):
    try:
        _fly(port, steps, target_alt, result)
    except Exception:  # noqa: BLE001 - reported by the test
        result["error"] = traceback.format_exc()


def _fly(port, steps, target_alt, result):
    """Minimal flight controller speaking PX4's simulator_mavlink protocol."""
    m = mavutil.mavlink_connection(f"tcp:127.0.0.1:{port}", source_system=1, source_component=1)
    result["answered"] = 0
    state, alt0, integ = None, None, 0.0
    answered = 0
    X, Y = (1, -1, 1, -1), (1, -1, -1, 1)          # PX4 quad-X motor order
    types = set()
    while answered < steps:
        msg = m.recv_match(blocking=True, timeout=5)
        if msg is None:
            result["stopped"] = f"no message for 5 s after {answered} replies"
            break
        t = msg.get_type()
        types.add(t)
        if t == "HIL_STATE_QUATERNION":
            state = msg
            if alt0 is None:
                alt0 = msg.alt / 1000.0
        elif t == "HIL_SENSOR":
            controls = [0.0] * 16
            if state is not None:
                w, x, y, z = state.attitude_quaternion
                roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
                pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
                alt = state.alt / 1000.0 - alt0
                climb = -state.vz / 100.0
                integ = max(-5.0, min(5.0, integ + (target_alt - alt) * 0.004))
                thr = max(0.2, min(0.95, 0.78 + 0.05 * (target_alt - alt) + 0.02 * integ - 0.08 * climb))
                rc = -(0.3 * roll + 0.06 * msg.xgyro)
                pc = -(0.3 * pitch + 0.06 * msg.ygyro)
                for i in range(4):
                    controls[i] = max(0.0, min(1.0, thr - Y[i] * rc + X[i] * pc))
                result["alt"] = alt
            m.mav.hil_actuator_controls_send(msg.time_usec, controls, 128 | 1, 0)
            answered += 1
            result["answered"] = answered
    result["types"] = types
    m.close()


def test_px4_sitl_lockstep_with_pymavlink():
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/general_airfield.json")
    bridge = aerosim.Px4Bridge(port=0, vehicle=1)
    steps = 250 * 8
    result = {}
    th = threading.Thread(target=_stand_in_px4, args=(bridge.port, steps, 2.0, result), daemon=True)
    th.start()
    assert bridge.wait(5000)
    t0 = sim.time
    for k in range(steps):
        ok = bridge.step(sim)
        if not ok:
            th.join(10)
        assert ok, f"PX4 stand-in disconnected at step {k}: {result}"
    th.join(10)
    assert bridge.lockstep_timeouts == 0
    assert bridge.armed
    assert sim.time - t0 == pytest.approx(8.0, abs=1e-6)
    assert {"HEARTBEAT", "HIL_SENSOR", "HIL_GPS", "HIL_STATE_QUATERNION"} <= result["types"]
    assert -sim.state(1)["position"][2] == pytest.approx(2.0, abs=0.5)


def test_ground_station_with_pymavlink():
    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/general_airfield.json")
    gcs = mavutil.mavlink_connection("udpin:127.0.0.1:0", source_system=255, source_component=190)
    gcs_port = gcs.port.getsockname()[1]
    link = aerosim.GcsLink(remote=f"127.0.0.1:{gcs_port}", local_port=0)

    def pump(seconds):
        seen = {}
        for _ in range(int(seconds / 0.02)):
            sim.step(10)
            link.update(sim)
            while True:
                msg = gcs.recv_match(blocking=False)
                if msg is None:
                    break
                seen.setdefault(msg.get_type(), []).append(msg)
        return seen

    seen = pump(2.0)
    assert {"HEARTBEAT", "ATTITUDE", "GLOBAL_POSITION_INT", "GPS_RAW_INT", "VFR_HUD", "SYS_STATUS"} <= set(seen)
    systems = {m.get_srcSystem(): m.type for m in seen["HEARTBEAT"]}
    assert systems[1] == mavutil.mavlink.MAV_TYPE_FIXED_WING and systems[2] == mavutil.mavlink.MAV_TYPE_QUADROTOR
    # pymavlink's udpin answers whoever spoke last, as QGroundControl does
    gcs.target_system, gcs.target_component = 2, 1
    gcs.mav.command_long_send(2, 1, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, 20.0)
    seen = pump(15.0)
    acks = seen.get("COMMAND_ACK", [])
    assert acks and acks[0].command == mavutil.mavlink.MAV_CMD_NAV_TAKEOFF
    assert acks[0].result == mavutil.mavlink.MAV_RESULT_ACCEPTED
    gpi = [m for m in seen["GLOBAL_POSITION_INT"] if m.get_srcSystem() == 2][-1]
    assert gpi.relative_alt / 1000.0 == pytest.approx(20.0, abs=1.0)
    assert link.last_command == "command_22"
    gcs.close()
