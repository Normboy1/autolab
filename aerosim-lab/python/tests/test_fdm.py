"""Physics checks for the sim-to-real flight-dynamics model (python/aerosim/fdm).

These pin the model to the component data it was built from (APC prop tables, motor specs, the
battery, the CAD aero tables), so a change that drifts away from the real hardware fails here.
"""
import json
import math
import socket
import struct

import numpy as np
import pytest

from aerosim.fdm.ardupilot import ArduPilotBridge
from aerosim.fdm.components import G0, Battery, Wind
from aerosim.fdm.quadplane import QuadplaneFDM, _euler_q, _q_to_euler

KGF = 9.80665


def _spin_up(motor, throttle, v=15.6, secs=1.5, dt=1e-3):
    for _ in range(int(secs / dt)):
        motor.step(throttle, v, 0.0, 1.225, dt)
    return motor.thrust / KGF, motor.current, motor.omega * 60 / (2 * math.pi)


def test_pusher_static_thrust_matches_bench_data():
    # 10x6E on a ~910 kV 2812 at 4S: bench tests of this combination give ~1.9-2.1 kgf at ~30-35 A
    m = QuadplaneFDM("stork").pusher
    kg, amps, rpm = _spin_up(m, 1.0)
    assert 1.7 < kg < 2.3 and 25 < amps < 40 and 10000 < rpm < 12500
    kg, amps, _ = _spin_up(m, 0.5)
    assert 0.45 < kg < 0.75 and amps < 8


def test_lift_motor_static_thrust_and_hover_margin():
    f = QuadplaneFDM("stork_vtol")
    kg, amps, _ = _spin_up(f.lift[0], 1.0)
    assert 1.1 < kg < 1.5 and amps < 30
    tw = 4 * kg / f.mass
    assert 1.8 < tw < 2.6                      # ArduPilot wants >= ~2 for quad control authority


def test_aero_tables_are_physical():
    f = QuadplaneFDM("stork")
    al = np.radians(np.arange(-5, 25, 0.5))
    CL = np.array([f.static(a, 16.0)[0] for a in al])
    CD = np.array([f.static(a, 16.0)[1] for a in al])
    assert 1.1 < CL.max() < 1.5                # CLmax of a thick low-Re airfoil wing with fuselage
    assert 8 < (CL / CD).max() < 20            # L/D of a 2 m foam/PLA fixed wing with a pod
    assert abs(f.static(math.radians(90), 16.0)[1] - 1.9) < 0.15     # flat plate, AR ~9 (Hoerner)
    cm = [f.static(math.radians(a), 16.0)[2] for a in (0.0, 8.0)]
    assert cm[1] < cm[0]                       # statically stable in pitch


def _flying(airframe, V=16.0, agl=150.0, pitch_deg=2.0):
    f = QuadplaneFDM(airframe)
    f.p = np.array([0.0, 0.0, -agl])
    f.q = _euler_q(0.0, math.radians(pitch_deg), 0.0)
    th = math.radians(pitch_deg)
    f.vel = np.array([V * math.cos(th), 0.0, -V * math.sin(th) * 0.0])
    f.on_ground = False
    return f


def _pwm(ail=0.0, ele=0.0, rud=0.0, thr=0.0, vtol=False):
    """Surface commands in -1..1 (+ail roll right, +ele nose down, +rud yaw left) to PWMs (TE down = high)."""
    s1 = 1500 + 400 * ail
    s2 = 1500 - 400 * ail
    s3 = 1500 + 400 * (ele + rud)
    s4 = 1500 + 400 * (ele - rud)
    t = 1000 + 1000 * thr
    if vtol:
        return [s1, s2, s3, s4, 1000, 1000, 1000, 1000, t]
    return [s1, s2, s3, s4, 1000, t]


@pytest.mark.parametrize("cmd,axis,sign", [({"ail": 0.5}, 0, +1), ({"ele": 0.5}, 1, -1), ({"rud": 0.5}, 2, -1)])
def test_control_surface_signs(cmd, axis, sign):
    f = _flying("stork")
    for _ in range(int(0.25 * 600)):
        f.step(_pwm(thr=0.35, **cmd), 1 / 600)
    assert sign * f.w[axis] > 0.1, f.w


def test_unpowered_glide_ratio():
    f = _flying("stork", agl=200.0)
    trim = _pwm(ele=-0.05, thr=0.0)
    dt = 1 / 600
    for _ in range(int(15 / dt)):                # settle the phugoid
        f.step(trim, dt)
    p0 = f.p.copy()
    for _ in range(int(15 / dt)):
        f.step(trim, dt)
    dist = math.hypot(*(f.p[:2] - p0[:2]))
    drop = f.p[2] - p0[2]
    assert not f.crashed and drop > 0
    assert 6 < dist / drop < 18
    roll, pitch, _ = _q_to_euler(f.q)
    assert abs(math.degrees(roll)) < 60


def test_battery_capacity_and_sag():
    b = Battery()
    v0 = b.voltage
    for _ in range(600):
        b.step(13.5, 1.0)                        # 1 C for 10 minutes
    assert 0.78 < b.soc < 0.88
    assert b.voltage < v0 - 13.5 * 0.01        # sags under load by at least I * R


def test_wind_mean_and_turbulence():
    w = Wind(w20=6.0, direction_deg=270.0, intensity=1.0, seed=3)
    # w20 is the MIL-F-8785C reference: wind at 20 ft (6.1 m); 1/7 power law above that
    assert abs(np.linalg.norm(w.mean(6.1)) - 6.0) < 1e-9
    assert abs(np.linalg.norm(w.mean(90.0)) - 6.0 * (90 / 6.1) ** 0.143) < 1e-9
    xs = np.array([w.step(0.01, 6.1, 16.0, 0.0, 2.0)[0] for _ in range(30000)])
    mean = xs.mean(axis=0)
    assert abs(np.hypot(mean[0], mean[1]) - 6.0) < 1.0
    assert mean[1] > 4.0                         # from the west: blowing east
    assert xs[:, :2].std(axis=0).max() > 0.3     # Dryden turbulence present


def test_ground_rest_and_no_drift():
    f = QuadplaneFDM("stork_vtol")
    for _ in range(600):
        f.step([1500] * 4 + [1000] * 5, 1 / 600)
    assert f.on_ground and not f.crashed
    assert np.linalg.norm(f.vel) < 0.05
    assert abs(f.accel_body[2] + G0) < 0.3      # IMU reads -1 g at rest


def test_ardupilot_json_bridge_roundtrip():
    f = QuadplaneFDM("stork_vtol")
    port = 19202
    br = ArduPilotBridge(f, port=port)
    br.start()
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(2.0)

    def frame(count):
        s.sendto(struct.pack("<HHI16H", 18458, 600, count, *([1500] * 4 + [1000] * 12)), ("127.0.0.1", port))
        return json.loads(s.recv(4096))

    try:
        a = frame(1)
        for k in ("timestamp", "imu", "position", "quaternion", "velocity", "airspeed", "battery"):
            assert k in a
        assert abs(a["timestamp"] - 1 / 600) < 1e-9
        b = frame(2)
        assert abs(b["timestamp"] - 2 / 600) < 1e-9
        c = frame(2)                             # duplicate frame: same state, not stepped again
        assert c["timestamp"] == b["timestamp"]
        assert abs(a["battery"]["voltage"] - 16.6) < 0.6
    finally:
        br.close()
