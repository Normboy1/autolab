"""Betaflight SITL link: packet layouts and MSP framing always; a real flight when
AEROSIM_BETAFLIGHT_SITL points at a built betaflight_SITL.elf (4.5.x), since the firmware isn't shipped."""
import os
import struct
import sys

import numpy as np
import pytest

from aerosim import betaflight as bf


def test_packet_layouts_match_betaflight():
    assert bf.FDM_44.size == 17 * 8          # 4.4: time, gyro, accel, quat, velocity, position
    assert bf.FDM_45.size == 18 * 8          # 4.5 adds pressure
    assert bf.RC_45.size == 8 + 16 * 2       # double timestamp + 16 channels, no padding
    assert bf.SERVO.size == 4 * 4


def test_msp_frame_checksum():
    f = bf.msp_frame(bf.MSP_STATUS_EX)
    assert f == b"$M<\x00\x96\x96"           # len 0, cmd 150, xor of the two
    f = bf.msp_frame(200, b"\x01\x02")
    assert f[:3] == b"$M<" and f[3] == 2 and f[4] == 200 and f[-1] == (2 ^ 200 ^ 1 ^ 2)


def test_status_parse():
    # A real MSP_STATUS_EX reply from Betaflight 4.4.3 at boot: RXLOSS, ANGLE, BOOTGRACE and MOTOR_PROTO set
    d = b"\xa2\x00\x00\x00!\x00\x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x1a\x04\x03\x00\x01\x00"
    armed, flags = bf.Msp.parse_status(d)
    assert not armed
    assert flags == ["RXLOSS", "ANGLE", "BOOTGRACE", "MOTOR_PROTO"]
    armed, _ = bf.Msp.parse_status(d[:6] + struct.pack("<I", 1) + d[10:])
    assert armed


def test_stick_mapping_signs():
    roll, pitch, yaw = bf.BetaflightLink.rates_to_sticks(np.radians(67), np.radians(67), np.radians(40))
    assert roll == pytest.approx(0.1) and yaw == pytest.approx(0.1)
    assert pitch == pytest.approx(-0.1)      # nose up (+q) is pitch stick back
    hover = bf.BetaflightLink.hover_throttle(2.064, 8.55)
    assert hover == pytest.approx(np.sqrt(2.064 * 9.80665 / (4 * 8.55)))
    *_, thr = bf.BetaflightLink.ctbr_to_sticks(1.0, 0, 0, 0, hover_throttle=hover)
    assert thr == pytest.approx(hover)


ELF = os.environ.get("AEROSIM_BETAFLIGHT_SITL")


@pytest.mark.skipif(not ELF or not os.path.exists(ELF), reason="set AEROSIM_BETAFLIGHT_SITL to a betaflight_SITL.elf")
def test_fly_with_real_betaflight(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
    from betaflight_fly import fly
    r = fly(ELF, workdir=str(tmp_path), quiet=True)
    assert r["armed"], r
    assert 1.4 < r["hold_height_m"] < 2.6
    assert r["hold_tilt_deg"] < 3
    for axis in ("roll", "pitch"):
        want, got = r[f"{axis}_rate_dps"]["commanded"], r[f"{axis}_rate_dps"]["flown"]
        assert np.sign(got) == np.sign(want) and abs(got - want) < 0.3 * abs(want), r
    assert r["landed"], r
    assert r["missed"] < 0.1 * (r["replies"] + r["missed"])
