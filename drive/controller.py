"""The C safety controller (drive/firmware), compiled for this machine, plus the command frame encoder."""
from __future__ import annotations

import ctypes as C
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = [os.path.join(HERE, "firmware", f) for f in ("safety.c", "safety.h")]
READY, AUTO, STOPPING, ESTOP = range(4)
MODES = ("ready", "auto", "stopping", "estop")
FAULTS = ("ok", "link lost", "autonomy asked to stop", "speed sensor", "steering sensor", "steering not following",
          "overspeed", "emergency stop")


class In(C.Structure):
    _fields_ = [("now_ms", C.c_uint32), ("speed", C.c_float), ("steer", C.c_float), ("driver_torque", C.c_float),
                ("speed_ok", C.c_uint8), ("steer_ok", C.c_uint8), ("estop", C.c_uint8), ("enable", C.c_uint8),
                ("driver_brake", C.c_uint8)]


class Out(C.Structure):
    _fields_ = [("steer", C.c_float), ("throttle", C.c_float), ("brake", C.c_float), ("steer_on", C.c_uint8),
                ("pedals_on", C.c_uint8), ("mode", C.c_uint8), ("fault", C.c_uint8)]


_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        out = os.path.join(HERE, "build", "libsafety." + ("dylib" if sys.platform == "darwin" else "so"))
        if not os.path.isfile(out) or os.path.getmtime(out) < max(map(os.path.getmtime, SRC)):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            tmp = f"{out}.{os.getpid()}"
            subprocess.run(["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", SRC[0],
                            "-lm", "-o", tmp], check=True)
            os.replace(tmp, out)
        _LIB = C.CDLL(out)
        _LIB.sc_receive.restype = C.c_bool
        _LIB.sc_receive.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32]
        _LIB.sc_step.argtypes = [C.c_void_p, C.POINTER(In), C.POINTER(Out)]
        _LIB.sc_init.argtypes = [C.c_void_p]
        _LIB.sc_state_size.restype = C.c_uint32
    return _LIB


class Controller:
    def __init__(self):
        self.lib = lib()
        self.s = C.create_string_buffer(self.lib.sc_state_size())
        self.lib.sc_init(self.s)

    def receive(self, frame: bytes, now_ms: int) -> bool:
        assert len(frame) == 8
        return bool(self.lib.sc_receive(self.s, frame, now_ms))

    def step(self, **kw) -> Out:
        out = Out()
        self.lib.sc_step(self.s, C.byref(In(**kw)), C.byref(out))
        return out


def crc8(data: bytes) -> int:
    c = 0xFF
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 0x1D if c & 0x80 else c << 1) & 0xFF
    return c ^ 0xFF


def encode(steer: float, speed: float, healthy: bool, counter: int) -> bytes:
    st = max(-32767, min(32767, round(steer * 1e4)))
    sp = max(0, min(65535, round(speed * 1e3)))
    b = struct.pack("<hHBBB", st, sp, int(healthy), 0, counter & 0xFF)
    return b + bytes([crc8(b)])
