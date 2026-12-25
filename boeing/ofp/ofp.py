"""The C flight program (src/fc.c), wrapped so the simulator can fly it.

    .venv/bin/python -m boeing.app --fsw boeing/ofp/ofp.py
    .venv/bin/python -m boeing.check --fsw boeing/ofp/ofp.py

It is compiled when loaded, so in the viewer RESTART picks up edits to the C code and shows any compiler error.
"""
import ctypes as C
import hashlib
import os
import subprocess
import tempfile

from boeing.aircraft import Commands
from boeing.check import ROOT_DIR

MUTANT = os.environ.get("FC_SRC")                       # mutate.py: fly a copy with a planted bug
SRC = MUTANT or os.path.join(ROOT_DIR, "boeing", "ofp", "src")
OUT = MUTANT or os.path.join(ROOT_DIR, "runs", "boeing", "ofp")
STRICT = ["-std=c99", "-pedantic", "-Wall", "-Wextra", "-Werror", "-Wconversion", "-Wdouble-promotion", "-Wshadow", "-Wfloat-equal",
          "-Wswitch-enum", "-Wmissing-prototypes", "-Wvla", "-Wundef"]
F, F2, F3 = C.c_float, C.c_float * 2, C.c_float * 3
SCALARS = ["alt_ft", "vs_fpm", "mach", "tas_kt", "roll_deg", "pitch_deg", "heading_deg", "roll_rate", "pitch_rate", "yaw_rate", "ny"]
WARNINGS = ["AIRSPEED DISAGREE", "AOA DISAGREE", "STALL PROTECTION", "ENGINE", "AUTOPILOT DISENGAGED"]


class In(C.Structure):
    _fields_ = [("airspeed_kt", F3), ("aoa_deg", F2)] + [(n, F) for n in SCALARS] + [("n1", F2)]


class Targets(C.Structure):
    _fields_ = [(n, F) for n in ("alt_ft", "speed_kt", "heading_deg", "flaps_deg")]


class Out(C.Structure):
    _fields_ = [(n, F) for n in ("aileron", "elevator", "rudder", "trim", "throttle", "flaps_deg", "speed_kt", "vs_cmd", "pitch_cmd", "bank_cmd")] + [("warnings", C.c_uint32)]


def library():
    """Compile src/ into a library named after its contents, so an edit is never hidden by a loaded older copy."""
    h = hashlib.sha256(" ".join(STRICT).encode())
    for f in ("fc.h", "fc.c"):
        with open(os.path.join(SRC, f), "rb") as fh:
            h.update(fh.read())
    path = os.path.join(OUT, f"fc_{h.hexdigest()[:16]}.so")
    if not os.path.isfile(path):
        os.makedirs(OUT, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=OUT, suffix=".tmp")
        os.close(fd)
        r = subprocess.run(["clang", *(["-std=c99", "-w"] if MUTANT else STRICT), "-O2", "-shared", "-fPIC", os.path.join(SRC, "fc.c"), "-lm", "-o", tmp], capture_output=True, text=True)
        if r.returncode:
            os.unlink(tmp)
            raise RuntimeError("the C code does not compile:\n" + r.stderr)
        os.replace(tmp, path)
    lib = C.CDLL(path)
    lib.fc_sizes.restype = C.c_uint32
    if [lib.fc_sizes(i) for i in range(3)] != [C.sizeof(x) for x in (In, Targets, Out)]:
        raise RuntimeError("fc.h and ofp.py disagree about the data layout: change both")
    return lib


class FlightSoftware:
    name = "C flight program"

    def __init__(self):
        self.lib, self.warnings = library(), []
        self.state = (C.c_uint32 * (self.lib.fc_sizes(3) // 4 + 1))()
        self.lib.fc_init(self.state)
        self.i, self.t, self.o = In(), Targets(), Out()

    def step(self, s, targets, dt):
        if abs(dt - 0.02) > 1e-6:
            raise ValueError("the C program runs at 50 Hz only")
        i, t, o = self.i, self.t, self.o
        i.airspeed_kt, i.aoa_deg, i.n1 = F3(*s["airspeed_kt"]), F2(*s["aoa_deg"]), F2(*s["n1"])
        for n in SCALARS:
            setattr(i, n, s[n])
        t.alt_ft, t.speed_kt, t.heading_deg, t.flaps_deg = targets["alt_ft"], targets["speed_kt"], targets["heading_deg"], targets.get("flaps", 0)
        self.lib.fc_step(self.state, C.byref(i), C.byref(t), C.byref(o))
        self.warnings = [w for k, w in enumerate(WARNINGS) if o.warnings >> k & 1]
        return Commands(aileron=o.aileron, elevator=o.elevator, rudder=o.rudder, trim=o.trim, throttle=(o.throttle, o.throttle), flaps=o.flaps_deg)
