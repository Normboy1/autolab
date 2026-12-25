"""The 767 flight program running as tasks on the simulated FreeRTOS.

    .venv/bin/python -m boeing.app --fsw boeing/rtos/flight_rtos.py       # the viewer shows the tasks and adds task failures
    .venv/bin/python -m boeing.check --fsw boeing/rtos/flight_rtos.py

Each call runs 20 ms of simulated processor time, in step with the simulated aeroplane.
"""
import ctypes as C
import hashlib
import os
import subprocess
import tempfile

from boeing.aircraft import Commands
from boeing.check import ROOT_DIR
from boeing.ofp.ofp import F2, F3, SCALARS, WARNINGS, In, Out, Targets

HERE = os.path.join(ROOT_DIR, "boeing", "rtos")
OUT = os.path.join(ROOT_DIR, "runs", "boeing", "rtos")
SOURCES = [os.path.join(HERE, *p) for p in (("sim", "kernel.c"), ("sim", "board_sim.c"), ("app", "flight_tasks.c"), ("..", "ofp", "src", "fc.c"))]
HEADERS = [os.path.join(HERE, "sim", h) for h in ("FreeRTOS.h", "task.h", "queue.h", "semphr.h", "sim.h")] + [
    os.path.join(HERE, "app", "board.h"), os.path.join(HERE, "app", "flight_tasks.h"), os.path.join(HERE, "..", "ofp", "src", "fc.h")]
FLAGS = ["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-D_DARWIN_C_SOURCE", "-D_GNU_SOURCE", f"-I{os.path.join(HERE, 'sim')}"]
FRAME_US, DEADLINE_US, HISTORY_US = 20_000, 10_000, 200_000


class Board(C.Structure):
    _fields_ = [("in_", In), ("targets", Targets), ("faults", C.c_uint32), ("out", Out), ("tripped", C.c_uint32),
                ("frames", C.c_uint32), ("late", C.c_uint32), ("worst_us", C.c_uint32)]


class Switch(C.Structure):
    _fields_ = [("us", C.c_uint64), ("task", C.c_int32), ("priority", C.c_uint32)]


class Plan(C.Structure):
    _fields_ = [("name", C.c_char_p)] + [(n, C.c_uint32) for n in ("priority", "period_ms", "offset_ms", "work_us", "lock_us")]


def library():
    h = hashlib.sha256(" ".join(FLAGS).encode())
    for f in SOURCES + HEADERS:
        with open(f, "rb") as fh:
            h.update(fh.read())
    path = os.path.join(OUT, f"rtos_{h.hexdigest()[:16]}.so")
    if not os.path.isfile(path):
        os.makedirs(OUT, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=OUT, suffix=".tmp")
        os.close(fd)
        r = subprocess.run(["clang", *FLAGS, "-shared", "-fPIC", *SOURCES, "-lpthread", "-lm", "-o", tmp], capture_output=True, text=True)
        if r.returncode:
            os.unlink(tmp)
            raise RuntimeError("the C code does not compile:\n" + r.stderr)
        os.replace(tmp, path)
    lib = C.CDLL(path)
    lib.sim_error.restype, lib.sim_now_us.restype = C.c_char_p, C.c_uint64
    if lib.board_size() != C.sizeof(Board):
        raise RuntimeError("board.h and flight_rtos.py disagree about the data layout: change both")
    return lib


def response_times(plan):
    """Worst time from release to finish for each task, by calculation (rate-monotonic response-time analysis with priority
    inheritance): own work, plus one lock held by a lower task, plus every preemption by higher tasks. None = never settles."""
    out = {}
    for i, t in enumerate(plan):
        block = max((x["lock_us"] for x in plan[i + 1:]), default=0) if any(x["lock_us"] for x in plan[:i + 1]) else 0
        r = t["work_us"] + block
        while True:
            n = t["work_us"] + block + sum(-(-r // (h["period_ms"] * 1000)) * h["work_us"] for h in plan[:i])
            if n == r or n > 1_000_000:
                break
            r = n
        out[t["name"]] = n if n == r else None
    return out


class FlightSoftware:
    name = "C flight program on simulated FreeRTOS"
    FAULTS = {"rtos_hang": "CONTROL task hangs", "rtos_inversion": "Mutex without priority inheritance",
              "rtos_slow": "SENSORS task too slow", "rtos_silent": "SENSORS task sends nothing"}
    _latest = None

    def __init__(self):
        self.lib, self.faults, self.warnings = library(), set(), []
        self.lib.board_boot()
        self.board = Board.in_dll(self.lib, "board")
        self.plan = [{n: getattr(p, n) for n, _ in Plan._fields_[1:]} | {"name": p.name.decode()} for p in (Plan * 5).in_dll(self.lib, "plan")]
        self.token = FlightSoftware._latest = object()
        self._check()

    def _check(self):
        if err := self.lib.sim_error():
            raise RuntimeError("the simulated FreeRTOS stopped: " + err.decode() + (". Restart the app to go on" if b"stuck" in err else ""))

    def step(self, s, targets, dt):
        if abs(dt * 1e6 - FRAME_US) > 1:
            raise ValueError("the C program runs at 50 Hz only")
        if self.token is not FlightSoftware._latest:
            raise RuntimeError("another flight has taken over the simulated kernel")
        b, i, t, o = self.board, self.board.in_, self.board.targets, self.board.out
        i.airspeed_kt, i.aoa_deg, i.n1 = F3(*s["airspeed_kt"]), F2(*s["aoa_deg"]), F2(*s["n1"])
        for n in SCALARS:
            setattr(i, n, s[n])
        t.alt_ft, t.speed_kt, t.heading_deg, t.flaps_deg = targets["alt_ft"], targets["speed_kt"], targets["heading_deg"], targets.get("flaps", 0)
        b.faults = sum(1 << k for k, name in enumerate(self.FAULTS) if name in self.faults)
        self.lib.sim_run(FRAME_US)
        self._check()
        self.warnings = [w for k, w in enumerate(WARNINGS) if o.warnings >> k & 1]
        if b.tripped:
            self.warnings.append("WATCHDOG TOOK OVER")
        return Commands(aileron=o.aileron, elevator=o.elevator, rudder=o.rudder, trim=o.trim, throttle=(o.throttle, o.throttle), flaps=o.flaps_deg)

    def tasks(self, history_us=HISTORY_US):
        """What ran when over the last stretch of time, for the viewer and the demo."""
        now, buf = self.lib.sim_now_us(), (Switch * 4096)()
        n = self.lib.sim_trace(buf, len(buf))
        start, runs = max(0, now - history_us), []
        for k in range(n):
            a, b = buf[k].us, buf[k + 1].us if k + 1 < n else now
            if b > start and b > a and buf[k].task < len(self.plan):
                runs.append([max(a, start) - start, b - start, buf[k].task, buf[k].priority])
        name, used, loads = C.create_string_buffer(16), C.c_uint64(), []
        for k in range(len(self.plan)):
            self.lib.sim_task_info(k, name, C.byref(used))
            loads.append(used.value / now if now else 0.0)
        b = self.board
        return {"names": [p["name"] for p in self.plan], "priorities": [p["priority"] for p in self.plan], "runs": runs, "span_us": history_us, "load": loads,
                "frames": b.frames, "late": b.late, "worst_us": b.worst_us, "deadline_us": DEADLINE_US, "tripped": bool(b.tripped)}
