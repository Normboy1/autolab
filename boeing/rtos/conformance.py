"""Does the simulated kernel behave like FreeRTOS? Run one test program on both and compare.

    .venv/bin/python -m boeing.rtos.conformance              # downloads the FreeRTOS kernel (MIT licence) once, about 15 s

The simulated run is exactly repeatable. The real kernel runs as an ordinary program here, so now and then the computer's timer
fires at an awkward moment and swaps two lines. So the real program runs several times, and each part must match in most runs.
"""
from __future__ import annotations

import hashlib
import io
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "runs", "boeing", "freertos")
VERSION, SHA = "11.1.0", "0e21928b3bcc4f9bcaf7333fb1c8c0299d97e2ec9e13e3faa2c5a7ac8a3bc573"
URL = f"https://github.com/FreeRTOS/FreeRTOS-Kernel/archive/refs/tags/V{VERSION}.tar.gz"
KERNEL = os.path.join(CACHE, f"FreeRTOS-Kernel-{VERSION}")
TEST = os.path.join(HERE, "test", "conformance.c")
RUNS = 9


def fetch():
    if os.path.isfile(os.path.join(KERNEL, "tasks.c")):
        return
    with urllib.request.urlopen(URL, timeout=60) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise SystemExit("the FreeRTOS download is not the expected file")
    os.makedirs(CACHE, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(CACHE, filter="data")


def cc(out, *args):
    subprocess.run(["clang", "-D_DARWIN_C_SOURCE", "-D_GNU_SOURCE", *args, "-lpthread", "-lm", "-o", out], check=True)


def real_sources():
    port = os.path.join(KERNEL, "portable", "ThirdParty", "GCC", "Posix")
    files = [os.path.join(KERNEL, f) for f in ("tasks.c", "queue.c", "list.c", "portable/MemMang/heap_3.c")]
    inc = [os.path.join(HERE, "real"), os.path.join(KERNEL, "include"), port, os.path.join(port, "utils")]
    return ["-O1", "-w", *(f"-I{i}" for i in inc), *files, os.path.join(port, "port.c"), os.path.join(port, "utils", "wait_for_event.c"),
            os.path.join(HERE, "real", "board_real.c")]


def simulated(d):
    exe, sim = os.path.join(d, "sim"), os.path.join(HERE, "sim")
    cc(exe, "-std=c99", "-g", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined", "-DSIMULATED", f"-I{sim}", os.path.join(sim, "kernel.c"), TEST)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=30)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout


def parts(log):
    return {p.split("\n", 1)[0].strip(): p.split("\n", 1)[1] for p in log.split("---- part")[1:]}


def once(exe):
    try:
        return parts(subprocess.run([exe], capture_output=True, text=True, timeout=20).stdout)
    except subprocess.TimeoutExpired:
        return {}


def flight():
    """The flight tasks themselves (app/flight_tasks.c), unchanged, on the real kernel: 1 s of normal running, then CONTROL hangs."""
    fetch()
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "flight")
        cc(exe, *real_sources(), os.path.join(HERE, "app", "flight_tasks.c"), os.path.join(HERE, "real", "flight_real.c"), os.path.join(HERE, "..", "ofp", "src", "fc.c"))
        return [int(x) for x in subprocess.run([exe], capture_output=True, text=True, timeout=30).stdout.split()]


def compare():
    """-> {part: (matching runs, runs)}, and one differing log per part"""
    fetch()
    with tempfile.TemporaryDirectory() as d:
        want, exe = parts(simulated(d)), os.path.join(d, "real")
        cc(exe, *real_sources(), TEST)
        with ThreadPoolExecutor(max_workers=max(1, min(3, (os.cpu_count() or 1) // 4))) as ex:       # few at once: a busy computer delays ticks
            runs = list(ex.map(once, [exe] * RUNS))
    score = {p: (sum(r.get(p) == text for r in runs), RUNS) for p, text in want.items()}
    odd = {p: next((r.get(p, "(no output)") for r in runs if r.get(p) != text), "") for p, text in want.items()}
    return score, want, odd


def main():
    score, want, odd = compare()
    ok = True
    for p, (n, total) in score.items():
        good = 2 * n > total
        ok = ok and good
        print(f"{'PASS' if good else 'FAIL'}  part {p:>2}: same as FreeRTOS {VERSION} in {n} of {total} runs")
        if not good:
            print("  simulated:\n" + want[p] + "  real:\n" + odd[p])
    frames, early, tripped = flight()
    good = frames >= 48 and not early and tripped
    print(f"{'PASS' if good else 'FAIL'}  flight tasks on the real kernel: {frames} control frames in 1 s, watchdog {'acted' if tripped else 'did not act'} when CONTROL hung")
    sys.exit(0 if ok and good else 1)


if __name__ == "__main__":
    main()
