#!/usr/bin/env python3
"""One command for the whole lab. Needs Python 3.11+, CMake and a C/C++ compiler.

    python3 lab.py setup            create .venv, install dependencies, build the C++ engine
    python3 lab.py demo             list the live demos
    python3 lab.py demo boeing      start one and open it in the browser
    python3 lab.py test             run every test suite
    python3 lab.py test city nav    run some of them
"""
import argparse
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(ROOT, ".venv", "Scripts" if os.name == "nt" else "bin", "python")
AEROSIM = os.path.join(ROOT, "aerosim-lab")

DEMOS = {  # name: (port, arguments, what you see)
    "boeing": (8098, ["-m", "boeing.app", "--fsw", "boeing/rtos/flight_rtos.py"], "Fly a 767 on C flight software, then break things"),
    "race": (8099, ["-m", "motorsport.app"], "Eight self-driving racing cars on 25 real circuits (downloads the track data once)"),
    "city": (8095, ["-m", "city.viewer"], "A self-driving Lexus in Los Angeles traffic (the first start simulates the drive: a few minutes)"),
    "matrix": (8090, ["-m", "matrix.server"], "Command a drone fleet: formations, missions, dogfights"),
    "drive": (8097, ["-m", "drive.app"], "The in-car screen and safety controller, with faults to inject"),
    "radar": (8103, ["-m", "radar.app"], "A radar aircraft tracking traffic across the valley: 3D replay, before and after clutter is removed"),
    "humanoid": (8102, ["-m", "humanoid.app"], "Drive an 85 kg humanoid that taught itself to walk, and shove it (needs mujoco; downloads the robot once)"),
}
SUITES = {  # name: (folder, test path); slowest first, so they start first
    "aerosim-lab": ("aerosim-lab", "python/tests"),
    "matrix": (".", "matrix/tests"),
    "nav": (".", "nav/tests"),
    "drive": (".", "drive/tests"),
    "dronesim-dashboard": ("dronesim-dashboard", "tests"),
    "boeing": (".", "boeing/tests"),
    "motorsport": (".", "motorsport/tests"),
    "aerostudio": (".", "aerostudio/tests"),
    "city": (".", "city/tests"),
    "radar": (".", "radar/tests"),
    "inference": (".", "inference/tests"),      # the engine tests need the optional torch
    "humanoid": (".", "humanoid/tests"),          # needs the optional mujoco and the downloaded robot
}


def setup():
    if sys.version_info < (3, 11):
        sys.exit("Python 3.11 or newer is needed")

    def run(*cmd):
        print("$", " ".join(cmd), flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode:
            sys.exit("setup stopped: the command above failed")
    if not os.path.exists(PY):
        run(sys.executable, "-m", "venv", ".venv")
    run(PY, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", "requirements.txt")
    pybind = subprocess.check_output([PY, "-c", "import pybind11; print(pybind11.get_cmake_dir())"], text=True).strip()
    build = os.path.join(AEROSIM, "build", "lab")
    run("cmake", "-S", AEROSIM, "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DAEROSIM_BUILD_TESTS=OFF",
        "-DAEROSIM_BUILD_HEADLESS=OFF", f"-DPython_EXECUTABLE={PY}", f"-DPYTHON_EXECUTABLE={PY}", f"-Dpybind11_DIR={pybind}")
    run("cmake", "--build", build, "--config", "Release", "--parallel", str(max(1, (os.cpu_count() or 2) // 2)))
    print("\nReady. Next: python3 lab.py demo boeing")


def test(names):
    def one(name):
        folder, path = SUITES[name]
        env = {**os.environ, "PYTHONPATH": "python"} if name == "aerosim-lab" else None
        t = time.time()
        r = subprocess.run([PY, "-m", "pytest", "-q", path], cwd=os.path.join(ROOT, folder), env=env,
                           capture_output=True, text=True)
        n = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|errors?)\b", (r.stdout.splitlines() or [""])[-1])}
        print(f"{'PASS' if r.returncode == 0 else 'FAIL'}  {name:20} {n.get('passed', 0):4} passed"
              f"{n.get('skipped', 0):4} skipped {time.time() - t:6.0f} s", flush=True)
        if r.returncode:
            print(r.stdout[-6000:], r.stderr[-2000:], flush=True)
        return r.returncode, n
    order = [s for s in SUITES if not names or s in names]
    with ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2))) as pool:
        results = list(pool.map(one, order))
    bad = sum(code != 0 for code, _ in results)
    print(f"\n{sum(n.get('passed', 0) for _, n in results)} tests passed, "
          f"{sum(n.get('skipped', 0) for _, n in results)} skipped, {bad} of {len(order)} suites failed")
    sys.exit(bool(bad))


def answers(url):
    try:
        urllib.request.urlopen(url, timeout=2).close()
        return True
    except urllib.error.HTTPError:
        return True
    except OSError:
        return False


def demo(name):
    if not name:
        for k, (port, _, text) in DEMOS.items():
            print(f"  python3 lab.py demo {k:8} http://127.0.0.1:{port}/   {text}")
        return
    port, args, _ = DEMOS[name]
    url = f"http://127.0.0.1:{port}/"
    if answers(url):
        print(f"Something is already running at {url}")
        webbrowser.open(url)
        return
    server = subprocess.Popen([PY, *args], cwd=ROOT)
    try:
        while server.poll() is None and not answers(url):
            time.sleep(0.5)
        if server.poll() is None:
            print(f"\n{name}: {url}   (Ctrl+C to stop)", flush=True)
            webbrowser.open(url)
        sys.exit(server.wait())
    except KeyboardInterrupt:
        server.terminate()
        server.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("setup")
    sub.add_parser("test").add_argument("names", nargs="*", choices=[*SUITES, []], metavar="suite")
    sub.add_parser("demo").add_argument("name", nargs="?", choices=DEMOS)
    a = ap.parse_args()
    if a.what != "setup" and not os.path.exists(PY) and not (a.what == "demo" and not a.name):
        sys.exit("First run: python3 lab.py setup")
    {"setup": setup, "test": lambda: test(a.names), "demo": lambda: demo(a.name)}[a.what]()


if __name__ == "__main__":
    main()
