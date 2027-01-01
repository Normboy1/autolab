"""Plants bugs, one at a time, and checks that the tests notice. Works on copies in build/mutate; the source is not touched.

    python tools/mutate.py [words from the file name or the changed text: only those bugs]
"""
import concurrent.futures
import os
import pathlib
import queue
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORK = ROOT / "build/mutate"
WORKERS = 4
C, G, W = "core/src/", "ground/spacelab_ground/", "web/src/"
BUGS = [
    (C + "time.cpp", "+ 32.184)", ")"),
    (C + "frames.cpp", "rot(0, -e.yp)", "rot(0, e.yp)"),
    (C + "frames.cpp", "rot(2, n.dpsi * std::cos(n.eps))", "rot(2, -n.dpsi * std::cos(n.eps))"),
    (C + "frames.cpp", "step -= std::round(step);", ""),
    (C + "sky.cpp", "+ 1162.0 * t", ""),
    (C + "sky.cpp", "if (c <= b - a) return 0.0;", "if (c <= b) return 0.0;"),
    (C + "propagator.cpp", "body / std::pow(body.squaredNorm(), 1.5)", "0.0 * body"),
    (C + "propagator.cpp", "s.v - spin.cross(s.r)", "s.v"),
    (C + "propagator.cpp", "(t.m == 0 ? 1.0 : 2.0)", "2.0"),
    (C + "propagator.cpp", "+ S * W[n + 1][m - 1]);\n        g.y()", "- S * W[n + 1][m - 1]);\n        g.y()"),
    (C + "published.cpp", "(wgs72, 'i'", "(wgs84, 'i'"),
    (C + "published.cpp", "-631'238'400'000'000", "-631'152'000'000'000"),
    (C + "published.cpp", "!SGP4Funcs::sgp4(rec, (t - epoch_) / 60.0, r, v) || rec.error != 0", "SGP4Funcs::sgp4(rec, (t - epoch_) / 60.0, r, v) && false"),
    (C + "passes.cpp", "std::atan2(east, north)", "std::atan2(north, east)"),
    (C + "passes.cpp", "now ? to : crossing(t, next, false)", "next"),
    (C + "packet.cpp", "bytes_.size() + 2 - kHeader - 1", "bytes_.size() + 2 - kHeader"),
    (C + "packet.cpp", "us % 1000));", "0));"),
    (C + "spacecraft.cpp", "(in_array - array_w - out_array)", "(in_array - out_array)"),
    (C + "spacecraft.cpp", "std::clamp((kFullV - ocv) / kResistance, 0.0, kChargeA)", "kChargeA"),
    (C + "spacecraft.cpp", "if (sunlight > 0.9F) {", "{"),
    (C + "spacecraft.cpp", "same_ >= 60", "same_ >= 1"),
    (C + "spacecraft.cpp", "p.battery_soc < 50.0F", "p.battery_soc < 5.0F"),
    (C + "spacecraft.cpp", "if (p.heater_cmd == 1) judge", "judge"),
    (G + "telemetry.py", "if crc16(body) != 0:", "if False:"),
    (G + "telemetry.py", "del self.buffer[:-3]", "self.buffer.clear()"),
    (G + "telemetry.py", " or length + 1 != TIME + known[1].size + CHECK", ""),
    (G + "telemetry.py", "- self.last[apid] - 1) % 0x4000", "- self.last[apid] - 1)"),
    (G + "telemetry.py", "if not red_low <= value <= red_high:", "if value < red_low or value > red_high:"),
    (G + "telemetry.py", "n + 1 if seen == now else 1", "n + 1"),
    (G + "catalog.py", "tried.touch()", "pass"),
    (G + "catalog.py", "path = kept if online and kept.exists()", "path = kept if online"),
    (G + "station.py", "self._clear()\n        args", "args"),
    (G + "station.py", "tracks_end - self.time_ms < KEEP_AHEAD_MIN * 60_000", "tracks_end - self.time_ms < -1e15"),
    (G + "__main__.py", "found.is_relative_to(root.resolve()) and ", ""),
    (G + "__main__.py", "origins=origins, ", ""),
    (W + "orbit.ts", "(f3 - f2) * h * b[k + 3]!", "(f3 + f2) * h * b[k + 3]!"),
    (W + "orbit.ts", "if (step < 0) step += 2 * Math.PI;", ""),
    (W + "orbit.ts", "north: lat < 0", "north: lat > 0"),
    (W + "mission.ts", "Math.min(now - this.at, 1000)", "(now - this.at)"),
    (W + "mission.ts", ".filter((p: number[]) => p[0]! > last)", ""),
]


def prepare(n):
    """A copy of the project for one worker, with the downloaded libraries of the ordinary build."""
    here = WORK / str(n)
    here.mkdir(parents=True, exist_ok=True)
    for part in ("CMakeLists.txt", "cmake", "core", "data/snapshot", "data/reference", "data/stations.json", "interfaces", "tools", "ground", "web/src", "web/tests",
                 "web/package.json", "web/tsconfig.json", "web/vite.config.ts"):
        a, b = ROOT / part, here / part
        if a.is_dir():
            shutil.rmtree(b, ignore_errors=True)
            shutil.copytree(a, b, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        else:
            b.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(a, b)
    modules = here / "web/node_modules"
    if not modules.exists():
        os.symlink(ROOT / "web/node_modules", modules, target_is_directory=True)
    deps = ROOT / "build/release/_deps"
    subprocess.run(["cmake", "-S", ".", "-B", "build/release"] + [f"-DFETCHCONTENT_SOURCE_DIR_{k.upper()}={deps / (k + '-src')}" for k in ("sgp4", "googletest")],
                   cwd=here, check=True, capture_output=True)
    build(here)
    return here


def build(here):
    return subprocess.run(["cmake", "--build", "build/release", "--parallel", "2"], cwd=here, capture_output=True, text=True)


def suite(file):
    if file.startswith("core"):
        return ["build/release/bin/spacelab_tests", "--gtest_brief=1", "--gtest_fail_fast"], "."
    if file.startswith("ground"):
        return [sys.executable, "-m", "pytest", "-q", "-x"], "ground"
    return ["npx", "vitest", "run"], "web"


def attempt(here, bug):
    file, old, new = bug
    path = here / file
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        return "NOT PLANTED"
    path.write_text(text.replace(old, new), encoding="utf-8")
    try:
        if file.startswith("core") and build(here).returncode:
            return "DOES NOT COMPILE"
        command, where = suite(file)
        env = {**os.environ, "SPACELAB_PROGRAM": str(here / "build/release/bin/spacelab")}
        try:
            return "caught" if subprocess.run(command, cwd=here / where, env=env, capture_output=True, timeout=90).returncode else "MISSED"
        except subprocess.TimeoutExpired:
            return "caught"
    finally:
        path.write_text(text, encoding="utf-8")


def main():
    bugs = [b for b in BUGS if not sys.argv[1:] or any(w in b[0] + b[1] for w in sys.argv[1:])]
    free = queue.Queue()
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        for here in pool.map(prepare, range(min(WORKERS, len(bugs)))):
            free.put(here)

        def one(bug):
            here = free.get()
            try:
                return attempt(here, bug)
            finally:
                free.put(here)
        results = list(pool.map(one, bugs))
    for (file, old, new), r in zip(bugs, results):
        print(f"{r:16} {file}: {' '.join(old.split())[:60]!r} -> {' '.join(new.split())[:40]!r}")
    print(f"{results.count('caught')} of {len(bugs)} planted bugs caught")
    raise SystemExit(results.count("caught") != len(bugs))


if __name__ == "__main__":
    main()
