"""Are the tests any good? Plants one bug at a time in a copy of the source and expects a test to fail.

    python tools/mutate.py [BUILD_FOLDER]       # default build/release; about a minute
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUGS = [  # file, code, bug
    ("src/orbit.cpp", "z2 - 3.0", "z2 - 1.0"),
    ("src/orbit.cpp", "0.5 * dt * a2", "0.5 * dt * a1"),
    ("src/orbit.cpp", "1.5 * earth::kJ2", "-1.5 * earth::kJ2"),
    ("src/orbit.cpp", "const Vec3 z = -s_.r.normalized()", "const Vec3 z = s_.r.normalized()"),
    ("src/orbit.cpp", "return {c * r.x() + s * r.y(), -s * r.x()", "return {c * r.x() - s * r.y(), s * r.x()"),
    ("src/aircraft.cpp", "+ pose->GetTl2i() * wind", ""),
    ("src/aircraft.cpp", "f.GetWinds()->SetWindNED(wind);", ""),
    ("src/aircraft.cpp", "f.DoTrim(1);", ""),
    ("src/aircraft.cpp", 'impl_->set("simulation/randomseed", spec.seed);', ""),
    ("src/aircraft.cpp", "kRankine = 1.0 / 1.8", "kRankine = 1.0 / 1.79"),
    ("src/aircraft.cpp", "f.Setdt(1.0 / spec.rate_hz);", "f.Setdt(1.0 / 120.0);"),
    ("src/aircraft.cpp", "const double sign = q(1) < 0.0 ? -1.0 : 1.0;", "const double sign = -1.0;"),
    ("src/aircraft.cpp", "< kGroundMargin", "< -1e9"),
    ("src/engine.cpp", "if (finite(now))", "if (true)"),
    ("src/engine.cpp", "s.steps_per_moment = rate / record_hz;", "s.steps_per_moment = 1;"),
    ("src/engine.cpp", "moment_ + 1 : 0", "moment_ : 0"),
    ("src/thread_pool.cpp", "if (error && !error_) error_ = error;", ""),
    ("src/thread_pool.cpp", "done_.wait(lock, [this] { return unfinished_ == 0; });", ""),
    ("src/log.cpp", "if (count != records_ || hash != hash_.value())", "if (false)"),
    ("src/log.cpp", 'if (get<std::uint32_t>(b, end) != crc32(std::span(b).first(size - 4))) throw Error(where + "damaged");', "(void)end;"),
    ("src/scenario.cpp", "if (!known_.contains(key))", "if (false)"),
    ("src/scenario.cpp", "if (!(x >= low && x <= high))", "if (x < low)"),
]


def main():
    build = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "build/release").resolve()
    deps = build / "_deps"
    missed = 0
    with tempfile.TemporaryDirectory(prefix="asp-mutate-") as tmp:
        copy = pathlib.Path(tmp) / "aerosim-platform"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("build", "out"))
        out = copy / "build"

        def run(*a):
            return subprocess.run([str(x) for x in a], capture_output=True, text=True, timeout=600)
        r = run("cmake", "-S", copy, "-B", out, f"-DFETCHCONTENT_SOURCE_DIR_JSBSIM={deps}/jsbsim-src", f"-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST={deps}/googletest-src",
                *([f"-DFETCHCONTENT_SOURCE_DIR_JSON={deps}/json-src"] if (deps / "json-src").exists() else []))
        r = run("cmake", "--build", out, "-j", 8, "--target", "asp_tests")
        if r.returncode or run(out / "tests/asp_tests").returncode:
            raise SystemExit("the unchanged program does not build and pass:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        for f, code, bug in BUGS:
            path = copy / f
            text = path.read_text()
            if text.count(code) != 1:
                raise SystemExit(f"{f}: expected once: {code}")
            path.write_text(text.replace(code, bug))
            built = run("cmake", "--build", out, "-j", 8, "--target", "asp_tests").returncode == 0
            try:
                caught = built and subprocess.run([str(out / "tests/asp_tests"), "--gtest_brief=1"], capture_output=True, timeout=60).returncode != 0
            except subprocess.TimeoutExpired:
                caught = True
            missed += not caught
            print("caught" if caught else "NOT BUILT" if not built else "MISSED", f"{f}: {code[:60]} -> {bug[:40] or '(removed)'}", flush=True)
            path.write_text(text)
    print(f"{len(BUGS) - missed} of {len(BUGS)} planted bugs caught")
    raise SystemExit(bool(missed))


if __name__ == "__main__":
    main()
