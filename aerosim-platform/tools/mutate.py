"""Are the tests any good? Plants one bug at a time in a copy of the source and expects a test to fail.

    python tools/mutate.py [BUILD_FOLDER] [--only TEXT]     # default build/release; --only fsw/ takes the bugs in files that start with that

Two of these can run side by side, for example with --only fsw/ and --only src/ (the name must start with it).
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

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
    ("src/link.cpp", "if (lost < spec_.loss) return;", ""),
    ("src/link.cpp", "(spec_.jitter_ms * late)", "spec_.jitter_ms"),
    ("src/link.cpp", "if (damaged < spec_.damage)", "if (false)"),
    ("src/sensors.cpp", "(cl * out) + (sl * s.vz)", "(cl * out) - (sl * s.vz)"),
    ("src/sensors.cpp", "e += f.value * (t - f.t)", "e += f.value * t"),
    ("src/sim_os.cpp", "e.task.priority > run->task.priority", "e.task.priority < run->task.priority"),
    ("src/sim_os.cpp", "if (took > run->task.deadline_us) ++run->stats.missed;", ""),
    ("src/sim_os.cpp", "std::min({run->left, next - now_, time_us - now_})", "std::min(run->left, time_us - now_)"),
    ("src/flight.cpp", "if (commanded && static_cast<std::int32_t>(p.seq - command_seq) <= 0) continue;", ""),
    ("fsw/src/packet.cpp", "if (get(in, in.size() - 4) != crc32(in.first(in.size() - 4))) return false;", ""),
    ("fsw/src/packet.cpp", "if (in.size() != kOverhead + (4 * n)) return false;", ""),
    ("fsw/src/inputs.cpp", "static_cast<std::int32_t>(p.seq - u.seq) <= 0) return;", "false) return;"),
    ("fsw/src/inputs.cpp", "s.angle ? wrap(a - b) : a - b", "a - b"),
    ("fsw/src/inputs.cpp", "middle = median(d[0], d[1], d[2]);", "middle = d[0];"),
    ("fsw/src/inputs.cpp", "if (persists(u.doubt, wrong[i]))", "if (false && persists(u.doubt, wrong[i]))"),
    ("fsw/src/inputs.cpp", "if (now_us - last > silent_us(unit) && !fault(UnitFault::Range))", "if (false)"),
    ("fsw/src/inputs.cpp", "if (u.out_of_range >= kRangeRepeats)", "if (false)"),
    ("fsw/src/inputs.cpp", "return !persists(argument, argue);", "return true;"),
    ("fsw/src/inputs.cpp", "u.repeats[i] + 1 : 0", "0 : 0"),
    ("fsw/src/guidance.cpp", "gps.time_us - measured_", "100000U + (0U * measured_)"),
    ("fsw/src/guidance.cpp", "Sum{fix, kAnchorSteps / 2}", "Sum{fix, 0}"),
    ("fsw/src/guidance.cpp", "if (++doubt_ >= kLieSteps) lying_ = true;", "++doubt_;"),
    ("fsw/src/guidance.cpp", "std::atan(steering_.off_track / kConverge)", "0.0F"),
    ("fsw/src/guidance.cpp", "(air.e + wind_.e, air.n + wind_.n)", "(air.e, air.n)"),
    ("fsw/src/control.cpp", "(0.3F * firm * error)", "(0.6F * firm * error)"),
    ("fsw/src/control.cpp", "const float turn = kG / tas * std::sin(e.roll) * std::tan(limit(e.roll, -1.0F, 1.0F));", "const float turn = 0.0F;"),
    ("fsw/src/control.cpp", "c.aileron = limit(-(0.6F * e.roll)", "c.aileron = limit((0.6F * e.roll)"),
    ("fsw/src/control.cpp", "!e.attitude ? Mode::Neutral : e.air ? Mode::Route : Mode::Hold", "e.air ? Mode::Route : Mode::Hold"),
    ("fsw/src/computer.cpp", "now - alive_ > kStoppedUs", "false"),
    ("fsw/src/computer.cpp", "if (shared_.tripped || control_", "if (control_"),
]


def main():
    args = sys.argv[1:]
    only = args.pop(args.index("--only") + 1) if "--only" in args else ""
    args = [a for a in args if a != "--only"]
    bugs = [b for b in BUGS if b[0].startswith(only)]
    build = pathlib.Path(args[0] if args else ROOT / "build/release").resolve()
    deps = build / "_deps"
    missed = 0
    with tempfile.TemporaryDirectory(prefix="asp-mutate-") as tmp:
        copy = pathlib.Path(tmp) / "aerosim-platform"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("build", "out"))
        out = copy / "build"

        def run(*a):
            return subprocess.run([str(x) for x in a], capture_output=True, text=True, timeout=600)
        r = run("cmake", "-S", copy, "-B", out, "-DASP_SHORT_TESTS=ON", f"-DFETCHCONTENT_SOURCE_DIR_JSBSIM={deps}/jsbsim-src", f"-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST={deps}/googletest-src",
                *([f"-DFETCHCONTENT_SOURCE_DIR_JSON={deps}/json-src"] if (deps / "json-src").exists() else []))
        r = run("cmake", "--build", out, "-j", 8, "--target", "asp_tests")
        if r.returncode or run(out / "tests/asp_tests").returncode:
            raise SystemExit("the unchanged program does not build and pass:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        for f, code, bug in bugs:
            path = copy / f
            text = path.read_text()
            if text.count(code) != 1:
                raise SystemExit(f"{f}: expected once: {code}")
            time.sleep(1.1)  # make compares whole seconds: a change right after a build would go unnoticed
            path.write_text(text.replace(code, bug))
            built = run("cmake", "--build", out, "-j", 8, "--target", "asp_tests").returncode == 0
            try:
                caught = built and subprocess.run([str(out / "tests/asp_tests"), "--gtest_brief=1", "--gtest_fail_fast"], capture_output=True, timeout=60).returncode != 0
            except subprocess.TimeoutExpired:
                caught = True
            missed += not caught
            print("caught" if caught else "NOT BUILT" if not built else "MISSED", f"{f}: {code[:60]} -> {bug[:40] or '(removed)'}", flush=True)
            path.write_text(text)
    print(f"{len(bugs) - missed} of {len(bugs)} planted bugs caught")
    raise SystemExit(bool(missed))


if __name__ == "__main__":
    main()
