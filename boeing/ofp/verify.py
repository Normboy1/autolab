"""Verify the C flight program: one command, the same on your computer and in CI.

    .venv/bin/python -m boeing.ofp.verify

Build with strict warnings, static analysis, memory and undefined-behaviour checks, requirement-based tests, MC/DC coverage,
timing, test flights on the simulated 767, and traceability. Writes runs/boeing/verification.md. Exit code 0 only if all pass.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from boeing.check import ROOT_DIR, SCENARIOS, fly

from .ofp import SRC, STRICT

HERE = os.path.dirname(os.path.abspath(__file__))
FC, TEST, BENCH = os.path.join(SRC, "fc.c"), os.path.join(HERE, "test", "test_fc.c"), os.path.join(HERE, "test", "bench.c")
REPORT = os.path.join(ROOT_DIR, "runs", "boeing", "verification.md")
MATH = {"asinf", "sinf", "tanf", "cosf", "sqrtf", "fmodf", "fminf", "fmaxf", "fabsf", "memset", "memcpy", "bzero", "sincosf_stret", "sincosf", "stack_chk_fail", "stack_chk_guard"}


def sh(*cmd, **env):
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **env})
    return r.returncode, r.stdout, r.stderr


def tool(name):
    return ["xcrun", name] if sys.platform == "darwin" else [os.environ.get(name.upper().replace("-", "_"), name)]


def static(d):
    obj = os.path.join(d, "fc.o")
    rc, _, err = sh("clang", *STRICT, "-Wframe-larger-than=512", "-O2", "-c", FC, "-o", obj)
    if rc:
        return [("HLR-018", "strict compile, stack under 512 bytes per function", False, err)]
    _, out, _ = sh("nm", "-u", obj)
    extra = {x.split()[-1].lstrip("_") for x in out.splitlines() if x.strip()} - MATH
    rc, o, e = sh("clang", "--analyze", "-Xanalyzer", "-analyzer-output=text", "-Xanalyzer", "-analyzer-werror", FC, "-o", os.path.join(d, "x.plist"))
    return [("HLR-018", "strict compile, stack under 512 bytes per function", True, ""),
            ("HLR-018", "calls nothing but math and memory-set functions", not extra, ", ".join(sorted(extra))),
            ("", "clang static analyzer finds nothing", rc == 0 and "warning:" not in e, o + e)]


def parse(out):
    rows = [x.split("|", 2) for x in out.splitlines() if x.count("|") == 2]
    return [(r[1], r[2], r[0] == "PASS") for r in rows]


def unit(d):
    exe, raw, prof = (os.path.join(d, x) for x in ("cov", "cov.raw", "cov.prof"))
    rc, _, err = sh("clang", "-std=c99", "-O0", "-g", "-fprofile-instr-generate", "-fcoverage-mapping", "-fcoverage-mcdc", FC, TEST, "-lm", "-o", exe)
    if rc:
        return [], [("", "tests compile (MC/DC needs clang 18 or later, or Xcode 16 or later)", False, err)], {}
    rc, out, err = sh(exe, LLVM_PROFILE_FILE=raw)
    checks = [("", "test program ran to the end", rc in (0, 1) and "HLR-018|" in out, err)]
    sh(*tool("llvm-profdata"), "merge", raw, "-o", prof)
    crc, js, err = sh(*tool("llvm-cov"), "export", "-summary-only", exe, f"-instr-profile={prof}", FC)
    if crc:
        return parse(out), checks + [("", "coverage measured", False, err)], {}
    tot = json.loads(js)["data"][0]["totals"]
    cov = {k: (tot[k]["covered"], tot[k]["count"]) for k in ("functions", "lines", "branches", "mcdc")}
    detail = ""
    if any(a < b for a, b in cov.values()):
        _, detail, _ = sh(*tool("llvm-cov"), "show", exe, f"-instr-profile={prof}", FC, "-show-mcdc", "-show-branches=count")
    checks += [("", f"{k if k != 'mcdc' else 'MC/DC'} coverage 100% ({a}/{b})", b > 0 and a == b, detail if k == "mcdc" else "") for k, (a, b) in cov.items()]
    return parse(out), checks, cov


def sanitize(d):
    exe = os.path.join(d, "san")
    rc, _, err = sh("clang", "-std=c99", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", FC, TEST, "-lm", "-o", exe)
    if rc == 0:
        rc, _, err = sh(exe)
    return [("", "no memory error or undefined behaviour while testing", "ERROR" not in err and "runtime error" not in err and rc in (0, 1), err)]


def timing(d):
    exe = os.path.join(d, "bench")
    rc, out, err = sh("clang", "-std=c99", "-D_POSIX_C_SOURCE=200809L", "-O2", FC, BENCH, "-lm", "-o", exe)
    if rc == 0:
        rc, out, err = sh(exe)
    if rc:
        return [("HLR-019", "timing", False, err or "disengaged during the benchmark")]
    mean, p, worst = map(float, out.split())
    return [("HLR-019", f"99.9% of steps under 1 ms on this computer (mean {mean / 1e3:.2f} us, 99.9% {p / 1e3:.2f} us)", p < 1e6, "")]


def trace(reqs, src, tests, flights, analysis):
    """-> problems, matrix rows. tests, flights and analysis hold (requirement, name, passed)."""
    hlr = {k: v for k, v in reqs.items() if k.startswith("HLR")}
    problems, rows = [], []
    tag = set(re.findall(r"\[(HLR-\d+)\]", src))
    for what, used in (("code", tag), ("tests", {t[0] for t in tests + analysis if t[0]})):
        problems += [f"{what} mention {x}, which is not a requirement" for x in sorted(used - set(hlr))]
    # every function must be a small helper (listed) or carry a requirement tag in the comment above it
    helpers = {"clampf", "in_range", "wrap180", "median3", "persists"}
    for m in re.finditer(r"(?m)^(?:static )?(?:bool|void|float|uint32_t) (\w+)\([^;{]*\) \{", src):
        above = src[:m.start()].rstrip().rsplit("\n", 1)[-1]
        if m[1] not in helpers and "[HLR-" not in above:
            problems.append(f"function {m[1]} traces to no requirement")
    for k, r in hlr.items():
        if r.get("parent") not in reqs:
            problems.append(f"{k} has no system requirement above it")
        if r.get("status") == "open":
            rows.append((k, r["parent"], "OPEN", "not built yet"))
            if k in tag:
                problems.append(f"{k} is marked open but the code claims it: remove status = \"open\" when it is done")
            continue
        found = {"test": [t for t in tests if t[0] == k], "analysis": [a for a in analysis if a[0] == k],
                 "sil": [f for f in flights if f[1] in r.get("scenarios", [])]}
        ok = True
        if k not in tag and r["method"] != ["analysis"]:
            problems.append(f"{k} has no code")
        for m in r["method"]:
            if not found[m]:
                problems.append(f"{k} has no {m}")
            ok = ok and bool(found[m]) and all(x[2] for x in found[m])
        how = ", ".join(f"{len(found[m])} {({'test': 'unit checks', 'sil': 'test flights', 'analysis': 'analyses'})[m]}" for m in r["method"])
        rows.append((k, r["parent"], "PASS" if ok else "FAIL", how))
    used = {r["parent"] for r in hlr.values()}
    problems += [f"{s} has no software requirement below it" for s in reqs if s.startswith("SYS") and s not in used]
    return problems, rows


def verify():
    with open(os.path.join(HERE, "requirements.toml"), "rb") as f:
        reqs = tomllib.load(f)
    fsw = os.path.join(HERE, "ofp.py")
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor() as ex:
        jobs = [ex.submit(f, d) for f in (static, unit, sanitize)]
        st, (tests, un, cov), sa = (j.result() for j in jobs)
        ti = timing(d)                                          # alone, so the other jobs don't disturb it
    flights = []
    if st[0][2]:
        with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as ex:
            flights = [("", r["name"], r["passed"], "; ".join(r["problems"])) for r in ex.map(fly, SCENARIOS, [fsw] * len(SCENARIOS))]
    with open(FC) as f:
        src = f.read()
    checks = st + sa + un + ti
    problems, rows = trace(reqs, src, tests, [f[:3] for f in flights], [(c[0], c[1], c[2]) for c in checks if c[0]])
    return {"reqs": reqs, "checks": checks, "tests": tests, "flights": flights, "problems": problems, "rows": rows, "cov": cov,
            "passed": all(c[2] for c in checks) and bool(tests) and all(t[2] for t in tests) and bool(flights) and all(f[2] for f in flights) and not problems}


def report(r):
    mark = lambda ok: "PASS" if ok else "FAIL"                                                   # noqa: E731
    L = ["# Verification report: 767 lab flight program", "", f"**Result: {mark(r['passed'])}**. Simulation only. This follows the shape of DO-178C "
         "verification; it is not a certification record.", "", "## Checks", "", "| Result | Check |", "|---|---|"]
    L += [f"| {mark(c[2])} | {c[1]} |" for c in r["checks"]]
    L += ["", "## Test flights on the simulated 767", "", "| Result | Flight | |", "|---|---|---|"]
    L += [f"| {mark(f[2])} | {SCENARIOS[f[1]][0]} | {f[3]} |" for f in r["flights"]]
    L += ["", "## Requirements", "", "| Requirement | From | Result | Verified by | Text |", "|---|---|---|---|---|"]
    L += [f"| {k} | {p} | {s} | {how} | {r['reqs'][k]['text']} |" for k, p, s, how in r["rows"]]
    L += ["", "## Traceability problems", ""] + ([f"- {p}" for p in r["problems"]] or ["None."])
    L += ["", "## Unit checks", "", "| Result | Requirement | Check |", "|---|---|---|"] + [f"| {mark(t[2])} | {t[0]} | {t[1]} |" for t in r["tests"]]
    return "\n".join(L) + "\n"


def main():
    r = verify()
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w") as f:
        f.write(report(r))
    for c in r["checks"]:
        print(f"{'PASS' if c[2] else 'FAIL'}  {c[1]}" + ("" if c[2] else "\n" + c[3][:6000]))
    print(f"\nunit checks   {sum(t[2] for t in r['tests'])}/{len(r['tests'])}")
    for t in r["tests"]:
        if not t[2]:
            print(f"  FAIL  {t[0]}  {t[1]}")
    print(f"test flights  {sum(f[2] for f in r['flights'])}/{len(r['flights'])}")
    for f in r["flights"]:
        if not f[2]:
            print(f"  FAIL  {f[1]}: {f[3]}")
    done = [x for x in r["rows"] if x[2] != "OPEN"]
    print(f"requirements  {sum(x[2] == 'PASS' for x in done)}/{len(done)} verified, open: {', '.join(x[0] for x in r['rows'] if x[2] == 'OPEN') or 'none'}")
    for p in r["problems"]:
        print(f"  TRACE {p}")
    print(f"\n{'PASS' if r['passed'] else 'FAIL'}   report: {os.path.relpath(REPORT, ROOT_DIR)}")
    sys.exit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()
