"""Runs every automatic test at once, then checks that each finished requirement has a passing one.

    python tools/verify.py [--build build/release] [--write] [--no-run]

--write makes docs/requirements.md and docs/trace.md anew; without it, they are only checked. --no-run uses the last results.
Needs the physics program built, the packages of ground/pyproject.toml, and web/node_modules (npm ci).
"""
import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import tomllib
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parent.parent


def run_all(build):
    reports = build / "reports"
    shutil.rmtree(reports, ignore_errors=True)
    reports.mkdir(parents=True)
    exe = ".exe" if os.name == "nt" else ""
    env = {**os.environ, "SPACELAB_PROGRAM": str(build / "bin" / f"spacelab{exe}")}
    npx = shutil.which("npx") or "npx"
    jobs = {"core": ([str(build / "bin" / f"spacelab_tests{exe}"), "--gtest_brief=1", f"--gtest_output=xml:{reports / 'core.xml'}"], ROOT)}
    for part in ("telemetry", "catalog", "end_to_end"):
        jobs[f"ground {part}"] = ([sys.executable, "-m", "pytest", "-q", f"tests/test_{part}.py", f"--junitxml={reports / part}.xml", "-o", "junit_family=xunit1"], ROOT / "ground")
    jobs["web"] = ([npx, "vitest", "run", "--reporter=junit", f"--outputFile={reports / 'web.xml'}"], ROOT / "web")
    started, running, bad = time.time(), {}, []
    for name, (command, where) in jobs.items():
        running[name] = subprocess.Popen(command, cwd=where, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for name, p in running.items():
        text, _ = p.communicate(timeout=300)
        print(f"{'ok  ' if p.returncode == 0 else 'FAIL'} {name}")
        if p.returncode:
            bad.append(name)
            print(text)
    print(f"{time.time() - started:.0f} s")
    return bad


def read(build):
    """Every test: name, whether it passed, the requirements it names, what it measured."""
    for f in sorted((build / "reports").glob("*.xml")):
        for case in ET.parse(f).getroot().iter("testcase"):
            ok = all(case.find(k) is None for k in ("failure", "error", "skipped")) and case.get("status") != "notrun"
            name, ids, seen = case.get("name"), [], []
            for p in case.iter("property"):
                if p.get("name") == "verifies":
                    ids += p.get("value").split(",")
                else:
                    seen.append((p.get("name"), p.get("value")))
            ids += re.findall(r"\[([A-Z]{3}-\d{3})\]", name)
            name = re.sub(r"\[[A-Z]{3}-\d{3}\] ", "", name).split(" > ")[-1]
            group = {"core": case.get("classname"), "web": "web"}.get(f.stem, "ground")
            yield f"{group}: {name}" if group in ("web", "ground") else f"{group}.{name}", ok, ids, seen


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--build", type=pathlib.Path, default=ROOT / "build/release")
    a.add_argument("--write", action="store_true")
    a.add_argument("--no-run", action="store_true")
    o = a.parse_args()
    build = o.build.resolve()
    errors = [] if o.no_run else [f"{b} failed" for b in run_all(build)]
    d = tomllib.loads((ROOT / "docs/requirements.toml").read_text(encoding="utf-8"))
    tests, measured, count = {k: {} for k in d["req"]}, [], 0
    for name, ok, ids, seen in read(build):
        count += 1
        if not ok:
            errors.append(f"{name} did not pass")
        measured += [(name, *s) for s in seen]
        for i in ids:
            if i in tests:
                plain = re.sub(r"\[.*\]$", "", name)  # the cases of one test together
                tests[i][plain] = tests[i].get(plain, True) and ok
            else:
                errors.append(f"{name} names {i}, which is not a requirement")
    due = [k for k, (m, _) in d["req"].items() if m <= d["finished"]]
    errors += [f"{k} has no passing test" for k in due if not any(tests[k].values())]

    made = "Made by `python tools/verify.py --write` from [requirements.toml](requirements.toml). Do not edit.\n"
    text = ["# Requirements\n", made]
    for m, title in d["milestones"].items():
        text += [f"## Milestone {m}: {title}{' (finished)' if int(m) <= d['finished'] else ''}\n", "| | |", "|---|---|"]
        text += [f"| {k} | {t} |" for k, (n, t) in d["req"].items() if n == int(m)] + [""]
    trace = ["# Requirements to tests\n", made, "| Requirement | Tests that prove it |", "|---|---|"]
    trace += [f"| {k} | {'<br>'.join(sorted(tests[k]))} |" for k in due] + [""]
    for name, lines in (("requirements.md", text), ("trace.md", trace)):
        path, new = ROOT / "docs" / name, "\n".join(lines)
        if o.write:
            path.write_text(new, encoding="utf-8", newline="\n")
        elif not path.exists() or path.read_text(encoding="utf-8") != new:
            errors.append(f"docs/{name} is out of date: run python tools/verify.py --write")
    (build / "measured.txt").write_text("\n".join(f"{n} | {k} | {v}" for n, k, v in measured) + "\n", encoding="utf-8")
    for e in errors:
        print("PROBLEM", e)
    print(f"{count} tests, {len(due)} requirements finished, {sum(any(tests[k].values()) for k in due)} proven")
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
