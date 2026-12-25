"""Would the tests notice a bug? Plant one small bug at a time in fc.c and see whether a unit check fails.

    .venv/bin/python -m boeing.ofp.mutate

Two kinds of bug: logic (a swapped operator or constant) and numbers (20% larger). A logic bug that the unit checks miss is then
flown on the test flights. Survivors are printed: each is a missing check, or a change that makes no difference (< for <= on
measured values, say). Surviving numbers are mostly control gains, which no requirement fixes; --all prints them too.
"""
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from .ofp import SRC
from .verify import FC, HERE, TEST

SWAPS = {"<=": "<", ">=": ">", "<": "<=", ">": ">=", "&&": "||", "||": "&&", " + ": " - ", " - ": " + ", " * ": " / ", "fminf": "fmaxf", "fmaxf": "fminf",
         "true": "false", "false": "true", "|=": "&="}


def mutants(src):
    """(line number, original line, changed line, whole changed source, kind)"""
    start = src.index("static float clampf")
    code = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m[0]), src, flags=re.S)
    spots = [(m.start(), m.end(), SWAPS[m[0]], "logic") for m in re.finditer(r"<=|>=|(?<![-<])[<>](?![<>=])|&&|\|\||\|=| [+*-] (?!=)|\bfm(?:in|ax)f\b|\btrue\b|\bfalse\b", code) if m.start() > start]
    for m in re.finditer(r"(?<![\w.])(\d+\.\d+)f\b|(?<=\s)(\d+)u?$", code, flags=re.M):
        if float(m[1] or m[2]) != 0:
            spots.append((m.start(), m.end(), f"{float(m[1]) * 1.2:.6f}f" if m[1] else f"{int(int(m[2]) * 1.2) + 1}u", "number"))
    for a, b, new, kind in sorted(spots):
        ln = src.count("\n", 0, a)
        out = src[:a] + new + src[b:]
        yield ln + 1, src.split("\n")[ln].strip(), out.split("\n")[ln].strip(), out, kind


def caught(job):
    out = job[3]
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "src"))
        os.makedirs(os.path.join(d, "test"))
        for path, text in ((os.path.join(d, "src", "fc.c"), out), (os.path.join(d, "src", "fc.h"), open(os.path.join(SRC, "fc.h")).read()),
                           (os.path.join(d, "test", "test_fc.c"), open(TEST).read())):
            with open(path, "w") as f:
                f.write(text)
        exe = os.path.join(d, "t")
        if subprocess.run(["clang", "-std=c99", "-w", "-O1", os.path.join(d, "src", "fc.c"), os.path.join(d, "test", "test_fc.c"), "-lm", "-o", exe], capture_output=True).returncode:
            return None                                          # not valid C: says nothing about the tests
        try:
            return subprocess.run([exe], capture_output=True, timeout=20).returncode != 0
        except subprocess.TimeoutExpired:
            return True


def crashes(job):
    """Does the bug fail a test flight?"""
    with tempfile.TemporaryDirectory() as d:
        for name, text in (("fc.c", job[3]), ("fc.h", open(os.path.join(SRC, "fc.h")).read())):
            with open(os.path.join(d, name), "w") as f:
                f.write(text)
        r = subprocess.run([sys.executable, "-m", "boeing.check", "--fsw", os.path.join(HERE, "ofp.py")], capture_output=True, text=True, env={**os.environ, "FC_SRC": d})
        if "/8 passed" not in r.stdout or "does not compile" in r.stdout:
            raise RuntimeError(r.stdout + r.stderr)
        return r.returncode != 0


def main():
    with open(FC) as f:
        jobs = list(mutants(f.read()))
    cpus = os.cpu_count() or 2
    with ThreadPoolExecutor(max_workers=max(1, cpus - 2)) as ex:
        found = [(j, ok) for j, ok in zip(jobs, ex.map(caught, jobs)) if ok is not None]
    left = [j for j, ok in found if not ok and j[4] == "logic"]
    with ThreadPoolExecutor(max_workers=max(1, cpus // 4)) as ex:                               # each runs four flights at once
        flown = list(ex.map(crashes, left))
    show = [j for j, bad in zip(left, flown) if not bad]
    numbers = [j for j, ok in found if not ok and j[4] == "number"]
    for ln, old, new, _, _ in show + (numbers if "--all" in sys.argv else []):
        print(f"missed  fc.c:{ln}\n    - {old}\n    + {new}")
    n = sum(j[4] == "logic" for j, _ in found)
    print(f"\nlogic bugs:   {n - len(left)} of {n} caught by unit checks, {sum(flown)} more by test flights, {len(show)} missed")
    print(f"number bugs:  {len(found) - n - len(numbers)} of {len(found) - n} caught by unit checks")


if __name__ == "__main__":
    main()
