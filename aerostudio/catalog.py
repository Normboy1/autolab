"""Experiment catalog: cases identified by a hash of everything that defines them, runs with provenance.

    cat = Catalog()                                  # runs/aerostudio.sqlite + runs/<hash>/
    case = cat.case("panel2d", {"airfoil": "naca0012-tmr", "panels": 300, "alpha": 10})
    if (r := cat.result(case)) is None:              # look up instead of rerunning
        with cat.run(case, backend="local") as run:
            res = solve(...)
            run.finish(results={"cl": ...}, status="ok")

A case's hash covers solver name, solver settings and inputs (canonical JSON). A run records host,
backend, start/end time, wall time, Python/numpy/OpenFOAM versions, the AutoLab git SHA (and whether
the tree was dirty), status, scalar results and its artifact directory.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import socket
import sqlite3
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "runs" / "aerostudio"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def case_hash(solver, spec):
    return hashlib.sha256(canonical({"solver": solver, "spec": spec}).encode()).hexdigest()[:16]


def git_info():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip())
        return {"sha": sha, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"sha": None, "dirty": None}


def versions(extra=None):
    import numpy
    v = {"python": platform.python_version(), "numpy": numpy.__version__, "platform": platform.platform()}
    try:
        import scipy
        v["scipy"] = scipy.__version__
    except ImportError:
        pass
    v.update(extra or {})
    return v


class Catalog:
    def __init__(self, directory=DEFAULT_DIR):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.dir / "aerostudio.sqlite")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS cases (hash TEXT PRIMARY KEY, solver TEXT, spec TEXT, label TEXT, created REAL);
            CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, case_hash TEXT, backend TEXT, host TEXT,
                start REAL, end REAL, wall REAL, status TEXT, versions TEXT, git TEXT, results TEXT, artifacts TEXT, log TEXT);
            CREATE INDEX IF NOT EXISTS runs_case ON runs(case_hash);
        """)

    def case(self, solver, spec, label=None):
        h = case_hash(solver, spec)
        self.db.execute("INSERT OR IGNORE INTO cases VALUES (?,?,?,?,?)", (h, solver, canonical(spec), label, time.time()))
        self.db.commit()
        return {"hash": h, "solver": solver, "spec": spec, "label": label, "dir": self.dir / h}

    def result(self, case):
        row = self.db.execute("SELECT results FROM runs WHERE case_hash=? AND status='ok' ORDER BY id DESC LIMIT 1",
                              (case["hash"],)).fetchone()
        return json.loads(row[0]) if row else None

    def runs(self, solver=None):
        q = "SELECT r.id, c.hash, c.solver, c.label, r.status, r.wall, r.results FROM runs r JOIN cases c ON c.hash=r.case_hash"
        args = ()
        if solver:
            q += " WHERE c.solver=?"
            args = (solver,)
        return [dict(zip(("id", "hash", "solver", "label", "status", "wall", "results"), r[:6] + (json.loads(r[6] or "null"),)))
                for r in self.db.execute(q + " ORDER BY r.id", args)]

    @contextlib.contextmanager
    def run(self, case, backend="local", extra_versions=None):
        rec = _Run(self, case, backend, extra_versions)
        try:
            yield rec
        except BaseException as e:
            rec.finish(status="failed", log=f"{type(e).__name__}: {e}")
            raise
        finally:
            if rec.status is None:
                rec.finish(status="incomplete")


class _Run:
    def __init__(self, cat, case, backend, extra_versions):
        self.cat, self.case, self.backend = cat, case, backend
        self.dir = Path(case["dir"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.status = None
        self.extra_versions = extra_versions or {}

    def finish(self, results=None, status="ok", log=""):
        self.status = status
        t1 = time.time()
        self.cat.db.execute(
            "INSERT INTO runs (case_hash, backend, host, start, end, wall, status, versions, git, results, artifacts, log)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (self.case["hash"], self.backend, socket.gethostname(), self.t0, t1, t1 - self.t0, status,
             canonical(versions(self.extra_versions)), canonical(git_info()), canonical(results or {}), str(self.dir), log[-4000:]))
        self.cat.db.commit()
        (self.dir / "provenance.json").write_text(json.dumps({
            "case": {k: v for k, v in self.case.items() if k != "dir"}, "backend": self.backend, "host": socket.gethostname(),
            "wall_s": t1 - self.t0, "status": status, "versions": versions(self.extra_versions), "git": git_info(),
            "results": results or {}}, indent=2, default=str))
