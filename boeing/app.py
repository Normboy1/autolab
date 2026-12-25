"""Fly the 767 live in the browser with your flight software.

    .venv/bin/python -m boeing.app [--fsw boeing/my_fsw.py]          # http://127.0.0.1:8098/

It flies a loop of waypoints by itself until someone changes a target (--manual: starts without the route).

RESTART re-reads the flight-software file, so: edit, save, restart. Listens on this computer only unless given --token.
"""
from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import sys
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .aircraft import FAULTS, FLAPS, B767, Commands
from .check import DT, FSW_EVERY, REFERENCE, ROOT_DIR, load_fsw
from .mesh import OUT as MESH

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
VENDOR = os.path.join(ROOT_DIR, "dronesim-dashboard", "flightsim", "world", "viewer", "vendor")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css"}
LIMITS = {"alt_ft": (1000, 43000), "speed_kt": (110, 360), "heading_deg": (0, 360), "flaps": (0, 30)}
STARTS = {"cruise": dict(alt_ft=35000, cas_kt=272), "climb": dict(alt_ft=10000, cas_kt=250), "low": dict(alt_ft=4000, cas_kt=210, mass=110_000)}

# a loop for the autopilot to fly by itself: name, km north and east of the start, height and speed compared with the start
ROUTE = [("BAKER", 28, 0, 2000, 10), ("CEDAR", 50, 22, 4000, 15), ("DELTA", 38, 55, 4000, 15), ("EMBER", 5, 50, 1000, 5),
         ("FROST", -14, 24, -1500, 0), ("GROVE", 0, 0, 0, 0)]


class Session:
    def __init__(self, fsw_path):
        self.path, self.lock, self.warp, self.start = fsw_path, threading.RLock(), 1.0, "climb"
        self.route, self.leg, self.again, self.togo = False, 0, None, 0.0
        self.restart()

    def restart(self, start=None, turbulence=None):
        with self.lock:
            self.start = start if start in STARTS else self.start
            self.turbulence = max(0.0, min(3.0, float(turbulence))) if turbulence is not None else getattr(self, "turbulence", 0.5)
            p = STARTS[self.start]
            self.sim = B767(turbulence=self.turbulence, seed=int(time.time()) % 100_000, **p)
            self.targets = {"alt_ft": p["alt_ft"], "speed_kt": p["cas_kt"], "heading_deg": 0, "flaps": 0}
            self.error, self.k, self.fsw = "", 0, None
            self.leg, self.again = 0, None
            t = (self.sim.trim_throttle - 0.05) / 0.95
            self.cmd = Commands(throttle=(t, t))
            try:
                self.fsw = load_fsw(self.path)
            except BaseException:                                # including a syntax error or sys.exit in the user's file
                self.error = traceback.format_exc(limit=-2)
            return {}

    def navigate(self):
        """Follow the route: aim at the next waypoint and start each turn early enough to roll out on the next leg."""
        s, p = self.sim.truth(), STARTS[self.start]
        north, east = (1000 * ROUTE[self.leg][k] - s[m] for k, m in ((1, "north_m"), (2, "east_m")))
        self.togo = math.hypot(north, east)
        course = math.degrees(math.atan2(east, north))
        _, n2, e2, _, _ = ROUTE[(self.leg + 1) % len(ROUTE)]
        turn = math.radians(abs((math.degrees(math.atan2(1000 * e2 - s["east_m"] - east, 1000 * n2 - s["north_m"] - north)) - course + 180) % 360 - 180))
        v = s["groundspeed_kt"] * 0.5144
        if self.togo < v * v / (9.81 * math.tan(math.radians(23))) * math.tan(min(turn, 2.4) / 2) + 5 * v:
            self.leg = (self.leg + 1) % len(ROUTE)
            return
        _, _, _, up, faster = ROUTE[self.leg]
        self.targets.update(heading_deg=course % 360, alt_ft=p["alt_ft"] + up, speed_kt=p["cas_kt"] + faster)

    def tend(self, now):
        """On the route it looks after itself: a new flight starts 15 s after a crash, or when the fuel is nearly gone."""
        if not self.route:
            self.again = None
        elif self.sim.fuel < 500 and not self.sim.crashed:
            self.restart()
        elif self.sim.crashed:
            self.again = self.again or now + 15
            if now > self.again:
                self.restart()

    def step(self):
        if self.route and self.k % FSW_EVERY == 0:
            self.navigate()
        if self.k % FSW_EVERY == 0 and self.fsw is not None:
            try:
                cmd = self.fsw.step(self.sim.sensors(), dict(self.targets), DT * FSW_EVERY)
                if not isinstance(cmd, Commands):
                    raise TypeError(f"step() must return Commands, not {type(cmd).__name__}")
                self.cmd = cmd
            except Exception:                                    # the software died: the controls stay where they were
                self.error, self.fsw = traceback.format_exc(limit=-2), None
        try:
            self.sim.step(self.cmd, DT)
        except Exception as e:                                   # a command that isn't a number, or a missing throttle
            self.error, self.fsw = f"{type(e).__name__}: {e}", None
            self.cmd = Commands(throttle=tuple(self.sim.n1))
        self.k += 1

    def run(self):
        wall, sim = time.monotonic(), 0.0
        while True:
            now = time.monotonic()
            sim += min(now - wall, 0.1) * self.warp
            wall = now
            with self.lock:
                while sim >= DT:
                    self.step()
                    sim -= DT
                self.tend(now)
            time.sleep(0.005)

    def state(self):
        with self.lock:
            c = self.cmd
            return {**self.sim.truth(), "q": self.sim.q, "targets": self.targets, "faults": sorted(self.sim.faults | getattr(self.fsw, "faults", set())), "warp": self.warp,
                    "start": self.start, "route": {"to": ROUTE[self.leg][0], "km": round(self.togo / 1000, 1)} if self.route else None, "turbulence": self.turbulence, "error": self.error, "file": os.path.basename(self.path),
                    "fsw": getattr(self.fsw, "name", "") if self.fsw else "", "warnings": [str(w) for w in (getattr(self.fsw, "warnings", None) or [])][:6],
                    "throttle": [float(x) for x in c.throttle],
                    "fsw_faults": getattr(self.fsw, "FAULTS", {}), "tasks": self.fsw.tasks() if hasattr(self.fsw, "tasks") else None}

    def call(self, op, p):
        with self.lock:
            if op == "restart":
                return self.restart(p.get("start"), p.get("turbulence"))
            if op == "warp":
                self.warp = max(0.0, min(16.0, float(p["warp"])))
            elif op == "route":
                self.route, self.leg = bool(p["on"]), 0
                self.togo = 0.0
            elif op == "fault":
                own = p["name"] in getattr(self.fsw, "FAULTS", {})
                if not own and p["name"] not in FAULTS:
                    raise ValueError("unknown fault")
                faults = self.fsw.faults if own else self.sim.faults
                (faults.add if p["on"] else faults.discard)(p["name"])
            elif op == "target":
                for k, v in p.items():
                    lo, hi = LIMITS[k]
                    v = float(v)
                    if not lo <= v <= hi:                        # also refuses NaN
                        raise ValueError(f"{k} must be {lo} to {hi}")
                    if k == "flaps" and v not in FLAPS:
                        raise ValueError(f"flaps must be one of {FLAPS}")
                    self.targets[k] = v % 360 if k == "heading_deg" else v
                    self.route = self.route and k == "flaps"     # someone took over
            else:
                raise KeyError(op)
            return {}


def handler(session, token):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def send(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-cache"), ("X-Content-Type-Options", "nosniff")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def file(self, base, rel):
            p = os.path.realpath(os.path.join(base, rel))
            if not p.startswith(os.path.realpath(base) + os.sep) or not os.path.isfile(p):
                return self.send(404, {"error": "not found"})
            with open(p, "rb") as f:
                self.send(200, f.read(), TYPES.get(os.path.splitext(p)[1], "application/octet-stream"))

        def allowed(self, u):
            """Same-origin only; with a token, the right token; without one, never through a proxy or a foreign host name."""
            o, host = self.headers.get("Origin"), self.headers.get("Host", "")
            if o and urllib.parse.urlparse(o).netloc != host:
                return False
            if token:
                return hmac.compare_digest((urllib.parse.parse_qs(u.query).get("token") or [""])[0].encode(), token.encode())
            proxied = any(self.headers.get(h) for h in ("X-Forwarded-For", "Cf-Connecting-Ip", "Forwarded"))
            return not proxied and host.rsplit(":", 1)[0] in ("127.0.0.1", "localhost")

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            path = urllib.parse.unquote(u.path)
            if path == "/":
                return self.file(WEB, "index.html")
            if path.startswith("/web/"):
                return self.file(WEB, path[5:])
            if path.startswith("/vendor/"):
                return self.file(VENDOR, path[8:])
            if not self.allowed(u):
                return self.send(403, {"error": "not allowed: missing or wrong token"})
            if path == "/mesh.bin":
                return self.file(os.path.dirname(MESH), os.path.basename(MESH))
            if path == "/api/state":
                return self.send(200, session.state())
            if path == "/api/info":
                return self.send(200, {"faults": FAULTS, "flaps": FLAPS})
            self.send(404, {"error": "not found"})

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(n, 10_000))
            if not self.allowed(u) or "json" not in self.headers.get("Content-Type", ""):
                return self.send(403, {"error": "not allowed"})
            try:
                self.send(200, session.call(u.path.removeprefix("/api/"), json.loads(body or b"{}")))
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                self.send(400, {"error": str(e)})
    return H


def main():
    ap = argparse.ArgumentParser(description="Fly the 767 live with your flight software")
    ap.add_argument("--fsw", default=REFERENCE)
    ap.add_argument("--manual", action="store_true", help="start without the route, holding height, speed and heading")
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--token", help="required to view it through a tunnel")
    a = ap.parse_args()
    if not os.path.isfile(a.fsw):
        sys.exit(f"no such file: {a.fsw}")
    s = Session(a.fsw)
    s.route = not a.manual
    threading.Thread(target=s.run, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(s, a.token))
    srv.daemon_threads = True
    print(f"767: http://127.0.0.1:{a.port}/   flight software: {a.fsw}", flush=True)
    if not os.path.isfile(MESH):
        print("No 3D model yet: run  python -m boeing.mesh 76682_max.zip", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
