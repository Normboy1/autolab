"""Watch autonomous cars race on real circuits, live in the browser.

    python -m motorsport.app                    # http://127.0.0.1:8099/
    python -m motorsport.app --track Suzuka --laps 10

The simulation runs here (200 Hz physics); the page only draws it. Track data is downloaded once, on first use.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .driver import Circuit
from .race import DT, REAL_2022, Race
from .track import NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
VENDOR = os.path.join(os.path.dirname(HERE), "dronesim-dashboard", "flightsim", "world", "viewer", "vendor", "three")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css"}
TITLES = {"IMS": "Indianapolis oval", "MexicoCity": "Mexico City", "SaoPaulo": "São Paulo", "Nuerburgring": "Nürburgring",
          "MoscowRaceway": "Moscow Raceway", "BrandsHatch": "Brands Hatch", "YasMarina": "Yas Marina", "Catalunya": "Barcelona",
          "Spielberg": "Red Bull Ring", "Sakhir": "Bahrain", "Spa": "Spa-Francorchamps"}


class Session:
    def __init__(self, track, cars, laps):
        self.lock, self.cache = threading.Lock(), {}
        self.cars, self.laps, self.warp, self.seed = cars, laps, 1, int(time.time()) % 10000
        self.race = self.error = None
        self.want, self.id, self.over = track, 0, None

    def load(self, name):
        if name not in self.cache:
            self.cache[name] = Circuit.load(name)
        self.seed += 1
        race = Race(self.cache[name], self.cars, self.laps, self.seed)
        with self.lock:
            self.race, self.over, self.error = race, None, None
            self.id += 1

    def run(self):
        clock, owed = time.perf_counter(), 0.0
        while True:
            if self.want:
                name, self.want = self.want, None
                try:
                    self.load(name)
                except Exception as e:                      # no network, for example: keep the old race going
                    traceback.print_exc()
                    self.error = f"Could not load {TITLES.get(name, name)}: {e}"
                clock, owed = time.perf_counter(), 0.0
            now = time.perf_counter()
            owed, clock = min(owed + (now - clock) * self.warp, 0.25 * max(1, self.warp)), now
            if self.race:
                with self.lock:
                    while owed >= DT:
                        self.race.step()
                        owed -= DT
                    if self.race.done and self.over is None:
                        self.over = now
                if self.over and now - self.over > 12 and not self.want:
                    self.want = self.race.c.name            # then the next race starts
            time.sleep(0.008)

    def track(self):
        with self.lock:
            c, i = self.race.c, self.id
            drv = self.race.entries[-1].d
        s = c.track.resample(4.0)
        r, l = c.track.boundaries(s)
        mid = c.track.position(s)
        line = [[round(c.x[j], 2), round(c.y[j], 2), round(drv.v_plan[j], 1)] for j in range(0, c.n, 4)]
        return dict(id=i, name=c.name, title=TITLES.get(c.name, c.name), length=c.L, left=l.round(2).tolist(), right=r.round(2).tolist(),
                    mid=mid.round(2).tolist(), k=c.track.curvature(s).round(5).tolist(), line=line, real=REAL_2022.get(c.name),
                    tracks=[[n, TITLES.get(n, n)] for n in NAMES], start=c.pose(0.0))

    def state(self):
        with self.lock:
            r = self.race
            if r is None:
                return dict(id=0, error=self.error)
            cars = []
            lead = r.entries[r.order[0]]
            for i in r.order:
                e = r.entries[i]
                d, st = e.d, e.d.rc.st
                gap = (e.finish - lead.finish) if e.finish and lead.finish else (lead.d.s - d.s) / max(st.vx, 15)
                cars.append(dict(i=i, x=round(st.x, 3), y=round(st.y, 3), h=round(st.psi, 4), v=round(st.vx, 2), st=round(st.steer, 3),
                                 fx=round(st.fx), ax=round(st.ax, 1), ay=round(st.ay, 1), lap=max(0, math.floor(d.s / r.c.L)) + 1, s=round(d.s, 1),
                                 gap=round(gap, 2), last=e.last, best=e.best, done=e.finish is not None, why=d.why, drs=d.drs))
            return dict(id=self.id, t=round(r.t, 3), hold=r.hold, laps=r.laps, warp=self.warp, passes=r.passes, contacts=r.contacts,
                        over=r.done, cars=cars, error=self.error)

    def call(self, op, p):
        if op == "track":
            if p["name"] not in NAMES:
                raise ValueError("unknown track")
            self.want = p["name"]
        elif op == "restart":
            self.want = self.race.c.name
        elif op == "warp":
            self.warp = {0: 0, 1: 1, 2: 2, 4: 4}[int(p["x"])]
        else:
            raise KeyError(op)
        return {}


def handler(session):
    class H(BaseHTTPRequestHandler):
        def send(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            return urllib.parse.urlsplit("//" + (self.headers.get("Host") or "")).hostname in ("127.0.0.1", "localhost")

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            if not self.local():
                return self.send(403, {"error": "not allowed"})
            if path == "/api/state":
                return self.send(200, session.state())
            if path == "/api/track":
                return self.send(200, session.track()) if session.race else self.send(503, {"error": "loading"})
            base, rel = (VENDOR, path[7:]) if path.startswith("/three/") else (WEB, path[1:] or "index.html")
            f = os.path.realpath(os.path.join(base, rel))
            if not f.startswith(os.path.realpath(base) + os.sep) or not os.path.isfile(f):
                return self.send(404, {"error": "not found"})
            with open(f, "rb") as fh:
                self.send(200, fh.read(), TYPES.get(os.path.splitext(f)[1], "application/octet-stream"))

        def do_POST(self):
            body = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 10_000))
            if not self.local() or "json" not in self.headers.get("Content-Type", ""):
                return self.send(403, {"error": "not allowed"})
            try:
                self.send(200, session.call(urllib.parse.urlparse(self.path).path.removeprefix("/api/"), json.loads(body or b"{}")))
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                self.send(400, {"error": str(e)})

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", default="Silverstone", choices=NAMES)
    ap.add_argument("--cars", type=int, default=8, choices=range(1, 13), metavar="1-12")
    ap.add_argument("--laps", type=int, default=5)
    ap.add_argument("--port", type=int, default=8099)
    a = ap.parse_args()
    s = Session(a.track, a.cars, a.laps)
    threading.Thread(target=s.run, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(s))
    srv.daemon_threads = True
    print(f"race: http://127.0.0.1:{a.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
