"""Watch the Lexus drive downtown in 3D: simulate a route, then replay it in the browser.

    .venv/bin/python -m city.viewer                      # downtown Los Angeles, then http://127.0.0.1:8095/
    .venv/bin/python -m city.viewer --route 7 --fresh    # another trip; simulate again after changing the driver
    CITY_AREA=annarbor .venv/bin/python -m city.viewer   # the quieter city

Route numbers are those of city.benchmark. The car's 3D body is built on first use (city.lexus_mesh).
"""
from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("CITY_AREA", "losangeles")          # before the map module is loaded

from . import lexus_mesh  # noqa: E402
from .benchmark import trip  # noqa: E402
from .lexus import LexusDBW  # noqa: E402
from .lexus_gates import _map  # noqa: E402
from .driver import ModularDriver  # noqa: E402
from .scenarios import episode  # noqa: E402
from .world import signal_state  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs", "city")
WEB = os.path.join(ROOT, "city", "web")
THREE = os.path.join(ROOT, "dronesim-dashboard", "flightsim", "world", "viewer", "vendor", "three")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".json": "application/json",
         ".glb": "model/gltf-binary"}
VIEW = 130.0                       # m: record other road users this close to the car


def simulate(route):
    rm = _map()
    start, goal = trip(rm, route)
    signals = [ln for ln in rm.lanes if ln.kind == "lane" and ln.control == "signal"]
    frames, first = [], {}
    count = [0]

    def rec(world, drv):
        first.setdefault("path", drv.path.pts)
        count[0] += 1
        if count[0] % 2:                                  # sim step 0.05 s, a frame every 0.1 s
            return
        e = world.ego
        near = [a for a in world.actors() if abs(a["pos"] - e.pos).max() < VIEW]
        frames.append(dict(
            e=[round(float(v), 3) for v in (e.x[0], e.x[1], e.heading, e.speed, e.steer)], why=drv.reason,
            a=[[a["id"], int(a["kind"] == "ped"), round(float(a["pos"][0]), 2), round(float(a["pos"][1]), 2),
                round(float(a["heading"]), 3), a.get("color", 0), *a["size"]] for a in near],
            s="".join(signal_state(rm, ln.id, world.t) for ln in signals)))

    res = episode(rm, ModularDriver, start, goal, seed=route, ego_kw=dict(vehicle_cls=LexusDBW), record=rec)

    def r2(pts):
        return [[round(float(x), 2), round(float(y), 2)] for x, y in pts]
    lights = []
    for ln in signals:
        p, h = ln.at(max(0.0, ln.length - ln.stop_back))
        lights.append([round(float(p[0]), 2), round(float(p[1]), 2), round(float(h), 3), int(ln.right < 0)])
    return dict(dt=0.1, route=route, result=res, frames=frames, path=r2(first["path"]), lights=lights,
                lanes=[r2(ln.pts) for ln in rm.lanes], dashes=lane_lines(rm),
                buildings=[dict(p=r2(b.poly), h=round(float(b.height), 1)) for b in rm.buildings],
                crosswalks=[[round(float(v), 2) for v in (*c.xy, c.heading, c.half_width)] for c in rm.crosswalks])


def lane_lines(rm):
    """The dashes painted between lanes of the same direction: 3 m long, one every 9 m."""
    out = []
    for ln in rm.lanes:
        if ln.kind != "lane" or ln.left < 0:
            continue
        other = rm.lanes[ln.left]
        for s in range(2, int(ln.length - ln.stop_back - 3), 9):
            seg = []
            for q in (s, s + 3):
                a, b = ln.at(float(q))[0], other.at(q * other.length / ln.length)[0]
                seg.append([round(float((a[0] + b[0]) / 2), 2), round(float((a[1] + b[1]) / 2), 2)])
            out.append(seg)
    return out


def handler(replay):
    files = {"/": os.path.join(WEB, "index.html"), "/viewer.js": os.path.join(WEB, "viewer.js"),
             "/lexus.glb": os.path.join(RUNS, "lexus.glb"), "/replay.json": replay}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            url = self.path.split("?")[0]
            path = files.get(url)
            if path is None and url.startswith("/three/"):
                path = os.path.realpath(os.path.join(THREE, url[7:]))
                if not path.startswith(os.path.realpath(THREE) + os.sep):
                    path = None
            if path is None or not os.path.isfile(path):
                return self.send_error(404)
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", TYPES.get(os.path.splitext(path)[1], "application/octet-stream"))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", type=int, default=403)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--no-serve", action="store_true")
    a = ap.parse_args()
    replay = os.path.join(RUNS, f"replay_lexus_{os.environ['CITY_AREA']}_{a.route}.json")
    if a.fresh or not os.path.isfile(replay):
        print("simulating the drive (a few minutes)...", flush=True)
        d = simulate(a.route)
        with open(replay, "w") as f:
            json.dump(d, f, separators=(",", ":"))
        print({k: d["result"][k] for k in ("driving_score", "completion", "time")},
              [e["kind"] for e in d["result"]["infractions"]], flush=True)
    if not a.no_serve:
        lexus_mesh.ensure()
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(replay))
        print(f"http://127.0.0.1:{a.port}/", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
