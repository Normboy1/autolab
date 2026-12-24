"""Matrix: web command center for the simulated drone fleet (standard library only).

    .venv/bin/python -m matrix.server            # http://127.0.0.1:8090/

Routes
  GET  /                 the command center (globe, fleet, commands)
  GET  /api/state        fleet snapshot
  GET  /api/log          recent events
  POST /api/<op>         spawn | remove | command | warp | console | trails | elevation  (JSON body)
  GET  /ws               WebSocket: {"id", "op", "params"} requests, streamed state + events

Text console (also POST /api/console {"text": ...}):
  spawn NAME LAT LON [ALT]      goto NAME LAT LON [ALT]      orbit NAME [LAT LON] [RADIUS]
  hold NAME    rtl NAME    alt NAME METRES    speed NAME M/S    follow NAME LEADER
  mission NAME LAT,LON[,ALT] LAT,LON ...    remove NAME    warp X    recharge NAME
  ("all" works as NAME for hold, rtl, alt, speed, orbit, recharge)

Security: binds to 127.0.0.1 by default; cross-origin browser requests are refused; --token requires
Authorization: Bearer <token> (or ?token=) for the API and WebSocket.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import queue
import shlex
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "dronesim-dashboard"))

from flightsim.world.websocket import ConnectionClosed, WebSocket, accept_key  # noqa: E402

from .fleet import Fleet, FleetError  # noqa: E402

WEB = os.path.join(HERE, "web")
DATA = os.path.join(HERE, "data")
VENDOR = os.path.join(ROOT, "dronesim-dashboard", "flightsim", "world", "viewer", "vendor")
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".jpg": "image/jpeg",
         ".png": "image/png", ".json": "application/json", ".woff2": "font/woff2", ".ttf": "font/ttf"}

DEMO = [("alpha", 39.7392, -104.9903, 120, 0), ("bravo", 39.7450, -104.9800, 140, 90),
        ("charlie", 46.5580, 7.9800, 200, 45), ("delta", 37.8080, -122.4750, 150, 270),
        ("echo", 35.3606, 138.7274, 300, 180)]


class Api:
    def __init__(self, fleet: Fleet):
        self.f = fleet

    def call(self, op, p=None):
        p = p or {}
        f = self.f
        try:
            if op == "state":
                return f.state()
            if op == "log":
                return list(f.log)
            if op == "trails":
                return f.trails()
            if op == "spawn":
                return f.spawn(p.get("name"), float(p["lat"]), float(p["lon"]), float(p.get("alt", 120)),
                               float(p.get("heading", 0)))
            if op == "remove":
                return f.remove(str(p["name"]))
            if op == "command":
                q = dict(p)
                name, cmd = str(q.pop("name")), str(q.pop("cmd"))
                if name == "all":
                    return [f.command(n, cmd, **q) for n in list(f.drones) if f.drones[n].status == "flying"]
                return f.command(name, cmd, **q)
            if op == "warp":
                return f.set_warp(float(p["warp"]))
            if op == "elevation":
                return {"lat": p["lat"], "lon": p["lon"], "ground": f.elev.ground(float(p["lat"]), float(p["lon"])),
                        "raw": f.elev.raw(float(p["lat"]), float(p["lon"]))}
            if op == "console":
                return self.console(str(p.get("text", "")))
        except FleetError as e:
            raise ApiError("rejected", str(e))
        except (KeyError, TypeError, ValueError) as e:
            raise ApiError("bad_request", f"{type(e).__name__}: {e}")
        raise ApiError("unknown_op", f"unknown op {op!r}")

    def console(self, text):
        try:
            w = shlex.split(text)
        except ValueError as e:
            raise ApiError("bad_request", str(e))
        if not w:
            raise ApiError("bad_request", "empty command")
        c, a = w[0].lower(), w[1:]
        num = lambda i, d=None: float(a[i]) if len(a) > i else d  # noqa: E731
        if c == "help":
            return {"help": __doc__.split("Text console")[1].split("Security")[0].strip()}
        if c == "spawn":
            return self.call("spawn", {"name": a[0], "lat": num(1), "lon": num(2), "alt": num(3, 120)})
        if c == "warp":
            return self.call("warp", {"warp": num(0)})
        if c == "remove":
            return self.call("remove", {"name": a[0]})
        if c in ("hold", "rtl", "recharge"):
            return self.call("command", {"name": a[0], "cmd": c})
        if c == "goto":
            return self.call("command", {"name": a[0], "cmd": "goto", "lat": num(1), "lon": num(2), "alt": num(3)})
        if c == "orbit":
            p = {"name": a[0], "cmd": "orbit"}
            if len(a) >= 3:
                p.update(lat=num(1), lon=num(2))
                if len(a) >= 4:
                    p["radius"] = num(3)
            elif len(a) == 2:
                p["radius"] = num(1)
            return self.call("command", p)
        if c in ("alt", "altitude"):
            return self.call("command", {"name": a[0], "cmd": "altitude", "alt": num(1)})
        if c == "speed":
            return self.call("command", {"name": a[0], "cmd": "speed", "speed": num(1)})
        if c == "follow":
            return self.call("command", {"name": a[0], "cmd": "follow", "leader": a[1]})
        if c == "mission":
            wps = [[float(x) for x in s.split(",")] for s in a[1:]]
            return self.call("command", {"name": a[0], "cmd": "mission", "waypoints": wps})
        raise ApiError("bad_request", f"unknown command {c!r} (try: help)")


class ApiError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


class _Client:
    def __init__(self, ws):
        self.ws, self.rate, self.next = ws, 10.0, 0.0
        self.q = queue.Queue(maxsize=256)
        self.alive = True

    def push(self, msg):
        try:
            self.q.put_nowait(json.dumps(msg, separators=(",", ":"), default=str))
        except queue.Full:
            pass

    def sender(self):
        while self.alive:
            try:
                txt = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.ws.send_text(txt)
            except (ConnectionClosed, OSError):
                self.alive = False


class MatrixServer:
    def __init__(self, fleet, host="127.0.0.1", port=8090, token=None):
        self.fleet, self.api, self.token = fleet, Api(fleet), token
        self.clients, self.lock = [], threading.Lock()
        fleet.listeners.append(self._broadcast)
        srv = self

        class H(_Handler):
            server_ref = srv

        self.httpd = ThreadingHTTPServer((host, port), H)
        self.httpd.daemon_threads = True
        self.host, self.port = host, self.httpd.server_address[1]

    def _broadcast(self, ev):
        with self.lock:
            for c in self.clients:
                c.push(ev)

    def _publisher(self):
        while True:
            now = time.monotonic()
            with self.lock:
                due = [c for c in self.clients if c.rate > 0 and now >= c.next]
            if due:
                st = self.fleet.state()
                for c in due:
                    c.push(st)
                    c.next = now + 1.0 / c.rate
            time.sleep(0.01)

    def serve_forever(self):
        threading.Thread(target=self._publisher, daemon=True).start()
        self.httpd.serve_forever(poll_interval=0.2)


class _Handler(BaseHTTPRequestHandler):
    server_ref: MatrixServer = None
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, default=str).encode())

    def _err(self, code, ec, msg):
        self._json(code, {"ok": False, "error": {"code": ec, "message": msg}})

    def _origin_ok(self):
        o = self.headers.get("Origin")
        return not o or urllib.parse.urlparse(o).netloc == self.headers.get("Host", "")

    def _auth_ok(self, query):
        tok = self.server_ref.token
        if not tok:
            return True
        a = self.headers.get("Authorization", "")
        given = a[7:] if a.startswith("Bearer ") else (query.get("token") or [""])[0]
        return hmac.compare_digest(given.encode(), tok.encode())

    def _static(self, base, rel):
        p = os.path.realpath(os.path.join(base, rel))
        if not p.startswith(os.path.realpath(base) + os.sep) or not os.path.isfile(p):
            return self._err(404, "not_found", rel)
        with open(p, "rb") as fh:
            self._send(200, fh.read(), TYPES.get(os.path.splitext(p)[1].lower(), "application/octet-stream"))

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        path = urllib.parse.unquote(u.path)
        if not self._origin_ok():
            return self._err(403, "forbidden", "cross-origin request refused")
        if path in ("/", "/index.html"):
            return self._static(WEB, "index.html")
        if path.startswith("/web/"):
            return self._static(WEB, path[5:])
        if path.startswith("/data/") and os.path.basename(path) in ("earth.jpg", "elevation_web.png"):
            return self._static(DATA, path[6:])
        if path.startswith("/vendor/"):
            return self._static(VENDOR, path[8:])
        if not self._auth_ok(q):
            return self._err(401, "unauthorized", "missing or bad token")
        if path == "/ws":
            return self._ws()
        if path in ("/api/state", "/api/log", "/api/trails"):
            return self._json(200, {"ok": True, "result": self.server_ref.api.call(path[5:])})
        self._err(404, "not_found", path)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if not self._origin_ok():
            return self._err(403, "forbidden", "cross-origin request refused")
        if not self._auth_ok(urllib.parse.parse_qs(u.query)):
            return self._err(401, "unauthorized", "missing or bad token")
        if not u.path.startswith("/api/") or "json" not in self.headers.get("Content-Type", ""):
            return self._err(400, "bad_request", "POST /api/<op> with Content-Type: application/json")
        n = min(int(self.headers.get("Content-Length") or 0), 1 << 20)
        try:
            params = json.loads(self.rfile.read(n) or b"{}")
            res = self.server_ref.api.call(u.path[5:], params)
        except json.JSONDecodeError as e:
            return self._err(400, "bad_json", str(e))
        except ApiError as e:
            return self._err({"unknown_op": 404, "rejected": 409}.get(e.code, 400), e.code, str(e))
        self._json(200, {"ok": True, "result": res})

    def _ws(self):
        key = self.headers.get("Sec-WebSocket-Key")
        if not key:
            return self._err(400, "bad_request", "expected a WebSocket upgrade")
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept_key(key))
        self.end_headers()
        self.wfile.flush()
        self.close_connection = True
        ws = WebSocket(self.rfile, self.wfile, mask=False, sock=self.connection)
        c = _Client(ws)
        srv = self.server_ref
        with srv.lock:
            srv.clients.append(c)
        threading.Thread(target=c.sender, daemon=True).start()
        c.push({"type": "hello", "server": "matrix", "elevation": srv.fleet.elev.source,
                "log": list(srv.fleet.log)[-30:], "trails": srv.fleet.trails()})
        try:
            while c.alive:
                msg = ws.recv()
                if not isinstance(msg, str):
                    continue
                try:
                    req = json.loads(msg)
                    rid, op, params = req.get("id"), req.get("op"), req.get("params") or {}
                except (ValueError, AttributeError):
                    c.push({"type": "response", "id": None, "ok": False, "error": {"code": "bad_json", "message": "bad JSON"}})
                    continue
                if op == "stream":
                    c.rate = max(0.0, min(30.0, float(params.get("rate", 10))))
                    c.push({"type": "response", "id": rid, "ok": True, "result": {"rate": c.rate}})
                    continue
                try:
                    c.push({"type": "response", "id": rid, "ok": True, "result": srv.api.call(str(op), params)})
                except ApiError as e:
                    c.push({"type": "response", "id": rid, "ok": False, "error": {"code": e.code, "message": str(e)}})
        except (ConnectionClosed, OSError):
            pass
        finally:
            c.alive = False
            with srv.lock:
                if c in srv.clients:
                    srv.clients.remove(c)
            ws.close()


def main():
    ap = argparse.ArgumentParser(description="Matrix command center")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--token", default=None)
    ap.add_argument("--no-demo", action="store_true", help="start with an empty fleet")
    ap.add_argument("--wind", type=float, default=3.0)
    a = ap.parse_args()
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.token:
        sys.exit("refusing to listen beyond localhost without --token")
    fleet = Fleet(wind_ms=a.wind)
    if not a.no_demo:
        for name, lat, lon, alt, hdg in DEMO:
            fleet.spawn(name, lat, lon, alt, hdg)
        fleet.command("bravo", "follow", leader="alpha")
        fleet.command("alpha", "orbit", lat=39.7392, lon=-104.9903, radius=300)
    fleet.start()
    srv = MatrixServer(fleet, a.host, a.port, a.token)
    print(f"Matrix command center: http://{a.host}:{srv.port}/  (elevation: {fleet.elev.source})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
