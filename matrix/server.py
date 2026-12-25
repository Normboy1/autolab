"""Matrix: web command center for the simulated drone fleet (standard library only).

    .venv/bin/python -m matrix.server            # http://127.0.0.1:8090/

The world is Ridgeview, the aerosim open world: a 6 x 6 km valley with hills, a 400 m peak, lakes, forest,
fields, an airfield, a town, roads, a wind farm and a radio mast. Positions are local metres: n (north)
and e (east) from the centre of the valley; altitudes are metres above the ground (AGL).

Routes
  GET  /                  the command center (3D valley, fleet, commands)
  GET  /world/meta.json   world description: size, places, objects, surface colours
  GET  /world/terrain.bin terrain grid: ground f32, canopy f32, surface u8, variant u8 (row = north)
  GET  /models/stork.bin  the Stork's CAD mesh (404 if it has not been built here)
  GET  /api/state         fleet snapshot
  GET  /api/log           recent events
  POST /api/<op>          spawn | remove | command | formation | combat | warp | console | trails | probe  (JSON body)
  GET  /ws                WebSocket: {"id", "op", "params"} requests, streamed state + events

Text console (also POST /api/console {"text": ...}). WHERE is a place name (airfield, town, lake,
south_peak, wind_farm, radio_tower, quarry, ...) or two numbers N E in metres:
  spawn NAME [WHERE] [ALT]   launch NAME [WHERE]   goto NAME WHERE   orbit NAME [WHERE] [RADIUS]
  hold NAME    rtl NAME    alt NAME METRES    speed NAME M/S    follow NAME LEADER
  mission NAME WHERE WHERE ... (N,E[,ALT] or place names) [loop]    remove NAME    warp X
  recharge NAME    places
  formation SHAPE [GROUP] [SPACING]   v, echelon, line, column, diamond, ring or off; GROUP: all, fleet, blue, red
  combat on|off    Blue and Red squads dogfight / ceasefire and form up again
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

from . import airframe  # noqa: E402
from .fleet import Fleet, FleetError  # noqa: E402

WEB = os.path.join(HERE, "web")
VENDOR = os.path.join(ROOT, "dronesim-dashboard", "flightsim", "world", "viewer", "vendor")
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".jpg": "image/jpeg",
         ".png": "image/png", ".json": "application/json", ".woff2": "font/woff2", ".ttf": "font/ttf"}



def demo(fleet):
    """A small fleet busy around the valley."""
    fleet.spawn("alpha", at="town", alt=120, heading=0)
    fleet.command("alpha", "orbit", place="town", radius=250)
    fleet.spawn("bravo", at="town", alt=120, heading=0)
    fleet.command("bravo", "follow", leader="alpha")
    fleet.spawn("charlie", at="lake", alt=100, heading=90)
    fleet.command("charlie", "mission", waypoints=["lake", "radio_tower", "south_peak", "quarry", "airfield"], loop=True)
    fleet.spawn("delta", at="wind_farm", alt=150, heading=200)
    fleet.command("delta", "orbit", place="wind_farm", radius=400)
    fleet.spawn("echo", at="airfield", heading=60, launch=True)
    fleet.squads()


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
                n, e = (float(p["n"]), float(p["e"])) if "n" in p else (None, None)
                return f.spawn(p.get("name"), n, e, float(p.get("alt") or 120), float(p.get("heading", 0)),
                               launch=bool(p.get("launch", False)), at=p.get("place"))
            if op == "remove":
                return f.remove(str(p["name"]))
            if op == "command":
                q = dict(p)
                name, cmd = str(q.pop("name")), str(q.pop("cmd"))
                if name == "all":
                    return [f.command(n, cmd, **q) for n in list(f.drones)
                            if f.drones[n].status == "flying" and f.drones[n].fighter is None]
                return f.command(name, cmd, **q)
            if op == "formation":
                return f.formation(str(p["shape"]), p.get("group") or "all", p.get("leader"), float(p.get("spacing") or 20))
            if op == "combat":
                if not isinstance(p.get("on"), bool):
                    raise ValueError("on must be true or false")
                return f.set_combat(p["on"])
            if op == "warp":
                return f.set_warp(float(p["warp"]))
            if op == "probe":
                n, e = float(p["n"]), float(p["e"])
                w = f.world
                return {"n": n, "e": e, "ground": round(w.ground(n, e), 2), "top": round(w.top(n, e), 2),
                        "surface": w.surface(n, e), "inside": w.inside(n, e)}
            if op == "places":
                return {k: [round(v[0], 1), round(v[1], 1)] for k, v in sorted(f.world.places.items())}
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
        places = self.f.world.places

        def where(i):
            """Parse WHERE starting at a[i]: a place name or N E. Returns (params, words used)."""
            if len(a) <= i:
                return {}, 0
            if a[i] in places:
                return {"place": a[i]}, 1
            if "," in a[i]:
                n, e = a[i].split(",")[:2]
                return {"n": float(n), "e": float(e)}, 1
            if len(a) > i + 1:
                return {"n": float(a[i]), "e": float(a[i + 1])}, 2
            raise ApiError("bad_request", f"{a[i]!r} is not a place; places: {', '.join(sorted(places))}")

        if c == "help":
            return {"help": __doc__.split("Text console")[1].split("Security")[0].strip()}
        if c == "places":
            return self.call("places")
        if c in ("spawn", "launch"):
            p, k = where(1)
            return self.call("spawn", {"name": a[0], **p, "alt": num(1 + k, 120), "launch": c == "launch"})
        if c == "formation":
            return self.call("formation", {"shape": a[0] if a else "", "group": a[1] if len(a) > 1 else "all",
                                           "spacing": num(2, 20)})
        if c == "combat":
            if a not in (["on"], ["off"]):
                raise ApiError("bad_request", "combat on|off")
            return self.call("combat", {"on": a[0] == "on"})
        if c == "warp":
            return self.call("warp", {"warp": num(0)})
        if c == "remove":
            return self.call("remove", {"name": a[0]})
        if c in ("hold", "rtl", "recharge"):
            return self.call("command", {"name": a[0], "cmd": c})
        if c == "goto":
            p, k = where(1)
            if not k:
                raise ApiError("bad_request", "goto NAME WHERE")
            return self.call("command", {"name": a[0], "cmd": "goto", **p})
        if c == "sethome":
            return self.call("command", {"name": a[0], "cmd": "sethome", **where(1)[0]})
        if c == "orbit":
            p, k = where(1) if len(a) > 1 and (a[1] in places or "," in a[1] or len(a) > 2) else ({}, 0)
            q = {"name": a[0], "cmd": "orbit", **p}
            if len(a) > 1 + k:
                q["radius"] = num(1 + k)
            return self.call("command", q)
        if c in ("alt", "altitude"):
            return self.call("command", {"name": a[0], "cmd": "altitude", "alt": num(1)})
        if c == "speed":
            return self.call("command", {"name": a[0], "cmd": "speed", "speed": num(1)})
        if c == "follow":
            return self.call("command", {"name": a[0], "cmd": "follow", "leader": a[1]})
        if c == "mission":
            loop = a[-1] == "loop"
            wps = [s if s in places else [float(x) for x in s.split(",")] for s in a[1:len(a) - loop]]
            return self.call("command", {"name": a[0], "cmd": "mission", "waypoints": wps, "loop": loop})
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
        self.stork = airframe.pack()
        meta, blob = fleet.world.export()
        self.world_meta, self.world_blob = json.dumps(meta, separators=(",", ":")).encode(), blob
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
        if path == "/world/meta.json":
            return self._send(200, self.server_ref.world_meta, "application/json")
        if path == "/world/terrain.bin":
            return self._send(200, self.server_ref.world_blob, "application/octet-stream")
        if path.startswith("/vendor/"):
            return self._static(VENDOR, path[8:])
        if not self._auth_ok(q):
            return self._err(401, "unauthorized", "missing or bad token")
        if path == "/models/stork.bin":
            # purchased model: never hand it out openly, even if someone tunnels a server that has no token
            proxied = any(self.headers.get(h) for h in ("X-Forwarded-For", "Cf-Connecting-Ip", "Forwarded"))
            if proxied and not self.server_ref.token:
                return self._err(403, "forbidden", "the Stork mesh needs a token when served through a proxy")
            blob = self.server_ref.stork
            return self._send(200, blob, "application/octet-stream") if blob else self._err(404, "not_found", path)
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
        c.push({"type": "hello", "server": "matrix", "world": "ridgeview",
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
        demo(fleet)
    fleet.start()
    srv = MatrixServer(fleet, a.host, a.port, a.token)
    print(f"Matrix command center: http://{a.host}:{srv.port}/  (world: Ridgeview valley)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
