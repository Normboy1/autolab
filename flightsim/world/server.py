"""HTTP + WebSocket server for the live world (standard library only).

Routes
------
``GET  /``                     3D viewer
``GET  /viewer/<file>``        viewer static files (Three.js is vendored: works offline)
``GET  /assets/<tok>/<file>``  model meshes / textures (only directories of loaded models)
``GET  /api``                  operation catalogue (``api.describe``)
``GET  /api/state``            current state snapshot
``POST /api/<op>``             call an operation, JSON body = params
``GET  /ws``                   WebSocket: requests/responses + streamed state and events

WebSocket protocol (JSON text frames)::

    -> {"id": 7, "op": "vehicle.command", "params": {"name": "alpha", "cmd": "takeoff", "alt": 10}}
    <- {"type": "response", "id": 7, "ok": true, "result": {...}}
    <- {"type": "response", "id": 8, "ok": false, "error": {"code": "rejected", "message": "..."}}
    -> {"op": "stream", "params": {"rate": 30}}        # state messages per second (0 = off)
    <- {"type": "state", "t": ..., "vehicles": [...]}   # pushed at the stream rate
    <- {"type": "event", "vehicle": "alpha", "kind": "mode", "name": "HOLD", ...}
    <- {"type": "world_changed", "what": "vehicle_added", "name": "bravo", "revision": 3}

Security: binds to 127.0.0.1 by default; browser requests from other origins are refused
(blocks cross-site WebSocket hijacking and CSRF from web pages); ``--token`` additionally
requires ``Authorization: Bearer <token>``, ``?token=`` or the viewer's ``flightsim_token`` cookie
for the API, the WebSocket and model assets (open the viewer as ``/?token=<token>``).
"""

from __future__ import annotations

import hmac
import json
import mimetypes
import os
import queue
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .api import Api, ApiError
from .core import World
from .websocket import ConnectionClosed, WebSocket, accept_key

VIEWER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer")
CONTENT_TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".html": "text/html",
                 ".json": "application/json", ".stl": "application/octet-stream", ".dae": "model/vnd.collada+xml",
                 ".glb": "model/gltf-binary", ".gltf": "model/gltf+json", ".obj": "text/plain",
                 ".mtl": "text/plain", ".ply": "application/octet-stream", ".bin": "application/octet-stream"}
MAX_BODY = 4 * 1024 * 1024


class _Client:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.rate = 30.0
        self.next_state = 0.0
        self.q: queue.Queue = queue.Queue(maxsize=512)
        self.alive = True

    def push(self, msg: dict):
        try:
            self.q.put_nowait(json.dumps(msg, separators=(",", ":"), allow_nan=False, default=str))
        except queue.Full:
            pass                         # a stalled client loses messages instead of stalling the world

    def sender(self):
        while self.alive:
            try:
                text = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.ws.send_text(text)
            except ConnectionClosed:
                self.alive = False


class WorldServer:
    def __init__(self, world: World, host="127.0.0.1", port=8080, token: str | None = None):
        self.world = world
        self.api = Api(world)
        self.token = token
        self.clients: list[_Client] = []
        self._clients_lock = threading.Lock()
        world.listeners.append(self._on_world_event)
        server = self

        class Handler(_Handler):
            srv = server

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.host = host
        self._pub = None
        self._running = False

    @property
    def url(self):
        return f"http://{self.host}:{self.port}/"

    def _on_world_event(self, ev):
        with self._clients_lock:
            for c in self.clients:
                c.push(ev)

    def _publisher(self):
        while self._running:
            now = time.monotonic()
            with self._clients_lock:
                due = [c for c in self.clients if c.rate > 0 and now >= c.next_state]
            if due:
                state = self.world.state()
                for c in due:
                    c.push(state)
                    c.next_state = now + 1.0 / c.rate
            time.sleep(0.005)

    def serve_forever(self):
        self._running = True
        self._pub = threading.Thread(target=self._publisher, name="flightsim-publish", daemon=True)
        self._pub.start()
        self.httpd.serve_forever(poll_interval=0.2)

    def start_background(self):
        t = threading.Thread(target=self.serve_forever, name="flightsim-http", daemon=True)
        t.start()
        return t

    def shutdown(self):
        self._running = False
        self.httpd.shutdown()
        self.httpd.server_close()
        with self._clients_lock:
            for c in self.clients:
                c.alive = False
                c.ws.close(1001)


class _Handler(BaseHTTPRequestHandler):
    srv: WorldServer
    server_version = "flightsim-world"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):   # quiet; errors still surface via responses
        pass

    # ------------------------------------------------------------------ helpers
    def _send(self, code, body: bytes, ctype="application/json", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, allow_nan=False, default=str).encode())

    def _error(self, code, err_code, message):
        self._json(code, {"ok": False, "error": {"code": err_code, "message": message}})

    def _origin_ok(self):
        origin = self.headers.get("Origin")
        if not origin:
            return True                 # non-browser client
        host = self.headers.get("Host", "")
        return urllib.parse.urlparse(origin).netloc == host

    def _auth_ok(self, query):
        tok = self.srv.token
        if not tok:
            return True
        auth = self.headers.get("Authorization", "")
        given = auth[7:] if auth.startswith("Bearer ") else (query.get("token") or [""])[0]
        if not given:
            # the viewer stores the token in a same-origin cookie so mesh/texture loads carry it
            for part in self.headers.get("Cookie", "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == "flightsim_token":
                    given = urllib.parse.unquote(v)
        return hmac.compare_digest(given.encode(), tok.encode())

    def _file(self, path):
        ext = os.path.splitext(path)[1].lower()
        ctype = CONTENT_TYPES.get(ext) or mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            data = f.read()
        self._send(200, data, ctype)

    # ------------------------------------------------------------------ routes
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        path = urllib.parse.unquote(url.path)
        if not self._origin_ok():
            return self._error(403, "forbidden", "cross-origin request refused")
        if path == "/ws":
            if not self._auth_ok(query):
                return self._error(401, "unauthorized", "missing or bad token")
            return self._websocket()
        if path in ("/", "/index.html"):
            return self._file(os.path.join(VIEWER_DIR, "index.html"))
        if path.startswith("/viewer/"):
            p = os.path.realpath(os.path.join(VIEWER_DIR, path[len("/viewer/"):]))
            if p.startswith(os.path.realpath(VIEWER_DIR) + os.sep) and os.path.isfile(p):
                return self._file(p)
            return self._error(404, "not_found", path)
        if path.startswith("/assets/"):
            if not self._auth_ok(query):
                return self._error(401, "unauthorized", "missing or bad token")
            tok, _, rel = path[len("/assets/"):].partition("/")
            p = self.srv.world.assets.resolve(tok, rel)
            if p:
                return self._file(p)
            return self._error(404, "not_found", path)
        if path.startswith("/api"):
            if not self._auth_ok(query):
                return self._error(401, "unauthorized", "missing or bad token")
            name = {"/api": "api.describe", "/api/": "api.describe", "/api/state": "world.state",
                    "/api/info": "world.info", "/api/models": "model.available"}.get(path)
            if name is None:
                return self._error(405, "method_not_allowed", "use POST /api/<op>")
            return self._json(200, {"ok": True, "result": self.srv.api.call(name)})
        self._error(404, "not_found", path)

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        query = urllib.parse.parse_qs(url.query)
        if not self._origin_ok():
            return self._error(403, "forbidden", "cross-origin request refused")
        if not self._auth_ok(query):
            return self._error(401, "unauthorized", "missing or bad token")
        if not url.path.startswith("/api/"):
            return self._error(404, "not_found", url.path)
        if "json" not in self.headers.get("Content-Type", ""):
            return self._error(415, "unsupported_media_type", "send Content-Type: application/json")
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            return self._error(413, "too_large", "request body too large")
        try:
            params = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError as e:
            return self._error(400, "bad_json", str(e))
        try:
            result = self.srv.api.call(url.path[len("/api/"):], params)
        except ApiError as e:
            status = {"unknown_op": 404, "bad_request": 400, "rejected": 409}.get(e.code, 400)
            return self._error(status, e.code, str(e))
        self._json(200, {"ok": True, "result": result})

    # ------------------------------------------------------------------ websocket
    def _websocket(self):
        key = self.headers.get("Sec-WebSocket-Key")
        if not key or "websocket" not in self.headers.get("Upgrade", "").lower():
            return self._error(400, "bad_request", "expected a WebSocket upgrade")
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept_key(key))
        self.end_headers()
        self.wfile.flush()
        self.close_connection = True
        ws = WebSocket(self.rfile, self.wfile, mask=False, sock=self.connection)
        client = _Client(ws)
        srv = self.srv
        with srv._clients_lock:
            srv.clients.append(client)
        sender = threading.Thread(target=client.sender, daemon=True)
        sender.start()
        client.push({"type": "hello", "server": "flightsim-world", "api": "api.describe",
                     "world": srv.world.info(), "recent_events": list(srv.world.recent_events)})
        try:
            while client.alive:
                msg = ws.recv()
                if not isinstance(msg, str):
                    continue
                self._ws_message(client, msg)
        except ConnectionClosed:
            pass
        finally:
            client.alive = False
            with srv._clients_lock:
                if client in srv.clients:
                    srv.clients.remove(client)
            ws.close()

    def _ws_message(self, client: _Client, text: str):
        try:
            req = json.loads(text)
            if not isinstance(req, dict):
                raise ValueError("request must be an object")
        except ValueError as e:
            client.push({"type": "response", "id": None, "ok": False, "error": {"code": "bad_json", "message": str(e)}})
            return
        rid, name, params = req.get("id"), req.get("op"), req.get("params") or {}
        if name == "stream":
            try:
                client.rate = max(0.0, min(120.0, float(params.get("rate", 30))))
            except (TypeError, ValueError):
                client.push({"type": "response", "id": rid, "ok": False,
                             "error": {"code": "bad_request", "message": "rate must be a number"}})
                return
            client.push({"type": "response", "id": rid, "ok": True, "result": {"rate": client.rate}})
            return
        try:
            result = self.srv.api.call(str(name), params)
            client.push({"type": "response", "id": rid, "ok": True, "result": result})
        except ApiError as e:
            client.push({"type": "response", "id": rid, "ok": False, "error": {"code": e.code, "message": str(e)}})
