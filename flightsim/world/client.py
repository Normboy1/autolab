"""Python client for a running flightsim world (standard library only).

    from flightsim.world.client import WorldClient

    w = WorldClient("http://127.0.0.1:8080")
    w.spawn(name="alpha", model="x500/x500.urdf", pos=[0, 0, 0])
    w.command("alpha", "arm")
    w.command("alpha", "takeoff", alt=10)
    for state in w.stream(rate=10):          # live state over WebSocket
        a = state["vehicles"][0]
        print(a["t"], a["mode"], -a["pos"][2])

Every operation in ``w.describe()`` is also callable as ``w.call("op.name", **params)``.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .websocket import ConnectionClosed, connect


class WorldApiError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


class WorldClient:
    def __init__(self, url="http://127.0.0.1:8080", token: str | None = None, timeout=30.0):
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def call(self, op: str, **params):
        req = urllib.request.Request(f"{self.url}/api/{op}", data=json.dumps(params).encode(),
                                     headers=self._headers(), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                body = json.loads(e.read())
            except ValueError:
                raise WorldApiError("http_error", f"HTTP {e.code}") from e
        if not body.get("ok"):
            err = body.get("error", {})
            raise WorldApiError(err.get("code", "error"), err.get("message", ""))
        return body["result"]

    # convenience wrappers ------------------------------------------------------
    def describe(self):
        return self.call("api.describe")

    def info(self):
        return self.call("world.info")

    def state(self):
        return self.call("world.state")

    def spawn(self, **spec):
        return self.call("vehicle.spawn", **spec)

    def remove(self, name):
        return self.call("vehicle.remove", name=name)

    def command(self, name, cmd, **args):
        return self.call("vehicle.command", name=name, cmd=cmd, **args)

    def goto(self, name, n, e, alt, **args):
        return self.command(name, "goto", n=n, e=e, alt=alt, **args)

    def fault(self, name, type, **fields):  # noqa: A002 - mirrors the scenario field name
        return self.call("vehicle.fault", name=name, type=type, **fields)

    def add_model(self, path, **spec):
        return self.call("model.add", path=path, **spec)

    def pause(self):
        return self.call("sim.pause")

    def resume(self):
        return self.call("sim.resume")

    def set_speed(self, speed):
        return self.call("sim.set_speed", speed=speed)

    def stream(self, rate=10, events=False):
        """Yield state messages (and event messages if ``events``) until the connection closes."""
        ws_url = "ws://" + self.url.split("://", 1)[1] + "/ws"
        if self.token:
            ws_url += f"?token={self.token}"
        ws = connect(ws_url)
        try:
            ws.send_text(json.dumps({"op": "stream", "params": {"rate": rate}}))
            while True:
                msg = json.loads(ws.recv())
                if msg.get("type") == "state" or (events and msg.get("type") in ("event", "world_changed")):
                    yield msg
        except ConnectionClosed:
            return
        finally:
            ws.close()
