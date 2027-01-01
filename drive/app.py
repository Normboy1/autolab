"""The in-car screen, live, connected to the simulated Lexus.

    .venv/bin/python -m drive.app                   # then open http://127.0.0.1:8097/

The screen shows only what the system itself knows: its GPS position, its route and its lidar returns. It can ask
for a stop. It cannot start the car or release the emergency stop: those stay physical controls, which here are
played by the "Simulator" panel.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from city import lexus_mesh

from .autonomy import FRONT, Autonomy, Route
from .controller import AUTO, ESTOP, FAULTS, READY, STOPPING
from .demo import lot_drive
from .simcar import DT, SimCar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "drive", "web")
THREE = os.path.join(ROOT, "dronesim-dashboard", "flightsim", "world", "viewer", "vendor", "three")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".glb": "model/gltf-binary",
         ".svg": "image/svg+xml"}
FILES = {"/": os.path.join(WEB, "index.html"), "/app.js": os.path.join(WEB, "app.js"),
         "/lexus.glb": os.path.join(ROOT, "runs", "city", "lexus.glb")}


def clusters(points, reach=0.6):
    """Group lidar returns into things: [(x, y, width)] in the car's frame."""
    out, left = [], [tuple(p) for p in points]
    while left:
        group, todo = [], [left.pop()]
        while todo:
            p = todo.pop()
            group.append(p)
            near = [q for q in left if math.hypot(q[0] - p[0], q[1] - p[1]) < reach]
            left = [q for q in left if q not in near]
            todo += near
        g = np.array(group)
        out.append((*g.mean(0), float(np.hypot(*np.ptp(g, axis=0)))))
    return out


def crosser(t0, p, side, wait=5.0, speed=1.3, far=4.5):
    """A person who walks onto the route at p, waits, then goes back."""
    leg = far / speed

    def at(t):
        u = t - t0
        if u > 2 * leg + wait:
            return None
        d = far - speed * u if u < leg else (0.0 if u < leg + wait else speed * (u - leg - wait))
        return p[0] + side[0] * d, p[1] + side[1] * d, 0.3
    return at


class Ride:
    """The simulated car plus the software under test. Every method is called with the lock held."""

    def __init__(self):
        self.lock = threading.RLock()
        self.car = None
        self.n = 0
        self.route_id = 0
        self.recording = None
        self.message = ""
        self.set_route(Route.from_log(lot_drive()))
        self.to_start()

    def set_route(self, route):
        self.route, self.route_id = route, self.route_id + 1
        v = np.maximum((route.v[1:] + route.v[:-1]) / 2, 0.3)
        self.left_s = np.r_[np.cumsum((np.diff(route.s) / v)[::-1])[::-1], 0.0]

    def to_start(self):
        p, h = self.route.pts[0], self.route.heading[0]
        self.car = SimCar(p[0], p[1], h, seed=self.n)
        self.car.mute, self.startup, self.brake_key = False, None, False
        self.new_ride()
        self.tick()

    def new_ride(self):
        old = getattr(self, "auto", None)
        self.auto = Autonomy(self.route)
        if old:
            self.auto.counter = old.counter         # the controller expects the count to keep rising
            if old.r is self.route and not old.done:
                self.auto.i = old.i                 # carry on from here

    def rejoin(self):
        """While a person drives, find where on the route the car is, if anywhere."""
        m, r = self.car.sensors(), self.route
        d = np.hypot(r.pts[:, 0] - m.x, r.pts[:, 1] - m.y)
        d[np.abs(np.angle(np.exp(1j * (r.heading - m.heading)))) > 0.8] = np.inf
        i = int(np.argmin(d))
        self.auto.i = i if d[i] < 1.0 else None

    def tick(self):
        c = self.car
        if self.startup is not None:                # the physical start: foot on brake, press, lift
            u = c.t - self.startup
            c.foot, c.enable = u < 1.2, 0.8 < u < 1.0
            if u > 1.3:
                self.startup = None
        elif c.out is None or c.out.mode == READY:  # a driver rests a foot on the brake when stopped
            c.foot = self.brake_key or (c.gas == 0 and c.v < 0.3)
        else:
            c.foot = self.brake_key
        if self.n % 5 == 0 and not c.mute:
            if c.out is not None and c.out.mode == READY and "off the route" in self.auto.reason:
                self.rejoin()
            c.send(self.auto.step(c.sensors()))
        c.tick()
        if self.recording is not None and self.n % 10 == 0:
            _, x, y, _ = c.pose_out
            self.recording.append((x, y))
        self.n += 1

    # ---------------------------------------------------------------- controls
    def act(self, a):
        c, k = self.car, a.get("do")
        self.message = ""
        if k == "stop":
            self.auto.stop_request = True
        elif k == "start":
            if c.out.mode == READY and c.v < 0.1 and self.recording is None:
                self.new_ride()
                self.startup = c.t
        elif k == "drive":                          # hands and feet
            if a.get("brake") or a.get("grab") or a.get("gas"):
                self.startup = None
            st, gas = float(a.get("steer", 0)), float(a.get("gas", 0))
            if not (math.isfinite(st) and math.isfinite(gas)):
                raise ValueError("not a number")
            c.hands, c.gas, self.brake_key = max(-1, min(1, st)) * 0.42, max(0, min(1, gas)) * 0.1, bool(a.get("brake"))
            c.torque = 5.0 if a.get("grab") else 0.0
        elif k == "estop":
            c.estop = bool(a.get("on"))
        elif k == "reset":                          # after the button is pulled out: foot on brake, press enable
            if c.out.mode == ESTOP and not c.estop:
                self.startup = c.t
        elif k in ("gps", "lidar", "computer"):
            setattr(c, {"gps": "fault_gps", "lidar": "fault_lidar", "computer": "mute"}[k], bool(a.get("on")))
        elif k == "person":
            i = min((self.auto.i or 0) + int((FRONT + 9.0) / 0.25), len(self.route.pts) - 1)
            h = self.route.heading[i]
            c.obstacles = [crosser(c.t, self.route.pts[i], (math.sin(h), -math.cos(h)))]
        elif k == "to_start":
            self.recording = None
            self.to_start()
        elif k == "record":
            if c.out.mode == READY and self.recording is None:
                self.recording = []
        elif k == "save":
            if self.recording is not None:
                rec, self.recording = self.recording, None
                try:
                    self.set_route(Route.from_log(np.array(rec)))
                    self.new_ride()
                    self.message = "Route saved"
                except ValueError as e:
                    self.message = f"Not saved: {e}"
        elif k == "demo_route":
            self.recording = None
            self.set_route(Route.from_log(lot_drive()))
            self.to_start()
        else:
            raise ValueError("unknown control")

    # ---------------------------------------------------------------- what the screen shows
    def words(self):
        """(tone, title, detail) for the status line."""
        o, r, v = self.car.out, self.auto.reason, self.car.v
        if o.mode == ESTOP:
            return "alert", "Emergency stop", "Pull the button out, hold the brake and press the start button to reset"
        if o.mode == STOPPING:
            why = r if o.fault == 2 else FAULTS[o.fault]
            if why == "stopped from the screen":
                return "warn", "Stopping" if v > 0 else "Stopped", "Press the brake pedal to take over"
            return "alert", "Take over now", f"{why.capitalize()}. " + ("Braking to a stop" if v > 0 else "Holding the brake")
        if o.mode == AUTO:
            if self.auto.done:
                return "good", "You've arrived", "Press the brake pedal to take over"
            if r == "stopping for obstacle":
                return "warn", "Slowing down", "Something is in the way"
            if r == "waiting for obstacle":
                return "warn", "Waiting", "The way ahead is blocked"
            return "good", "Driving itself", "Press the brake or turn the wheel to take over"
        if self.recording is not None:
            return "rec", "Recording route", "Drive the route, then save it"
        if v > 0.1:
            return "idle", "You're driving", ""
        if self.car.mute:
            return "warn", "Not ready", "Driving computer is not responding"
        if "off the route" in r:
            return "warn", "Not ready", "Drive onto the route, or move the car to the start"
        if r in ("position lost", "position inaccurate", "lidar blind", "bad sensor data"):
            return "warn", "Not ready", r.capitalize()
        return "idle", "Ready", "Hold the brake and press the start button"

    def state(self):
        c, a = self.car, self.auto
        m = c.sensors()
        i = a.i or 0
        co, si = math.cos(m.heading), math.sin(m.heading)
        things = [[round(m.x + co * x - si * y, 2), round(m.y + si * x + co * y, 2), round(max(w, 0.4), 2)]
                  for x, y, w in clusters(m.points)] if m.t - m.scan_t < 0.5 else []
        tone, title, detail = self.words()
        return dict(
            t=round(c.t, 2), x=round(m.x, 3), y=round(m.y, 3), h=round(m.heading, 4), v=round(c.v, 3),
            steer=round(c.steer, 3), mode=c.out.mode, tone=tone,
            title=title, detail=detail, message=self.message, things=things, route_id=self.route_id, i=i,
            left_m=round(float(self.route.s[-1] - self.route.s[i]), 1), left_s=round(float(self.left_s[i])),
            total=round(float(self.route.s[-1]), 1), free=round(a.free, 1) if math.isfinite(a.free) else None,
            recording=len(self.recording) if self.recording is not None else None,
            gps=m.t - m.pose_t < 0.3 and m.pose_std < 0.2, gps_cm=round(m.pose_std * 100),
            lidar=m.t - m.scan_t < 0.3, computer=not c.mute, estop=bool(c.estop))


def loop(ride, stop):
    """Run the simulation in real time."""
    due = time.perf_counter()
    while not stop.is_set():
        with ride.lock:
            ride.tick()
        due += DT
        wait = due - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        elif wait < -0.5:                           # the computer slept: do not race to catch up
            due = time.perf_counter()


def make_handler(ride):
    class H(BaseHTTPRequestHandler):
        def reply(self, data, kind="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = self.path.split("?")[0]
            if url == "/events":
                return self.events()
            if url == "/route":
                with ride.lock:
                    d = dict(id=ride.route_id, pts=ride.route.pts.round(2).tolist())
                return self.reply(json.dumps(d).encode())
            path = FILES.get(url)
            if url.startswith("/three/"):
                path = os.path.realpath(os.path.join(THREE, url[7:]))
                if not path.startswith(os.path.realpath(THREE) + os.sep):
                    path = None
            if path is None or not os.path.isfile(path):
                return self.send_error(404)
            with open(path, "rb") as f:
                self.reply(f.read(), TYPES.get(os.path.splitext(path)[1], "application/octet-stream"))

        def events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                while True:
                    with ride.lock:
                        s = ride.state()
                    self.wfile.write(b"data: " + json.dumps(s).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(0.05)
            except OSError:
                pass

        def do_POST(self):
            # JSON only and same origin only, so another web page cannot press the buttons.
            origin = self.headers.get("Origin")
            size = int(self.headers.get("Content-Length") or 0)
            if (self.path != "/act" or self.headers.get("Content-Type") != "application/json" or size > 1000
                    or (origin and origin != f"http://{self.headers.get('Host')}")):
                return self.send_error(403)
            try:
                a = json.loads(self.rfile.read(size))
                with ride.lock:
                    ride.act(a)
            except (ValueError, TypeError, AttributeError) as e:
                return self.reply(json.dumps(dict(error=str(e))).encode(), code=400)
            self.reply(b"{}")

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8097)
    a = ap.parse_args()
    lexus_mesh.ensure()
    ride, stop = Ride(), threading.Event()
    threading.Thread(target=loop, args=(ride, stop), daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(ride))
    srv.daemon_threads = True
    print(f"http://127.0.0.1:{a.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
