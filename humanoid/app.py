"""Drive the trained T800 live in the browser, and make its life hard.

    .venv/bin/python -m humanoid.app            # http://127.0.0.1:8102/

The simulation runs here, in the maker's full model; the page only draws it. The idea of a live studio with a key for
sudden trouble comes from DroneLab (github.com/lucialuka/DroneLab); none of its code is used.
"""
import argparse
import json
import os
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mujoco
import numpy as np

from .env import DT, VX, VY, YAW
from .robot import XML, build
from .show import PHYSICS, WALK, Controller, Robot

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
VENDOR = os.path.join(os.path.dirname(HERE), "dronesim-dashboard", "flightsim", "world", "viewer", "vendor", "three")
TEXTURES = os.path.join(os.path.dirname(os.path.dirname(XML)), "texture")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".png": "image/png"}
TROUBLE = {  # name: (seconds, words)
    "shove": (0.6, "Shoved, 0.8 m/s"), "wind": (4, "Gust of wind, 60 N"), "ice": (8, "Slippery floor, grip 0.2"),
    "pack": (15, "Carrying 15 kg more"), "knee": (10, "Left knee motor at 60%")}
LOW, HIGH = np.array([VX[0], VY[0], YAW[0]]), np.array([VX[1], VY[1], YAW[1]])


def heading(q):
    return np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5]**2 + q[6]**2))


def steer(q, goal):
    """The command that walks towards a point, or None once there. Turns first, then goes."""
    d = np.asarray(goal, float) - q[:2]
    far = np.hypot(*d)
    if far < 0.25:
        return None
    off = (np.arctan2(d[1], d[0]) - heading(q) + np.pi) % (2 * np.pi) - np.pi
    return np.array([np.clip(0.9 * far, 0.2, 0.9) * max(0.0, np.cos(off))**2, 0, np.clip(1.5 * off, *YAW)])


class Session:
    def __init__(self, walk=WALK, seed=None):
        self.lock, self.rng, self.walk = threading.Lock(), np.random.default_rng(seed), walk
        self.m = build(full=True, dt=PHYSICS)
        self.usual = {k: getattr(self.m, k).copy() for k in ("geom_friction", "body_mass", "actuator_gainprm", "actuator_biasprm")}
        self.falls, self.best = 0, 0.0
        self.restart()

    def restart(self, at=(0, 0), facing=0.0):
        self.trouble, self.goal, self.want, self.heard = {}, None, np.zeros(3), 0.0
        self.apply()
        self.r = Robot(self.m, Controller(self.walk), self.rng, delay=0.005)
        q = self.r.d.qpos
        q[:2], q[3:7] = at, (np.cos(facing / 2), 0, 0, np.sin(facing / 2))
        mujoco.mj_forward(self.m, self.r.d)
        self.asked, self.doing, self.up, self.down = np.zeros(3), np.zeros(3), 0.0, 0.0

    def apply(self):
        """Set the model to its usual values, then add whatever is wrong at the moment."""
        m, now = self.m, self.trouble
        for k, v in self.usual.items():
            getattr(m, k)[:] = v
        if "ice" in now:
            m.geom_friction[:, 0] = 0.2
        if "knee" in now:
            m.actuator_gainprm[3, 0] *= 0.6
            m.actuator_biasprm[3, 1:3] *= 0.6
        if "pack" in now:
            m.body_mass[m.body("LINK_WAIST_YAW").id] += 15
        mujoco.mj_setConst(m, mujoco.MjData(m))

    def cause(self, kind):
        if kind == "surprise":
            kind = str(self.rng.choice(list(TROUBLE)))
        a = self.rng.uniform(0, 2 * np.pi)
        way = np.array([np.cos(a), np.sin(a)])
        self.trouble[kind] = [TROUBLE[kind][0], way]
        if kind == "shove":
            self.r.d.qvel[:2] += 0.8 * way
        self.apply()

    def step(self):
        """One decision of the controller, 0.02 s."""
        r = self.r
        if r.fallen or self.down:
            if not self.down:
                self.falls += 1
            self.down += DT
            r.step((0, 0, 0))
            if self.down > 2.5 or not np.isfinite(r.d.qpos).all():
                q = np.nan_to_num(r.d.qpos)
                self.restart(q[:2].copy(), heading(q))
            return
        want = self.want
        if self.goal is not None:
            want = steer(r.d.qpos, self.goal)
            if want is None:
                self.goal, want = None, np.zeros(3)
        self.asked = self.asked + np.clip(want - self.asked, -0.04, 0.04)
        self.asked[np.abs(self.asked) < 1e-9] = 0
        r.d.xfrc_applied[:] = 0
        if "wind" in self.trouble:
            r.d.xfrc_applied[self.m.body("LINK_WAIST_YAW").id, :2] = 60 * self.trouble["wind"][1]
        r.step(self.asked)
        self.doing += 0.05 * (r.velocity() - self.doing)
        self.up += DT
        self.best = max(self.best, self.up)
        for x in self.trouble.values():
            x[0] -= DT
        ended = [k for k, x in self.trouble.items() if x[0] <= 0]
        for k in ended:
            del self.trouble[k]
        if ended:
            self.apply()

    def run(self):
        due = time.perf_counter()
        while True:
            with self.lock:
                if time.perf_counter() - self.heard > 1:        # the page has gone quiet: let go of the stick
                    self.want = np.zeros(3)
                self.step()
            due = max(due + DT, time.perf_counter() - 0.1)
            time.sleep(max(0, due - time.perf_counter()))

    def state(self):
        with self.lock:
            d, out = self.r.d, []
            quat = np.zeros(4)
            for g in self.parts():
                mujoco.mju_mat2Quat(quat, d.geom_xmat[g])
                out += [*d.geom_xpos[g].round(4).tolist(), *quat.round(4).tolist()]
            return dict(parts=out, at=d.qpos[:3].round(3).tolist(), facing=round(float(heading(d.qpos)), 3), asked=self.asked.round(2).tolist(),
                        doing=self.doing.round(2).tolist(), up=round(self.up, 1), best=round(self.best, 1), falls=self.falls, down=bool(self.down),
                        goal=self.goal, trouble=[dict(kind=k, words=TROUBLE[k][1], left=round(x[0], 1), way=x[1].round(3).tolist()) for k, x in self.trouble.items()])

    def parts(self):
        return np.flatnonzero((self.m.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (self.m.geom_group < 3)).tolist()

    def body(self):
        """The robot's visible shapes: a JSON list, then for all of them positions, normals and texture coordinates."""
        m, spec, about, data = self.m, mujoco.MjSpec.from_file(XML), [], []
        files = {t.name: os.path.basename(t.file) for t in spec.textures}
        for g in self.parts():
            k = m.geom_dataid[g]
            faces = slice(m.mesh_faceadr[k], m.mesh_faceadr[k] + m.mesh_facenum[k])
            corners = [m.mesh_vert[m.mesh_vertadr[k] + m.mesh_face[faces].ravel()], m.mesh_normal[m.mesh_normaladr[k] + m.mesh_facenormal[faces].ravel()]]
            uv = m.mesh_texcoord[m.mesh_texcoordadr[k] + m.mesh_facetexcoord[faces].ravel()] * [1, -1] + [0, 1]
            mat = m.geom_matid[g]
            tex = m.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB] if mat >= 0 else -1
            about.append(dict(corners=len(uv), texture=files.get(m.texture(tex).name) if tex >= 0 else None))
            data += [a.astype("<f4").tobytes() for a in (*corners, uv)]
        head = json.dumps(about).encode()
        head += b" " * (-len(head) % 4)
        return len(head).to_bytes(4, "little") + head + b"".join(data)

    def call(self, op, p):
        with self.lock:
            if op == "drive":
                want = np.array([float(p[k]) for k in ("forward", "left", "turn")])
                if not np.isfinite(want).all():
                    raise ValueError("not a number")
                self.want, self.heard = np.clip(want, LOW, HIGH), time.perf_counter()
                if want.any():
                    self.goal = None
            elif op == "go":
                x, y = float(p["x"]), float(p["y"])
                if not (abs(x) < 1e4 and abs(y) < 1e4):
                    raise ValueError("too far")
                self.goal = [x, y]
            elif op == "trouble":
                if p["kind"] != "surprise" and p["kind"] not in TROUBLE:
                    raise ValueError("unknown trouble")
                if not self.down:
                    self.cause(p["kind"])
            elif op == "restart":
                self.falls, self.best = 0, 0.0
                self.restart()
            else:
                raise KeyError(op)
        return {}


def handler(session):
    body = session.body()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def send(self, code, data, kind="application/json"):
            data = data if isinstance(data, bytes) else json.dumps(data, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def local(self):
            return urllib.parse.urlsplit("//" + (self.headers.get("Host") or "")).hostname in ("127.0.0.1", "localhost")

        def do_GET(self):
            path = urllib.parse.urlparse(self.path).path
            if not self.local():
                return self.send(403, {"error": "not allowed"})
            if path == "/api/state":
                return self.send(200, session.state())
            if path == "/api/body":
                return self.send(200, body, "application/octet-stream")
            for start, base in (("/three/", VENDOR), ("/texture/", TEXTURES), ("/", WEB)):
                if path.startswith(start):
                    f = os.path.realpath(os.path.join(base, path[len(start):] or "index.html"))
                    break
            if not f.startswith(os.path.realpath(base) + os.sep) or not os.path.isfile(f):
                return self.send(404, {"error": "not found"})
            with open(f, "rb") as fh:
                self.send(200, fh.read(), TYPES.get(os.path.splitext(f)[1], "application/octet-stream"))

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            if not self.local() or "json" not in self.headers.get("Content-Type", "") or not 0 <= size <= 10_000:
                self.close_connection = True
                return self.send(403, {"error": "not allowed"})
            try:
                self.send(200, session.call(urllib.parse.urlparse(self.path).path.removeprefix("/api/"), json.loads(self.rfile.read(size) or b"{}")))
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                self.send(400, {"error": str(e)})

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--walk", default=WALK, help="another trained network, for example runs/humanoid/walk.npz")
    ap.add_argument("--port", type=int, default=8102)
    a = ap.parse_args()
    s = Session(a.walk)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(s))
    srv.daemon_threads = True
    threading.Thread(target=s.run, daemon=True).start()
    print(f"humanoid: http://127.0.0.1:{a.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
