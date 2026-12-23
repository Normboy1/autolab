"""Real-time surveillance sim with a ground-control link (standard library only).

    PYTHONPATH=python .venv/bin/python tools/uav_server.py --airframe stork_vtol      # then open http://localhost:8765

Threads/processes:
  sim thread       Autonomy.step() every 10 ms of sim time, paced to the wall clock (x time_scale)
  camera process   renders the gimbal camera at the pose the sim thread sends, runs the detector,
                   returns detections (fed to the tracker) and an annotated JPEG
  chase process    renders a chase view with the CAD airframe drawn in
  HTTP server      ground-control API + the browser GCS:

  GET  /                     ground control station (browser)
  GET  /api/state[?truth=1]  telemetry JSON
  GET  /api/stream           server-sent events: telemetry at 10 Hz
  POST /api/command          {"cmd": ..., ...} (see aerosim.surveillance.autonomy)
  POST /api/reset            {"airframe": "stork"|"stork_vtol", "weather": ..., "seed": ...}
  POST /api/time_scale       {"scale": 1..8}
  GET  /api/map              static map layers (runway, roads, pad, search sector)
  GET  /video/camera.mjpg    gimbal camera with detections
  GET  /video/chase.mjpg     chase camera
  GET  /api/alerts           person alerts (aerosim.surveillance.alerts), newest last
  GET  /alerts/              this session's alert gallery; /alerts/<session>/<file>.jpg pictures
"""
import json
import math
import multiprocessing as mp
import os
import queue
import threading
import traceback
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


# ----------------------------------------------------------------------------- render processes
def _camera_proc(jobs, results, weather, seed, detector_spec):
    import cv2
    from .autonomy import world_sim
    from .camera import Camera, CameraMount
    from .perception import OracleDetector, YoloDetector
    from .targets import TargetWorld
    sim = world_sim(weather, seed)
    world = TargetWorld(sim, seed=seed)
    cam = Camera(CameraMount())
    det = OracleDetector(world, seed=seed) if detector_spec == "oracle" else YoloDetector(detector_spec)
    while True:
        job = jobs.get()
        if job is None:
            return
        _set_targets(world, job["targets"])
        for k, v in job["mount"].items():
            setattr(cam.m, k, v)
        r = cam.render(sim, job["pos"], job["quat"])
        dets = det(r["rgb"], r["seg"])
        img = r["rgb"][:, :, ::-1].copy()
        for cls, conf, x0, y0, x1, y1 in dets:
            col = (60, 60, 255) if cls == "person" else (255, 170, 40)
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), col, 2)
            cv2.putText(img, f"{cls} {conf:.2f}", (int(x0), max(12, int(y0) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1,
                        cv2.LINE_AA)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        results.put({"job": job, "dets": dets, "jpg": jpg.tobytes()})


def _photo_proc(jobs, results, weather, seed, detector_spec):
    """Alert pictures (hi-res scene + close-up), off the video path so the live camera never stalls."""
    from .alerts import take_photos
    from .autonomy import world_sim
    from .perception import OracleDetector, YoloDetector
    from .targets import TargetWorld
    sim = world_sim(weather, seed)
    world = TargetWorld(sim, seed=seed)
    det = OracleDetector(world, seed=seed) if detector_spec == "oracle" else YoloDetector(detector_spec)
    while True:
        job = jobs.get()
        if job is None:
            return
        _set_targets(world, job["targets"])
        try:
            results.put(take_photos(sim, world, det, job))
        except Exception as ex:
            results.put({"alert": job["alert"], "error": f"{type(ex).__name__}: {ex}"})


def _chase_proc(jobs, results, weather, seed, npz_by_airframe, size):
    import cv2
    from ..fixedwing import AirframeMesh, euler_to_quat
    from .autonomy import world_sim
    from .targets import TargetWorld
    sim = world_sim(weather, seed)
    world = TargetWorld(sim, seed=seed)
    meshes = {k: AirframeMesh(p, 20.0) for k, p in npz_by_airframe.items()}
    W, H = size
    chi_s = None
    while True:
        job = jobs.get()
        if job is None:
            return
        _set_targets(world, job["targets"])
        pos, quat, vel = np.asarray(job["pos"]), job["quat"], np.asarray(job["vel"])
        chi = math.atan2(vel[1], vel[0]) if np.hypot(vel[0], vel[1]) > 2.5 else job["yaw"]
        chi_s = chi if chi_s is None else chi_s + 0.25 * ((chi - chi_s + math.pi) % (2 * math.pi) - math.pi)
        b = 1.62
        dist, up = 6.5 * b / 2.2 * 1.3, 2.2 * b / 2.2 * 1.3
        cam = pos - dist * np.array([math.cos(chi_s), math.sin(chi_s), 0.0]) + np.array([0, 0, -up])
        g = sim.terrain_height(float(cam[0]), float(cam[1]))
        cam[2] = min(cam[2], -(g + 0.6))
        look = pos - cam
        q = euler_to_quat(0.0, math.atan2(-look[2], math.hypot(look[0], look[1])), math.atan2(look[1], look[0]))
        img = np.asarray(sim.render_view(cam.tolist(), q, width=W, height=H, hfov_deg=62, max_depth=4000,
                                         cinematic=True)["rgb"], np.uint8)[:, :, ::-1].copy()
        m = meshes[job["airframe"]]
        m.draw(img, cam, q, W, H, 62, pos, quat, job["act"], lift=0.7 if job["rotors"] else 0.0)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        results.put(jpg.tobytes())


def _set_targets(world, poses):
    for t, (n, e, yaw) in zip(world.targets, poses):
        t.n, t.e, t.yaw = n, e, yaw
    world._place_all()


# ----------------------------------------------------------------------------- live system
class LiveSystem:
    def __init__(self, airframe="stork_vtol", weather="calm", seed=7, detector="oracle", camera_hz=5.0, chase_fps=8.0,
                 time_scale=1.0, chase_size=(960, 540), alerts=None, backend="builtin", sitl_instance=0):
        self.detector = detector
        self.backend = backend                        # "builtin" (engine + built-in pilot) or "ardupilot" (SITL + companion)
        self.sitl = None
        self.sitl_instance = sitl_instance
        self.alerts = alerts                          # AlertManager or None
        self.camera_hz, self.chase_fps = camera_hz, chase_fps
        self.time_scale = time_scale
        self.chase_size = chase_size
        self.lock = threading.RLock()
        self.cam_jpg = None
        self.chase_jpg = None
        self.frame_id = 0
        self.chase_id = 0
        self.running = True
        self.real_rate = 0.0
        self.procs = []
        self._start(airframe, weather, seed)
        threading.Thread(target=self._sim_loop, daemon=True).start()

    def _start(self, airframe, weather, seed):
        from ..fixedwing import load_fixed_wing
        from .autonomy import Autonomy
        if self.backend == "ardupilot":
            from ..fdm.sitl import StorkSITL
            from .companion import CompanionAutonomy
            wmap = {"calm": "calm", "breezy": "breezy", "windy": "windy", "dusk": "light", "fog": "calm"}
            self.sitl = StorkSITL(airframe, weather=wmap.get(weather, "calm"), seed=seed, speedup=1.0,
                                  instance=self.sitl_instance).start()
            self.time_scale = 1.0
            self.auto = CompanionAutonomy(airframe, weather=weather, seed=seed, camera_hz=self.camera_hz, sitl=self.sitl,
                                          url=self.sitl.mavlink_url)
        else:
            self.auto = Autonomy(airframe, weather=weather, seed=seed, detector=None, render_inline=False,
                                 camera_hz=self.camera_hz)
        self.airframe, self.weather, self.seed = airframe, weather, seed
        ctx = mp.get_context("spawn")
        self.cam_jobs, self.cam_res = ctx.Queue(maxsize=1), ctx.Queue()
        self.chase_jobs, self.chase_res = ctx.Queue(maxsize=1), ctx.Queue()
        self.photo_jobs, self.photo_res = ctx.Queue(), ctx.Queue()
        npz = {}
        for a in ("stork", "stork_vtol"):
            v = load_fixed_wing(a)
            npz[a] = os.path.join(ROOT, "data", "vehicles", v["visual"]["render"])
        self.procs = [ctx.Process(target=_camera_proc, args=(self.cam_jobs, self.cam_res, weather, seed, self.detector), daemon=True),
                      ctx.Process(target=_chase_proc, args=(self.chase_jobs, self.chase_res, weather, seed, npz,
                                                           self.chase_size), daemon=True)]
        if self.alerts is not None:
            self.procs.append(ctx.Process(target=_photo_proc, args=(self.photo_jobs, self.photo_res, weather, seed,
                                                                    self.detector), daemon=True))
        for p in self.procs:
            p.start()
        self._cam_busy = False
        self._chase_busy = False
        self._last_cam = -1.0
        self._last_chase = -1.0

    def reset(self, airframe=None, weather=None, seed=None):
        with self.lock:
            for q in (self.cam_jobs, self.chase_jobs, self.photo_jobs):
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
            for p in self.procs:
                p.terminate()
            if self.sitl is not None:
                self.auto.close()
                self.sitl.stop()
                self.sitl = None
            self._start(airframe or self.airframe, weather or self.weather, int(seed if seed is not None else self.seed))

    def command(self, c):
        with self.lock:
            self.auto.command(c)

    def telemetry(self, truth=False):
        with self.lock:
            t = self.auto.telemetry(truth=truth)
        t["time_scale"] = self.time_scale
        t["real_time_factor"] = round(self.real_rate, 2)
        t["weather"] = self.weather
        if self.alerts is not None:
            t["alerts"] = self.alerts.recent(6)
            t["alerts_total"] = self.alerts.count()
        return t

    def _targets(self):
        return [(t.n, t.e, t.yaw) for t in self.auto.world.targets]

    def _sim_loop(self):
        wall0, sim0 = time.time(), self.auto.t
        rate_t, rate_s = time.time(), self.auto.t
        while self.running:
            with self.lock:
                a = self.auto
                if a.t < sim0:                                    # reset happened
                    wall0, sim0 = time.time(), a.t
                if not a.done or a.state in ("landed", "parked"):
                    try:
                        a.step()
                    except Exception as ex:                       # keep serving; report the fault
                        traceback.print_exc()
                        a.done, a.state = True, "fault"
                        a.event("warn", f"autonomy fault: {type(ex).__name__}: {ex}"[:120])
                st = a.render_state() if hasattr(a, "render_state") else a._state()
                # camera: one frame in flight at a time; results are folded in when they come back
                if not self._cam_busy and a.t - self._last_cam >= 1.0 / self.camera_hz:
                    job = a.camera_job()
                    job["targets"] = self._targets()
                    try:
                        self.cam_jobs.put_nowait(job)
                        self._cam_busy = True
                        self._last_cam = a.t
                    except queue.Full:
                        pass
                try:
                    r = self.cam_res.get_nowait()
                    a.ingest(r["dets"], r["job"])
                    if self.alerts is not None:
                        for pj in self.alerts.check(a):
                            pj["targets"] = self._targets()
                            self.photo_jobs.put(pj)
                    self.cam_jpg = r["jpg"]
                    self.frame_id += 1
                    self._cam_busy = False
                except queue.Empty:
                    pass
                if not self._chase_busy and a.t - self._last_chase >= 1.0 / self.chase_fps * self.time_scale:
                    try:
                        self.chase_jobs.put_nowait({"pos": list(map(float, st["position"])), "quat": list(map(float, st["quaternion"])),
                                                    "vel": list(map(float, st["velocity"])), "yaw": float(st["euler"][2]),
                                                    "act": list(getattr(a, "_act", [0, 0, 0, 0])), "airframe": a.airframe,
                                                    "rotors": a.vtol and a.state in ("vtol_climb", "transition", "back_transition", "hover", "landing"),
                                                    "targets": self._targets()})
                        self._chase_busy = True
                        self._last_chase = a.t
                    except queue.Full:
                        pass
                if self.alerts is not None:
                    try:
                        pr = self.photo_res.get_nowait()
                        if "error" in pr:
                            a.event("warn", f"alert {pr['alert']}: photo failed ({pr['error']})"[:120])
                        else:
                            self.alerts.photo_done(pr, a)
                    except queue.Empty:
                        pass
                try:
                    self.chase_jpg = self.chase_res.get_nowait()
                    self.chase_id += 1
                    self._chase_busy = False
                except queue.Empty:
                    pass
                sim_t = a.t
            # pace to the wall clock
            target_wall = wall0 + (sim_t - sim0) / self.time_scale
            lag = target_wall - time.time()
            if lag > 0:
                time.sleep(lag)
            elif lag < -0.5:                                       # cannot keep up: do not try to catch up
                wall0, sim0 = time.time(), sim_t
            if time.time() - rate_t > 1.0:
                self.real_rate = (sim_t - rate_s) / (time.time() - rate_t)
                rate_t, rate_s = time.time(), sim_t


# ----------------------------------------------------------------------------- HTTP
def map_layers():
    from .autonomy import FW_LAUNCH, FW_TOUCHDOWN, PAD, SECTOR
    from .targets import arena_roads
    roads = [{"name": k, "points": r["points"], "width": r["width"]} for k, r in arena_roads().items()]
    return {"runway": {"from": [-1050, -900], "to": [-150, -900], "width": 30}, "roads": roads, "pad": PAD,
            "launch": FW_LAUNCH, "touchdown": FW_TOUCHDOWN, "sector": SECTOR, "tower": [-520, -820]}


def make_handler(live):
    gcs = os.path.join(HERE, "gcs", "index.html")

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(b)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                b = open(gcs, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif u.path == "/api/state":
                self._json(live.telemetry(truth="truth" in parse_qs(u.query)))
            elif u.path == "/api/alerts":
                self._json(live.alerts.all() if live.alerts else [])
            elif u.path.startswith("/alerts/") and live.alerts is not None:
                rel = u.path[len("/alerts/"):]
                if rel.strip("/") in ("", live.alerts.session):
                    rel = live.alerts.session + "/index.html"
                f = live.alerts.path_for(rel)
                if f is None:
                    return self._json({"error": "not found"}, 404)
                b = open(f, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg" if f.endswith(".jpg") else "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif u.path == "/api/map":
                self._json(map_layers())
            elif u.path == "/api/stream":
                truth = "truth" in parse_qs(u.query)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                try:
                    while True:
                        self.wfile.write(b"data: " + json.dumps(live.telemetry(truth=truth)).encode() + b"\n\n")
                        self.wfile.flush()
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    return
            elif u.path in ("/video/camera.mjpg", "/video/chase.mjpg"):
                cam = "camera" in u.path
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last = -1
                try:
                    while True:
                        fid = live.frame_id if cam else live.chase_id
                        jpg = live.cam_jpg if cam else live.chase_jpg
                        if jpg is not None and fid != last:
                            last = fid
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                             str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                            self.wfile.flush()
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad json"}, 400)
            u = urlparse(self.path)
            if u.path == "/api/command":
                if "cmd" not in body:
                    return self._json({"error": "missing cmd"}, 400)
                live.command(body)
                self._json({"ok": True, "queued": body})
            elif u.path == "/api/reset":
                live.reset(body.get("airframe"), body.get("weather"), body.get("seed"))
                self._json({"ok": True})
            elif u.path == "/api/time_scale":
                if live.backend != "ardupilot":                     # ArduPilot SITL runs in real time here
                    live.time_scale = float(np.clip(body.get("scale", 1.0), 0.25, 8.0))
                self._json({"ok": True, "time_scale": live.time_scale})
            else:
                self._json({"error": "not found"}, 404)

    return H


def serve(host="127.0.0.1", port=8765, mavlink=(), alerts=None, **kw):
    """alerts: None (off) or dict(classes=..., notify_mac=..., webhook=..., out_root=...) for AlertManager."""
    am = None
    if alerts is not None:
        from .alerts import AlertManager
        url_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
        am = AlertManager(alerts.get("out_root", os.path.join(ROOT, "runs", "alerts")),
                          classes=alerts.get("classes", ("person",)), notify_mac=alerts.get("notify_mac", True),
                          webhook=alerts.get("webhook"), base_url=alerts.get("base_url", f"http://{url_host}:{port}"))
        print(f"person alerts: pictures in {am.dir}  (gallery http://{url_host}:{port}/alerts/)", flush=True)
    live = LiveSystem(alerts=am, **kw)
    srv = ThreadingHTTPServer((host, port), make_handler(live))
    srv.daemon_threads = True
    print(f"ground control: http://{host}:{port}   (API: /api/state, /api/command, /api/stream)", flush=True)
    if mavlink and live.backend == "ardupilot":
        i = live.sitl_instance
        print(f"mavlink: ArduPilot SITL itself serves udp {14550 + 10 * i} (QGroundControl) and tcp {5760 + 10 * i}",
              flush=True)
        mavlink = ()
    if mavlink:
        from .mav import MavlinkEndpoint
        live.mav = MavlinkEndpoint(live, urls=mavlink)
        if am is not None:
            am.listeners.append(live.mav.image_captured)
        print("mavlink:", ", ".join(mavlink), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        live.running = False
        for p in live.procs:
            p.terminate()
        if live.sitl is not None:
            live.sitl.stop()
