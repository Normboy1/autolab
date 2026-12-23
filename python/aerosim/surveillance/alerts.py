"""Person alerts: every time the UAV's camera confirms a new person it takes pictures and messages you.

For each new confirmed camera track of an alert class (default: person):
  1. photo   the camera process renders a 1280x960 still of the scene at the UAV's pose (the person
             boxed) and a close-up with the gimbal aimed at the person and the zoom lens narrowed (18 deg
             at most, then a 2x digital crop when the person is still small); the detector runs on
             both, so the close-up says whether the person is confirmed in it.
  2. save    runs/alerts/<session>/alert_0001_person3_{scene,closeup}.jpg, alerts.jsonl, and an
             index.html gallery for the session
  3. message ground station (toast, browser notification, alert gallery), macOS notification centre
             (grouped when several people show up at once), MAVLink (STATUSTEXT at ALERT severity +
             CAMERA_IMAGE_CAPTURED with the picture's URL), and an optional webhook to your phone:
             an ntfy.sh topic URL (sends the close-up as the attachment) or a Slack / Discord
             incoming-webhook URL (JSON text with links).

The same person is not reported twice: one alert per track, and a new track within DEDUPE_M of
an earlier alert in the last DEDUPE_S seconds counts as the same person.
"""
import datetime as dt
import html
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request

DEDUPE_M = 20.0
DEDUPE_S = 120.0


def _ll(n, e):
    from .mav import ned_to_ll
    return ned_to_ll(n, e)


class AlertManager:
    def __init__(self, out_root, classes=("person",), notify_mac=True, webhook=None, base_url="http://127.0.0.1:8765"):
        self.classes = tuple(classes)
        self.session = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = os.path.join(out_root, self.session)
        os.makedirs(self.dir, exist_ok=True)
        self.notify_mac = notify_mac and sys.platform == "darwin"
        self.webhook = webhook
        self.base_url = base_url.rstrip("/")
        self.alerts = []
        self.lock = threading.Lock()
        self.listeners = []                      # callables(alert) once its photos are saved
        self._alerted = set()
        self._auto_id = None
        self._outbox = queue.Queue()
        threading.Thread(target=self._notifier, daemon=True).start()

    # ------------------------------------------------------------------ detection -> alert
    def check(self, auto):
        """New alerts for this autonomy instance; returns photo jobs for the camera."""
        if id(auto) != self._auto_id:                     # a reset: track ids start again
            self._auto_id, self._alerted = id(auto), set()
        jobs = []
        st = None
        for tr in auto.tracker.confirmed():
            if tr.cls not in self.classes or tr.id in self._alerted:
                continue
            self._alerted.add(tr.id)
            n, e = float(tr.x[0]), float(tr.x[1])
            with self.lock:
                dup = next((a for a in reversed(self.alerts) if a["cls"] == tr.cls and auto.t - a["t"] < DEDUPE_S and
                            a.get("run") == id(auto) and math.hypot(a["n"] - n, a["e"] - e) < DEDUPE_M), None)
                if dup is not None:
                    dup["also_tracks"].append(tr.id)
                    continue
                st = st or (auto.render_state() if hasattr(auto, "render_state") else auto._state())
                lat, lon = _ll(n, e)
                a = {"id": len(self.alerts) + 1, "cls": tr.cls, "track": tr.id, "also_tracks": [], "t": round(auto.t, 1),
                     "time": dt.datetime.now().isoformat(timespec="seconds"), "n": round(n, 1), "e": round(e, 1),
                     "lat": round(lat, 7), "lon": round(lon, 7), "conf": round(float(tr.conf), 2),
                     "uav": {"n": round(float(st["position"][0]), 1), "e": round(float(st["position"][1]), 1),
                             "alt": round(float(-st["position"][2]), 1), "state": auto.state},
                     "status": "capturing", "photos": {}, "run": id(auto)}
                self.alerts.append(a)
            auto.event("alert", f"{tr.cls.upper()} #{tr.id} spotted: taking pictures (alert {a['id']})")
            jobs.append({"alert": a["id"], "track": tr.id, "cls": tr.cls, "target": [n, e],
                         "pos": [float(x) for x in st["position"]], "quat": [float(x) for x in st["quaternion"]],
                         "mount": auto.cam.m.to_dict(), "t": auto.t, "lat": lat, "lon": lon})
        return jobs

    def photo_done(self, r, auto=None):
        """Photo result from the camera process: save, then message."""
        with self.lock:
            a = next((x for x in self.alerts if x["id"] == r["alert"]), None)
        if a is None:
            return
        stem = f"alert_{a['id']:04d}_{a['cls']}{a['track']}"
        for kind in ("scene", "closeup"):
            name = f"{stem}_{kind}.jpg"
            with open(os.path.join(self.dir, name), "wb") as f:
                f.write(r[kind])
            a["photos"][kind] = f"/alerts/{self.session}/{name}"
        a["closeup_conf"] = r.get("closeup_conf")
        a["range_m"] = r.get("range_m")
        a["status"] = "sent"
        rec = {k: v for k, v in a.items() if k != "run"}
        with open(os.path.join(self.dir, "alerts.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        self._write_gallery()
        if auto is not None:
            seen = "confirmed in the close-up" if a["closeup_conf"] else "not re-detected in the close-up"
            auto.event("alert", f"{a['cls'].upper()} #{a['track']}: photos saved ({seen})")
        for fn in self.listeners:
            try:
                fn(a)
            except Exception:
                pass
        self._outbox.put(a)

    def recent(self, k=8):
        with self.lock:
            return [{x: v for x, v in a.items() if x != "run"} for a in self.alerts[-k:]]

    def all(self):
        return self.recent(len(self.alerts))

    def count(self):
        return len(self.alerts)

    def path_for(self, rel):
        """Map /alerts/<session>/<file> to a file on disk (or None)."""
        parts = rel.strip("/").split("/")
        if len(parts) != 2 or any(p in ("", ".", "..") or "\\" in p for p in parts):
            return None
        p = os.path.join(os.path.dirname(self.dir), parts[0], parts[1])
        return p if os.path.isfile(p) else None

    # ------------------------------------------------------------------ outputs
    def _write_gallery(self):
        rows = []
        for a in reversed(self.alerts):
            if a["status"] != "sent":
                continue
            ph = {k: os.path.basename(v) for k, v in a["photos"].items()}
            rows.append(f"""<div class="a"><h3>Alert {a['id']}: {a['cls']} #{a['track']}</h3>
<p>{html.escape(a['time'])} · sim t {a['t']} s · {a['lat']:.6f}, {a['lon']:.6f} (n {a['n']}, e {a['e']}) ·
range {a.get('range_m', '?')} m · detector {a['conf']:.2f}{' · close-up ' + format(a['closeup_conf'], '.2f') if a.get('closeup_conf') else ''}</p>
<a href="{ph['closeup']}"><img src="{ph['closeup']}"></a><a href="{ph['scene']}"><img src="{ph['scene']}"></a></div>""")
        doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Person alerts {self.session}</title>
<meta http-equiv="refresh" content="15"><style>body{{background:#0f1216;color:#d9dee5;font:14px -apple-system,sans-serif;margin:20px}}
.a{{border:1px solid #2a3039;border-radius:8px;padding:10px 14px;margin:0 0 14px;background:#171b21}}
h3{{margin:2px 0}}p{{color:#8a94a3;margin:4px 0 8px}}img{{height:300px;margin-right:8px;border-radius:4px}}</style></head>
<body><h1>Person alerts: session {self.session}</h1>{''.join(rows) or '<p>none yet</p>'}</body></html>"""
        with open(os.path.join(self.dir, "index.html"), "w") as f:
            f.write(doc)

    def _message(self, a):
        return (f"{a['cls'].capitalize()} #{a['track']} at {a['lat']:.5f}, {a['lon']:.5f} "
                f"({a.get('range_m', '?')} m from the UAV), {a['time'][11:]}")

    def _notifier(self):
        """Sends the messages; groups alerts that arrive within 2 s into one notification."""
        while True:
            batch = [self._outbox.get()]
            end = time.time() + 2.0
            while time.time() < end:
                try:
                    batch.append(self._outbox.get(timeout=max(0.01, end - time.time())))
                except queue.Empty:
                    break
            if self.notify_mac:
                self._mac(batch)
            if self.webhook:
                for a in batch:
                    self._hook(a)

    def _mac(self, batch):
        if len(batch) == 1:
            title, msg = f"Stork: {batch[0]['cls']} detected", self._message(batch[0])
        else:
            title = f"Stork: {len(batch)} people detected"
            msg = "; ".join(f"#{a['track']} ({a['n']:.0f}, {a['e']:.0f})" for a in batch)
        q = lambda s: s.replace("\\", "\\\\").replace('"', '\\"')  # noqa: E731
        try:
            subprocess.Popen(["osascript", "-e", f'display notification "{q(msg)}" with title "{q(title)}" '
                                                 f'subtitle "photos saved: {q(os.path.basename(self.dir))}" sound name "Glass"'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass

    def _hook(self, a):
        url = self.webhook
        msg = self._message(a)
        links = " ".join(self.base_url + a["photos"][k] for k in ("closeup", "scene"))
        try:
            if "ntfy" in url:
                with open(os.path.join(self.dir, os.path.basename(a["photos"]["closeup"])), "rb") as f:
                    body = f.read()
                hdr = {"Title": f"Stork: {a['cls']} detected (alert {a['id']})", "Message": msg, "Tags": "rotating_light",
                       "Priority": "high", "Filename": os.path.basename(a["photos"]["closeup"])}
                if "127.0.0.1" not in self.base_url and "localhost" not in self.base_url:
                    hdr["Click"] = self.base_url + "/alerts/"
                req = urllib.request.Request(url, data=body, method="PUT", headers=hdr)
            else:                                             # Slack ("text") / Discord ("content") webhooks
                body = json.dumps({"text": f"{msg}\n{links}", "content": f"{msg}\n{links}"}).encode()
                req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()
        except Exception as ex:
            print(f"alert webhook failed: {ex}", flush=True)


# ----------------------------------------------------------------------------- photo rendering (camera process)
def take_photos(sim, world, det, job, size=(1280, 960)):
    """Scene still + close-up of the target for an alert job; JPEG bytes and the close-up confidence."""
    import cv2
    import numpy as np
    from .camera import Camera, CameraMount, Gimbal
    W, H = size
    pos, quat = np.asarray(job["pos"]), np.asarray(job["quat"])
    n, e = job["target"]
    tgt = np.array([n, e, -(world.ground(n, e) + 0.9)])
    rng = float(np.linalg.norm(tgt - pos))
    m = dict(job["mount"])
    m.update(width=W, height=H)
    scene_cam = Camera(CameraMount(**m))
    r = scene_cam.render(sim, pos, quat)
    dets = det(r["rgb"], r["seg"])
    u, v, x = scene_cam.project(tgt, pos, quat)
    img = r["rgb"][:, :, ::-1].copy()
    _boxes(img, dets, (float(u[0]), float(v[0])) if x[0] > 1 else None, f"{job['cls'].upper()} #{job['track']}")
    _caption(img, job, rng, "scene")
    # close-up: gimbal on the person, zoomed so ~12 m of ground fills the frame (lens limit 18 deg)
    az, tilt = Gimbal.angles_for(tgt - pos, quat)
    hfov = float(np.clip(math.degrees(2 * math.atan(6.0 / max(rng, 1.0))), 18.0, 50.0))
    cu = Camera(CameraMount(azimuth_deg=math.degrees(az), depression_deg=float(np.clip(math.degrees(tilt), -10, 90)),
                            hfov_deg=hfov, width=W, height=H))
    r2 = cu.render(sim, pos, quat)
    d2 = det(r2["rgb"], r2["seg"])
    img2 = r2["rgb"][:, :, ::-1].copy()
    near = [d for d in d2 if d[0] == job["cls"] and math.hypot((d[2] + d[4]) / 2 - W / 2, (d[3] + d[5]) / 2 - H / 2) < 0.2 * W]
    best = max(near, key=lambda d: d[1]) if near else None
    zoom = 1.0
    if best is None or best[5] - best[3] < 140:                  # still small: 2x digital crop around it
        cx, cy = ((best[2] + best[4]) / 2, (best[3] + best[5]) / 2) if best else (W / 2, H / 2)
        x0 = int(np.clip(cx - W / 4, 0, W / 2))
        y0 = int(np.clip(cy - H / 4, 0, H / 2))
        img2 = cv2.resize(img2[y0:y0 + H // 2, x0:x0 + W // 2], (W, H), interpolation=cv2.INTER_CUBIC)
        d2 = [(c, p, (a0 - x0) * 2, (b0 - y0) * 2, (a1 - x0) * 2, (b1 - y0) * 2) for c, p, a0, b0, a1, b1 in d2]
        zoom = 2.0
    _boxes(img2, d2, (W / 2, H / 2), f"{job['cls'].upper()} #{job['track']}")
    _caption(img2, job, rng, f"close-up {hfov:.0f} deg lens" + (" + 2x digital" if zoom > 1 else ""))
    enc = lambda im: cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()  # noqa: E731
    return {"alert": job["alert"], "scene": enc(img), "closeup": enc(img2),
            "closeup_conf": round(float(best[1]), 2) if best else None, "range_m": round(rng)}


def _boxes(img, dets, aim, label):
    import cv2
    best = None
    if aim is not None and dets:
        best = min(dets, key=lambda d: math.hypot((d[2] + d[4]) / 2 - aim[0], (d[3] + d[5]) / 2 - aim[1]))
        if math.hypot((best[2] + best[4]) / 2 - aim[0], (best[3] + best[5]) / 2 - aim[1]) > 0.12 * img.shape[1]:
            best = None
    for d in dets:
        cls, conf, x0, y0, x1, y1 = d
        hi = d is best
        col = (40, 40, 255) if cls == "person" else (255, 170, 40)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), col, 3 if hi else 1)
        cv2.putText(img, f"{label} {conf:.2f}" if hi else f"{cls} {conf:.2f}", (int(x0), max(16, int(y0) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7 if hi else 0.5, col, 2 if hi else 1, cv2.LINE_AA)
    if best is None and aim is not None:                         # mark where the track says it is
        x, y = int(aim[0]), int(aim[1])
        cv2.drawMarker(img, (x, y), (40, 40, 255), cv2.MARKER_SQUARE, 60, 2)
        cv2.putText(img, label + " (track)", (x - 60, y - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 255), 2,
                    cv2.LINE_AA)


def _caption(img, job, rng, what):
    import cv2
    H, W = img.shape[:2]
    cv2.rectangle(img, (0, H - 34), (W, H), (0, 0, 0), -1)
    txt = (f"STORK  {job['cls'].upper()} #{job['track']}   {job['lat']:.6f}, {job['lon']:.6f}   range {rng:.0f} m   "
           f"sim t {job['t']:.1f} s   {dt.datetime.now():%Y-%m-%d %H:%M:%S}   {what}")
    cv2.putText(img, txt, (10, H - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
