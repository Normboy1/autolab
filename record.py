#!/usr/bin/env python3
"""Film every project in the lab. Needs ffmpeg, Google Chrome and Pillow.

    .venv/bin/python record.py                  all of them, one after another
    .venv/bin/python record.py race drive       some of them
    .venv/bin/python record.py --join           put the finished clips into one video

The live demos are started, opened in Chrome without a window, operated and filmed as they run. The others are drawn
from a real run (nav, aerosim) or from saved solver results (aerostudio). Clips go to runs/recordings/.
"""
import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "runs", "recordings")
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
W, H, BAND, FPS = 1280, 720, 64, 30         # the caption goes in a band under the picture, so it hides nothing
ORDER = ["boeing", "city", "race", "matrix", "drive", "aerosim", "flightsim", "nav", "aerostudio", "inference"]


def font(size, bold=False):
    path = "/System/Library/Fonts/HelveticaNeue.ttc"
    return ImageFont.truetype(path, size, index=1 if bold else 0) if os.path.exists(path) else ImageFont.load_default(size)


def band(name, caption):
    im = Image.new("RGB", (W, BAND), "#0c1016")
    d = ImageDraw.Draw(im)
    d.text((24, 18), name, font=font(24, True), fill="#5aa9ff")
    d.text((24 + d.textlength(name, font=font(24, True)) + 22, 20), caption, font=font(21), fill="#e8edf4")
    return im


class Clip:
    def __init__(self, key):
        os.makedirs(OUT, exist_ok=True)
        self.path, self.bands = os.path.join(OUT, f"{ORDER.index(key) + 1:02}-{key}.mp4"), {}
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H + BAND}",
                                   "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
                                   "-movflags", "+faststart", self.path], stdin=subprocess.PIPE)

    def add(self, picture, name, caption):
        if (name, caption) not in self.bands:
            self.bands[name, caption] = band(name, caption)
        im = Image.new("RGB", (W, H + BAND))
        im.paste(picture, (0, 0))
        im.paste(self.bands[name, caption], (0, H))
        self.p.stdin.write(im.tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError(f"ffmpeg failed on {self.path}")
        print("saved", self.path, flush=True)


# ---- filming a web page ----

class Chrome:
    """Chrome without a window, driven over its DevTools connection."""

    def __init__(self):
        from websockets.sync.client import connect
        self.dir = tempfile.mkdtemp(prefix="record-chrome-")
        self.p = subprocess.Popen([CHROME, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={self.dir}", "--use-angle=metal",
                                   "--no-first-run", "--mute-audio", "--hide-scrollbars", f"--window-size={W},{H}", "about:blank"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        port_file, end = os.path.join(self.dir, "DevToolsActivePort"), time.time() + 20
        while not (os.path.exists(port_file) and open(port_file).read().strip()):
            if time.time() > end:
                raise RuntimeError("Chrome did not start")
            time.sleep(0.1)
        port = open(port_file).read().split()[0]
        page = next(t for t in json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json")) if t["type"] == "page")
        self.ws, self.n, self.frames = connect(page["webSocketDebuggerUrl"], max_size=None, legacy=True), 0, []
        self.call("Runtime.enable")
        self.call("Page.enable")
        self.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=1, mobile=False)

    def send(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        return self.n

    def pump(self, seconds):
        """Handle what Chrome sends for a while; returns the first message, or None."""
        try:
            m = json.loads(self.ws.recv(timeout=max(0.001, seconds)))
        except TimeoutError:
            return None
        if m.get("method") == "Page.screencastFrame":
            self.send("Page.screencastFrameAck", sessionId=m["params"]["sessionId"])
            self.frames.append((m["params"]["metadata"]["timestamp"], m["params"]["data"]))
        elif m.get("method") == "Runtime.exceptionThrown":
            print("  page error:", str(m["params"]["exceptionDetails"].get("exception", {}).get("description"))[:300], flush=True)
        return m

    def call(self, method, **params):
        n, end = self.send(method, **params), time.time() + 30
        while time.time() < end:
            m = self.pump(1)
            if m and m.get("id") == n:
                if "error" in m:
                    raise RuntimeError(m["error"])
                return m["result"]
        raise RuntimeError(f"no answer to {method}")

    def js(self, code):
        r = self.call("Runtime.evaluate", expression=f"(async()=>{{{code}}})()", awaitPromise=True, userGesture=True)
        if "exceptionDetails" in r:
            print("  step failed:", str(r["exceptionDetails"].get("exception", {}).get("description"))[:300], flush=True)

    def wait(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.pump(end - time.time())

    def close(self):
        self.ws.close()
        self.p.terminate()
        self.p.wait()
        shutil.rmtree(self.dir, ignore_errors=True)


HELP = """window.click=(s)=>{const e=document.querySelector(s);if(!e)throw new Error('no '+s);e.click()};
window.press=(t)=>{const e=[...document.querySelectorAll('button')].find(b=>b.textContent.trim().startsWith(t));if(!e)throw new Error('no button '+t);e.click()};"""


def film(key, name, server, port, query, steps, seconds, settle=4, cwd=ROOT, helper=None):
    """steps: (time, caption, JavaScript to run then)."""
    url = f"http://127.0.0.1:{port}/"
    log = open(os.path.join(tempfile.gettempdir(), f"record-{key}.log"), "w+")
    started, chrome = [subprocess.Popen([sys.executable, *server], cwd=cwd, stdout=log, stderr=log)], None
    try:
        end = time.time() + 120
        while True:
            try:
                urllib.request.urlopen(url, timeout=2).close()
                break
            except (urllib.error.URLError, OSError):
                if started[0].poll() is not None or time.time() > end:
                    log.seek(0)
                    raise RuntimeError(f"{key} did not start:\n{log.read()[-2000:]}") from None
                time.sleep(0.3)
        chrome = Chrome()
        chrome.call("Page.navigate", url=url + query)
        chrome.wait(settle)
        chrome.js(HELP)
        if helper:
            started.append(subprocess.Popen([sys.executable, *helper], cwd=cwd, stdout=log, stderr=log))
        chrome.frames.clear()
        chrome.call("Page.startScreencast", format="jpeg", quality=90, maxWidth=W, maxHeight=H)
        t0, todo, marks = time.time(), list(steps), []
        while time.time() - t0 < seconds:
            if todo and time.time() - t0 >= todo[0][0]:
                _, caption, code = todo.pop(0)
                marks.append((time.time(), caption))
                if code:
                    chrome.js(code)
            chrome.pump(0.02)
        frames = chrome.frames
    finally:
        if chrome:
            chrome.close()
        for p in started:
            if p.poll() is None:
                p.terminate()
                p.wait()
    if len(frames) < 2:
        raise RuntimeError(f"{key}: the page did not draw")
    print(f"  {key}: {len(frames) / seconds:.0f} different pictures per second", flush=True)
    clip, i, last, picture = Clip(key), 0, None, None
    for k in range(int(seconds * FPS)):
        t = t0 + k / FPS
        while i + 1 < len(frames) and frames[i + 1][0] <= t:
            i += 1
        if i != last:
            picture, last = Image.open(io.BytesIO(base64.b64decode(frames[i][1]))).convert("RGB"), i
        clip.add(picture, name, [c for a, c in marks if a <= max(t, marks[0][0])][-1])
    clip.close()


def boeing():
    film("boeing", "Boeing 767", ["-m", "boeing.app", "--fsw", "boeing/rtos/flight_rtos.py", "--port", "8198"], 8198, "", [
        (0, "An autopilot written in C flies a 767 along a route by itself", ""),
        (7, "The view from the wing", "click('[data-view=wing]')"),
        (13, "Now the left engine fails", "click('[data-view=chase]');await fetch('/api/fault',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:'engine_left',on:true})});click('[data-tab=engines]')"),
        (23, "The autopilot runs as real-time tasks on a simulated FreeRTOS", "click('[data-tab=tasks]')"),
        (29, "We hang the control task: the watchdog takes over and the autopilot switches off", "await fetch('/api/fault',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:'rtos_hang',on:true})})"),
    ], 36, settle=6)


def city():
    film("city", "Self-driving in LA", ["-m", "city.viewer", "--port", "8195"], 8195, "?t=87", [       # a stretch with little waiting at lights
        (0, "A Civic drives itself through simulated downtown Los Angeles", "click('#play')"),
        (10, "What a driver would see", "press('Driver')"),
        (19, "From above", "press('Top')"),
        (27, "Around the car", "press('Orbit')"),
    ], 35, settle=6)


def race():
    film("race", "Racing", ["-m", "motorsport.app", "--track", "Suzuka", "--port", "8199"], 8199, "", [
        (0, "Eight self-driving cars race at Suzuka, filmed by an automatic TV director", ""),
        (13, "On board: the planned path, green to speed up and red to brake", "press('Onboard')"),
        (23, "It starts to rain. The cars must feel the grip change for themselves", "click('#rain')"),
        (31, "From the helicopter", "press('Helicopter')"),
    ], 38, settle=8)


def matrix():
    film("matrix", "Matrix", ["-m", "matrix.server", "--port", "8190"], 8190, "", [
        (0, "A command center for a fleet of drones over a 6 x 6 km valley", ""),
        (6, "Blue squad: form a V", "click('[data-s=v]')"),
        (17, "Change to a diamond", "click('[data-s=diamond]')"),
        (27, "Combat on: blue against red", "click('#combatBtn')"),
    ], 44, settle=8)


def drive():
    film("drive", "Car safety controller", ["-m", "drive.app", "--port", "8197"], 8197, "?theme=dark", [
        (0, "The in-car screen, with C safety software deciding what the computer may do", ""),
        (3, "Hold the brake and press start: the car drives its route", "click('[data-do=start]')"),
        (14, "A person walks out in front of the car", "click('[data-do=person]')"),
        (28, "The lidar fails", "click('[data-t=lidar]')"),
    ], 36)


def flightsim():
    film("flightsim", "flightsim", ["-m", "flightsim", "world", "worlds/demo.toml", "--port", "8180"], 8180, "", [
        (0, "Three simulated drones, flown by an outside program over the network", "click('[data-cam=orbit]')"),
        (16, "Following one of them", "click('[data-cam=follow]')"),
        (25, "The map", "click('[data-cam=top]')"),
    ], 34, settle=5, cwd=os.path.join(ROOT, "dronesim-dashboard"),
        helper=["examples/world_client/swarm.py", "--url", "http://127.0.0.1:8180", "--laps", "2"])


# ---- drawn from real runs and results ----

def from_video(key, path, parts):
    """parts: (start in the source, seconds, name, caption)."""
    clip = Clip(key)
    for start, seconds, name, caption in parts:
        p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-ss", str(start), "-t", str(seconds), "-i", path, "-vf",
                              f"fps={FPS},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        while len(b := p.stdout.read(W * H * 3)) == W * H * 3:
            clip.add(Image.frombytes("RGB", (W, H), b), name, caption)
        p.wait()
    clip.close()


def aerosim():
    lab, path = os.path.join(ROOT, "aerosim-lab"), os.path.join(tempfile.mkdtemp(prefix="record-race-"), "race.mp4")
    spec = os.path.join(os.path.dirname(path), "mpc.json")
    with open(spec, "w") as f:                  # untuned, the default 10 m/s hits a gate; 9 m/s finishes
        json.dump({"controller": "mpc", "params": {"v_max": 9.0, "a_lat": 8.0}}, f)
    r = subprocess.run([sys.executable, "tools/race_video.py", f"controller:{spec}", "--out", path], cwd=lab, check=True,
                       env={**os.environ, "PYTHONPATH": "python"}, stdout=subprocess.PIPE, text=True)
    print(r.stdout, flush=True)
    if "FINISHED" not in r.stdout:
        raise RuntimeError("the drone did not finish the race")
    from_video("aerosim", path, [(0, 60, "Drone racing", "Model predictive control flies 14 gates, limited to 9 m/s")])
    shutil.rmtree(os.path.dirname(path))


def inference():
    d = os.path.join(ROOT, "runs", "inference", "recordings")
    if not os.path.exists(os.path.join(d, "4-scheduler.mp4")):
        subprocess.run([sys.executable, "-m", "inference.record"], cwd=ROOT, check=True)
    from_video("inference", os.path.join(d, "all-parts.mp4"), [(0, 120, "LLM serving", "A language-model server built from scratch, in five parts")])


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"text.color": "#e8edf4", "axes.labelcolor": "#a9b4c2", "xtick.color": "#a9b4c2", "ytick.color": "#a9b4c2",
                         "axes.edgecolor": "#3a4452", "axes.facecolor": "#141a23", "figure.facecolor": "#10141b", "font.size": 12})
    return plt, plt.figure(figsize=(W / 100, H / 100), dpi=100)


def picture(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def nav():
    from matrix.world import World
    from nav.baselines import AirspeedDR, InsOnly
    from nav.harness import Run, errors
    off, length, warp = 60.0, 420.0, 18
    world = World()
    run = Run(world, seed=1, gps_off_at=off, duration=length, camera=False)
    guesses = [(run.add(InsOnly()).name, "Motion sensors only", "#ff6b6b"), (run.add(AirspeedDR()).name, "Airspeed and compass", "#ffa94d")]
    r = run.go()
    if r["crashed"]:
        raise RuntimeError("the aircraft crashed")
    t, p = r["t"], r["p"]
    plt, fig = figure()
    ax, ex = fig.add_axes([0.05, 0.09, 0.50, 0.84]), fig.add_axes([0.64, 0.13, 0.33, 0.72])
    g = np.linspace(-3000, 3000, 150)
    ground = np.array([[world.ground(n, e) for e in g] for n in g])
    ax.imshow(ground, extent=(-3, 3, -3, 3), origin="lower", cmap="gray", alpha=0.45)
    ax.set(xlim=(-3, 3), ylim=(-3, 3), xlabel="km east", ylabel="km north")
    ex.set(xlim=(0, length), ylim=(1, 20000), yscale="log", xlabel="seconds", ylabel="metres")
    ex.set_title("Distance from the true position", fontsize=13)
    ex.axvline(off, color="#8b98a9", ls="--", lw=1)
    lines = [(ax.plot([], [], color="white", lw=2.5, label="True path")[0], ax.plot([], [], "o", color="white", ms=8)[0], None, p, None)]
    for key, label, color in guesses:
        lines.append((ax.plot([], [], color=color, lw=2, label=label)[0], ax.plot([], [], "o", color=color, ms=8)[0],
                      ex.plot([], [], color=color, lw=2)[0], r["tracks"][key]["p"], errors(r, key)[1]))
    ax.legend(loc="lower left", facecolor="#141a23", edgecolor="#3a4452", labelcolor="#e8edf4")
    words = fig.text(0.64, 0.93, "", fontsize=16)
    clip = Clip("nav")
    for f in range(int((t[-1] / warp + 3) * FPS)):
        now = min(t[-1], f / FPS * warp)
        if f % 2 == 0:
            i = max(1, int(np.searchsorted(t, now)))
            for track, dot, err, q, e in lines:
                track.set_data(q[:i, 1] / 1000, q[:i, 0] / 1000)
                dot.set_data([q[i - 1, 1] / 1000], [q[i - 1, 0] / 1000])
                if err:
                    err.set_data(t[:i], np.maximum(1, e[:i]))
            words.set_text(f"{now:3.0f} s   GPS {'working' if now < off else 'lost'}")
            words.set_color("#51cf80" if now < off else "#ff6b6b")
            im = picture(fig)
        clip.add(im, "Navigation without GPS", f"How fast do today's fallbacks get lost? ({warp}x speed)")
    clip.close()
    plt.close(fig)


def read_foam(path):
    """The first list in an OpenFOAM text file, as numbers."""
    with open(path) as f:
        s = f.read()
    a = s.index("\n(\n") + 3
    return np.array(s[a:s.index("\n)\n", a)].replace("(", " ").replace(")", " ").split(), float)


def aerostudio():
    from scipy.interpolate import LinearNDInterpolator
    from scipy.ndimage import map_coordinates
    base, cases = os.path.join(ROOT, "runs", "aerostudio"), {}
    for d in os.listdir(base):
        prov = os.path.join(base, d, "provenance.json")
        if os.path.exists(prov):
            v = json.load(open(prov))
            if v["case"]["label"].endswith("[tmr]"):
                cases[v["case"]["spec"]["alpha"]] = (os.path.join(base, d, "case"), v["results"])
    if not cases:
        raise RuntimeError("no saved flow solutions: first run  .venv/bin/python -m aerostudio validate m1")
    nx, ny = 640, 360
    x, y = np.linspace(-0.6, 1.8, nx), np.linspace(-0.675, 0.675, ny)
    X, Y = np.meshgrid(x, y)
    half = 0.594689181 * (0.298222773 * np.sqrt(np.clip(X, 0, 1)) - 0.127125232 * X - 0.357907906 * X**2 + 0.291984971 * X**3 - 0.105174606 * X**4)
    wing = (X >= 0) & (X <= 1) & (np.abs(Y) <= half)
    plt, fig = figure()
    ax = fig.add_axes([0, 0, 1, 1])
    clip, rng, caption = Clip("aerostudio"), np.random.default_rng(0), "Computed airflow over a NACA 0012 wing section, from saved CFD solutions"
    for alpha in sorted(cases):
        case, res = cases[alpha]
        mesh = os.path.join(case, "constant", "polyMesh")
        pts = read_foam(os.path.join(mesh, "points")).reshape(-1, 3)
        faces = read_foam(os.path.join(mesh, "faces")).reshape(-1, 5)[:, 1:].astype(int)
        owner, nb = (read_foam(os.path.join(mesh, k)).astype(int) for k in ("owner", "neighbour"))
        mid, n = pts[faces].mean(1), owner.max() + 1
        total, count = np.zeros((n, 3)), np.zeros(n)
        for cells, m in ((owner, mid), (nb, mid[:len(nb)])):
            np.add.at(total, cells, m)
            np.add.at(count, cells, 1)
        c = (total / count[:, None])[:, :2]
        U = read_foam(os.path.join(case, "8000", "U")).reshape(-1, 3)[:, :2]
        near = (np.abs(c[:, 0] - 0.6) < 2) & (np.abs(c[:, 1]) < 1.5)
        F = np.nan_to_num(LinearNDInterpolator(c[near], U[near])(X, Y))
        F[wing] = 0
        speed = np.where(wing, np.nan, np.hypot(F[..., 0], F[..., 1]))
        ax.clear()
        ax.set_axis_off()
        ax.imshow(speed, extent=(x[0], x[-1], y[0], y[-1]), origin="lower", cmap="turbo", vmin=0, vmax=1.9, interpolation="bilinear")
        s = np.linspace(0, 1, 300)
        h = 0.594689181 * (0.298222773 * np.sqrt(s) - 0.127125232 * s - 0.357907906 * s**2 + 0.291984971 * s**3 - 0.105174606 * s**4)
        ax.fill_between(s, -h, h, color="#10141b", zorder=5)
        ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
        ax.text(-0.56, 0.60, f"Angle of attack {alpha:.0f}°     lift {res['cl']:.3f}     drag {res['cd']:.4f}", fontsize=19, color="white", zorder=6,
                bbox=dict(facecolor="#10141b", edgecolor="none", alpha=0.75, pad=8))
        ax.text(-0.56, -0.64, "Colour: air speed, blue slow and red fast. White: air carried along by the computed average flow", fontsize=12, color="white",
                zorder=6, bbox=dict(facecolor="#10141b", edgecolor="none", alpha=0.75, pad=6))
        P = np.c_[rng.uniform(x[0], x[-1], 900), rng.uniform(y[0], y[-1], 900)]
        tail = np.repeat(P[:, None], 9, 1)
        from matplotlib.collections import LineCollection
        lc = LineCollection(tail, colors="white", linewidths=0.9, alpha=0.75, zorder=4)
        ax.add_collection(lc)

        def flow(q):
            at = [(q[:, 1] - y[0]) / (y[1] - y[0]), (q[:, 0] - x[0]) / (x[1] - x[0])]
            return np.c_[map_coordinates(F[..., 0], at, order=1), map_coordinates(F[..., 1], at, order=1)]
        for f in range(7 * FPS):
            if f % 2 == 0:
                P = P + 0.014 * flow(P + 0.007 * flow(P))
                tail = np.concatenate((P[:, None], tail[:, :-1]), 1)
                lost = (P[:, 0] > x[-1]) | (P[:, 1] > y[-1]) | (P[:, 1] < y[0]) | (rng.random(len(P)) < 0.004) | (np.hypot(*flow(P).T) < 0.02)
                P[lost] = np.c_[rng.uniform(x[0], x[-1], lost.sum()), rng.uniform(y[0], y[-1], lost.sum())]
                tail[lost] = P[lost][:, None]
                lc.set_segments(tail)
                im = picture(fig)
            clip.add(im, "AeroStudio", caption)
    clip.close()
    plt.close(fig)


def join():
    clips = [p for k in ORDER if os.path.exists(p := os.path.join(OUT, f"{ORDER.index(k) + 1:02}-{k}.mp4"))]
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.writelines(f"file '{p}'\n" for p in clips)
        f.flush()
        path = os.path.join(OUT, "autolab.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f.name, "-c", "copy",
                        "-movflags", "+faststart", path], check=True)
    print("saved", path, f"({len(clips)} clips)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="project", help=", ".join(ORDER))
    ap.add_argument("--join", action="store_true")
    a = ap.parse_args()
    if bad := set(a.names) - set(ORDER):
        ap.error(f"unknown: {', '.join(bad)}. Choose from: {', '.join(ORDER)}")
    os.chdir(ROOT)
    for k in a.names or ([] if a.join else ORDER):
        globals()[k]()
    if a.join or not a.names:
        join()


if __name__ == "__main__":
    main()
