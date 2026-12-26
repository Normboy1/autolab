"""Record a short video of each part of the project. Needs ffmpeg and Pillow.

    .venv/bin/python -m inference.record

First it runs each part for real and notes when everything happened, one part at a time so they do not slow each other
down. Then it draws the videos from those times. A video that plays slower than reality says so on screen.
"""
import http.client
import json
import os
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from http.server import ThreadingHTTPServer

from PIL import Image, ImageDraw, ImageFont

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "inference", "recordings")
W, H, FPS = 1280, 720, 30
BG, PANEL, TEXT, DIM = "#10141b", "#1a212c", "#e8edf4", "#8b98a9"
BLUE, ORANGE, GREEN, RED = "#5aa9ff", "#ffa94d", "#51cf80", "#ff6b6b"
COLORS = ["#5aa9ff", "#ffa94d", "#51cf80", "#c792ea", "#f783ac", "#4dd4c6", "#ffd43b", "#9aa8ff"]


def font(size, bold=False):
    for path in ("/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size, index=1 if bold and path.endswith("ttc") else 0)
    return ImageFont.load_default(size)


F = {s: font(s) for s in (16, 18, 20, 24)} | {"title": font(32, True), "big": font(40, True)}


def wrap(text, width):
    lines = []
    for part in text.split("\n"):
        line = ""
        for word in part.split(" "):
            if len(line) + len(word) + 1 > width and line:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}" if line else word
        lines.append(line)
    return lines


# ---- 1. run everything for real ----

def median_run(name, runs):
    """Single runs vary with the GPU's clock speed, so show a typical one."""
    runs = sorted(runs, key=lambda times: times[-1])
    print(f"  {name:14} seconds:", *(f"{r[-1]:.2f}" for r in runs), flush=True)
    return runs[len(runs) // 2]


def capture():
    from . import model as M
    from .bench import requests, warm_up
    from .engine import Engine, Request, generate_without_cache
    from .server import Service, handler
    tok, data = M.load_tokenizer(), {}
    data["sizing"] = subprocess.check_output([sys.executable, "-m", "inference.sizing"], text=True).replace("bandwidth; ", "bandwidth;\n").rstrip().split("\n")

    m = M.load(16, 512)
    warm_up(m)
    prompt = tok.encode(M.chat("Why is the sky blue?")).ids
    slows, fasts = [], []
    for _ in range(4):                      # the first run only compiles the shapes
        ids, slow, t0 = list(prompt), [], time.perf_counter()
        for _ in range(160):
            ids += generate_without_cache(m, ids, 1)
            slow.append(time.perf_counter() - t0)
        e, t0 = Engine(m), time.perf_counter()
        r = e.submit(Request(prompt, 160, ignore_eos=True))
        e.run()
        slows.append(slow)
        fasts.append([t - t0 for t in r.times])
    slow, fast = median_run("without cache", slows[1:]), median_run("with cache", fasts[1:])
    data["cache"] = {"same": r.out == ids[len(prompt):], "runs": [
        {"name": n, "times": t, "text": [tok.decode(o[:i + 1]) for i in range(160)]}
        for n, t, o in (("Without KV cache", slow, ids[len(prompt):]), ("With KV cache", fast, r.out))]}

    data["batch"] = []
    for n in (1, 4, 16):
        runs = []
        for _ in range(4):
            e = Engine(m)
            rs = [e.submit(Request(prompt, 128, ignore_eos=True)) for _ in range(n)]
            e.run()
            start = max(r.times[0] for r in rs)
            runs.append(sorted(t - start for r in rs for t in r.times if t > start))
        data["batch"].append({"n": n, "times": median_run(f"batch {n}", runs[1:])})

    small = M.load(8, 512)
    warm_up(small)
    data["schedule"] = []
    for policy in ("static", "continuous"):
        rng, rs, at = random.Random(7), requests(48), []
        for _ in rs:
            at.append((at[-1] if at else 0) + rng.expovariate(8))
        e, slot, i, t0 = Engine(small, policy), {}, 0, time.perf_counter()
        while i < len(rs) or e.busy:
            now = time.perf_counter() - t0
            while i < len(rs) and at[i] <= now:
                rs[i].arrived = t0 + at[i]
                e.submit(rs[i])
                i += 1
            if not e.busy:
                time.sleep(0.0005)
                continue
            e.step()
            for s, r in enumerate(e.running):
                if r and id(r) not in slot:
                    slot[id(r)] = s
        data["schedule"].append({"policy": policy, "jobs": [
            {"slot": slot[id(r)], "arrived": a, "first": r.times[0] - t0, "end": r.times[-1] - t0} for r, a in zip(rs, at)]})

    two = M.load(2, 1024)
    warm = Engine(two)
    for _ in range(2):
        for _ in range(2):
            warm.submit(Request(prompt, 260, ignore_eos=True))
        warm.run()
    service = Service(Engine(two, max_waiting=2))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(service, lambda s: tok.encode(M.chat(s)).ids, tok.decode))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    asks = ["Tell me a long story about a train.", "Explain how rain forms, in detail.", "Why is the sky blue?",
            "Describe the planet Mars.", "What is a black hole?"]
    clients = [{"ask": q, "sent": 0.1 + 0.1 * k, "events": [], "status": None, "ended": None} for k, q in enumerate(asks)]
    t0 = time.perf_counter()

    def client(k, c):
        time.sleep(max(0, t0 + c["sent"] - time.perf_counter()))
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
        conn.request("POST", "/generate", json.dumps({"prompt": c["ask"], "max_tokens": 220}))
        r = conn.getresponse()
        c["status"], c["answered"] = r.status, time.perf_counter() - t0
        while r.status == 200 and (line := r.readline()):
            now = time.perf_counter() - t0
            if line.startswith(b"data: "):
                body = json.loads(line[6:])
                if body.get("done"):
                    break
                c["events"].append((now, body.get("text", "")))
            if k == 0 and now > 0.9:        # this user closes the page
                c["left"] = True
                break
        c["ended"] = time.perf_counter() - t0
        r.close()
        conn.close()
    threads = [threading.Thread(target=client, args=(k, c)) for k, c in enumerate(clients)]
    [t.start() for t in threads]
    metrics = []
    while any(t.is_alive() for t in threads):
        metrics.append((time.perf_counter() - t0, service.metrics()))
        time.sleep(0.02)
    time.sleep(0.2)
    metrics.append((time.perf_counter() - t0, service.metrics()))
    server.shutdown()
    data["server"] = {"clients": clients, "metrics": metrics}
    return data


# ---- 2. draw it ----

def draw_sizing(d, t, data):
    lines = ["$ python -m inference.sizing", ""] + data
    for i, line in enumerate(lines[:1 + int(t * 1.8)]):
        d.text((50, 190 + i * 38), line, font=F[20], fill=GREEN if i == 0 else BLUE if line.startswith("model") else TEXT)
    if t > 6.5:
        d.text((50, 560), "KV per token = 2 x layers x KV heads x head size x 2 bytes", font=F[20], fill=ORANGE)
        d.text((50, 595), "8B:  2 x 32 x 8 x 128 x 2 = 128 K        70B: 2 x 80 x 8 x 128 x 2 = 320 K", font=F[20], fill=ORANGE)


def draw_cache(d, t, data):
    for k, (r, color) in enumerate(zip(data["runs"], (ORANGE, BLUE))):
        x, n = 40 + k * 610, sum(a <= t for a in r["times"])
        d.rounded_rectangle((x, 150, x + 590, 675), 12, fill=PANEL)
        d.text((x + 24, 168), r["name"], font=F[24], fill=color)
        done = n == len(r["times"])
        d.text((x + 24, 204), f"{n:3} tokens   {min(t, r['times'][-1]):5.2f} s" + ("   done" if done else ""), font=F[20], fill=GREEN if done else DIM)
        d.rectangle((x + 24, 240, x + 24 + 542 * n / len(r["times"]), 246), fill=color)
        for i, line in enumerate(wrap(r["text"][n - 1] if n else "", 48)[-17:]):
            d.text((x + 24, 262 + i * 24), line, font=F[18], fill=TEXT)


def draw_batch(d, t, data):
    for k, (r, color) in enumerate(zip(data, (ORANGE, BLUE, GREEN))):
        y, n, end = 160 + k * 175, sum(a <= t for a in r["times"]), r["times"][-1]
        d.rounded_rectangle((40, y, W - 40, y + 158), 12, fill=PANEL)
        d.text((64, y + 14), f"{r['n']} request{'s' * (r['n'] > 1)} at once", font=F[24], fill=color)
        d.text((400, y + 16), f"{n:5} tokens in {min(t, end):4.2f} s", font=F[20], fill=TEXT)
        if t >= end:
            d.text((800, y + 16), f"{n / end:5.0f} tokens/s, {end / (n / r['n']) * 1e3:.1f} ms each", font=F[20], fill=GREEN)
        for i in range(n):          # one square per token
            d.rectangle((64 + i // 16 * 9, y + 56 + i % 16 * 5.8, 70 + i // 16 * 9, y + 60 + i % 16 * 5.8), fill=color)


def draw_schedule(d, t, data):
    end = max(j["end"] for r in data for j in r["jobs"])
    sx = 1060 / end
    for k, r in enumerate(data):
        y = 150 + k * 272
        d.rounded_rectangle((40, y, W - 40, y + 260), 12, fill=PANEL)
        waiting = sum(j["arrived"] <= t < j["first"] for j in r["jobs"])
        waits = sorted(j["first"] - j["arrived"] for j in r["jobs"] if j["first"] <= t)
        d.text((60, y + 10), f"{r['policy'].capitalize()} batching", font=F[24], fill=ORANGE if k == 0 else BLUE)
        d.text((400, y + 13), f"waiting: {waiting:2}", font=F[20], fill=RED if waiting else DIM)
        if waits:
            d.text((600, y + 13), f"median wait for first token: {waits[(len(waits) - 1) // 2] * 1e3:5.0f} ms", font=F[20], fill=TEXT)
        for s in range(8):
            d.text((60, y + 50 + s * 25), f"slot {s + 1}", font=F[16], fill=DIM)
            d.rectangle((150, y + 50 + s * 25, 150 + 1060, y + 70 + s * 25), fill="#141a23")
        for i, j in enumerate(r["jobs"]):
            if j["first"] <= t:
                yy = y + 50 + j["slot"] * 25
                d.rectangle((150 + j["first"] * sx, yy, max(152 + j["first"] * sx, 150 + min(t, j["end"]) * sx - 1), yy + 20), fill=COLORS[i % 8])
        x = 150 + min(t, end) * sx
        d.line((x, y + 46, x, y + 252), fill=TEXT, width=2)


def draw_server(d, t, data):
    for k, c in enumerate(data["clients"]):
        x, y = 40 + k % 3 * 405, 150 + k // 3 * 268
        d.rounded_rectangle((x, y, x + 390, y + 256), 12, fill=PANEL)
        if t < c["sent"]:
            continue
        first = c["events"][0][0] if c["events"] else None
        if c["status"] != 200:
            state = ("429 busy, try again later", RED) if t >= c["answered"] else ("sending", DIM)
        elif t < first:
            state = ("waiting for a slot", ORANGE)
        elif t < c["ended"]:
            state = ("streaming", BLUE)
        else:
            state = ("user left: slot freed", RED) if c.get("left") else ("done", GREEN)
        d.text((x + 16, y + 12), f"User {k + 1}", font=F[20], fill=TEXT)
        d.text((x + 110, y + 14), state[0], font=F[18], fill=state[1])
        d.text((x + 16, y + 42), c["ask"], font=F[16], fill=DIM)
        text = "".join(s for a, s in c["events"] if a <= t)
        for i, line in enumerate(wrap(text, 36)[-8:]):
            d.text((x + 16, y + 70 + i * 22), line, font=F[16], fill=TEXT)
    m = [b for a, b in data["metrics"] if a <= t]
    x, y = 850, 418
    d.text((x + 16, y + 12), "GET /metrics", font=F[20], fill=GREEN)
    for i, key in enumerate(("running", "waiting", "finished", "rejected", "cancelled")):
        d.text((x + 16, y + 50 + i * 34), f"{key:10} {m[-1][key] if m else 0}", font=F[24], fill=TEXT)


def scenes(data):
    c, s = data["cache"]["runs"], data["schedule"]
    n = len(s[0]["jobs"])
    same = "Both give exactly the same answer." if data["cache"]["same"] else "The answers differ slightly from GPU rounding."
    return [  # file, title, explanation, how many times slower than real, real seconds, draw, data
        ("1-sizing", "1. Sizing: will it fit?", "Memory and speed limits worked out before renting a GPU", 1, 9, draw_sizing, data["sizing"]),
        ("2-kv-cache", "2. KV cache: do not re-read the whole text for every token", same, 2, max(r["times"][-1] for r in c), draw_cache, data["cache"]),
        ("3-batching", "3. Batching: share each step of the GPU", "One square is one token. Sixteen requests share each step, so far more tokens come out in total", 5,
         max(r["times"][-1] for r in data["batch"]), draw_batch, data["batch"]),
        ("4-scheduler", "4. Scheduler: who runs next?", f"The same {n} requests, 8 slots. Static waits for the whole batch; continuous refills a slot at once", 1,
         max(j["end"] for r in s for j in r["jobs"]), draw_schedule, s),
        ("5-server", "5. Server: streaming to real HTTP clients", "2 slots, 2 places in line. User 1 leaves early, user 5 is turned away", 3,
         data["server"]["metrics"][-1][0], draw_server, data["server"]),
    ]


def render(scene):
    name, title, note, slower, seconds, draw, data = scene
    path = os.path.join(OUT, name + ".mp4")
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-threads", "2", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                         stdin=subprocess.PIPE)
    speed = "real time" if slower == 1 else f"slowed down {slower}x"
    for f in range(int((seconds * slower + 3.5) * FPS)):        # hold the start for 1 s and the end for 2.5 s
        t = min(seconds, max(0, f / FPS - 1) / slower)
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((40, 30), title, font=F["title"], fill=TEXT)
        d.text((40, 82), note, font=F[18], fill=DIM)
        if name != "1-sizing":
            d.text((40, 112), f"{t:5.2f} s, {speed}", font=F[18], fill=DIM)
        draw(d, t, data)
        p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f"ffmpeg failed on {path}")
    return path


def main():
    os.makedirs(OUT, exist_ok=True)
    print("running each part for real", flush=True)
    data = capture()
    with open(os.path.join(OUT, "data.json"), "w") as f:
        json.dump(data, f)
    print("drawing", flush=True)
    with ProcessPoolExecutor(5) as pool:
        paths = list(pool.map(render, scenes(data)))
    with open(os.path.join(OUT, "list.txt"), "w") as f:
        f.writelines(f"file '{p}'\n" for p in paths)
    everything = os.path.join(OUT, "all-parts.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f.name, "-c", "copy",
                    "-movflags", "+faststart", everything], check=True)
    print(*paths, everything, sep="\n")


if __name__ == "__main__":
    main()
