"""A neural network that stands in for the panel method: NACA 4-digit section and angle in, surface flow and lift out.

    .venv/bin/python -m aerostudio.surrogate train               # about a minute; needs torch
    .venv/bin/python -m aerostudio.surrogate predict 2412 4
    .venv/bin/python -m aerostudio.surrogate bench               # speed against the panel method
    .venv/bin/python -m aerostudio.surrogate compare             # against saved solutions of the full airflow solver
    .venv/bin/python -m aerostudio.surrogate serve               # curl 'localhost:8101/predict?airfoil=2412&alpha=4'

Potential flow is linear in the free stream, so the surface speed at any angle is exactly
    vt(alpha) = cos(alpha) * vt(0 deg) + sin(alpha) * vt(90 deg).
The network only learns those two curves from the shape; the angle is handled by the formula. Lift follows from the
circulation, the sum of vt along the surface. Like the panel method it copies: no viscosity, so no drag and no stall.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .aero.panel2d import PanelSolver
from .geometry.airfoils import naca4

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "data", "surrogate_naca4.npz")
PANELS = 300
ANGLES = np.arange(-4.0, 12.5, 1.0)
CAMBER, PLACE, THICK = (0, 6), (2, 6), (6, 21)          # the trained range of the digits
MAX_CL, MAX_CP_RMS = 0.01, 0.02                          # V-SUR-1, fixed before the first training run


def codes():
    """Every NACA 4-digit section in the trained range (without camber, its place means nothing)."""
    return [f"00{t:02}" for t in range(THICK[0], THICK[1] + 1)] + [
        f"{m}{p}{t:02}" for m in range(1, CAMBER[1] + 1) for p in range(PLACE[0], PLACE[1] + 1) for t in range(THICK[0], THICK[1] + 1)]


def margin():
    """Sections just outside the range, for training only: without them the range's own corners are guesses."""
    return [f"00{t:02}" for t in (THICK[0] - 1, THICK[1] + 1)] + [
        f"{m}{p}{t:02}" for m in range(1, CAMBER[1] + 2) for p in range(PLACE[0], PLACE[1] + 1) for t in range(THICK[0] - 1, THICK[1] + 2)
        if m > CAMBER[1] or not THICK[0] <= t <= THICK[1]]


def split(seed=10):                                       # (seeds 0 to 3 were used to develop it)
    """Whole sections are held out, not single angles: an angle of a known section would be too easy a question."""
    c = np.array(codes())
    np.random.default_rng(seed).shuffle(c)
    n = len(c) // 5
    return np.r_[c[2 * n:], margin()], c[n:2 * n], c[:n]                   # train, validation, test


def features(code):
    m, p, t = int(code[0]), int(code[1]), int(code[2:])
    return np.array([m / 3 - 1, m * p / 12 - 1, (t - 13.5) / 7.5], np.float32)


def check(code, alpha):
    """Refuse what the network has not been trained for: outside its range it is wrong without looking wrong."""
    if len(code) != 4 or not (code.isascii() and code.isdigit()):
        raise ValueError("airfoil must be four digits, such as 2412")
    m, p, t = int(code[0]), int(code[1]), int(code[2:])
    if m > CAMBER[1] or not THICK[0] <= t <= THICK[1] or (m and not PLACE[0] <= p <= PLACE[1]) or (not m and p):
        raise ValueError(f"NACA {code} is outside the trained range")
    if not ANGLES[0] <= alpha <= ANGLES[-1]:              # also refuses NaN
        raise ValueError(f"angle must be {ANGLES[0]:.0f} to {ANGLES[-1]:.0f} degrees")


def curves(code):
    """The truth: surface speed from the panel method at 0 and at 90 degrees."""
    s = PanelSolver(naca4(code, PANELS))
    return np.stack([s.solve(0.0).vt, s.solve(90.0).vt])


def mix(c, alpha_deg):
    a = np.radians(alpha_deg)
    return np.cos(a) * c[..., 0, :] + np.sin(a) * c[..., 1, :]


def lift(code, vt):
    """From the circulation (Kutta-Joukowski)."""
    return 2 * np.sum(vt * np.hypot(*np.diff(naca4(code, PANELS), axis=0).T), axis=-1)


class Surrogate:
    """Runs the trained network with numpy alone."""

    def __init__(self, path=WEIGHTS):
        with np.load(path) as f:
            self.w = {k: f[k] for k in f.files}
        self.layers = sum(k.startswith("W") for k in self.w)

    def curves(self, code):
        x = features(code)
        for i in range(self.layers):
            x = self.w[f"W{i}"] @ x + self.w[f"b{i}"]
            if i < self.layers - 1:
                x = np.tanh(x)
        return x.reshape(2, PANELS) * self.w["scale"] + self.w["mean"]

    def predict(self, code, alpha):
        check(code, alpha)
        vt = mix(self.curves(code), alpha)
        return dict(airfoil=code, alpha_deg=alpha, cl=float(lift(code, vt)), cp_min=float((1 - vt**2).min())), 1 - vt**2


def score(predicted, true, names):
    """Errors over whole held-out sections at every angle. predicted, true: [section, angle, panel] surface speed."""
    dcl = np.array([lift(c, p) - lift(c, t) for c, p, t in zip(names, predicted, true)])
    dcp = (1 - predicted**2) - (1 - true**2)
    rms = np.sqrt((dcp**2).mean(-1))
    return dict(cl_max=float(np.abs(dcl).max()), cl_mean=float(np.abs(dcl).mean()), cp_rms=float(np.sqrt((dcp**2).mean())),
                cp_rms_worst=float(rms.max()), worst=str(names[int(np.unravel_index(np.abs(dcl).argmax(), dcl.shape)[0])]))


def fit(kind, X, Y, Xv, Yv, steps, seed=0):
    """kind "physics": shape -> two curves. "plain": shape and angle -> surface speed, with no help."""
    import torch
    torch.manual_seed(seed)
    ang = np.radians(ANGLES)
    at = lambda C: np.stack([mix(C, a) for a in ANGLES], 1)                                         # noqa: E731
    if kind == "plain":
        grid = lambda F: np.concatenate([np.repeat(F, len(ang), 0), np.tile(ANGLES[:, None] / 8 - 0.5, (len(F), 1))], 1)  # noqa: E731
        X, Xv, Y, Yv = grid(X), grid(Xv), at(Y).reshape(-1, PANELS), at(Yv).reshape(-1, PANELS)
    mean, scale = Y.mean(0), Y.std(0).mean(-1, keepdims=True) if kind == "physics" else Y.std()
    T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)                                  # noqa: E731
    out = Y[0].size
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 128), torch.nn.Tanh(), torch.nn.Linear(128, 128), torch.nn.Tanh(),
                              torch.nn.Linear(128, out))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 1e-5)
    x, xv, y, yv, mu, sc = T(X), T(Xv), T(Y), T(Yv), T(mean), T(scale)
    trig = T(np.stack([np.cos(ang), np.sin(ang)]))
    # judge the physics network by what it is for: the speed at the real angles, not the curves themselves
    view = (lambda d: torch.einsum("ncp,ca->nap", d, trig)) if kind == "physics" else (lambda d: d)
    run = lambda q: net(q).reshape(-1, *Y.shape[1:]) * sc + mu                                      # noqa: E731
    best, keep = math.inf, None
    for k in range(steps):
        opt.zero_grad()
        i = torch.arange(len(x)) if kind == "physics" else torch.randint(len(x), (1024,))
        (view(run(x[i]) - y[i])**2).mean().backward()
        opt.step()
        plan.step()
        if k % 50 == 49:
            with torch.no_grad():
                v = float((view(run(xv) - yv)**2).mean())
            if v < best:                                                    # chosen on validation, never on test
                best, keep = v, {n: p.detach().clone() for n, p in net.state_dict().items()}
    net.load_state_dict(keep)
    w = {f"{a}{i}": getattr(net[2 * i], n).detach().numpy() for i in range(3) for a, n in (("W", "weight"), ("b", "bias"))}

    def predict(F):
        with torch.no_grad():
            if kind == "plain":
                return run(T(grid(F))).numpy().reshape(len(F), len(ang), PANELS)
            return at(run(T(F)).numpy())
    return w | dict(mean=mean.astype(np.float32), scale=np.float32(scale)), predict


def train(steps=6000):
    names = split()
    t0 = time.perf_counter()
    with ProcessPoolExecutor(6) as pool:
        C = [np.stack(list(pool.map(curves, n, chunksize=8))) for n in names]
    F = [np.stack([features(c) for c in n]) for n in names]
    print(f"{sum(map(len, names))} sections solved with the panel method in {time.perf_counter() - t0:.0f} s: "
          f"{len(names[0])} to train, {len(names[1])} to choose, {len(names[2])} to test", flush=True)
    truth, report = np.stack([mix(C[2], a) for a in ANGLES], 1), {}
    for kind in ("plain", "physics"):
        t0 = time.perf_counter()
        w, predict = fit(kind, F[0], C[0], F[1], C[1], steps)
        r = report[kind] = score(predict(F[2]), truth, names[2])
        print(f"{kind:8} lift error: mean {r['cl_mean']:.4f}, worst {r['cl_max']:.4f} (NACA {r['worst']});  pressure error: "
              f"RMS {r['cp_rms']:.4f}, worst case {r['cp_rms_worst']:.4f}   [{time.perf_counter() - t0:.0f} s]", flush=True)
    ok = r["cl_max"] < MAX_CL and r["cp_rms"] < MAX_CP_RMS
    print(f"V-SUR-1 {'PASS' if ok else 'FAIL'}: worst lift error < {MAX_CL}, pressure RMS < {MAX_CP_RMS}")
    os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)
    np.savez_compressed(WEIGHTS, **w)
    return report


def compare():
    """Against the saved airflow solutions with viscosity (NACA 0012, Re 6 million)."""
    from .catalog import Catalog
    s, base = Surrogate(), Catalog().dir
    print("NACA 0012   network   full solver   difference")
    for d in sorted(os.listdir(base)):
        f = os.path.join(base, d, "provenance.json")
        if os.path.exists(f):
            v = json.load(open(f))
            if v["case"]["label"].endswith("[tmr]"):
                a, cl = v["case"]["spec"]["alpha"], v["results"]["cl"]
                mine = s.predict("0012", a)[0]["cl"]
                print(f"{a:6.0f} deg{mine:10.3f}{cl:14.3f}{mine - cl:+13.3f}")


def bench():
    s, test = Surrogate(), split()[2]
    s.predict("2412", 4.0)
    slow, fast = [], []
    for c in test[:40]:
        t0 = time.perf_counter()
        PanelSolver(naca4(c, PANELS)).solve(4.0)
        t1 = time.perf_counter()
        s.predict(c, 4.0)
        slow.append(t1 - t0)
        fast.append(time.perf_counter() - t1)
    a, b = np.median(slow) * 1e3, np.median(fast) * 1e3
    print(f"one new section, median of 40: panel method {a:.1f} ms, network {b:.3f} ms ({a / b:.0f}x)")


def handler(model):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            u = urllib.parse.urlsplit(self.path)
            q = dict(urllib.parse.parse_qsl(u.query))
            code, t0 = 200, time.perf_counter()
            try:
                if u.path != "/predict":
                    raise LookupError("not found")
                r, cp = model.predict(q["airfoil"], float(q["alpha"]))
                body = r | dict(ms=round((time.perf_counter() - t0) * 1e3, 3))
                if q.get("cp"):
                    body["cp"] = cp.round(4).tolist()
            except KeyError as e:
                code, body = 400, {"error": f"missing {e.args[0]}"}
            except ValueError as e:
                code, body = 400, {"error": str(e)}
            except LookupError as e:
                code, body = 404, {"error": str(e)}
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("train")
    sub.add_parser("bench")
    sub.add_parser("compare")
    p = sub.add_parser("predict")
    p.add_argument("airfoil")
    p.add_argument("alpha", type=float)
    sub.add_parser("serve").add_argument("--port", type=int, default=8101)
    a = ap.parse_args()
    if a.what == "train":
        train()
    elif a.what == "bench":
        bench()
    elif a.what == "compare":
        compare()
    elif a.what == "predict":
        try:
            print(json.dumps(Surrogate().predict(a.airfoil, a.alpha)[0]))
        except ValueError as e:
            ap.error(str(e))
    else:
        print(f"http://127.0.0.1:{a.port}/predict?airfoil=2412&alpha=4", flush=True)
        ThreadingHTTPServer(("127.0.0.1", a.port), handler(Surrogate())).serve_forever()


if __name__ == "__main__":
    main()
