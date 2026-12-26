"""Measure the engine on this computer. Every run uses the same seeded requests.

    .venv/bin/python -m inference.bench            all three experiments, a few minutes
    .venv/bin/python -m inference.bench cache      one of: cache, batch, load
"""
import argparse
import json
import os
import random
import time

from . import model as M
from .engine import Engine, Request, generate_without_cache


def percentile(values, p):
    """Nearest rank: a value that really happened."""
    v = sorted(values)
    return v[max(0, -(-len(v) * p // 100) - 1)]


def requests(n, seed=1):
    """Prompts of 16-256 tokens, answers of 8-200, mostly short with a long tail."""
    rng = random.Random(seed)
    return [Request([rng.randrange(100, 40000) for _ in range(rng.randint(16, 256))],
                    max(8, min(200, int(rng.expovariate(1 / 50)))), ignore_eos=True) for _ in range(n)]


def warm_up(model):
    """The first run of each shape compiles it. Do that before the clock starts."""
    for policy in ("static", "continuous"):
        e = Engine(model, policy)
        for r in requests(40, seed=99):
            e.submit(r)
        e.run()


def cache(model):
    print("\n1. KV cache: one request, 64-token prompt\n   new tokens   without cache   with cache   speedup")
    prompt, rows = requests(20)[0].prompt[:16] * 4, []
    for n in (32, 128, 256):
        t = {}
        for name in ("without", "with"):
            for _ in range(2):          # the first run only compiles the shapes
                t0 = time.perf_counter()
                if name == "without":
                    out = generate_without_cache(model, prompt, n)
                else:
                    e = Engine(model)
                    r = e.submit(Request(prompt, n, ignore_eos=True))
                    e.run()
                    out = r.out
                t[name] = time.perf_counter() - t0
            assert len(out) == n
        print(f"   {n:10}{t['without']:14.2f} s{t['with']:11.2f} s{t['without'] / t['with']:9.1f}x", flush=True)
        rows.append({"new_tokens": n, **t})
    return rows


def batch(model):
    print("\n2. Batch size: more requests per step, 128 tokens each\n   batch   tokens/s   time per token")
    rows = []
    for n in [b for b in (1, 2, 4, 8, 16, 32) if b <= model.slots]:
        for _ in range(2):
            e = Engine(model)
            rs = [e.submit(Request(r.prompt[:16] * 4, 128, ignore_eos=True)) for r in requests(n)]
            e.run()
        start = max(r.times[0] for r in rs)         # after the last prefill: decode only
        end = max(r.times[-1] for r in rs)
        tokens = sum(sum(t > start for t in r.times) for r in rs)
        steps = max(sum(t > start for t in r.times) for r in rs)
        rows.append({"batch": n, "tokens_per_s": tokens / (end - start), "ms_per_token": (end - start) / steps * 1e3})
        print(f"   {n:5}{rows[-1]['tokens_per_s']:11.0f}{rows[-1]['ms_per_token']:14.1f} ms", flush=True)
    return rows


def drive(model, policy, rate, n):
    """Open loop: requests arrive at random times and do not wait for the server, as real users do not."""
    rng = random.Random(7)
    rs, t = requests(n), 0.0
    at = []
    for _ in rs:
        t += rng.expovariate(rate)
        at.append(t)
    e, i, t0 = Engine(model, policy), 0, time.perf_counter()
    while i < n or e.busy:
        now = time.perf_counter() - t0
        while i < n and at[i] <= now:
            rs[i].arrived = t0 + at[i]      # when the user pressed enter, not when the loop noticed
            e.submit(rs[i])
            i += 1
        if e.busy:
            e.step()
        else:
            time.sleep(max(0, min(0.001, at[i] - now)))
    wall = max(r.times[-1] for r in rs) - t0
    return {"policy": policy, "rate": rate, "tokens_per_s": sum(len(r.out) for r in rs) / wall,
            "ttft_p50_ms": percentile([r.ttft for r in rs], 50) * 1e3, "ttft_p99_ms": percentile([r.ttft for r in rs], 99) * 1e3,
            "tpot_p50_ms": percentile([r.tpot for r in rs], 50) * 1e3, "tpot_p99_ms": percentile([r.tpot for r in rs], 99) * 1e3,
            "mean_batch": e.slot_steps / max(1, e.steps)}


def load_test(model, rates, n):
    print(f"\n3. Load: {n} requests at random times, {model.slots} slots. TTFT: time to first token. TPOT: time per token after it")
    print("   policy       req/s   tokens/s   batch   TTFT p50      p99   TPOT p50     p99")
    rows = []
    for rate in rates:
        for policy in ("static", "continuous"):
            r = drive(model, policy, rate, n)
            rows.append(r)
            print(f"   {policy:11}{rate:7g}{r['tokens_per_s']:11.0f}{r['mean_batch']:8.1f}{r['ttft_p50_ms']:8.0f} ms{r['ttft_p99_ms']:6.0f} ms"
                  f"{r['tpot_p50_ms']:8.1f} ms{r['tpot_p99_ms']:5.1f} ms", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=["all", "cache", "batch", "load"], default="all")
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--rates", type=float, nargs="+", default=[2, 4, 8])
    ap.add_argument("--requests", type=int, default=100)
    ap.add_argument("--device")
    a = ap.parse_args()
    m = M.load(a.slots, 512, a.device)
    print(f"{M.REPO} on {m.device}, {m.dtype}, {m.slots} slots of {m.max_len} tokens, KV cache {m.cache_bytes / 2**20:.0f} MiB")
    warm_up(m)
    out = {"device": m.device, "slots": m.slots}
    if a.what in ("all", "cache"):
        out["cache"] = cache(m)
    if a.what in ("all", "batch"):
        out["batch"] = batch(m)
    if a.what in ("all", "load"):
        out["load"] = load_test(m, a.rates, a.requests)
    path = os.path.join(os.path.dirname(M.MODEL_DIR), f"bench-{a.what}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
