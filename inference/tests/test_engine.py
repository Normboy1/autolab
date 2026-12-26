"""The engine on a tiny random model: no download, runs on the CPU."""
import http.client
import json
import random
import threading
from http.server import ThreadingHTTPServer

import pytest

torch = pytest.importorskip("torch")
from inference.engine import Engine, Full, Request, generate_without_cache  # noqa: E402
from inference.model import Config, Model, random_weights  # noqa: E402
from inference.server import Service, handler  # noqa: E402
from inference.sizing import LLM  # noqa: E402

TINY = Config(vocab=97, dim=48, layers=2, heads=6, kv_heads=2, ffn=64)


def tiny(slots=3, max_len=128):
    return Model(TINY, random_weights(TINY), slots, max_len, dtype=torch.float64)


def workload(n, seed=0):
    rng = random.Random(seed)
    return [([rng.randrange(97) for _ in range(rng.randint(1, 60))], rng.randint(1, 40)) for _ in range(n)]


@pytest.mark.parametrize("policy", ["continuous", "static"])
def test_batching_and_the_cache_never_change_an_answer(policy):
    """12 requests through 3 reused slots give exactly what each gives alone, with no cache at all."""
    e = Engine(tiny(), policy)
    rs = [e.submit(Request(p, n, ignore_eos=True)) for p, n in workload(12)]
    e.run()
    alone = tiny(1)
    for r in rs:
        assert r.done and r.out == generate_without_cache(alone, r.prompt, r.max_new)


def test_continuous_batching_needs_fewer_steps():
    steps = {}
    for policy in ("static", "continuous"):
        e = Engine(tiny(), policy)
        for p, n in workload(12):
            e.submit(Request(p, n, ignore_eos=True))
        e.run()
        steps[policy] = e.steps
    assert steps["continuous"] < steps["static"]


def test_cancelled_request_frees_its_slot():
    e = Engine(tiny(1))
    a, b = e.submit(Request([5], 50, ignore_eos=True)), e.submit(Request([6], 3, ignore_eos=True))
    e.step()
    a.cancelled = True
    e.run()
    assert a.done and len(a.out) < 50 and len(b.out) == 3


def test_limits():
    e = Engine(tiny(1, 32), max_waiting=1)
    for prompt, n in (([1] * 30, 3), ([], 3), ([1], 0)):
        with pytest.raises(ValueError):
            e.submit(Request(prompt, n))
    r = e.submit(Request([1] * 30, 2, ignore_eos=True))       # fills the cache to the last position
    with pytest.raises(Full):
        e.submit(Request([1], 1))
    e.run()
    assert len(r.out) == 2


def test_cache_size_matches_the_formula():
    m = tiny(3, 128)
    formula = LLM("tiny", 0, TINY.layers, TINY.kv_heads, TINY.head_dim)
    assert m.cache_bytes == 3 * 128 * formula.kv_per_token(bytes_per_value=8)


def test_server_streams_to_many_clients_and_refuses_bad_requests():
    service = Service(Engine(tiny()))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(service, lambda s: [ord(c) % 97 for c in s],
                                                           lambda ids: "".join(chr(65 + i % 26) for i in ids)))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(body):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
        c.request("POST", "/generate", json.dumps(body))
        r = c.getresponse()
        return r.status, r.read().decode()
    try:
        got = {}
        ts = [threading.Thread(target=lambda i=i: got.update({i: post({"prompt": f"hello {i}", "max_tokens": 10})})) for i in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        for status, text in got.values():
            events = [json.loads(line[6:]) for line in text.split("\n\n") if line]
            assert status == 200 and events[-1]["done"]
            assert len("".join(e.get("text", "") for e in events)) == events[-1]["tokens"]
        assert len(got) == 8 and service.metrics()["finished"] == 8
        assert post({"max_tokens": 5})[0] == 400
        assert post({"prompt": "x" * 500})[0] == 400
    finally:
        server.shutdown()
