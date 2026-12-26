"""Stream answers over HTTP. Many connections, one engine thread, one model.

    .venv/bin/python -m inference.server
    curl -N localhost:8100/generate -d '{"prompt": "Why is the sky blue?"}'
    curl localhost:8100/metrics
"""
import argparse
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import model as M
from .engine import Engine, Full, Request


class Service:
    """Puts the engine on its own thread. Only that thread touches the model."""

    def __init__(self, engine):
        self.engine, self.wake = engine, threading.Condition()
        self.finished = self.rejected = self.cancelled = 0
        self.failed = None
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        try:
            while True:
                with self.wake:
                    self.wake.wait_for(lambda: self.engine.busy)
                self.engine.step()
        except Exception as e:          # say so on every open connection instead of hanging them
            self.failed = repr(e)
            raise

    def stream(self, prompt, max_new):
        """Yields tokens. Closing the generator early (the client left) frees the slot."""
        if self.failed:
            raise RuntimeError(self.failed)
        q = queue.Queue()
        r = Request(prompt, max_new, on_token=q.put)
        with self.wake:
            try:
                self.engine.submit(r)
            except Full:
                self.rejected += 1
                raise
            self.wake.notify()
        return self._tokens(r, q)

    def _tokens(self, r, q):
        try:
            while True:
                try:
                    yield q.get(timeout=0.05)
                except queue.Empty:
                    if self.failed:
                        raise RuntimeError(self.failed)
                    if r.done and q.empty():
                        self.finished += 1
                        return
        finally:
            if not r.done:
                r.cancelled = True
                self.cancelled += 1

    def metrics(self):
        e = self.engine
        return {"running": sum(r is not None for r in e.running), "slots": len(e.running), "waiting": len(e.waiting),
                "finished": self.finished, "rejected": self.rejected, "cancelled": self.cancelled,
                "mean_batch": round(e.slot_steps / max(1, e.steps), 2), "failed": self.failed}


def handler(service, encode, decode):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _json(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._json(200, service.metrics()) if self.path == "/metrics" else self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/generate":
                return self._json(404, {"error": "not found"})
            try:
                body = json.loads(self.rfile.read(min(1 << 20, int(self.headers.get("Content-Length", 0)))))
                tokens = service.stream(encode(str(body["prompt"])), int(body.get("max_tokens", 128)))
            except Full:
                return self._json(429, {"error": "busy, try again later"})
            except RuntimeError as e:
                return self._json(500, {"error": str(e)})
            except (ValueError, KeyError, TypeError) as e:
                return self._json(400, {"error": f"bad request: {e}"})
            ids, sent = [], ""
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for t in tokens:
                    ids.append(t)
                    text = decode(ids)
                    if not text.endswith("\ufffd"):         # half a character: wait for the next token
                        self._event({"text": text[len(sent):]})
                        sent = text
                self._event({"done": True, "tokens": len(ids)})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except RuntimeError as e:
                self._event({"error": str(e)})
            finally:
                tokens.close()

        def _event(self, body):
            self.wfile.write(f"data: {json.dumps(body)}\n\n".encode())
            self.wfile.flush()
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--max-waiting", type=int, default=32)
    a = ap.parse_args()
    tok, m = M.load_tokenizer(), M.load(a.slots, 1024)
    service = Service(Engine(m, max_waiting=a.max_waiting))
    h = handler(service, lambda s: tok.encode(M.chat(s)).ids, tok.decode)
    print(f"{M.REPO} on {m.device}: http://127.0.0.1:{a.port}/generate", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), h).serve_forever()


if __name__ == "__main__":
    main()
