"""Watch the radar flight in the browser.

    .venv/bin/python -m radar.app             # http://127.0.0.1:8103/

Replays the recorded flight in radar/data. Record a new one with: .venv/bin/python -m radar.mission
"""
import argparse
import os
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDERS = (("/three/", os.path.join(os.path.dirname(HERE), "dronesim-dashboard", "flightsim", "world", "viewer", "vendor", "three")),
           ("/data/", os.path.join(HERE, "data")), ("/", os.path.join(HERE, "web")))
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".json": "application/json"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        base, name = next((b, path[len(s):] or "index.html") for s, b in FOLDERS if path.startswith(s))
        f = os.path.realpath(os.path.join(base, name))
        ok = f.startswith(os.path.realpath(base) + os.sep) and os.path.isfile(f)
        data = open(f, "rb").read() if ok else b"not found"
        self.send_response(200 if ok else 404)
        self.send_header("Content-Type", TYPES.get(os.path.splitext(f.removesuffix(".gz"))[1], "application/octet-stream") if ok else "text/plain")
        if ok and f.endswith(".gz"):
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8103)
    srv = ThreadingHTTPServer(("127.0.0.1", ap.parse_args().port), Handler)
    srv.daemon_threads = True
    print(f"radar: http://127.0.0.1:{srv.server_address[1]}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
