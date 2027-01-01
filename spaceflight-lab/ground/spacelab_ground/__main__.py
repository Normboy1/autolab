"""Starts the laboratory: the simulated satellite, the ground station and the web display.

    python -m spacelab_ground [--port 8300] [--offline] [--start 2026-12-30T00:00:00]
"""
import argparse
import asyncio
import json
import mimetypes
import pathlib
import urllib.parse

from websockets.asyncio.server import broadcast, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

from . import ROOT, catalog
from .station import Station

WEB = ROOT / "web/dist"
TYPES = {".js": "text/javascript", ".css": "text/css", ".html": "text/html; charset=utf-8", ".json": "application/json", ".svg": "image/svg+xml"}


def file_for(path: str, root: pathlib.Path) -> pathlib.Path | None:
    """The file that a web address names, or None if there is none or it lies outside root."""
    name = urllib.parse.unquote(urllib.parse.urlsplit(path).path).lstrip("/") or "index.html"
    if "\0" in name or "\\" in name or ":" in name:
        return None
    found = (root / name).resolve()
    return found if found.is_relative_to(root.resolve()) and found.is_file() else None


def answer(request, root: pathlib.Path) -> Response | None:
    if request.headers.get("Upgrade", "").lower() == "websocket":
        return None
    found = file_for(request.path, root)
    if found is None:
        text = b"Not found. If this is the first page: the display is not built yet (cd web && npm ci && npm run build)."
        return Response(404, "Not Found", Headers({"Content-Type": "text/plain", "Content-Length": str(len(text)), "Connection": "close"}), text)
    body = found.read_bytes()
    kind = TYPES.get(found.suffix) or mimetypes.guess_type(found.name)[0] or "application/octet-stream"
    return Response(200, "OK", Headers({"Content-Type": kind, "Content-Length": str(len(body)), "Connection": "close", "X-Content-Type-Options": "nosniff"}), body)


async def run(station: Station, port: int, root: pathlib.Path = WEB, ready: asyncio.Event | None = None):
    displays = set()

    async def display(socket):
        await socket.send(json.dumps(station.hello()))
        displays.add(socket)
        try:
            async for text in socket:
                try:
                    message = json.loads(text)
                    problem = await station.command(message) if isinstance(message, dict) else "not a command"
                except ValueError:
                    problem = "not JSON"
                if problem:
                    await socket.send(json.dumps({"type": "problem", "text": problem}))
        except ConnectionClosed:
            pass
        finally:
            displays.discard(socket)

    station.send = lambda message: broadcast(set(displays), json.dumps(message))
    # Only pages from this server may connect: any other web page open in the same browser could otherwise give commands.
    origins = [f"http://{h}:{port}" for h in ("localhost", "127.0.0.1")] + [None]
    async with serve(display, "127.0.0.1", port, origins=origins, process_request=lambda c, r: answer(r, root), max_size=4096):
        await station.launch()
        fresh = asyncio.create_task(station.keep_fresh())
        if ready:
            ready.set()
        try:
            while not fresh.done():
                await asyncio.sleep(0.2)
                station.send(station.update())
            fresh.result()
        finally:
            fresh.cancel()
            await station.stop()


def main():
    a = argparse.ArgumentParser(prog="spacelab_ground", description=__doc__.splitlines()[0])
    a.add_argument("--port", type=int, default=8300)
    a.add_argument("--offline", action="store_true", help="use the stored copies of the public data")
    a.add_argument("--start", help="start the mission at this UTC time instead of now")
    o = a.parse_args()
    sources = catalog.get_all(online=not o.offline)
    for s in sources.values():
        print(f"{s['title']}: {s['copy']}, {s['when']}" + (f". {s['problem']}" if s["problem"] else ""))
    print(f"Open http://localhost:{o.port}  (Ctrl+C stops it)", flush=True)
    try:
        asyncio.run(run(Station(sources, o.start), o.port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
