"""Minimal RFC 6455 WebSocket framing (server and client), standard library only."""

from __future__ import annotations

import base64
import hashlib
import os
import socket
import struct
import threading

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_MESSAGE = 16 * 1024 * 1024
OP_CONT, OP_TEXT, OP_BIN, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA


class ConnectionClosed(Exception):
    pass


def accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + GUID).encode()).digest()).decode()


def _recv_exact(rfile, n):
    buf = b""
    while len(buf) < n:
        chunk = rfile.read(n - len(buf))
        if not chunk:
            raise ConnectionClosed()
        buf += chunk
    return buf


class WebSocket:
    """A connected WebSocket over a file-like pair. ``mask`` is True for the client side."""

    def __init__(self, rfile, wfile, mask: bool, sock: socket.socket | None = None):
        self.rfile, self.wfile, self.mask, self.sock = rfile, wfile, mask, sock
        self._wlock = threading.Lock()
        self.closed = False

    def _send_frame(self, opcode, payload: bytes):
        head = bytearray([0x80 | opcode])
        n = len(payload)
        mbit = 0x80 if self.mask else 0
        if n < 126:
            head.append(mbit | n)
        elif n < 65536:
            head += bytes([mbit | 126]) + struct.pack(">H", n)
        else:
            head += bytes([mbit | 127]) + struct.pack(">Q", n)
        if self.mask:
            key = os.urandom(4)
            head += key
            payload = bytes(b ^ key[i % 4] for i, b in enumerate(payload))
        with self._wlock:
            if self.closed and opcode != OP_CLOSE:
                raise ConnectionClosed()
            try:
                self.wfile.write(bytes(head) + payload)
                self.wfile.flush()
            except (OSError, ValueError) as e:
                self.closed = True
                raise ConnectionClosed() from e

    def send_text(self, text: str):
        self._send_frame(OP_TEXT, text.encode("utf-8"))

    def recv(self) -> str | bytes:
        """Next complete message (text as str). Answers pings; raises ConnectionClosed on close."""
        parts, first_op = [], None
        total = 0
        while True:
            b1, b2 = _recv_exact(self.rfile, 2)
            fin, opcode = b1 & 0x80, b1 & 0x0F
            masked, n = b2 & 0x80, b2 & 0x7F
            if n == 126:
                n = struct.unpack(">H", _recv_exact(self.rfile, 2))[0]
            elif n == 127:
                n = struct.unpack(">Q", _recv_exact(self.rfile, 8))[0]
            if n > MAX_MESSAGE:
                self.close(1009)
                raise ConnectionClosed()
            key = _recv_exact(self.rfile, 4) if masked else None
            data = _recv_exact(self.rfile, n) if n else b""
            if key:
                data = bytes(b ^ key[i % 4] for i, b in enumerate(data))
            if opcode == OP_CLOSE:
                self.close()
                raise ConnectionClosed()
            if opcode == OP_PING:
                self._send_frame(OP_PONG, data)
                continue
            if opcode == OP_PONG:
                continue
            if opcode in (OP_TEXT, OP_BIN):
                first_op, parts, total = opcode, [], 0
            total += len(data)
            if total > MAX_MESSAGE:
                self.close(1009)
                raise ConnectionClosed()
            parts.append(data)
            if fin:
                msg = b"".join(parts)
                return msg.decode("utf-8") if first_op == OP_TEXT else msg

    def close(self, code=1000):
        if self.closed:
            return
        try:
            self._send_frame(OP_CLOSE, struct.pack(">H", code))
        except ConnectionClosed:
            pass
        self.closed = True
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def connect(url: str, timeout=10.0) -> WebSocket:
    """Client: connect to ws://host:port/path."""
    if not url.startswith("ws://"):
        raise ValueError("only ws:// URLs are supported")
    hostport, _, path = url[5:].partition("/")
    host, _, port = hostport.partition(":")
    sock = socket.create_connection((host, int(port or 80)), timeout=timeout)
    key = base64.b64encode(os.urandom(16)).decode()
    sock.sendall((f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    rfile = sock.makefile("rb")
    status = rfile.readline()
    if b" 101 " not in status:
        raise ConnectionError(f"WebSocket upgrade refused: {status.decode(errors='replace').strip()}")
    headers = {}
    while True:
        line = rfile.readline().decode("latin-1").strip()
        if not line:
            break
        k, _, v = line.partition(":")
        headers[k.strip().lower()] = v.strip()
    if headers.get("sec-websocket-accept") != accept_key(key):
        raise ConnectionError("bad Sec-WebSocket-Accept")
    sock.settimeout(None)
    return WebSocket(rfile, sock.makefile("wb"), mask=True, sock=sock)
