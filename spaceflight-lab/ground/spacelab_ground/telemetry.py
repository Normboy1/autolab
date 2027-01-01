"""Telemetry: bytes to packets to values, and the watch over limits, gaps and silence."""
import dataclasses
import pathlib
import struct
import tomllib

from . import ROOT

SYNC = b"\x1a\xcf\xfc\x1d"
CODES = {"f64": "d", "f32": "f", "u8": "B", "u16": "H", "u32": "I"}
HEADER, TIME, CHECK = 6, 8, 2
EPOCH_DAYS = 4383  # from the CCSDS epoch, 1958, to 1970


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc = (crc << 8 & 0xFFFF) ^ CRC_TABLE[crc >> 8 ^ b]
    return crc


def _entry(n: int) -> int:
    n <<= 8
    for _ in range(8):
        n = (n << 1 ^ 0x1021 if n & 0x8000 else n << 1) & 0xFFFF
    return n


CRC_TABLE = [_entry(n) for n in range(256)]


class Dictionary:
    """interfaces/telemetry.toml, with the struct layout of every packet."""

    def __init__(self, path: pathlib.Path = ROOT / "interfaces/telemetry.toml"):
        self.raw = tomllib.loads(path.read_text(encoding="utf-8"))
        self.packets = {}
        self.fields = {}
        for name, p in self.raw["packet"].items():
            layout = struct.Struct(">" + "".join(CODES[f["type"]] for f in p["fields"]))
            self.packets[p["apid"]] = (name, layout, [f["id"] for f in p["fields"]])
            for f in p["fields"]:
                if f["id"] in self.fields:
                    raise ValueError(f"two fields are called {f['id']}")
                self.fields[f["id"]] = {**f, "packet": name}
        self.events = {e["code"]: {**e, "name": k} for k, e in self.raw["event"].items()}


@dataclasses.dataclass(frozen=True)
class Packet:
    name: str
    sequence: int
    time_us: int  # UTC, since 1970
    values: dict


class Decoder:
    """Finds packets in a stream of bytes that may be cut anywhere, damaged or incomplete."""

    def __init__(self, dictionary: Dictionary):
        self.dictionary = dictionary
        self.buffer = bytearray()
        self.last = {}  # packet number: last sequence count
        self.received = self.damaged = self.lost = 0
        self._bad_run = False

    def _bad(self):
        if not self._bad_run:  # one damaged packet counts once, however many places are tried inside it
            self.damaged += 1
        self._bad_run = True

    def feed(self, data: bytes) -> list[Packet]:
        self.buffer += data
        out = []
        while True:
            at = self.buffer.find(SYNC)
            if at < 0:
                if len(self.buffer) > 3:
                    self._bad()
                    del self.buffer[:-3]  # the marker may be cut in two
                return out
            if at > 0:
                self._bad()
                del self.buffer[:at]
            if len(self.buffer) < 4 + HEADER:
                return out
            first, control, length = struct.unpack_from(">HHH", self.buffer, 4)
            known = self.dictionary.packets.get(first & 0x7FF)
            # Known packets have a known size, so a damaged length cannot make the decoder wait for bytes that never come.
            if not known or first >> 11 != 1 or control >> 14 != 3 or length + 1 != TIME + known[1].size + CHECK:
                self._bad()
                del self.buffer[:1]
                continue
            size = 4 + HEADER + length + 1
            if len(self.buffer) < size:
                return out
            body = bytes(self.buffer[4:size])
            if crc16(body) != 0:
                self._bad()
                del self.buffer[:1]
                continue
            del self.buffer[:size]
            self._bad_run = False
            apid, sequence = first & 0x7FF, control & 0x3FFF
            if apid in self.last:
                self.lost += (sequence - self.last[apid] - 1) % 0x4000
            self.last[apid] = sequence
            self.received += 1
            day, ms, us = struct.unpack_from(">HIH", body, HEADER)
            name, layout, ids = known
            values = dict(zip(ids, layout.unpack_from(body, HEADER + TIME)))
            out.append(Packet(name, sequence, ((day - EPOCH_DAYS) * 86_400_000 + ms) * 1000 + us, values))


class Monitor:
    """Compares values with their limits, and notices silence. A state changes only after PERSIST values in a row agree."""

    PERSIST = 3
    SILENT = 5  # periods without a packet

    def __init__(self, dictionary: Dictionary):
        self.dictionary = dictionary
        self.state = {k: "ok" for k, f in dictionary.fields.items() if "limits" in f}
        self._next = {}  # field: (state, how often in a row)
        self.last_time = {}
        self.silent = set()

    @staticmethod
    def judge(value, limits) -> str:
        red_low, yellow_low, yellow_high, red_high = limits
        if not red_low <= value <= red_high:  # also true for a value that is not a number
            return "red"
        return "ok" if yellow_low <= value <= yellow_high else "yellow"

    def packet(self, p: Packet) -> list[dict]:
        news = []
        self.last_time[p.name] = p.time_us
        if p.name in self.silent:
            self.silent.discard(p.name)
            news.append(self._entry(p.time_us, "info", f"Receiving {p.name} packets again"))
        for k, v in p.values.items():
            if k not in self.state:
                continue
            f = self.dictionary.fields[k]
            now = self.judge(v, f["limits"])
            seen, n = self._next.get(k, (now, 0))
            self._next[k] = (now, n + 1 if seen == now else 1)
            if now != self.state[k] and self._next[k][1] >= self.PERSIST:
                self.state[k] = now
                shown = f["names"][v] if "names" in f and v < len(f["names"]) else f"{v:.{f.get('decimals', 0)}f} {f['unit']}".strip()
                level = {"ok": "info", "yellow": "warning", "red": "critical"}[now]
                news.append(self._entry(p.time_us, level, f"{f['text']} {'back within limits' if now == 'ok' else 'outside its ' + now + ' limits'}: {shown}"))
        if p.name == "event":
            e = self.dictionary.events.get(p.values["code"])
            text = e["text"].format(value=p.values["value"]) if e else f"Unknown event {p.values['code']}"
            if e and e["name"] == "found_clear":
                was = self.dictionary.events.get(int(p.values["value"]))
                text = f"No longer present: {was['name'].replace('_', ' ') if was else 'unknown fault'}"
            news.append({**self._entry(p.time_us, e["level"] if e else "warning", text), "by": "spacecraft"})
        return news

    def clock(self, time_us: int) -> list[dict]:
        news = []
        for name, p in self.dictionary.raw["packet"].items():
            if p["period_s"] and name not in self.silent and name in self.last_time and time_us - self.last_time[name] > self.SILENT * p["period_s"] * 1_000_000:
                self.silent.add(name)
                news.append(self._entry(time_us, "warning", f"No {name} packets for {self.SILENT * p['period_s']} s"))
        return news

    @staticmethod
    def _entry(time_us: int, level: str, text: str) -> dict:
        return {"time_ms": time_us // 1000, "level": level, "text": text, "by": "ground"}
