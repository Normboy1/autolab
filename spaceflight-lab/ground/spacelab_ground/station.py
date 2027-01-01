"""The ground station: runs the physics program, keeps the state of the mission, and tells every open display about it."""
import asyncio
import collections
import datetime
import json
import os
import pathlib
import sys

from . import ROOT, catalog
from .telemetry import Decoder, Dictionary, Monitor

HISTORY_STEP_MS, HISTORY = 10_000, 1200  # 200 minutes: two orbits
WINDOW_MIN, KEEP_AHEAD_MIN = 200, 100
RATES = (0, 1, 10, 60, 600)
HISTORY_FIELDS = ("battery_soc", "bus_v", "array_w", "load_w", "t_battery", "t_avionics", "t_structure", "t_array", "sunlight")


def find_program() -> pathlib.Path:
    name = "spacelab.exe" if sys.platform == "win32" else "spacelab"
    places = [pathlib.Path(p) for p in [os.environ.get("SPACELAB_PROGRAM", "")] if p] + [ROOT / "build/release/bin" / name, ROOT / "build/bin" / name]
    for p in places:
        if p.is_file():
            return p
    raise SystemExit("The physics program is not built yet:\n  cmake -S . -B build/release && cmake --build build/release --parallel")


def iso(ms: int) -> str:
    return datetime.datetime.fromtimestamp(ms / 1000, datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")


class Station:
    def __init__(self, sources: dict, start: str | None = None, program: pathlib.Path | None = None):
        self.program, self.sources, self.start = program or find_program(), sources, start
        self.dictionary = Dictionary()
        self.send = lambda message: None  # set by the server: sends to every display
        self.process = None
        self.rate = 1
        self.tasks = set()
        self._clear()

    def _clear(self):
        self.decoder, self.monitor = Decoder(self.dictionary), Monitor(self.dictionary)
        self.values, self.time_ms, self.first_ms = {}, 0, 0
        self.state = None  # time in ms and the six numbers of the last orbit packet
        self.history = collections.deque(maxlen=HISTORY)
        self.log = collections.deque(maxlen=200)
        self.faults = {k: False for k in self.dictionary.raw["fault"]}
        self.tracks = self.passes = None
        self.tracks_end = self.passes_from = 0
        self.new_points, self.new_log = [], []

    # ---- The simulated satellite ------------------------------------------------------------------------------------------------

    async def launch(self):
        """Starts it, or starts it again from now with every fault gone."""
        await self.stop()
        self._clear()
        args = ["telemetry", "--rotation", str(self.sources["earth_rotation.csv"]["path"]), "--rate", str(self.rate)]
        if self.start:
            args += ["--start", self.start]
        self.process = await asyncio.create_subprocess_exec(str(self.program), *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        self._spawn(self._read(self.process))

    async def stop(self):
        p, self.process = self.process, None
        if p and p.returncode is None:
            p.stdin.close()  # the program ends when its input does
            try:
                await asyncio.wait_for(p.wait(), 3)
            except TimeoutError:
                p.kill()
                await p.wait()

    def _spawn(self, work):
        task = asyncio.create_task(work)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _read(self, process):
        while data := await process.stdout.read(65536):
            if process is not self.process:
                return
            self.receive(data)
        if process is self.process:
            self._note([Monitor._entry(self.time_ms * 1000, "critical", "The simulation has stopped")])

    def receive(self, data: bytes):
        for p in self.decoder.feed(data):
            self.time_ms = max(self.time_ms, p.time_us // 1000)
            self.first_ms = self.first_ms or self.time_ms
            if p.name != "event":
                self.values.update(p.values)
            if p.name == "orbit":
                self.state = (p.time_us // 1000, [p.values[k] for k in ("pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z")])
            self._note(self.monitor.packet(p) + self.monitor.clock(p.time_us))
            last = self.history[-1][0] if self.history else 0
            if self.time_ms - last >= HISTORY_STEP_MS and all(k in self.values for k in HISTORY_FIELDS):
                row = [self.time_ms] + [round(self.values[k], 3) for k in HISTORY_FIELDS]
                self.history.append(row)
                self.new_points.append(row)

    def _note(self, entries: list):
        self.log.extend(entries)
        self.new_log.extend(entries)

    async def command(self, message: dict) -> str | None:
        """Carries out what a display asks. Returns what was wrong with it, if anything."""
        what, name, value = message.get("cmd"), message.get("name"), message.get("value")
        if what == "rate" and type(value) is int and value in RATES:
            self.rate = value
            return await self._tell(f"rate {self.rate}")
        if what == "fault" and isinstance(name, str) and name in self.faults and isinstance(message.get("on"), bool):
            self.faults[name] = message["on"]
            text = self.dictionary.raw["fault"][name]["text"]
            self._note([{**Monitor._entry(self.time_ms * 1000, "info", f"{'Caused' if message['on'] else 'Removed'}: {text}"), "by": "laboratory"}])
            return await self._tell(f"fault {name} {'on' if message['on'] else 'off'}")
        if what == "now":
            self.rate = 1
            await self.launch()
            self.send(self.hello())
            return None
        return "not a command"

    async def _tell(self, line: str) -> str | None:
        try:
            self.process.stdin.write((line + "\n").encode())
            await self.process.stdin.drain()
        except (AttributeError, ConnectionError):
            return "the simulation is not running"
        return None

    # ---- Orbits and passes ------------------------------------------------------------------------------------------------------

    async def ask(self, *args) -> dict | list:
        p = await asyncio.create_subprocess_exec(str(self.program), *map(str, args), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(p.communicate(), 60)
        if p.returncode:
            raise RuntimeError(err.decode(errors="replace").strip())
        return json.loads(out)

    def _where(self) -> list:
        path = {k: v["path"] for k, v in self.sources.items()}
        time_ms, state = self.state
        return ["--elements", path["elements.json"], "--rotation", path["earth_rotation.csv"], "--start", iso(time_ms), "--state", ",".join(map(repr, state))]

    async def refresh(self):
        """New orbits when the old ones run out, new passes every six hours of mission time."""
        if self.state is None:
            return
        process = self.process
        if self.tracks is None or self.tracks_end - self.time_ms < KEEP_AHEAD_MIN * 60_000:
            where = self._where()
            nasa = self.sources["iss_nasa.oem"]
            use = [] if nasa.get("unusable") else ["--ephemeris", nasa["path"]]
            try:
                tracks = await self.ask("tracks", *where, "--minutes", WINDOW_MIN, *use)
            except RuntimeError as e:
                if not use or "ephemeris" not in str(e):
                    raise
                nasa["unusable"] = str(e)
                tracks = await self.ask("tracks", *where, "--minutes", WINDOW_MIN)
            if process is self.process:
                self.tracks, self.tracks_end = tracks, tracks["start_ms"] + WINDOW_MIN * 60_000
                self.send({"type": "tracks", **tracks})
        if self.passes is None or self.time_ms - self.passes_from > 6 * 3_600_000:
            begin, where = self.time_ms, self._where()
            passes = await self.ask("passes", *where, "--stations", ROOT / "data/stations.json", "--hours", 24)
            if process is self.process:
                self.passes, self.passes_from = passes, begin
                self.send({"type": "passes", "passes": passes})

    async def keep_fresh(self):
        while True:
            try:
                await self.refresh()
            except (RuntimeError, TimeoutError, json.JSONDecodeError) as e:
                self._note([Monitor._entry(self.time_ms * 1000, "warning", f"Orbits not computed: {e}")])
                await asyncio.sleep(10)
            await asyncio.sleep(0.2)

    # ---- What the displays are told ---------------------------------------------------------------------------------------------

    def hello(self) -> dict:
        d = self.dictionary
        return {"type": "hello", "spacecraft": d.raw["spacecraft"], "fields": d.fields, "faults": {k: f["text"] for k, f in d.raw["fault"].items()},
                "sources": [{k: v for k, v in s.items() if k != "path"} for s in self.sources.values()],
                "stations": json.loads((ROOT / "data/stations.json").read_text())["stations"], "rates": RATES, "history_fields": HISTORY_FIELDS,
                "history": list(self.history), "log": list(self.log), "tracks": self.tracks, "passes": self.passes or []}

    def update(self) -> dict:
        points, log, self.new_points, self.new_log = self.new_points, self.new_log, [], []
        d = self.decoder
        return {"type": "telemetry", "time_ms": self.time_ms, "rate": self.rate, "live": self.start is None and self._live(), "values": self.values,
                "limits": self.monitor.state, "silent": sorted(self.monitor.silent), "faults": self.faults,
                "link": {"received": d.received, "damaged": d.damaged, "lost": d.lost}, "points": points, "log": log}

    def _live(self) -> bool:
        now = datetime.datetime.now(datetime.UTC).timestamp() * 1000
        return self.rate == 1 and abs(now - self.time_ms) < 5000
