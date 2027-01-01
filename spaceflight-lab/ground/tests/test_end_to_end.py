"""The whole chain: C++ satellite, packets, ground station, web socket. No network is used."""
import asyncio
import contextlib
import json
import socket

import pytest
from spacelab_ground import catalog
from spacelab_ground.__main__ import run
from spacelab_ground.station import Station
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

START = "2026-12-30T00:00:00"


def laboratory(test, start=START):
    async def go():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        station, ready = Station(catalog.get_all(online=False), start), asyncio.Event()
        task = asyncio.create_task(run(station, port, ready=ready))
        try:
            await asyncio.wait({asyncio.create_task(ready.wait()), task}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
            async with connect(f"ws://127.0.0.1:{port}", max_size=None) as ws:
                await asyncio.wait_for(test(ws, station, port), 50)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        assert station.process is None
    asyncio.run(go())


async def until(ws, good):
    while True:
        m = json.loads(await ws.recv())
        if good(m):
            return m


def test_tracks_agree_with_telemetry_and_with_nasa(verifies):
    verifies("GND-003,VIS-002")

    async def check(ws, station, port):
        assert json.loads(await ws.recv())["type"] == "hello"
        tracks = await until(ws, lambda m: m["type"] == "tracks")
        by_id = {o["id"]: o for o in tracks["objects"]}
        assert set(by_id) == {"25544", "20580", "48274", "labsat"}
        assert by_id["labsat"]["source"] == "simulated" and by_id["25544"]["source"] == "elements"
        assert max(by_id["25544"]["km_from_nasa"]) < 5
        await ws.send(json.dumps({"cmd": "rate", "value": 600}))
        # The prediction made at the start is still right an hour later, as told by the satellite itself.
        end = tracks["start_ms"] + 60 * 60_000
        m = await until(ws, lambda m: m["type"] == "telemetry" and m["time_ms"] >= end)
        i = (m["time_ms"] - tracks["start_ms"]) / 60_000
        a, b = by_id["labsat"]["ground"][int(i)], by_id["labsat"]["ground"][int(i) + 1]
        lat = a[0] + (b[0] - a[0]) * (i % 1)
        assert abs(lat - m["values"]["lat"]) < 0.1
        assert m["link"]["damaged"] == 0 and m["link"]["lost"] == 0
        # The window moves on with the mission.
        again = await until(ws, lambda m: m["type"] == "tracks")
        assert again["start_ms"] > tracks["start_ms"]
        passes = station.passes
        assert passes and {p["object"] for p in passes} >= {"25544", "labsat"}
    laboratory(check)


def test_a_trajectory_with_a_manoeuvre_is_left_out(tmp_path, verifies):
    verifies("ORB-003,GND-003")
    sources = catalog.get_all(online=False)
    lines = sources["iss_nasa.oem"]["path"].read_text().splitlines()
    (tmp_path / "x.oem").write_text("\n".join(lines + [lines[-1]]) + "\n")  # the same time twice: the speed changes there
    sources["iss_nasa.oem"]["path"] = tmp_path / "x.oem"

    async def check():
        station = Station(sources, START)
        await station.launch()
        while station.state is None:
            await asyncio.sleep(0.05)
        await station.refresh()
        await station.stop()
        assert "manoeuvre" in sources["iss_nasa.oem"]["unusable"]
        assert len(station.tracks["objects"]) == 4 and "km_from_nasa" not in station.tracks["objects"][0]
    asyncio.run(asyncio.wait_for(check(), 20))


def test_a_fault_is_reported_and_restart_clears_it(verifies):
    verifies("GND-003,HLT-001")

    async def check(ws, station, port):
        await ws.send(json.dumps({"cmd": "rate", "value": 600}))
        await ws.send(json.dumps({"cmd": "fault", "name": "array_string", "on": True}))
        await until(ws, lambda m: m["type"] == "telemetry" and any("Array string 2" in e["text"] and e["by"] == "spacecraft" for e in m["log"]))
        await ws.send(json.dumps({"cmd": "now"}))
        hello = await until(ws, lambda m: m["type"] == "hello")
        assert hello["history"] == [] and hello["log"] == []
        m = await until(ws, lambda m: m["type"] == "telemetry" and m["time_ms"] > 0)
        assert m["rate"] == 1 and not any(m["faults"].values())
    laboratory(check)


def test_a_noisy_link_is_counted(verifies):
    verifies("TLM-003,GND-003")

    async def check(ws, station, port):
        await ws.send(json.dumps({"cmd": "fault", "name": "link_noise", "on": True}))
        await ws.send(json.dumps({"cmd": "rate", "value": 600}))
        m = await until(ws, lambda m: m["type"] == "telemetry" and m["link"]["received"] > 3000)
        total = m["link"]["received"] + m["link"]["lost"]
        assert 0.17 < m["link"]["lost"] / total < 0.23  # damaged packets are lost as well
        assert 0.07 < m["link"]["damaged"] / total < 0.12
        assert all(-90 <= v <= 90 for v in [m["values"]["lat"]])
    laboratory(check)


NONSENSE = ["", "x", "[]", "1", "{}", '{"cmd":"rate","value":7}', '{"cmd":"rate","value":true}', '{"cmd":"fault","name":"quit","on":true}',
            '{"cmd":"fault","name":"array_half","on":"yes"}', '{"cmd":"fault","name":["a"],"on":true}', '{"cmd":"rate","value":[1]}', '{"cmd":["now"]}',
            '{"cmd":"fault","name":"array_half on\\nquit","on":true}']


def test_nonsense_from_a_display_is_refused(verifies):
    verifies("GND-004")

    async def check(ws, station, port):
        for text in NONSENSE:
            await ws.send(text)
            assert (await until(ws, lambda m: m["type"] == "problem"))["text"], text
        assert not any(station.faults.values()) and station.rate == 1
        assert (await until(ws, lambda m: m["type"] == "telemetry"))["values"] is not None  # still at work
    laboratory(check)


def test_other_web_pages_cannot_connect(verifies):
    verifies("GND-004")

    async def check(ws, station, port):
        with pytest.raises(InvalidStatus):
            async with connect(f"ws://127.0.0.1:{port}", origin="https://example.com"):
                pass
        async with connect(f"ws://127.0.0.1:{port}", origin=f"http://localhost:{port}") as ok:
            assert json.loads(await ok.recv())["type"] == "hello"
    laboratory(check)
