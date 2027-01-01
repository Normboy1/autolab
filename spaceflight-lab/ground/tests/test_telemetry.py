import math
import random
import struct
import subprocess
import sys

import pytest
from spacelab_ground import ROOT
from spacelab_ground.station import find_program
from spacelab_ground.telemetry import SYNC, Decoder, Dictionary, Monitor, Packet, crc16

D = Dictionary()
START = "2026-12-30T00:00:00"


@pytest.fixture(scope="module")
def stream():
    """Ten minutes of real output of the C++ program."""
    return subprocess.run([find_program(), "telemetry", "--rotation", ROOT / "data/snapshot/earth_rotation.csv", "--start", START, "--seconds", "600"],
                          capture_output=True, check=True, timeout=60).stdout


def test_generated_header_is_current(verifies):
    verifies("TLM-004")
    subprocess.run([sys.executable, ROOT / "tools/make_telemetry.py", "--check"], check=True)


def test_reads_what_the_cpp_program_writes(stream, verifies):
    verifies("TLM-001,TLM-004")
    d = Decoder(D)
    packets = d.feed(stream)
    assert (d.damaged, d.lost, len(d.buffer)) == (0, 0, 0)
    count = {n: sum(p.name == n for p in packets) for n in D.raw["packet"]}
    assert (count["orbit"], count["power"], count["thermal"], count["status"]) == (600, 600, 120, 120)
    orbit = [p for p in packets if p.name == "orbit"]
    assert orbit[0].time_us == 1_798_588_801_000_000  # one second after the start
    assert orbit[-1].time_us - orbit[0].time_us == 599_000_000
    for a, b in zip(orbit, orbit[1:]):  # position and velocity belong together
        moved = [b.values[k] - a.values[k] for k in ("pos_x", "pos_y", "pos_z")]
        speed = [(b.values[k] + a.values[k]) / 2 for k in ("vel_x", "vel_y", "vel_z")]
        assert math.dist(moved, speed) < 1.0
    assert 540_000 < orbit[0].values["alt"] < 560_000


@pytest.mark.parametrize("size", [1, 2, 7, 64, 1000])
def test_any_cut_of_the_stream_gives_the_same_packets(stream, size, verifies):
    verifies("TLM-001")
    part = stream[:20_000]
    d = Decoder(D)
    got = [p for i in range(0, len(part), size) for p in d.feed(part[i:i + size])]
    assert got == Decoder(D).feed(part)


def test_damage_never_becomes_a_value(stream, verifies):
    """Random damage of every kind: no false packet may come out, and nearly every undamaged one must."""
    verifies("TLM-002,TLM-003")
    rng = random.Random(1)
    real = {(p.name, p.sequence): p for p in Decoder(D).feed(stream)}
    marks = [i for i in range(len(stream)) if stream.startswith(SYNC, i)]
    frames = [stream[a:b] for a, b in zip(marks, marks[1:] + [len(stream)])]
    d, sent, hurt, dropped = Decoder(D), bytearray(), 0, 0
    for f in frames:
        kind = rng.random()
        if kind < 0.05:
            f = bytearray(f)
            f[rng.randrange(len(f))] ^= 1 << rng.randrange(8)
            hurt += 1
        elif kind < 0.10:
            f = f[:rng.randrange(1, len(f))]
            hurt += 1
        elif kind < 0.15:
            f = rng.randbytes(rng.randrange(1, 80))
            hurt += 1
        elif kind < 0.20:
            dropped += 1
            continue
        sent += f
    got = d.feed(bytes(sent) + frames[0])
    for p in got[:-1]:
        assert real[p.name, p.sequence] == p
    whole = len(frames) - hurt - dropped
    assert whole * 0.99 <= len(got) - 1 <= whole
    assert 0.7 * hurt <= d.damaged <= hurt  # neighbours in one run count once


def test_a_damaged_length_does_not_block_the_stream(stream, verifies):
    verifies("TLM-003")
    b = bytearray(stream[:5000])
    b[8] = 0xFF
    assert len(Decoder(D).feed(bytes(b))) == len(Decoder(D).feed(stream[:5000])) - 1


def test_a_marker_cut_in_two_after_rubbish(stream, verifies):
    verifies("TLM-001,TLM-003")
    whole = Decoder(D).feed(stream[:400])
    for cut in range(1, 4):
        d = Decoder(D)
        assert d.feed(b"rubbish" + stream[:cut]) == []
        assert d.feed(stream[cut:400]) == whole and d.damaged == 1


def test_lost_packets_are_counted_across_the_wrap(verifies):
    verifies("TLM-003")

    def frame(seq):
        body = struct.pack(">HHHHIHBf", 0x0800 | 104, 0xC000 | seq, 14, 25000, 0, 0, 1, 0.0)
        return SYNC + body + crc16(body).to_bytes(2, "big")
    d = Decoder(D)
    d.feed(frame(0x3FFE) + frame(1))
    assert d.lost == 2
    d.feed(frame(2))
    assert d.lost == 2


def power(t, **values):
    return Packet("power", 0, t * 1_000_000, {"bus_v": 30.0, **values})


def test_limits_need_three_in_a_row(verifies):
    verifies("GND-001")
    m = Monitor(D)
    assert not m.packet(power(1, bus_v=20.0)) and not m.packet(power(2, bus_v=20.0)) and not m.packet(power(3))
    assert not m.packet(power(4, bus_v=20.0)) and not m.packet(power(5, bus_v=20.0))
    news = m.packet(power(6, bus_v=20.0))
    assert [n["level"] for n in news] == ["critical"] and "20.00 V" in news[0]["text"]
    assert not m.packet(power(7, bus_v=20.0))  # said once
    assert [m.packet(power(t)) for t in (8, 9)] == [[], []]
    assert m.packet(power(10))[0]["level"] == "info"


@pytest.mark.parametrize("value,state", [(26.0, "yellow"), (25.99, "red"), (27.6, "ok"), (27.59, "yellow"), (33.4, "ok"), (33.41, "yellow"), (33.81, "red"),
                                         (float("nan"), "red"), (float("inf"), "red")])
def test_edges_of_the_limits(value, state, verifies):
    verifies("GND-001")
    assert Monitor.judge(value, D.fields["bus_v"]["limits"]) == state


def test_silence_is_noticed_once_and_its_end(verifies):
    verifies("GND-002")
    m = Monitor(D)
    m.packet(power(100))
    assert not m.clock(105_000_000)
    assert "No power packets" in m.clock(105_100_000)[0]["text"]
    assert not m.clock(200_000_000)
    assert "again" in m.packet(power(201))[0]["text"]
