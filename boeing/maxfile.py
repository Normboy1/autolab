"""Read meshes out of a 3ds Max (.max) scene without 3ds Max.

A .max file is an OLE compound file whose "Scene" stream is a tree of chunks (u16 type, u32 length, top bit
= container). This reads what the Boeing 767 scene uses: Node -> Position/Rotation/Scale controller, pivot offset,
Editable Mesh, Standard and Multi/Sub-Object materials. It is not a general importer.
"""
from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass

import numpy as np

END = 0xFFFFFFFE


def ole_streams(b: bytes) -> dict[str, bytes]:
    """{name: bytes} for every stream of an OLE compound file."""
    if b[:8] != bytes.fromhex("d0cf11e0a1b11ae1"):
        raise ValueError("not an OLE compound file, so not a .max scene")
    size, msize = 1 << struct.unpack_from("<H", b, 30)[0], 1 << struct.unpack_from("<H", b, 32)[0]
    dir0, cutoff, mfat0, difat0 = (struct.unpack_from("<I", b, o)[0] for o in (48, 56, 60, 68))
    sector = lambda i: b[(i + 1) * size:(i + 2) * size]                      # noqa: E731
    difat = list(struct.unpack_from("<109I", b, 76))
    while difat0 < END - 1:
        s = struct.unpack(f"<{size // 4}I", sector(difat0))
        difat += s[:-1]
        difat0 = s[-1]
    fat = np.concatenate([np.frombuffer(sector(i), "<u4") for i in difat if i < END - 1])

    def chain(i, table, get):
        out = []
        while i < END - 1:
            if len(out) > len(table):
                raise ValueError("corrupt file: looping sector chain")
            out.append(get(i))
            i = int(table[i])
        return b"".join(out)

    d = chain(dir0, fat, sector)
    mfat = np.frombuffer(chain(mfat0, fat, sector), "<u4")
    entries = []
    for o in range(0, len(d), 128):
        n = struct.unpack_from("<H", d, o + 64)[0]
        entries.append((d[o:o + max(n - 2, 0)].decode("utf-16le"), d[o + 66], *struct.unpack_from("<IQ", d, o + 116)))
    mini = chain(entries[0][2], fat, sector)
    out = {}
    for name, kind, start, length in entries:
        if kind == 2:
            s = (chain(start, mfat, lambda i: mini[i * msize:(i + 1) * msize]) if length < cutoff else chain(start, fat, sector))[:length]
            out[name] = gzip.decompress(s) if s[:2] == b"\x1f\x8b" else s
    return out


def chunks(b, o=0, end=None):
    """[(type, bytes or nested list)]"""
    end, out = len(b) if end is None else end, []
    while o + 6 <= end:
        t, n = struct.unpack_from("<HI", b, o)
        h, nested = 6, n >> 31
        n &= 0x7FFFFFFF
        if n == 0:                                                           # 64-bit length follows
            n, h = struct.unpack_from("<Q", b, o + 6)[0], 14
            nested, n = n >> 63, n & ((1 << 63) - 1)
        if n < h or o + n > end:
            raise ValueError("corrupt scene chunk")
        out.append((t, chunks(b, o + h, o + n) if nested else b[o + h:o + n]))
        o += n
    return out


def _get(c, t):
    return next((x for k, x in c if k == t), None)


@dataclass
class Part:
    name: str
    vertices: np.ndarray           # scene units, world frame
    faces: np.ndarray
    material: np.ndarray           # material id per face


def read(data: bytes) -> list[Part]:
    s = ole_streams(data)
    stream = lambda p: next(v for k, v in s.items() if k.startswith(p))      # noqa: E731
    names = [next((x.decode("utf-16le") for k, x in c if k == 0x2042), "?") for _, c in chunks(stream("ClassDirectory"))]
    objs = chunks(stream("Scene"))[0][1]
    cls = lambda i: names[objs[i][0]] if objs[i][0] < len(names) else "?"    # noqa: E731

    def refs(i):
        c = objs[i][1]
        if (r := _get(c, 0x2034)) is not None:
            return dict(enumerate(np.frombuffer(r, "<i4").tolist()))
        if (r := _get(c, 0x2035)) is not None:
            a = np.frombuffer(r, "<i4").tolist()[1:]
            return dict(zip(a[::2], a[1::2]))
        return {}

    out = []
    for i in range(len(objs)):
        if cls(i) != "Node" or cls(o := refs(i).get(1, 0)) != "Editable Mesh":
            continue
        node, r = objs[i][1], refs(i)
        f4 = lambda x: np.frombuffer(x, "<f4").astype(float)                 # noqa: E731
        pos, rot, scale = (objs[k][1] for k in (refs(r[0])[j] for j in range(3)))
        same = (np.allclose(np.abs(f4(_get(rot, 0x2504))), [0, 0, 0, 1], atol=1e-4) and np.allclose(f4(_get(scale, 0x2505))[:3], 1)
                and np.allclose(np.abs(f4(_get(node, 0x96B))), [0, 0, 0, 1], atol=1e-4) and np.allclose(f4(_get(node, 0x96C))[:3], 1))
        if not same:
            raise ValueError("rotated or scaled parts are not supported")
        g = _get(objs[o][1], 0x8FE)
        v = np.frombuffer(_get(g, 0x914), "<f4", offset=4).reshape(-1, 3).astype(float)
        f = np.frombuffer(_get(g, 0x912), "<u4", offset=4).reshape(-1, 5)    # a, b, c, smoothing groups, flags + material id
        if f[:, :3].max() >= len(v):
            raise ValueError("corrupt mesh")
        out.append(Part(_get(node, 0x962).decode("utf-16le"), v + f4(_get(pos, 0x2503)) + f4(_get(node, 0x96A)),
                        f[:, :3].astype(np.int64), (f[:, 4] >> 16).astype(int)))
    return out
