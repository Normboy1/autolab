"""Published reference grids, fetched on demand into runs/aerostudio/grids/ (never committed).

The NASA Turbulence Modeling Resource NACA 0012 grid family is what the TMR code-to-code results were
computed on, so the V-N12 checks use it: a disagreement then says something about the solver, not about
our own mesh generator (which is scored separately, as experimental).
"""
from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

# turbmodels.larc.nasa.gov serves a broken TLS chain; the Internet Archive copy is byte-identical and
# fetched with certificate checks on.
TMR = "https://web.archive.org/web/2025id_/https://turbmodels.larc.nasa.gov/NACA0012numerics_grids/"
GRIDS = {
    # level: (file, points i x j)   Family I (TE spacing 1.25e-4 c), farfield ~500 c, wall spacing ~1e-7 x 2^(7-level)
    5: ("n0012familyI.5.p2dfmt.gz", (449, 129)),
    4: ("n0012familyI.4.p2dfmt.gz", (897, 257)),
    3: ("n0012familyI.3.p2dfmt.gz", (1793, 513)),
}


def tmr_naca0012(level=5, cache=None):
    """Path to the TMR NACA 0012 Family I grid at `level` (5 = 449x129, coarsest provided here)."""
    name, _ = GRIDS[level]
    cache = Path(cache or Path(__file__).resolve().parents[2] / "runs" / "aerostudio" / "grids")
    cache.mkdir(parents=True, exist_ok=True)
    p = cache / name
    if not p.exists():
        tmp = p.with_suffix(".part")
        req = urllib.request.Request(TMR + name, headers={"User-Agent": "aerostudio/0.1"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as fh:
                    while chunk := r.read(1 << 20):
                        fh.write(chunk)
                break
            except urllib.error.HTTPError as e:              # the archive throttles with 503s
                if e.code not in (429, 502, 503, 504) or attempt == 4:
                    raise
                time.sleep(10 * (attempt + 1))
        tmp.rename(p)
    return p


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()
