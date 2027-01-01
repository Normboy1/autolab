"""Public data: fetched rarely, kept on disk, and with a copy in the repository for when there is no network."""
import dataclasses
import datetime
import json
import os
import pathlib
import time
import urllib.error
import urllib.request

from . import ROOT

CACHE = ROOT / "data/cache"
SNAPSHOT = ROOT / "data/snapshot"
MIN_AGE = 2 * 3600  # CelesTrak asks for no more than one request per file every two hours
LIMIT = 20_000_000
CATALOG_NUMBERS = (25544, 20580, 48274)  # space station, Hubble, Tiangong


def _elements(parts: list[bytes]) -> bytes:
    rows = [row for p in parts for row in json.loads(p)]
    if [r["NORAD_CAT_ID"] for r in rows] != list(CATALOG_NUMBERS):
        raise ValueError("not the satellites that were asked for")
    return json.dumps(rows, indent=1).encode()


def _starts_with(start: bytes):
    def check(parts):
        if not parts[0].startswith(start):
            raise ValueError("not the expected file")
        return parts[0]
    return check


@dataclasses.dataclass(frozen=True)
class Item:
    file: str
    urls: tuple
    check: object
    title: str
    kind: str  # published or computed; what the satellite sends is "simulated"
    text: str


ITEMS = (
    Item("iss_nasa.oem", ("https://nasa-public-data.s3.amazonaws.com/iss-coords/current/ISS_OEM/ISS.OEM_J2K_EPH.txt",), _starts_with(b"CCSDS_OEM_VERS"),
         "Space station trajectory", "published", "NASA Johnson Space Center. Tracked up to its creation date, predicted after it. The standard the station's position is compared with."),
    Item("elements.json", tuple(f"https://celestrak.org/NORAD/elements/gp.php?CATNR={n}&FORMAT=json" for n in CATALOG_NUMBERS), _elements,
         "Orbital elements", "published", "US Space Force measurements, from CelesTrak. The positions shown are computed from them with SGP4, good to a few kilometres."),
    Item("earth_rotation.csv", ("https://celestrak.org/SpaceData/EOP-Last5Years.csv",), _starts_with(b"DATE,MJD,X,Y,UT1-UTC"),
         "Earth rotation", "published", "International Earth Rotation Service, from CelesTrak."),
)


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "spacelab/0.1"})
    with urllib.request.urlopen(request, timeout=20) as r:
        data = r.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("larger than expected")
    return data


def get(item: Item, online: bool = True, cache: pathlib.Path = CACHE, download=fetch) -> dict:
    """Where the newest usable copy is, and what to tell the user about it."""
    kept, problem = cache / item.file, None
    # A failed try also counts: the time of the last one is kept in a file of its own.
    tried = cache / (item.file + ".tried")
    if online and (not tried.exists() or time.time() - tried.stat().st_mtime > MIN_AGE):
        try:
            cache.mkdir(parents=True, exist_ok=True)
            tried.touch()
            data = item.check([download(u) for u in item.urls])
            part = kept.with_suffix(".part")
            part.write_bytes(data)
            os.replace(part, kept)
        except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as e:
            problem = f"Download failed ({e})"
    path = kept if online and kept.exists() else SNAPSHOT / item.file
    copy = "downloaded" if path == kept else "stored"
    when = datetime.datetime.fromtimestamp(kept.stat().st_mtime, datetime.UTC).isoformat(timespec="minutes") if path == kept else "2026-12-29T21:00+00:00"
    return {"path": path, "title": item.title, "kind": item.kind, "text": item.text, "copy": copy, "when": when, "problem": problem, "url": item.urls[0]}


def get_all(online: bool = True) -> dict:
    return {i.file: get(i, online) for i in ITEMS}
