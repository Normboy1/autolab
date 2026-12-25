"""OpenStreetMap download and cache (Overpass API).

Map data (c) OpenStreetMap contributors, available under the Open Database License (ODbL).
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "runs", "city", "osm")
OVERPASS = "https://overpass-api.de/api/interpreter"

# (south, west, north, east)
AREAS = {
    "annarbor": (42.2760, -83.7520, 42.2840, -83.7400),   # downtown Ann Arbor, Michigan: ~1.0 x 0.9 km
}

QUERY = """[out:json][timeout:90];
(way["highway"]({b});way["building"]({b});node["highway"~"traffic_signals|stop|crossing"]({b}););
out body;>;out skel qt;"""


def fetch(area: str = "annarbor", refresh: bool = False) -> dict:
    """The raw Overpass JSON for an area, downloaded once and cached under runs/city/osm/."""
    path = os.path.join(CACHE, f"{area}.json")
    if os.path.exists(path) and not refresh:
        with open(path) as f:
            return json.load(f)
    s, w, n, e = AREAS[area]
    q = QUERY.format(b=f"{s},{w},{n},{e}")
    data = urllib.parse.urlencode({"data": q}).encode()
    for attempt in range(5):
        try:
            req = urllib.request.Request(OVERPASS, data=data, headers={"User-Agent": "autolab-city/0.1"})
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = r.read()
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "wb") as f:
        f.write(raw)
    return json.loads(raw)
