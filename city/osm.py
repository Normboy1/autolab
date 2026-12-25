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
DEFAULT = os.environ.get("CITY_AREA", "annarbor")          # which city to drive in
AREAS = {
    "annarbor": (42.2760, -83.7520, 42.2840, -83.7400),   # downtown Ann Arbor, Michigan: ~1.0 x 0.9 km
    "losangeles": (34.0415, -118.2610, 34.0510, -118.2480),   # downtown Los Angeles: ~1.2 x 1.05 km
}

# how busy each city is: cars kept within `bubble` metres of the ego, share of drivers who change lanes, ...
TRAFFIC = {
    "annarbor": dict(n_cars=40),
    "losangeles": dict(n_cars=130, bubble=260.0, jaywalk=0.05, lane_changes=True, mixed=True),
}

QUERY = """[out:json][timeout:90];
(way["highway"]({b});way["building"]({b});node["highway"~"traffic_signals|stop|crossing"]({b}););
out body;>;out skel qt;"""


def fetch(area: str = DEFAULT, refresh: bool = False) -> dict:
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
