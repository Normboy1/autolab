"""Writes data/reference/passes.csv: passes of the space station and Hubble by Skyfield, to check the core against.

    pip install skyfield==1.55 && python tools/make_passes.py
"""
import json
import pathlib

from skyfield.api import EarthSatellite, load, wgs84

ROOT = pathlib.Path(__file__).resolve().parent.parent
ts = load.timescale(builtin=True)
t0, t1 = ts.utc(2026, 12, 30), ts.utc(2026, 12, 31)
rows = ["# Skyfield 1.55, above 5 degrees, no refraction. catalog number, station, rise, highest, set (UTC), highest elevation (deg)"]
for e in json.loads((ROOT / "data/snapshot/elements.json").read_text())[:2]:
    sat = EarthSatellite.from_omm(ts, {**e, "MEAN_MOTION_DDOT": 0})
    for i, s in enumerate(json.loads((ROOT / "data/stations.json").read_text())["stations"]):
        place = wgs84.latlon(s["lat"], s["lon"], s["alt"])
        found, row = zip(*sat.find_events(place, t0, t1, altitude_degrees=5.0)), []
        for t, kind in found:
            if kind == 0:
                row = [t]
            elif row:
                row.append(t)
                if kind == 2:
                    if len(row) == 3:
                        top = (sat - place).at(row[1]).altaz()[0].degrees
                        rows.append(f"{e['NORAD_CAT_ID']},{i}," + ",".join(x.utc_iso(places=3).rstrip("Z") for x in row) + f",{top:.3f}")
                    row = []
(ROOT / "data/reference/passes.csv").write_text("\n".join(rows) + "\n")
print(len(rows) - 1, "passes")
