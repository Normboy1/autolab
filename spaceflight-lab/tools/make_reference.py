"""Writes data/reference/sky.csv: Earth orientation, Sun and Moon from ERFA, the standard astronomy library, to check the core against.

    pip install pyerfa==2.0.1.5 numpy && python tools/make_reference.py
"""
import pathlib

import erfa
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
rows = ["# ERFA " + erfa.__version__ + ". time, UT1-UTC (s), GMST (rad), J2000 to TEME by rows (IAU 1976/1980), Sun (m, J2000), Moon (m, J2000)"]
rng = np.random.default_rng(1)
for year, dat in [(2000, 32), (2004, 32), (2010, 34), (2016, 36), (2020, 37), (2024, 37), (2026, 37), (2026, 37), (2027, 37), (2030, 37)] * 3:
    month, day, h, m, s = int(rng.integers(1, 13)), int(rng.integers(1, 29)), int(rng.integers(0, 24)), int(rng.integers(0, 60)), int(rng.integers(0, 60))
    dut1 = round(float(rng.uniform(-0.5, 0.5)), 4)
    d1, d2 = erfa.cal2jd(year, month, day)
    frac = (h * 3600 + m * 60 + s) / 86400
    utc = (d1, d2 + frac)
    tt = (d1, d2 + frac + (dat + 32.184) / 86400)
    gmst = erfa.gmst82(utc[0], utc[1] + dut1 / 86400)
    eq = erfa.nut80(*tt)[0] * np.cos(erfa.obl80(*tt))  # the short equation of the equinoxes, as TEME is defined
    c, sn = np.cos(eq), np.sin(eq)
    teme = np.array([[c, sn, 0], [-sn, c, 0], [0, 0, 1]]) @ erfa.pnm80(*tt)
    earth = erfa.epv00(*tt)[0]
    sun, moon = -earth["p"] * erfa.DAU, erfa.moon98(*tt)["p"] * erfa.DAU
    rows.append(",".join([f"{year}-{month:02}-{day:02}T{h:02}:{m:02}:{s:02}", repr(dut1)] + [f"{float(x):.15g}" for x in [gmst, *teme.ravel(), *sun, *moon]]))
(ROOT / "data/reference/sky.csv").write_text("\n".join(rows) + "\n")
