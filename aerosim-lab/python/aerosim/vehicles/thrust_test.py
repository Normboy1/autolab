"""Thrust-stand data -> the engine's propulsion model (per motor).

Input: a CSV (or a list of row dicts), one row per throttle step of ONE motor + prop. The
columns are found by name, with the unit taken from the name, so exports from the common
stands (RCbenchmark / Tyto "Thrust (kgf)", "ESC signal (µs)", "Motor Optical Speed (RPM)" ...)
work as they are:

    throttle   0..1, 0..100 %, or the ESC signal in µs (1000..2000)       required
    thrust     g, kg / kgf, N, lbf, oz                                   required
    rpm        motor speed                                               optional (better)
    current    A                                                         optional
    voltage    V                                                         optional
    torque     N m                                                       optional
    power      W (electrical)                                            optional

Out: max thrust and rotor speed at full throttle (extrapolated if the test stops short),
the yaw torque ratio, and, with rpm, a measured static propeller table (CT, CP against rpm)
in the UIUC format the engine's "table" prop model reads. The engine runs rotor speed
linear in the command; `fit_rms_pct` says how well thrust(throttle) is then reproduced.
"""
import csv
import json
import math
import os
import re

import numpy as np

RHO = 1.225
G = 9.81

_UNITS = {"thrust": [("kgf", G), ("kg", G), ("lbf", 4.44822), ("oz", 0.278014), ("gf", G / 1000), ("(g)", G / 1000),
                     ("_g", G / 1000), (" g", G / 1000), ("grams", G / 1000), ("gram", G / 1000), ("(n)", 1.0),
                     ("_n", 1.0), (" n", 1.0), ("newton", 1.0)]}


def _find(cols, *pats, avoid=()):
    for p in pats:
        for c in cols:
            lc = c.lower()
            if re.search(p, lc) and not any(re.search(a, lc) for a in avoid):
                return c
    return None


def read_rows(src):
    if isinstance(src, (list, tuple)):
        return [dict(r) for r in src]
    with open(src, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t") if sample else csv.excel
        return [r for r in csv.DictReader(f, dialect=dialect)]


def _col(rows, c):
    out = []
    for r in rows:
        try:
            out.append(float(str(r[c]).strip()))
        except (TypeError, ValueError, KeyError):
            out.append(float("nan"))
    return np.array(out)


def parse(src):
    """-> dict of numpy arrays in SI: u (0..1), thrust N, rpm, current A, voltage V, torque N m, power W."""
    rows = read_rows(src)
    if not rows:
        raise ValueError("thrust test: no rows")
    cols = list(rows[0].keys())
    c_thr = _find(cols, r"thrust")
    c_u = _find(cols, r"throttle", r"esc ?signal", r"pwm", r"command", r"input", r"^u$", avoid=(r"time",))
    if c_thr is None or c_u is None:
        raise ValueError(f"thrust test: need a throttle and a thrust column, found {cols}")
    T = _col(rows, c_thr)
    lc = c_thr.lower()
    scale = next((s for k, s in _UNITS["thrust"] if k in lc), None)
    if scale is None:                                   # no unit in the name: guess from the size
        scale = G / 1000 if np.nanmax(T) > 50 else 1.0
    T = T * scale
    u = _col(rows, c_u)
    lu = c_u.lower()
    if "µs" in lu or "us)" in lu or "pwm" in lu or np.nanmax(u) > 200:
        u = (u - 1000.0) / 1000.0
    elif "%" in lu or np.nanmax(u) > 1.5:
        u = u / 100.0
    out = {"u": u, "thrust": T}
    for key, pats, avoid in (("rpm", (r"optical.*rpm", r"rpm", r"speed"), (r"air",)),
                             ("current", (r"current", r"\(a\)", r"amps?"), ()),
                             ("voltage", (r"voltage", r"\(v\)", r"volts?"), ()),
                             ("torque", (r"torque",), ()),
                             ("power", (r"electrical power", r"power"), (r"mechanical",))):
        c = _find(cols, *pats, avoid=avoid)
        if c is not None:
            v = _col(rows, c)
            if key == "torque" and ("n·mm" in c.lower() or "nmm" in c.lower()):
                v = v / 1000.0
            out[key] = np.abs(v) if key == "torque" else v
    ok = np.isfinite(out["u"]) & np.isfinite(out["thrust"]) & (out["u"] >= 0)
    out = {k: v[ok] for k, v in out.items()}
    order = np.argsort(out["u"])
    out = {k: v[order] for k, v in out.items()}
    if len(out["u"]) < 3:
        raise ValueError("thrust test: need at least 3 valid rows")
    return out


def fit_thrust_test(src, diameter_m=None, name="measured_prop", out_dir=None):
    """Fit the engine's propulsion model to a thrust test. Writes the prop table (with rpm data
    and a diameter) to out_dir/<name>.json and returns its path in "table"."""
    d = parse(src)
    u, T = d["u"], d["thrust"]
    # full-throttle thrust: thrust ~ (a u + b)^2 on the upper half, extrapolated to u = 1
    hi = u >= max(0.3, float(np.median(u)) * 0.6)
    if hi.sum() < 3:
        hi = np.ones_like(u, bool)
    k = np.polyfit(u[hi], np.sqrt(np.maximum(T[hi], 0)), 1)
    T_max = float(max(np.polyval(k, 1.0) ** 2, T.max()) if u.max() < 0.98 else T[u >= u.max() - 1e-9].max())
    res = {"max_thrust": T_max, "points": int(len(u))}
    # the engine: rotor speed = u * max_speed (after the lag), thrust ~ speed^2 -> T_max u^2
    model_T = T_max * u ** 2
    m = T > 0.05 * T_max
    res["fit_rms_pct"] = round(float(np.sqrt(np.mean(((model_T[m] - T[m]) / T_max) ** 2)) * 100), 2)
    if "current" in d and np.isfinite(d["current"]).any():
        res["current_curve"] = [[float(a), float(b)] for a, b in zip(T, d["current"]) if np.isfinite(b)]
    if "rpm" in d and np.isfinite(d["rpm"]).sum() >= 3:
        rpm = d["rpm"]
        okr = np.isfinite(rpm) & (rpm > 100)
        kr = np.polyfit(u[okr], rpm[okr], 1)
        rpm_max = float(max(np.polyval(kr, 1.0), rpm[okr].max()) if u.max() < 0.98 else rpm[okr].max())
        res["max_speed"] = rpm_max * 2 * math.pi / 60
    else:
        res["max_speed"] = None
    # yaw torque ratio Q / T
    if "torque" in d and np.isfinite(d["torque"]).sum() >= 3:
        mm = np.isfinite(d["torque"]) & (T > 0.2 * T_max)
        res["torque_ratio"] = float(np.median(d["torque"][mm] / T[mm]))
    elif diameter_m and res["max_speed"] and "power" in d:
        mm = np.isfinite(d["power"]) & (T > 0.2 * T_max) & np.isfinite(d.get("rpm", np.full_like(T, np.nan)))
        if mm.sum() >= 2:
            w = d["rpm"][mm] * 2 * math.pi / 60
            res["torque_ratio"] = float(np.median(0.75 * d["power"][mm] / w / T[mm]))   # ~75 % motor + ESC efficiency
    if "torque_ratio" not in res:
        res["torque_ratio"] = 0.016 if not diameter_m else float(0.031 / (2 * math.pi * 0.10) * diameter_m)
    # measured static prop table
    if diameter_m and res["max_speed"]:
        rpm = d["rpm"]
        okr = np.isfinite(rpm) & (rpm > 300) & (T > 0)
        n = rpm[okr] / 60.0
        ct = T[okr] / (RHO * n ** 2 * diameter_m ** 4)
        if "torque" in d and np.isfinite(d["torque"][okr]).all():
            cp = d["torque"][okr] * 2 * math.pi * n / (RHO * n ** 3 * diameter_m ** 5)
        elif "power" in d and np.isfinite(d["power"][okr]).all():
            cp = 0.75 * d["power"][okr] / (RHO * n ** 3 * diameter_m ** 5)
        elif "current" in d and "voltage" in d:
            cp = 0.75 * d["current"][okr] * d["voltage"][okr] / (RHO * n ** 3 * diameter_m ** 5)
        else:
            cp = res["torque_ratio"] * 2 * math.pi * ct / diameter_m * np.ones_like(ct)
        order = np.argsort(rpm[okr])
        r_s, ct_s, cp_s = rpm[okr][order], ct[order], cp[order]
        keep = np.concatenate([[True], np.diff(r_s) > 1.0])
        table = {"name": name, "description": "measured on a thrust stand (static), fitted by aerosim.vehicles.thrust_test",
                 "diameter_m": diameter_m, "source": "thrust test",
                 "definitions": "CT = T/(rho n^2 D^4); CP = P/(rho n^3 D^5); n in rev/s",
                 "static": {"rpm": [round(float(x), 2) for x in r_s[keep]], "CT": [round(float(x), 6) for x in ct_s[keep]],
                            "CP": [round(float(x), 6) for x in cp_s[keep]]},
                 "sweeps": []}
        out_dir = out_dir or os.getcwd()
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.abspath(os.path.join(out_dir, f"{name}.json"))
        with open(path, "w") as f:
            json.dump(table, f, indent=1)
        res["table"] = path
    if res["max_speed"] is None:
        # no rpm: pick a rotor speed consistent with a typical prop (only the ratio matters to the
        # ideal model, but the motor lag and telemetry use it)
        D = diameter_m or 0.254
        res["max_speed"] = 2 * math.pi * math.sqrt(T_max / (0.1 * RHO * D ** 4))
    return res
