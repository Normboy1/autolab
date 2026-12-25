"""Real F1 telemetry through FastF1 (public timing data; cached under runs/motorsport/fastf1/).

Each lap is the fastest qualifying lap of a session: speed vs distance, sampled ~4 Hz (car data) merged with
position. Simulated and real traces are compared on lap fraction, after one circular shift that lines up
the database's start point with the timing line.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parents[1] / "runs" / "motorsport" / "fastf1"

# circuit altitude [m] (air density through ISA: Mexico City's thin air is worth ~25 km/h of top speed)
ALTITUDE = {"Catalunya": 115, "Silverstone": 153, "Budapest": 264, "Suzuka": 45, "Austin": 165, "Sakhir": 7,
            "Spielberg": 677, "Montreal": 13, "MexicoCity": 2238, "SaoPaulo": 785, "Monza": 162, "Spa": 410}

# database track -> FastF1 event name (only events whose layout matches the database, ~2019-2020 layouts)
EVENTS = {"Catalunya": "Spain", "Silverstone": "British", "Budapest": "Hungary", "Suzuka": "Japan",
          "Austin": "United States", "Sakhir": "Bahrain", "Spielberg": "Austria", "Montreal": "Canada",
          "MexicoCity": "Mexico", "SaoPaulo": "Sao Paulo", "Monza": "Italy", "Spa": "Belgium"}


@dataclass
class TelemetryLap:
    track: str
    year: int
    driver: str
    lap_time: float
    frac: np.ndarray       # distance / lap distance
    speed: np.ndarray      # [km/h]
    throttle: np.ndarray
    brake: np.ndarray
    gear: np.ndarray
    compound: str = ""

    @property
    def wet(self):
        return self.compound.upper() in ("INTERMEDIATE", "WET")


def fastest_qualifying_lap(track, year=2022):
    import fastf1
    logging.getLogger("fastf1").setLevel(logging.ERROR)
    CACHE.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE))
    ses = fastf1.get_session(year, EVENTS[track], "Q")
    ses.load(laps=True, telemetry=True, weather=False, messages=False)
    lap = ses.laps.pick_fastest()
    tel = lap.get_telemetry()
    d = tel["Distance"].to_numpy(float)
    return TelemetryLap(track, year, str(lap["Driver"]), float(lap["LapTime"].total_seconds()), d / d.max(),
                        tel["Speed"].to_numpy(float), tel["Throttle"].to_numpy(float),
                        tel["Brake"].to_numpy(float), tel["nGear"].to_numpy(float), str(lap["Compound"]))


def on_grid(lap: TelemetryLap, n=1000):
    u = np.linspace(0, 1, n, endpoint=False)
    return u, np.interp(u, lap.frac, lap.speed)


def best_shift(v_sim, v_tel):
    """Circular shift (in samples) of v_sim that best matches v_tel (max correlation)."""
    n = len(v_tel)
    a = (v_sim - v_sim.mean()) / v_sim.std()
    b = (v_tel - v_tel.mean()) / v_tel.std()
    xc = np.fft.irfft(np.fft.rfft(b) * np.conj(np.fft.rfft(a)), n)
    return int(np.argmax(xc))
