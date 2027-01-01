"""Draw a flight with faults: map, height and bank, with a mark where the flight computer reported each fault. Needs matplotlib.

    aerosim run scenarios/faults.json --out f.asp && aerosim export f.asp && python tools/plot_faults.py scenarios/faults.json f.asp.csv picture.png
"""
import csv
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTE, GRID, PAPER, BLUE, RED = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb", "#2a78d6", "#d03b3b"
UNITS = ["air data unit 1", "air data unit 2", "air data unit 3", "inertial unit 1", "inertial unit 2", "inertial unit 3", "GPS"]
KINDS = ["silent", "damaged packets", "impossible values", "frozen", "is wrong"]
OTHER = {35: "no air data", 36: "no attitude", 39: "control task hung"}     # the rest follow from these


def main():
    plane = json.load(open(sys.argv[1]))["vehicles"][0]
    with open(sys.argv[2], newline="") as f:
        rows = [{k.split(" [")[0]: v for k, v in r.items()} for r in csv.DictReader(f) if r["vehicle"] == plane["name"]]
    col = {k: [float(r[k]) for r in rows] for k in ("t", "lat", "lon", "alt", "roll", "fc_alt_cmd", "fc_roll_cmd", "fc_faults", "fc_mode")}
    lat0, lon0 = math.radians(plane["lat_deg"]), math.radians(plane["lon_deg"])
    east = lambda lon: (lon - lon0) * 6378.137 * math.cos(lat0)                                      # noqa: E731
    north = lambda lat: (lat - lat0) * 6378.137                                                      # noqa: E731
    marks, before = [], 0
    for i, x in enumerate(col["fc_faults"]):
        for c in range(41):
            if int(x) >> c & 1 and not before >> c & 1 and (c < 35 or c in OTHER):
                marks.append((i, OTHER[c] if c in OTHER else f"{UNITS[c // 5]} {KINDS[c % 5]}"))
        before = int(x)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE})
    fig, axes = plt.subplot_mosaic([["map", "alt"], ["map", "bank"]], figsize=(12, 6.2), facecolor=PAPER, width_ratios=[1, 1.25])
    route = [(east(math.radians(w["lon_deg"])), north(math.radians(w["lat_deg"]))) for w in plane["flight_computer"]["route"]]
    m = axes["map"]
    m.plot(*zip(*route, route[0]), color=MUTE, lw=1.2, ls=(0, (5, 4)), label="Route")
    m.plot([east(x) for x in col["lon"]], [north(x) for x in col["lat"]], color=BLUE, lw=2, label="Flown")
    m.set_aspect("equal")
    m.set_title("Map, km", loc="left", fontsize=12)
    t, on = col["t"], next(i for i, x in enumerate(col["fc_mode"]) if x > 0)
    axes["alt"].plot(t[on:], col["fc_alt_cmd"][on:], color=MUTE, lw=1.2, ls=(0, (5, 4)), label="Asked for")
    axes["alt"].plot(t, col["alt"], color=BLUE, lw=2, label="Flown")
    axes["alt"].set_title("Altitude, m", loc="left", fontsize=12, pad=20)
    axes["bank"].plot(t[on:], [math.degrees(x) for x in col["fc_roll_cmd"][on:]], color=MUTE, lw=1.2, ls=(0, (5, 4)))
    axes["bank"].plot(t, [math.degrees(x) for x in col["roll"]], color=BLUE, lw=1.6)
    axes["bank"].set_title("Bank, degrees", loc="left", fontsize=12)
    axes["bank"].set_xlabel("Time, s")
    for n, (i, text) in enumerate(marks, 1):
        x, y = east(col["lon"][i]), north(col["lat"][i])
        m.plot(x, y, "o", ms=17, color=RED, mec=PAPER, mew=2, zorder=5)
        m.text(x, y, str(n), color="white", ha="center", va="center", fontsize=10, fontweight="bold", zorder=6)
        for k in ("alt", "bank"):
            axes[k].axvline(t[i], color=RED, lw=1, alpha=0.7)
        axes["alt"].text(t[i], 1.02, str(n), color=RED, transform=axes["alt"].get_xaxis_transform(), ha="center", fontsize=10, fontweight="bold")
    for ax in axes.values():
        ax.set_facecolor(PAPER)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0)
    m.legend(frameon=False, loc="center", labelcolor=INK)
    axes["alt"].legend(frameon=False, loc="upper left", labelcolor=INK)
    fig.text(0.5, 0.02, "Reported by the flight computer:   " + "     ".join(f"{n}  {text}" for n, (_, text) in enumerate(marks, 1)), ha="center", color=INK, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(sys.argv[3], dpi=110)


if __name__ == "__main__":
    main()
