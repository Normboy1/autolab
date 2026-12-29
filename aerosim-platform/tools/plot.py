"""Draw a recording: aerosim export run.asp, then python tools/plot.py run.asp.csv picture.png. Needs matplotlib."""
import csv
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTE, GRID, COLORS = "#0b0b0b", "#52514e", "#e1e0d9", ["#2a78d6", "#1baf7a", "#eda100"]


def main():
    rows = {}
    with open(sys.argv[1], newline="") as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["vehicle"], []).append(r)
    planes = {n: r for n, r in rows.items() if float(r[0]["tas [m/s]"]) > 0}
    get = lambda r, k, s=1.0: [float(x[k]) * s for x in r]                                           # noqa: E731
    deg = 180 / math.pi
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE})
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, facecolor="#fcfcfb")
    for ax, (key, scale, title) in zip(axes, (("alt [m]", 1, "Altitude, m"), ("pitch [rad]", deg, "Pitch, degrees"), ("tas [m/s]", 1, "True airspeed, m/s"))):
        for (name, r), c in zip(planes.items(), COLORS):
            ax.plot(get(r, "t [s]"), get(r, key, scale), color=c, lw=2, label=name)
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.set_facecolor("#fcfcfb")
        ax.grid(color=GRID, lw=0.8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0)
    axes[-1].set_xlabel("Time, s")
    axes[0].legend(frameon=False, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(sys.argv[2], dpi=110)


if __name__ == "__main__":
    main()
