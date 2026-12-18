"""Sketch of what the pipeline removes before the MSD, on one real track (a sketch of one flight, not a result).

Reads  the IGC file of FLIGHT_ID (catalogue through pieces.select) and its pre-processing, as pieces.cleaned_fixes does.
Writes synthesis/departure_sketch.pdf and .png.
Run    common/memguard.sh 2 uv run python -m synthesis.code.departure_sketch

Raw fixes the pre-processing dropped are found by their row in the IGC file (the cleaned table keeps the row numbers of the raw one):
the ground before take-off and after landing, and the fixes removed by the other rules (spikes, repeated positions).
The departure is the first time the cleaned track is 3 km from its first fix (pieces.departure_time); only the track after it is used.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from xc_dynamics.preprocessing.flight import preprocess
from xc_dynamics.preprocessing.igc import read_igc

from common.lambert import lambert93
from common.palette import TERRAIN
from synthesis.code import pieces
from synthesis.code.msd import NAMES

FLIGHT_ID = 20164536  # chosen among 500 open 1 Hz mountain flights: a ground phase at take-off, then 30 min of local flying in the 3 km circle
RELIEF = "high"
GROUND_KM = 0.15  # half-width of the right panel
RED, ORANGE, GREY = "#e8868a", "#e8820c", "#555555"


def load(flight_id):
    """Raw fixes removed by the cleaning, cleaned fixes before and after the departure, all in km from the first cleaned fix."""
    cat = pieces.select()[0]
    path = pieces.TRACKS / cat.loc[cat.flight_id == flight_id, "local_path"].iloc[0]
    c = yaml.safe_load(pieces.PREPROCESSING.read_text())
    clean, row = preprocess(path, c["altitude"], c["speed"]["median_max_kmh"]["para"], c["speed"]["max_kmh"]["para"],
                            c["excursion"]["window_s"], c["vertical"]["max_ms"]["para"], c["airborne"], c["sampling"]["max_s"])
    raw = read_igc(path)
    removed = raw[~raw.index.isin(clean.index)]
    removed = removed[removed.lat.notna() & removed.lon.notna()]
    t = np.round(clean.t.to_numpy(float))
    xy = np.column_stack(lambert93(clean.lat.to_numpy(), clean.lon.to_numpy()))
    x0 = xy[0].copy()
    rx, ry = lambert93(removed.lat.to_numpy(), removed.lon.to_numpy())
    t_dep = pieces.departure_time(t, xy)
    before = t < t_dep
    dist = np.hypot(*(xy - x0).T)
    i = np.flatnonzero(dist >= pieces.R_DEP_M)[0]
    share = (pieces.R_DEP_M - dist[i - 1]) / (dist[i] - dist[i - 1])
    dep = xy[i - 1] + share * (xy[i] - xy[i - 1])
    km = lambda a: (a - x0) / 1000
    return {"removed": km(np.column_stack([rx, ry])), "before": km(xy[before]), "after": km(xy[~before]), "dep": km(dep),
            "n_raw": len(raw), "n_removed": len(raw) - len(clean), "n_before": int(before.sum()), "n_after": int((~before).sum()),
            "min_before": (t_dep - t[0]) / 60, "interval": row["sampling_s"]}


def draw(axes, d, relief, title=True):
    """Left: the whole track. Middle: the take-off area (the 3 km circle and a margin). Right: the ground fixes at the take-off."""
    colour = TERRAIN[relief]
    theta = np.linspace(0, 2 * np.pi, 200)
    for k, ax in enumerate(axes):
        ax.scatter(*d["removed"].T, s=16 if k == 0 else 8, color=RED, lw=0, zorder=5 if k == 0 else 1)
        ax.scatter(*d["before"].T, s=5 if k == 0 else 8, color=ORANGE, lw=0, zorder=2)
        ax.scatter(*d["after"].T, s=3 if k == 0 else 7, color=colour, lw=0, zorder=3)
        if k < 2:
            ax.plot(3 * np.cos(theta), 3 * np.sin(theta), "--", color=GREY, lw=1.1, zorder=4)
            ax.plot(*d["dep"], "*", color="white", mec="black", ms=13, mew=1.2, zorder=6)
        ax.plot(0, 0, "o", color="white", mec="black", ms=7, mew=1.4, zorder=6)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xlabel("east from take-off (m)" if k == 2 else "east from take-off (km)")
    axes[0].set_ylabel("north from take-off (km)")
    axes[2].set_ylabel("north from take-off (m)")
    for ax in (axes[2].xaxis, axes[2].yaxis):
        ax.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 1000:.0f}"))
    lim = 3.0 * 1.35
    axes[1].set_xlim(-lim, lim)
    axes[1].set_ylim(-lim, lim)
    axes[2].set_xlim(-GROUND_KM, GROUND_KM)
    axes[2].set_ylim(-GROUND_KM, GROUND_KM)
    allx = np.vstack([d["before"], d["after"], d["removed"]])
    pad = 2
    axes[0].set_xlim(min(allx[:, 0].min(), -3.0) - pad, max(allx[:, 0].max(), 3.0) + pad)  # the 3 km circle stays whole
    axes[0].set_ylim(min(allx[:, 1].min(), -3.0) - pad, max(allx[:, 1].max(), 3.0) + pad)
    axes[0].add_patch(plt.Rectangle((-lim, -lim), 2 * lim, 2 * lim, fill=False, ec=GREY, lw=0.8, zorder=4))
    axes[1].add_patch(plt.Rectangle((-GROUND_KM, -GROUND_KM), 2 * GROUND_KM, 2 * GROUND_KM, fill=False, ec=GREY, lw=0.8, zorder=4))
    axes[0].set_title("whole track")
    axes[1].set_title("take-off area")
    axes[2].set_title("ground fixes at take-off")
    if title:
        axes[0].figure.suptitle(
            f"{NAMES[relief].capitalize()} flight: removed by cleaning {d['n_removed']} fixes ({d['n_removed'] / 60:.0f} min), "
            f"before departure {d['n_before']} fixes ({d['min_before']:.0f} min), used {d['n_after']} fixes", fontsize=11)


def main():
    d = load(FLIGHT_ID)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    draw(axes, d, RELIEF)
    handles = [Line2D([], [], marker="o", ls="", color=RED, ms=4, label="removed by cleaning"),
               Line2D([], [], marker="o", ls="", color=ORANGE, ms=4, label="before departure (not used)"),
               Line2D([], [], marker="o", ls="", color=TERRAIN[RELIEF], ms=4, label="after departure (used)"),
               Line2D([], [], ls="--", color=GREY, label="3 km circle"),
               Line2D([], [], marker="o", ls="", mfc="white", mec="black", ms=7, label="first cleaned fix"),
               Line2D([], [], marker="*", ls="", mfc="white", mec="black", ms=11, label="departure")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    out = pieces.OUT / "departure_sketch"
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=170)
    print(d["n_raw"], d["n_removed"], d["n_before"], d["n_after"], d["min_before"], d["interval"], file=sys.stderr)


if __name__ == "__main__":
    main()
