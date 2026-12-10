"""figures/departure_radius.pdf + png from out/relief80_departure_radius.json.
(a) alpha* of the flight at 9350 s against the departure radius, per terrain x rho class (open solid, returned dashed), 90% band (pilots x blocks).
(b) turn-backs per 100 km after departure against the radius, same lines, log scale, 90% two-way band.
The 3 km points are on the same 20% sample as the 5 and 10 km ones. A cell where the lag grid does not reach 9350 s (too few flights: lowland returned) is not drawn in (a).

    MEMGUARD_OFF=1 uv run python -m analyses.motion.paper.departure_radius_figure
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion.paper import departure_radius as dr
from common import palette

HERE = Path(__file__).parent
FIGURES = HERE / "figures"
LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
STYLE = {"open": "-", "returned": "--"}
JITTER = {"open": -0.12, "returned": 0.12}  # km, so the bands of the two classes do not overlap


def series(S, key, get):
    """(radii, values, lo, hi) of terrain/class `key`; get(entry) -> (value, lo, hi)."""
    xs, v, lo, hi = [], [], [], []
    for r in dr.RADII_KM:
        e = S["radii"][str(r)].get(key)
        if e is None:
            continue
        if get(e)[0] is None:
            continue
        a, b, c = get(e)
        xs.append(r)
        v.append(a)
        lo.append(b)
        hi.append(c)
    return xs, v, lo, hi


def panel(ax, S, get, ylabel, log=False):
    for t in dr.TERR:
        for c in dr.CLASSES:
            xs, v, lo, hi = series(S, f"{LONG[t]}/{c}", get)
            x = [r + JITTER[c] for r in xs]
            col = palette.TERRAIN[t]
            ax.errorbar(x, v, yerr=[[a - b for a, b in zip(v, lo)], [h - a for a, h in zip(v, hi)]], color=col, ls=STYLE[c], lw=fs.LW, marker="o", ms=4,
                        mfc=col if c == "open" else "white", mec=col, capsize=0, elinewidth=0.8)
    ax.set(xlabel="departure radius (km)", ylabel=ylabel, xticks=dr.RADII_KM)
    if log:
        ax.set_yscale("log")


def main():
    S = json.loads(dr.OUT.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 3.0), gridspec_kw={"wspace": 0.35})
    panel(axes[0], S, lambda e: (None,) * 3 if e["alpha_9350"] is None or e["alpha_9350"]["lag"] != 9350 else (e["alpha_9350"]["value"], *e["alpha_9350"]["band"]), r"$\alpha^*$ of the flight at 9350 s")
    panel(axes[1], S, lambda e: (e["turnbacks_per_100km"]["per_100km"], *e["turnbacks_per_100km"]["band90"]), "turn-backs / 100 km after departure", log=True)
    handles = [Line2D([], [], color=palette.TERRAIN[t], lw=fs.LW, label=LONG[t]) for t in dr.TERR]
    handles += [Line2D([], [], color="0.3", ls=STYLE[c], marker="o", ms=4, mfc="0.3" if c == "open" else "white", lw=fs.LW, label=f"{c} (rho of the flight)") for c in dr.CLASSES]
    axes[0].legend(handles=handles, frameon=False, fontsize=6, loc="center", bbox_to_anchor=(0.5, 0.57))
    for a, l in zip(axes, "ab"):
        fs.letter(a, l, x=-0.2)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"departure_radius.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
