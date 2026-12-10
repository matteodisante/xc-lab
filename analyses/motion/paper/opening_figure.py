"""figures/opening.pdf + png from out/relief80_opening.json: (a) histogram of rho per terrain, (b) route C(u) per terrain, returned (dashed) against open (solid).

    MEMGUARD_OFF=1 uv run python -m analyses.motion.paper.opening_figure
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion import freeze as fz
from analyses.motion.paper import opening
from common import palette

HERE = Path(__file__).parent
FIGURES = fz.FIGURES  # paper/figures, or paper/out/freeze/figures under XC_FREEZE=1
COLOR = palette.TERRAIN
LABEL = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
LS = {"returned": "--", "open": "-"}


def panel_hist(ax, S, leg=6, xlabel=r"$\rho$ = |landing $-$ take-off| / max distance"):
    h = S["rho_hist"]
    e = np.array(h["edges"])
    x = (e[:-1] + e[1:]) / 2
    for t, short in (("lowland", "lowland"), ("low mountains", "low"), ("high mountains", "high")):
        n = np.array(h[t], float)
        ax.step(e, np.r_[n, n[-1]] / n.sum(), where="post", color=COLOR[short], lw=fs.LW, label=LABEL[short])
    for v in (opening.LOW, opening.HIGH):
        ax.axvline(v, color=fs.GUIDE, lw=0.6, ls=":")
    ax.set(xlabel=xlabel, ylabel="share of flights", xlim=(0, 1))
    ax.legend(frameon=False, fontsize=leg, loc="center")


def panel_c(ax, S):
    for short in ("lowland", "low", "high"):
        for cl in ("returned", "open"):
            g = S.get("legs", {}).get("groups", {}).get(f"{LONG[short]}/{cl}")
            if not g or not g.get("decomp_flight"):
                continue
            d = g["decomp_flight"]
            u = np.array(d["u_m"]) / 1e3
            c = d["curves"]["C_all"]
            k = u <= 70
            ax.fill_between(u[k], np.array(c["band"][0], float)[k], np.array(c["band"][1], float)[k], color=COLOR[short], alpha=0.25, lw=0)
            ax.plot(u[k], np.array(c["value"], float)[k], color=COLOR[short], ls=LS[cl], lw=fs.LW)
    ax.set(yscale="log", xlim=(0, 70), ylim=(0.03, 1.05), xlabel=r"$u$ (km)", ylabel=r"$C(u)$ of the route")
    ax.legend(handles=[Line2D([], [], color="0.3", ls=LS[cl], lw=fs.LW, label=cl) for cl in ("returned", "open")], frameon=False, fontsize=6, loc="lower right")


def main(src=None, suffix=""):
    """src: the JSON to draw (default opening.OUT); suffix: added to the file name (relief80dep_figures.py: `_dep`)."""
    S = json.loads((src or opening.OUT).read_text())
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 3.3), gridspec_kw={"wspace": 0.35})
    panel_hist(axes[0], S)
    panel_c(axes[1], S)
    for a, l in zip(axes, "ab"):
        fs.letter(a, l, x=-0.2)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"opening{suffix}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
