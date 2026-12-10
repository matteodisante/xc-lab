"""figures/equal_windows: the group gaps of alpha* on windows of equal length for G, A and S (equal_windows.py), from out/relief80_groups_equal.json.

Columns the three terrains (all opening classes), alpha* of the flight. Top row: G - A on the paired flights (those with a G and an A window of that length).
Bottom row: A - S (S windows of the solo flights of the terrain). One line per window length L (1000, 2000, 4000 s), darker for longer windows, with its 90% band; a
line stops at 0.8 L.

    common/memguard.sh 1 uv run python -m analyses.motion.group.figures_equal
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from analyses.motion import figstyle as fs
from analyses.motion.group import equal_windows as ew
from analyses.motion.group import figures_sag as fg
from common import palette

ROWS = (("paired G-A", r"$\alpha^*_G-\alpha^*_A$ (paired flights)", "G-A", (-0.03, 0.06)), ("all A-S", r"$\alpha^*_A-\alpha^*_S$", "A-S", (-0.02, 0.12)))
SHADE_OF_L = {1000: 0.45, 2000: 0.72, 4000: 1.0}  # share of the row colour (the rest is white): longer windows darker


def tint(color, share):
    return tuple(1 - share * (1 - c) for c in to_rgb(color))


def main():
    res = json.loads(ew.OUT.read_text())["results"]
    fs.apply(8)
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN, 4.4), sharex=True, sharey="row", gridspec_kw=dict(hspace=0.14, wspace=0.08))
    for j, t in enumerate(ew.TERRAINS):
        for i, (design, label, key, ylim) in enumerate(ROWS):
            ax = axes[i, j]
            ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            for L in ew.LS:
                g = res[str(L)][t]["gap"].get(design)
                if not g:
                    continue
                s = g["flight"]["series"]
                fg.band(ax, s["lags"], s["value"], s["lo"], s["hi"], tint(palette.GAP[key], SHADE_OF_L[L]), lw=1.6, shade=0.15, label=f"L = {L} s")
            ax.set(xscale="log", xlim=(60, 4e3), ylim=ylim)
            if i == 0:
                ax.set_title(fg.LABEL[t])
            if j == 0:
                ax.set_ylabel(label)
                ax.legend(frameon=False, loc="upper left", fontsize=7)
            if i == 1:
                ax.set_xlabel("lag (s)")
    fg.save(fig, "equal_windows")


if __name__ == "__main__":
    main()
