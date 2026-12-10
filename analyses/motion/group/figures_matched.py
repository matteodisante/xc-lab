"""figures/matched_SAG: the gaps of alpha* against the length- and position-matched controls (matched.py), from out/relief80_groups_matched.json.

Columns the three terrains (all flights of the terrain), alpha* of the flight. Top row: A - S (dashed: all A stretches against whole S flights, as ga/as_terrain)
and A - S* (solid with its 90% band: against windows of S of the same duration and position). Bottom row: G - A (dashed) and G - A* (solid, windows of A).

    common/memguard.sh 1 uv run python -m analyses.motion.group.figures_matched
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs
from analyses.motion.group import figures_sag as fg
from analyses.motion.group import matched
from common import palette

ROWS = (("A-S", "A-S*", r"$\alpha^*_A-\alpha^*_S$", "A-S"), ("G-A", "G-A*", r"$\alpha^*_G-\alpha^*_A$", "G-A"))  # current, control, label, colour key
LABEL = fg.LABEL


def main():
    res = json.loads(matched.OUT.read_text())
    fs.apply(8)
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN, 4.4), sharex=True, sharey="row", gridspec_kw=dict(hspace=0.14, wspace=0.08))
    for j, t in enumerate(matched.TERRAINS):
        g = res["subsets"][t]["gap"]["flight"]
        for i, (cur, ctl, label, key) in enumerate(ROWS):
            ax = axes[i, j]
            color = palette.GAP[key]
            ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            s = g[cur]["series"]
            ax.plot(s["lags"], s["value"], color=color, ls="--", lw=1.3, label=f"{cur.replace('-', ' − ')}: whole stretches")
            s = g[ctl]["series"]
            fg.band(ax, s["lags"], s["value"], s["lo"], s["hi"], color, lw=1.8, label=f"{ctl.replace('-', ' − ')}: matched windows")
            ax.set(xscale="log", xlim=(60, 3e4), ylim=(-0.12, 0.30) if i == 0 else (-0.10, 0.06))
            if i == 0:
                ax.set_title(LABEL[t])
            if j == 0:
                ax.set_ylabel(label)
                ax.legend(frameon=False, loc="upper left", fontsize=7)
            if i == 1:
                ax.set_xlabel("lag (s)")
    fg.save(fig, "matched_SAG")


if __name__ == "__main__":
    main()
