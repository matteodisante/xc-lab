"""figures/itt_by_class of the class check (v5_class.py, out/[freeze/]relief80_groups_v5_class.json).

Rows: terrains (lowland, low mountains, high mountains). Columns: opening class of the parent flight (open rho > 0.8, between, returned rho < 0.2) and the pooled windows (the headline).
Curves: the ITT gap alpha*_G - alpha*_A of the flight against the lag, A reweighted on position x hour inside the class, one shade per window length L = 1000, 2000, 4000 s (a curve stops at 0.8 L),
with its 95% band (pilot x calendar-day bootstrap).

    XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 1 uv run python -m analyses.motion.group.figures_v5
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion.group import equal_windows as ew
from analyses.motion.group import figures_sag as fg
from analyses.motion.group import v4, v5_class as v5
from analyses.motion.group.figures_equal import tint
from common import palette

SHADE_OF_L = {1000: 0.45, 2000: 0.8, 4000: 1.0}
COLUMNS = (("open", r"open ($\rho>0.8$)"), ("between", "between"), ("returned", r"returned ($\rho<0.2$)"), ("pooled", "all flights"))


def itt_by_class():
    res = json.loads(v5.OUT.read_text())
    Ls = [int(k) for k in res if k != "params"]
    fs.apply(8)
    fig, axes = plt.subplots(3, 4, figsize=(fs.TEXT_WIDTH_IN, 5.6), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.14, wspace=0.08))
    for i, t in enumerate(ew.TERRAINS):
        for j, (c, title) in enumerate(COLUMNS):
            ax = axes[i, j]
            ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            for L in Ls:
                g = res[str(L)][t]["gap"][c]
                if not g or not g.get("gap_w"):
                    if L == Ls[-1]:
                        ax.text(0.5, 0.5, f"too few flights\n({res[str(L)][t]['gap'][c]['counts']['flights'] if g else 0})", transform=ax.transAxes, ha="center", va="center", fontsize=6, color=fs.GUIDE)
                    continue
                s = g["gap_w"][v5.KEY]
                fg.band(ax, s["lags"], s["value"], s["lo"], s["hi"], tint(palette.GAP["G-A"], SHADE_OF_L[L]), lw=1.4, shade=0.15)
            ax.set(xscale="log", xlim=(60, 3e3), ylim=(-0.045, 0.06))
            if i == 0:
                ax.set_title(title, fontsize=7)
            if j == 0:
                ax.set_ylabel(fg.LABEL[t] + "\n" + r"$\alpha^*_G-\alpha^*_A$ (flight)")
            if i == 2:
                ax.set_xlabel("lag (s)")
    handles = [Line2D([], [], color=tint(palette.GAP["G-A"], SHADE_OF_L[L]), lw=1.6, label=f"L = {L} s") for L in Ls]
    axes[0, 0].legend(handles=handles, frameon=False, loc="upper left", fontsize=5.5)
    fg.save(fig, "itt_by_class")


if __name__ == "__main__":
    itt_by_class()
