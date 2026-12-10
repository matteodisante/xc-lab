"""figures/equal_windows and figures/equal_windows_AS of the groups outline v3.

equal_windows: the group gap of alpha* on equal windows of the paired flights, per terrain (columns), rows G - A of the flight and G - A of the route at uniform speed. Solid line
with its 90% band (pilot x day pigeonhole bootstrap): A reweighted to the position of the G windows (the numbers quoted); thin dashed line: raw (A not reweighted). One colour
per window length L = 1000, 2000, 4000 s (darker for longer windows); a line stops at 0.8 L. From out/relief80_groups_v3.json, key item2_terrain.

equal_windows_AS (Suppl.): A - S of alpha* of the flight on all windows (position and flight type differ between A and S, so it is not a group effect), from out/relief80_groups_equal.json.

    common/memguard.sh 1 uv run python -m analyses.motion.group.figures_v3
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion.group import equal_windows as ew
from analyses.motion.group import figures_sag as fg
from analyses.motion.group import v3
from analyses.motion.group.figures_equal import SHADE_OF_L, tint
from common import palette

ROWS = (("flight", r"$\alpha^*_G-\alpha^*_A$ (flight)", (-0.03, 0.06)), ("route", r"$\alpha^*_G-\alpha^*_A$ (route)", (-0.03, 0.06)))


def gap_figure():
    res = json.loads(v3.OUT.read_text())["item2_terrain"]
    fs.apply(8)
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN, 4.4), sharex=True, sharey="row", gridspec_kw=dict(hspace=0.14, wspace=0.08))
    for j, t in enumerate(ew.TERRAINS):
        for i, (obj, label, ylim) in enumerate(ROWS):
            ax = axes[i, j]
            ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            for L in ew.LS:
                r = res[str(L)][t]
                if not r:
                    continue
                color = tint(palette.GAP["G-A"], SHADE_OF_L[L])
                raw, wgt = r["gap_raw"][obj]["series"], r["gap_w"][obj]["series"]
                ax.plot(raw["lags"], raw["value"], color=color, lw=0.7, ls="--")
                fg.band(ax, wgt["lags"], wgt["value"], wgt["lo"], wgt["hi"], color, lw=1.6, shade=0.15)
            ax.set(xscale="log", xlim=(60, 4e3), ylim=ylim)
            if i == 0:
                ax.set_title(fg.LABEL[t])
            if j == 0:
                ax.set_ylabel(label)
            if i == 1:
                ax.set_xlabel("lag (s)")
    handles = [Line2D([], [], color=tint(palette.GAP["G-A"], SHADE_OF_L[L]), lw=1.6, label=f"L = {L} s") for L in ew.LS]
    handles += [Line2D([], [], color="k", lw=1.6, label="A at the position of G"), Line2D([], [], color="k", lw=0.7, ls="--", label="raw")]
    axes[0, 0].legend(handles=handles, frameon=False, loc="upper left", fontsize=6.5)
    fg.save(fig, "equal_windows")


def as_figure():
    res = json.loads(ew.OUT.read_text())["results"]
    fs.apply(8)
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.4), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08))
    for j, t in enumerate(ew.TERRAINS):
        ax = axes[j]
        ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
        for L in ew.LS:
            g = res[str(L)][t]["gap"].get("all A-S")
            if not g:
                continue
            s = g["flight"]["series"]
            fg.band(ax, s["lags"], s["value"], s["lo"], s["hi"], tint(palette.GAP["A-S"], SHADE_OF_L[L]), lw=1.6, shade=0.15, label=f"L = {L} s")
        ax.set(xscale="log", xlim=(60, 4e3), ylim=(-0.02, 0.12), xlabel="lag (s)", title=fg.LABEL[t])
        if j == 0:
            ax.set_ylabel(r"$\alpha^*_A-\alpha^*_S$ (flight)")
            ax.legend(frameon=False, loc="upper left", fontsize=7)
    fg.save(fig, "equal_windows_AS")


if __name__ == "__main__":
    gap_figure()
    as_figure()
