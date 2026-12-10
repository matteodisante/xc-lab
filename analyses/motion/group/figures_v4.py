"""figures/itt_windows and figures/memory_itt of the round-2 referee tests (v4.py, out/relief80_groups_v4.json).

itt_windows: the group gap of alpha* (flight), columns terrains, rows the window length L = 1000, 2000, 4000 s (small multiples, two curves per panel). Design 2: intent-to-treat windows (start points
every 5 min, labelled by the state at the start point), A reweighted on position x hour. Design 1 (windows cut from inside the stretches; no L = 4000 s): A reweighted on position x parent-stretch
length x hour. Weighted curves only, with their bands (pigeonhole bootstrap, 95% in the freeze); the raw and position-only curves stay in the JSON. A line stops at 0.8 L.

memory_itt: ITT windows, G against A reweighted (position x hour). Row 1: the gap of the heading memory C(u) of the route at u = 1, 3, 10 km (band: bootstrap), one marker per L; row 2: turn-backs per
100 km of detectable route (3 km chords inside the window) of G and of A reweighted.

    common/memguard.sh 1 uv run python -m analyses.motion.group.figures_v4
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion.group import equal_windows as ew
from analyses.motion.group import figures_sag as fg
from analyses.motion.group import v4
from analyses.motion.group.figures_equal import tint
from common import palette

SHADE_OF_L = {1000: 0.45, 2000: 0.8, 4000: 1.0}
OBJ = "flight"


DESIGN_COLOR = {2: palette.GAP["G-A"], 1: palette.TERM["topology"]}  # design 2 (every window followed), design 1 (windows kept inside their stretch)
DESIGN_LABEL = {2: "design 2: every window followed", 1: "design 1: kept inside G"}


def itt_windows(save=True):
    """Small multiples: one row per window length L, one column per terrain; each panel has the weighted gap of design 2 (ITT windows) and of design 1 (windows kept inside their stretch; no
    L = 4000 s) with its band, so two curves per panel. The raw and position-only curves are in the JSON (test1_itt gap_raw, test2_current position_only)."""
    res = json.loads(v4.OUT.read_text())
    fs.apply(8)
    fig, axes = plt.subplots(len(v4.LS_ITT), 3, figsize=(0.75 * 7.08, 5.0), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.12, wspace=0.08))  # printed width: 0.75 of the text width (7.08 in)
    for i, L in enumerate(v4.LS_ITT):
        for j, t in enumerate(ew.TERRAINS):
            ax = axes[i, j]
            ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            r2 = res["test1_itt"]["q0.1"][str(L)][t]
            r1 = res["test2_current"].get(str(L), {}).get(t)  # the current design has no L = 4000 s (equal windows cache)
            wgt = {2: r2 and r2["gap_w"], 1: r1 and r1["position_length_hour"] and r1["position_length_hour"]["gap_w"]}
            for d in (2, 1):
                if wgt[d]:
                    q = wgt[d][OBJ]
                    fg.band(ax, q["lags"], q["value"], q["lo"], q["hi"], DESIGN_COLOR[d], lw=1.4, shade=0.18)
            ax.set(xscale="log", xlim=(60, 3e3), ylim=(-0.03, 0.06))
            if i == 0:
                ax.set_title(fg.LABEL[t])
            if j == 0:
                ax.set_ylabel(f"L = {L} s\n" + r"$\alpha^*_G-\alpha^*_A$ (flight)", fontsize=7)
            if i == len(v4.LS_ITT) - 1:
                ax.set_xlabel("lag (s)")
    handles = [Line2D([], [], color=DESIGN_COLOR[d], lw=1.4, label=DESIGN_LABEL[d]) for d in (2, 1)]
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.4), bbox_transform=axes[-1, 1].transAxes)  # below the panels, off the data; savefig.bbox is tight
    if save:
        fg.save(fig, "itt_windows")
    return fig


def memory_itt():
    """Row 1 limits come from the bands of every point except L = 1000 s at u = 10 km (few windows reach 10 km at that L): that point is drawn clipped at the axis edge, with a triangle where its
    band or value leaves the axis (in low mountains its band is [-0.155, +0.057]). The legend of the figure sits below the panels, off the data."""
    res = json.loads(v4.OUT.read_text())["test6_memory"]
    fs.apply(8)
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN, 4.5), sharex="row", gridspec_kw=dict(hspace=0.5, wspace=0.35))
    for j, t in enumerate(ew.TERRAINS):
        ax = axes[0, j]
        ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
        rows = []  # (L index, u in km, value, lo, hi, color, clipped candidate)
        for k, L in enumerate(v4.LS_ITT):
            r = res["memory"][str(L)][t]
            if not r:
                continue
            color = tint(palette.GAP["G-A"], SHADE_OF_L[L])
            for u in r["u_m"]:
                q = r.get(str(int(u)))
                if q:
                    rows.append((k, u / 1e3, q["gap_w"]["value"], *q["gap_w"]["band"], color, L == 1000 and u >= 1e4))
        keep = [x for x in rows if not x[-1]]
        lo, hi = min(x[3] for x in keep), max(x[4] for x in keep)
        pad = 0.08 * (hi - lo)
        lim = (min(lo, 0) - pad, max(hi, 0) + pad)
        for k, u, y, l, h, color, clip in rows:
            x = u * (1 + 0.06 * (k - (len(v4.LS_ITT) - 1) / 2))
            l_c, h_c = max(l, lim[0]), min(h, lim[1])
            ax.errorbar([x], [min(max(y, lim[0]), lim[1])], yerr=[[min(max(y, lim[0]), lim[1]) - l_c], [h_c - min(max(y, lim[0]), lim[1])]], fmt="o" if lim[0] <= y <= lim[1] else "none", ms=3, color=color, capsize=2, lw=1)
            if l < lim[0]:
                ax.plot([x], [lim[0]], marker="v", ms=4, color=color, clip_on=False)
            if h > lim[1]:
                ax.plot([x], [lim[1]], marker="^", ms=4, color=color, clip_on=False)
        ax.set(xscale="log", ylim=lim, title=fg.LABEL[t], xlabel="u (km)")
        ax.xaxis.set_label_coords(0.5, -0.2)
        if j == 0:
            ax.set_ylabel(r"$C_G(u)-C_A(u)$ (A reweighted)")
        ax = axes[1, j]
        for k, L in enumerate(v4.LS_ITT):
            r = res["turnbacks"][str(L)][t]
            if not r:
                continue
            for m, (name, col) in enumerate((("G", palette.POP["G"]), ("A", palette.POP["A"]))):
                q = r["w"]["rate_per_100km_detectable"][name]
                x = k + 0.25 * (m - 0.5)
                ax.errorbar([x], [q["value"]], yerr=[[q["value"] - q["band"][0]], [q["band"][1] - q["value"]]], fmt="o", ms=3, color=col, capsize=2, lw=1)
        ax.set(xticks=range(len(v4.LS_ITT)), xticklabels=[f"{L} s" for L in v4.LS_ITT], xlim=(-0.6, len(v4.LS_ITT) - 0.4), xlabel="window length L")
        if j == 0:
            ax.set_ylabel("turn-backs per 100 km\n(detectable route)")
    handles = [Line2D([], [], marker="o", ls="", ms=3, color=tint(palette.GAP["G-A"], SHADE_OF_L[L]), label=f"L = {L} s") for L in v4.LS_ITT]
    handles += [Line2D([], [], marker="o", ls="", ms=3, color=palette.POP[n], label=n) for n in ("G", "A")]
    handles += [Line2D([], [], marker="^", ls="", ms=4, color="k", label="clipped at the axis")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(bottom=0.2)
    fg.save(fig, "memory_itt")


if __name__ == "__main__":
    itt_windows()
    memory_itt()
