"""figures/itt_windows and figures/memory_itt of the round-2 referee tests (v4.py, out/relief80_groups_v4.json).

itt_windows: the group gap of alpha* (flight), columns terrains. Row 1: intent-to-treat windows (start points every 5 min, labelled by the state at the start point), solid with its 90% band
(pilot x calendar-day pigeonhole bootstrap): A reweighted to G on position decile x hour tercile; dashed: raw. Row 2: design 1 (windows cut from inside the stretches), solid: A reweighted
on position x parent-stretch length x hour; dashed: position only (the v3 headline). One colour per window length L = 1000, 2000 s (darker for longer); a line stops at 0.8 L.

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


def itt_windows():
    res = json.loads(v4.OUT.read_text())
    fs.apply(8)
    fig, axes = plt.subplots(2, 3, figsize=(0.75 * 7.08, 4.2), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.14, wspace=0.08))  # printed width: 0.75 of the text width (7.08 in)
    for j, t in enumerate(ew.TERRAINS):
        for i in range(2):
            ax = axes[i, j]
            ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            for L in v4.LS_ITT:
                color = tint(palette.GAP["G-A"], SHADE_OF_L[L])
                if i == 0:
                    r = res["test1_itt"]["q0.1"][str(L)][t]
                    raw, wgt = r and r["gap_raw"], r and r["gap_w"]
                else:
                    if str(L) not in res["test2_current"]:  # the current design has no L = 4000 s (equal windows cache)
                        continue
                    r = res["test2_current"][str(L)][t]
                    raw = r["position_only"] and r["position_only"]["gap_w"]
                    wgt = r["position_length_hour"] and r["position_length_hour"]["gap_w"]
                if not raw or not wgt:
                    continue
                ax.plot(raw[OBJ]["lags"], raw[OBJ]["value"], color=color, lw=0.7, ls="--")
                fg.band(ax, wgt[OBJ]["lags"], wgt[OBJ]["value"], wgt[OBJ]["lo"], wgt[OBJ]["hi"], color, lw=1.6, shade=0.15)
            ax.set(xscale="log", xlim=(60, 3e3 if 4000 in v4.LS_ITT else 2e3), ylim=(-0.03, 0.06))
            if i == 0:
                ax.set_title(fg.LABEL[t])
            if j == 0:
                ax.set_ylabel(["design 2 (every window followed)\n" + r"$\alpha^*_G-\alpha^*_A$ (flight)", "design 1 (windows kept inside G)\n" + r"$\alpha^*_G-\alpha^*_A$ (flight)"][i], fontsize=7)
            if i == 1:
                ax.set_xlabel("lag (s)")
    handles = [Line2D([], [], color=tint(palette.GAP["G-A"], SHADE_OF_L[L]), lw=1.6, label=f"L = {L} s") for L in v4.LS_ITT]
    axes[0, 0].legend(handles=handles + [Line2D([], [], color="k", lw=1.6, label="A reweighted"),
                                         Line2D([], [], color="k", lw=0.7, ls="--", label="dashed: raw / position only")], frameon=False, loc="upper left", fontsize=6.5)
    fg.save(fig, "itt_windows")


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
