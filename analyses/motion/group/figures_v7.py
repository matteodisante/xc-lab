"""Forest plots of the clock of the past-only label (v7_clock_past.py, out/v7_clock/clock_past.json).

One panel per quantity and terrain (rows: quantities, columns: lowland, low mountains, high mountains). In a panel the rows are the window length L (1000, 2000, 4000 s, blocks) and the past D (10, 20, 38.1
min); two series, the real company G_past - A_past (filled circles, G-A colour of common/palette.py) and the near miss P_past - A_past (open squares, grey: place, corridor and day without company), each with
its 95% band (the three-factor pigeonhole bootstrap, 1000 draws, XC_FREEZE=1 JSON; the lab JSON has 90% bands). A near-miss cell with fewer than MIN_FLIGHTS paired flights is not drawn (v6_near.py). The
third mark is the relief yardstick: the contrast high mountains - lowland of the quantity over all windows of the same L (grey diamond with its band, at the middle row of the L block). A band that leaves
the panel is cut at the edge (the limits follow the real series and the yardstick).

    common/memguard.sh 1 uv run python -m analyses.motion.group.figures_v7
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs
from analyses.motion.group import v7_clock_past as v7
from common import palette

MIN_FLIGHTS = 100  # paired flights of a cell to be drawn (v6_near.MIN_FLIGHTS)
TERRAINS = ("lowland", "low", "high")
TITLE = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
NAME = {"share_glide": "share of time in glides", "share_search": "share of time in searches", "share_climb": "share of time in climbs",
        "rate_glide": "glides per hour", "rate_search": "searches per hour", "rate_climb": "climbs per hour",
        "search_found": "searches from a glide that end in a climb", "search_end_climb": "searches of any kind that end in a climb", "mean_search": "mean search duration (s)",
        "climb_rate": "mean climb rate (m/s)", "glide_loss": "height lost per km glided (m/km)", "glide_speed": "glide ground speed (km/h)"}
FIGURES = {"time": ["share_glide", "share_search", "share_climb", "rate_glide", "rate_search", "rate_climb"],
           "outcomes": ["search_found", "search_end_climb", "mean_search", "climb_rate", "glide_loss", "glide_speed"]}
REAL, NEAR, YARD = palette.GAP["G-A"], "#7f7f7f", "#9a9a9a"
D_LABEL = {600: "10", 1200: "20", 2285: "38.1"}


def rows_of(Ls, Ds):
    """[(L, D, y)]: y positions, a gap between the blocks of L; the first row on top."""
    out, y = [], 0.0
    for L in Ls:
        for D in Ds:
            out.append((L, D, y))
            y -= 1.0
        y -= 0.6
    return out


def draw(res, names, fname, out_dir):
    Ls = [int(L) for L in res["params"]["Ls"]]
    Ds = [int(D) for D in res["params"]["D_s"]]
    rows = rows_of(Ls, Ds)
    fs.apply(7)
    fig, axes = plt.subplots(len(names), 3, figsize=(7.08, 1.55 * len(names) + 0.6), sharey=True, gridspec_kw=dict(hspace=0.62, wspace=0.08))
    level = res["params"]["band"].split("%")[0]
    for i, q in enumerate(names):
        xs = []
        for j, t in enumerate(TERRAINS):
            ax = axes[i, j]
            ax.axvline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            for L, D, y in rows:
                cell = res.get(str(L), {}).get(t, {}).get(str(D), {})
                for kind, off, color, marker, filled in (("real", 0.14, REAL, "o", True), ("near", -0.14, NEAR, "s", False)):
                    c = cell.get(kind)
                    if not c or c["counts"]["flights"] < MIN_FLIGHTS:
                        continue
                    d = c["w"][q]["diff"]
                    lo, hi = d["band"]
                    if not (np.isfinite(lo) and np.isfinite(hi)):
                        continue
                    ax.plot([lo, hi], [y + off, y + off], color=color, lw=1.1, solid_capstyle="butt", zorder=2)
                    ax.plot([d["value"]], [y + off], marker=marker, ms=3.6, mfc=color if filled else "white", mec=color, mew=0.9, ls="", zorder=3)
                    if kind == "real":
                        xs += [lo, hi]
            for L in Ls:  # the relief yardstick of the block of L: HM - LL
                yd = res.get(str(L), {}).get("yardstick", {}).get("HM-LL", {}).get(q)
                if yd is None:
                    continue
                ys = [y for LL, _, y in rows if LL == L]
                mid = float(np.mean(ys))
                ax.plot(yd["band"], [mid, mid], color=YARD, lw=1.6, alpha=0.6, solid_capstyle="butt", zorder=1)
                ax.plot([yd["value"]], [mid], marker="D", ms=3.8, mfc=YARD, mec="0.35", mew=0.5, ls="", zorder=1)
                xs += [yd["value"]]
            ax.set_yticks([y for _, _, y in rows])
            if j == 0:
                ax.set_yticklabels([D_LABEL[D] for _, D, _ in rows], fontsize=5.5)
            ax.tick_params(axis="y", labelleft=(j == 0))
            ax.tick_params(axis="y", length=2, pad=1)
            if i == 0:
                ax.set_title(TITLE[t], fontsize=7.5)
        lim = np.nanpercentile(np.abs(xs), 100) * 1.12 if xs else 1.0
        lim = max(lim, 1e-9)
        for j in range(3):
            axes[i, j].set_xlim(-lim, lim)
            axes[i, j].set_ylim(rows[-1][2] - 0.7, 0.7)
        axes[i, 0].text(0.0, 1.07 if i else 1.2, NAME[q], transform=axes[i, 0].transAxes, fontsize=7.5, fontweight="bold", ha="left", va="bottom")
        for L in Ls:  # the block labels, in axes fraction of the left panel
            ys = [y for LL, _, y in rows if LL == L]
            axes[i, 0].annotate(f"{L} s", xy=(0, float(np.mean(ys))), xycoords=("axes fraction", "data"), xytext=(-20, 0), textcoords="offset points", ha="right", va="center", fontsize=5.5, color="0.2", rotation=90)
    for j in range(3):
        axes[-1, j].set_xlabel("group minus alone (past-only label)", fontsize=6.8)
    handles = [plt.Line2D([], [], color=REAL, marker="o", ms=3.6, lw=1.1, label="real company, G$_{past}$ $-$ A$_{past}$"),
               plt.Line2D([], [], color=NEAR, marker="s", ms=3.6, mfc="white", lw=1.1, label="near miss, P$_{past}$ $-$ A$_{past}$"),
               plt.Line2D([], [], color=YARD, marker="D", ms=3.8, mec="0.35", mew=0.5, lw=1.6, alpha=0.8, label="relief contrast, high mountains $-$ lowland (same $L$)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(f"Clock of the past-only label, {level}% bands; rows: past $D$ = 10, 20, 38.1 min within each window length $L$", fontsize=7.5, y=0.995)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.925, bottom=0.07)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{fname}.{ext}", dpi=200)
    plt.close(fig)


def main():
    path = v7.OUT if v7.OUT.exists() else v7.OUT.with_name("clock_past.json")
    res = json.loads(path.read_text())
    out_dir = v7.OUT_DIR / "figures"
    for fname, names in FIGURES.items():
        draw(res, names, f"clock_past_{fname}", out_dir)
        print("wrote", out_dir / f"clock_past_{fname}.pdf")


if __name__ == "__main__":
    main()
