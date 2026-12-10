"""figures/itt_past: the group gap of alpha* (flight) of the past-only label (v6_past.py, out/[freeze/]relief80_groups_v6_past.json).

Rows: terrains (and the placebo of high mountains); columns: the past D (10, 20, 38.1 min of continuous contact before the window starts); one colour per window length L = 1000, 2000, 4000 s (darker for longer; a line stops at 0.8 L),
solid with its band (pilot x calendar-day pigeonhole bootstrap, 95% under XC_FREEZE=1): G_past against A_past, A reweighted to G on elapsed time x hour x distance from the take-off x past straightness.
Last row: the placebo of high mountains (the same pipeline with the contacts of time-shifted null pairs), dashed; three curves (one per L) in every panel.

    common/memguard.sh 1 uv run python -m analyses.motion.group.figures_v6
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion.group import equal_windows as ew
from analyses.motion.group import figures_sag as fg
from analyses.motion.group import v6_past as v6
from analyses.motion.group.figures_equal import tint
from common import palette

SHADE_OF_L = {1000: 0.45, 2000: 0.8, 4000: 1.0}
OBJ = "flight"
VARIANT = "full"


def itt_past():
    res = json.loads(v6.OUT.read_text())
    Ds = [int(d) for d in res["params"]["D_s"]]
    Ls = [int(L) for L in res["params"]["Ls"]]
    fs.apply(8)
    rows = [(t, "real") for t in ew.TERRAINS] + [("high", "placebo")]  # three curves (one per L) in every panel; the placebo of high mountains has its own row
    fig, axes = plt.subplots(len(rows), len(Ds), figsize=(0.75 * 7.08, 6.6), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.16, wspace=0.08))  # printed width: 0.75 of the text width (7.08 in)
    for i, (t, kind) in enumerate(rows):
        for j, D in enumerate(Ds):
            ax = axes[i, j]
            ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            for L in Ls:
                cell = res.get(str(L), {}).get(t, {}).get(str(D))
                if not cell:
                    continue
                color = tint(palette.GAP["G-A"], SHADE_OF_L[L])
                a = cell[kind]["alpha"].get(VARIANT)
                if not a or not a["gap_w"]:
                    continue
                g = a["gap_w"][OBJ]
                fg.band(ax, g["lags"], g["value"], g["lo"], g["hi"], color, ls="-" if kind == "real" else "--", lw=1.6 if kind == "real" else 1.2, shade=0.15 if kind == "real" else 0.1)
            ax.set(xscale="log", xlim=(60, 3e3), ylim=(-0.03, 0.04))
            n = res.get(str(Ls[-1]), {}).get(t, {}).get(str(D), {}).get(kind, {}).get("counts", {}).get("flights")
            ax.text(0.97, 0.04, f"{n} flights ($L$ = {Ls[-1]} s)", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color="0.35")
            if i == 0:
                ax.set_title(f"past contact $D$ = {D / 60:.1f} min".replace(".0 min", " min"), fontsize=7.5)
            if j == 0:
                name = fg.LABEL[t] if kind == "real" else "high mountains,\nplacebo (shifted contacts)"
                ax.set_ylabel(name + "\n" + r"$\alpha^*_G-\alpha^*_A$ (flight)", fontsize=7)
            if i == len(rows) - 1:
                ax.set_xlabel("lag (s)")
    handles = [Line2D([], [], color=tint(palette.GAP["G-A"], SHADE_OF_L[L]), lw=1.6, label=f"$L$ = {L} s") for L in Ls]
    axes[0, 0].legend(handles=handles, frameon=False, loc="upper left", fontsize=6.5)
    fg.save(fig, "itt_past")


if __name__ == "__main__":
    itt_past()
