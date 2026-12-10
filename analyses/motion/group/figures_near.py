"""figures/near_miss: company or place? The alpha* gap (flight) of the high-mountain windows with the near-miss placebo (v6_near.py, out/[freeze/]relief80_groups_v6_near.json).

Rows: window length L = 1000, 2000, 4000 s; columns: the past D (10, 20, 38.1 min). Three curves with their 95% bands (pilot x calendar-day pigeonhole bootstrap), the second group reweighted to the
first on elapsed time x hour x distance from the take-off x past straightness:
  G - A  real contact over the past against no contact (the v6 gain);
  P - A  near-miss (same place and day, 20 to 60 min apart, never in real contact) against no contact: what place and corridor give;
  G - P  real contact against near-miss: what company gives beyond the place.

    common/memguard.sh 1 uv run python -m analyses.motion.group.figures_near
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion.group import figures_sag as fg
from analyses.motion.group import v6_near as vn
from common import palette

TERRAIN = "high"
CURVES = (("GA", palette.GAP["G-A"], "-", r"$G-A$ (real contact vs none)"), ("PA", "#52514e", "--", r"$P-A$ (near miss vs none)"), ("GP", "#2a78d6", "-", r"$G-P$ (real contact vs near miss)"))
OBJ = "flight"


def near_miss():
    res = json.loads(vn.OUT.read_text())
    Ds = [int(d) for d in res["params"]["D_s"] if int(d) < 1500]  # D = 10 and 20 min: at tau* the near misses are too rare (the tau* column is in itt_past)
    Ls = [int(L) for L in res["params"]["Ls"]]
    # figure size = printed size: 0.8 of the revtex text width (7.08 in)
    fs.apply(8)
    fig, axes = plt.subplots(len(Ls), len(Ds), figsize=(0.8 * 7.08, 1.75 * len(Ls) + 0.3), sharex=True, sharey=True, squeeze=False, gridspec_kw=dict(hspace=0.14, wspace=0.08))
    for i, L in enumerate(Ls):
        for j, D in enumerate(Ds):
            ax = axes[i, j]
            ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
            cell = res.get(str(L), {}).get(TERRAIN, {}).get(str(D))
            txt = []
            if cell:
                for k, color, ls, _ in CURVES:
                    a = (cell[k].get("alpha") or {})
                    if not a or not a["gap_w"]:
                        continue
                    g = a["gap_w"][OBJ]
                    fg.band(ax, g["lags"], g["value"], g["lo"], g["hi"], color, ls=ls, lw=1.5, shade=0.15)
                n = {k: cell[k]["counts"]["flights"] for k in ("GA", "PA", "GP")}
                txt = [f"flights G-A {n['GA']}, P-A {n['PA']}, G-P {n['GP']}"]
            ax.set(xscale="log", xlim=(60, 3e3), ylim=(-0.04, 0.05))
            ax.text(0.97, 0.04, "\n".join(txt), transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color="0.35")
            if i == 0:
                ax.set_title(f"past contact $D$ = {D / 60:.1f} min".replace(".0 min", " min"))
            if j == 0:
                ax.set_ylabel(f"$L$ = {L} s\n" + r"$\alpha^*$ gap (flight)")
            if i == len(Ls) - 1:
                ax.set_xlabel("lag (s)")
    handles = [Line2D([], [], color=c, ls=ls, lw=1.5, label=lab) for _, c, ls, lab in CURVES]
    axes[0, 0].legend(handles=handles, frameon=False, loc="upper left", fontsize=6.5)
    fg.save(fig, "near_miss")


if __name__ == "__main__":
    near_miss()
