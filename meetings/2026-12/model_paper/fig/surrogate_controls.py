"""Slide figure "Is the lift built into the operator?": alpha* of all flights at 9350 s before and after the surrogate operator.

    common/memguard.sh 2 uv run python meetings/2026-12/model_paper/fig/surrogate_controls.py

Values come from the frozen macros (story/model/model_numbers_ground.tex, model_numbers_surrctl.tex, model_numbers_opnull.tex),
so the chart shows the numbers the papers quote. Writes surrogate_controls_slide.pdf beside this script.
Rows per terrain: the three operators on the data (headline; donors from all flights with a random start; the same donors
started along the real heading after the farthest point), then the headline operator on model tracks with and without homing.
"""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from common import palette  # noqa: E402

MACROS = {}
for name in ("model_numbers_ground", "model_numbers_surrctl", "model_numbers_opnull"):
    for k, v in re.findall(r"\\newcommand\{\\(\w+)\}\{([-\d.]+)\}", (ROOT / "story" / "model" / f"{name}.tex").read_text()):
        MACROS[k] = float(v)


def vb(key):
    return MACROS[key], MACROS[key + "Lo"], MACROS[key + "Hi"]


PAL = {"LM": palette.TERRAIN["low"], "HM": palette.TERRAIN["high"]}
TITLE = {"LM": "low mountains", "HM": "high mountains"}
MODEL = "#1a1a1a"
# (label, before macro, after macro, model row?)
ROWS = (("data, headline operator", "MGSurrRealAlpha{t}", "MGSurrSurrAlpha{t}", False),
        ("data, random start", "MGSurrCtlAllRandomRealAlpha{t}", "MGSurrCtlAllRandomSurrAlpha{t}", False),
        ("data, real start", "MGSurrCtlAllPostRealAlpha{t}", "MGSurrCtlAllPostSurrAlpha{t}", False),
        ("model with way home", "MGOpNullHomeBeforeAlpha{t}", "MGOpNullHomeAfterAlpha{t}", True),
        ("model, no goal", "MGOpNullNoHomeBeforeAlpha{t}", "MGOpNullNoHomeAfterAlpha{t}", True))

plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 14, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "mathtext.default": "regular"})
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True, gridspec_kw={"wspace": 0.12})
for ax, t in zip(axes, ("LM", "HM")):
    ax.axvline(0.5, color=palette.REF["diffusive"], lw=0.9, ls=(0, (4, 3)), zorder=0)
    for y, (lab, kb, ka, model) in enumerate(ROWS):
        c = MODEL if model else PAL[t]
        b, blo, bhi = vb(kb.format(t=t))
        a, alo, ahi = vb(ka.format(t=t))
        ax.plot([blo, bhi], [y - 0.18, y - 0.18], color=c, alpha=0.3, lw=4.5, solid_capstyle="butt", zorder=1)
        ax.plot([alo, ahi], [y + 0.18, y + 0.18], color=c, alpha=0.6, lw=4.5, solid_capstyle="butt", zorder=1)
        ax.plot([b, a], [y, y], color=c, lw=1.4, zorder=2)
        ax.plot(b, y, "o", ms=8, mfc="white", mec=c, mew=1.6, zorder=3)
        ax.plot(a, y, "o", ms=8, mfc=c, mec=c, zorder=3)
    ax.axhline(2.5, color="0.8", lw=0.6)
    ax.set_xlim(0.2, 1.0)
    ax.set_xticks([0.25, 0.5, 0.75])
    ax.set_xlabel(r"$\alpha^*$ at 9350 s")
    ax.set_title(TITLE[t], color=PAL[t], pad=4)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(range(len(ROWS)))
axes[0].set_yticklabels([r[0] for r in ROWS])
axes[0].set_ylim(len(ROWS) - 0.5, -0.6)
handles = [plt.Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec="0.3", mew=1.6, label="before"),
           plt.Line2D([], [], marker="o", ls="", ms=8, mfc="0.3", mec="0.3", label="after the operator"),
           plt.Line2D([], [], color="0.3", alpha=0.45, lw=4.5, label="95% bands")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.6, -0.23), handletextpad=0.4, columnspacing=1.5)
fig.savefig(HERE / "surrogate_controls_slide.pdf")
print("wrote", HERE / "surrogate_controls_slide.pdf")
