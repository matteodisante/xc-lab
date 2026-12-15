"""Slide figures of the closing model slides (model_closing.tex): the ICRW of open flights against the data, ground and air frame.

Source: analyses/motion/model/out/icrw_open/icrw_open.json (analyses/motion/model/icrw_open.py, lab run, 90% bands pilot x day).
Run: common/memguard.sh 1 uv run python meetings/2026-12/motion_paper/fig/model_figures.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from common import palette  # noqa: E402

SRC = ROOT / "analyses/motion/model/out/icrw_open/icrw_open.json"
T = palette.TERRAIN
TERR = [("LL", T["lowland"], "lowland"), ("LM", T["low"], "low mountains"), ("HM", T["high"], "high mountains")]
NULL = "#8a8a8a"
SIZE = 11


def style():
    plt.rcParams.update({"font.size": SIZE, "axes.labelsize": SIZE, "xtick.labelsize": SIZE - 1, "ytick.labelsize": SIZE - 1,
                         "legend.fontsize": SIZE - 1, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.7, "savefig.bbox": "tight", "mathtext.default": "regular", "pdf.fonttype": 42})


def alpha_slide(d):
    """alpha*(tau) of open flights, 2 x 3: ground (top: data, ICRW without bias, ICRW + downwind bias C1) and air (bottom: data, Bs, C1a)."""
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.2), sharex=True, sharey=True, gridspec_kw={"hspace": 0.18, "wspace": 0.08})
    rows = (("g", "A1s", "C1", "ground (with wind)"), ("a", "Bs", "C1a", "air (wind removed)"))
    for i, (fr, base, best, ylab) in enumerate(rows):
        for j, (code, col, lab) in enumerate(TERR):
            ax = axes[i, j]
            cell = d["terrains"][code]["all"][fr]
            v = cell["data"]
            ax.fill_between(v["lags"], v["lo"], v["hi"], color=col, alpha=0.3, lw=0)
            ax.plot(v["lags"], v["alpha"], color=col, lw=2.4, label="data")
            ax.plot(cell[base]["lags"], cell[base]["alpha"], color=NULL, lw=1.4, ls="--", label="ICRW, no bias")
            ax.plot(cell[best]["lags"], cell[best]["alpha"], color="black", lw=1.4, label="ICRW + downwind bias")
            ax.axvline(9350, color="0.8", lw=0.8, zorder=0)
            ax.set_xscale("log")
            ax.set_ylim(0.75, 1.01)
            if i == 0:
                ax.set_title(lab, fontsize=SIZE)
            if j == 0:
                ax.set_ylabel(r"$\alpha^*$, " + ylab)
            if i == 1:
                ax.set_xlabel(r"lag $\tau$ (s)")
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.savefig(HERE / "icrw_alpha_slide.pdf")
    plt.close(fig)


def c_slide(d):
    """Heading memory C(u) of open flights per terrain: data ground and air, model C1 ground and air."""
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (code, col, lab) in zip(axes, TERR):
        cu = d["C_u"][code]
        for key, c, ls, lw, name in (("data_g", col, "-", 2.4, "data, ground"), ("data_a", col, ":", 2.4, "data, air"),
                                     ("C1_g", "black", "-", 1.3, "model, ground"), ("C1a_a", "black", ":", 1.3, "model, air")):
            u = np.array(cu[key]["u_m"]) / 1000
            ax.plot(u, cu[key]["C"], color=c, ls=ls, lw=lw, label=name)
        ax.set_xscale("log")
        ax.set_title(lab, fontsize=SIZE)
        ax.set_xlabel("distance along the route u (km)")
        ax.axhline(0, color="0.8", lw=0.8, zorder=0)
    axes[0].set_ylabel(r"$C(u)=\langle\cos\Delta\theta\rangle$")
    axes[0].legend(frameon=False, loc="lower left")
    fig.savefig(HERE / "icrw_C_slide.pdf")
    plt.close(fig)


def main():
    style()
    d = json.loads(SRC.read_text())
    alpha_slide(d)
    c_slide(d)


if __name__ == "__main__":
    main()
