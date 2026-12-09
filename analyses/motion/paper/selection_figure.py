"""figures/selection.pdf + png from out/relief80_selection.json.
(a) alpha* of the flight at 3000 s (the lag 2760 s of the grid), whole flight (filled) against the part before the farthest point (open), per terrain x opening class.
(b) route C(u) of the 40-80 km cohort: all flights (dashed), flights with rho > 0.8 (solid), and the synthetic correlated random walk after the same filter (dotted).

    MEMGUARD_OFF=1 uv run python -m analyses.motion.paper.selection_figure
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion.paper import selection_tests as st
from common import palette

HERE = Path(__file__).parent
FIGURES = HERE / "figures"
LAG = "3000"
COHORT = "40-80"


def panel_alpha(ax, S):
    a = S["test1"]["alpha"]
    x = 0.0
    ticks = []
    for t in st.TERR:
        for c in st.CLASSES:
            v = a.get(f"{st.LONG[t]}/{c}")
            if v:
                for part, dx, fill in (("whole", -0.17, True), ("outward", 0.17, False)):
                    q = v[part][LAG]
                    col = palette.TERRAIN[t]
                    ax.errorbar(x + dx, q["value"], yerr=[[q["value"] - q["band"][0]], [q["band"][1] - q["value"]]], color=col, lw=fs.LW,
                                marker="o", ms=4.5, mfc=col if fill else "white", mec=col, capsize=0)
                    lag = q["lag"]
            ticks.append((x, c))
            x += 1
        x += 0.6
    ax.set_xticks([p for p, _ in ticks])
    ax.set_xticklabels([c for _, c in ticks], rotation=45, ha="right", rotation_mode="anchor")
    ax.set(ylabel=rf"$\alpha^*$ of the flight at {lag} s", ylim=(0.4, 1.0))
    for i, t in enumerate(st.TERR):
        ax.text(i * 3.6 + 1, 0.405, {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}[t], ha="center", va="bottom", fontsize=6, color=palette.TERRAIN[t] if t != "lowland" else "#4f8a3a")
    ax.legend(handles=[Line2D([], [], color="0.3", marker="o", ls="", mfc="0.3", label="whole flight"), Line2D([], [], color="0.3", marker="o", ls="", mfc="white", label="before the farthest point")],
              frameon=False, fontsize=6, loc="lower right", bbox_to_anchor=(1.0, 0.07))


def panel_c(ax, S):
    for t in st.TERR:
        col = palette.TERRAIN[t]
        c = S["test2a_cohorts"][st.LONG[t]][COHORT]
        for cl, ls in (("all", "--"), ("open", "-")):
            r = c[cl]
            u = np.array(r["u_km"])
            k = u <= float(COHORT.split("-")[0])
            ax.fill_between(u[k], np.array(r["C"]["band"][0], float)[k], np.array(r["C"]["band"][1], float)[k], color=col, alpha=0.2, lw=0)
            ax.plot(u[k], np.array(r["C"]["value"], float)[k], color=col, ls=ls, lw=fs.LW)
        s = S["test2b_synthetic"][st.LONG[t]][COHORT]
        us = np.array(s["u_km"])
        ax.plot(us, s["open"]["value"], color=col, ls=":", lw=fs.LW + 0.4)
    ax.set(yscale="log", xlim=(0, float(COHORT.split("-")[0])), ylim=(0.03, 1.05), xlabel=r"$u$ (km)", ylabel=rf"$C(u)$ of the route, {COHORT} km routes")
    ax.legend(handles=[Line2D([], [], color="0.3", ls="--", lw=fs.LW, label="all flights"), Line2D([], [], color="0.3", ls="-", lw=fs.LW, label=r"$\rho>0.8$"),
                       Line2D([], [], color="0.3", ls=":", lw=fs.LW + 0.4, label=r"random walk, $\rho>0.8$")], frameon=False, fontsize=6, loc="lower left")


def main():
    S = json.loads(st.OUT.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 3.3), gridspec_kw={"wspace": 0.35})
    panel_alpha(axes[0], S)
    panel_c(axes[1], S)
    for a, l in zip(axes, "ab"):
        fs.letter(a, l, x=-0.2)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"selection.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
