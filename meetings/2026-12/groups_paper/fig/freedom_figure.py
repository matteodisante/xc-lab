"""Freedom-of-choice slide of the groups deck: does company help more where the pilot can choose the direction?
Left, a sketch of the place anisotropy S (headings of 5 km chords of OTHER days' flights in the 15 km block around the window):
open places (lowest tercile of S) against corridors (highest tercile). Right, the net-speed difference in open places, in corridors,
and open minus corridor (the interaction), for G-A and G-P, as % of the size of the relief contrast HM-LL. High mountains,
D = 600 s, L = 2000 s, 95% bands of the frozen pigeonhole bootstrap (pilot x day x site), from the v10 lab run
(analyses/motion/group/out/v10_freedom/freedom.json, commit 576e757); a lab result, not in the paper.

    common/memguard.sh 1 uv run python meetings/2026-12/groups_paper/fig/freedom_figure.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import slide_figures_v2 as sf

ROOT = sf.ROOT
fd, f2 = sf.fd, sf.f2
MINUS = sf.MINUS
JSON = ROOT / "analyses" / "motion" / "group" / "out" / "v10_freedom" / "freedom.json"
CELL = "2000/high/600"
OUT = "net_speed"


def rows(d):
    c = d["cells"][CELL]
    assert d["params"]["freeze"] and d["params"]["n_boot"] == 1000, "freedom.json is not the frozen run"
    s = 100.0 / abs(d["yardstick"]["2000"]["HM-LL"][OUT]["value"])
    out = []
    for comp, col in (("GA", sf.GA), ("GP", sf.GP)):
        lab = comp[0] + MINUS + comp[1]
        for name, node, filled in (("open", c["strata"]["t1"][comp]["diff"][OUT], True), ("corridor", c["strata"]["t3"][comp]["diff"][OUT], True),
                                   ("open " + MINUS + " corridor", c["interaction"][comp][OUT], False)):
            v, (a, b) = node["value"] * s, node["b95"]
            out.append((lab, name, v, a * s, b * s, col, filled))
    return out, c["cuts"]


def rose(ax, y0, angles, title):
    r = 0.4
    ax.add_patch(plt.Circle((0, y0), r + 0.04, fc="none", ec="#b0b0b0", lw=0.9))
    for a in angles:
        dx, dy = r * np.cos(a), r * np.sin(a)
        ax.plot([-dx, dx], [y0 - dy, y0 + dy], color="#4a4a4a", lw=1.6, solid_capstyle="round")
    ax.text(0.6, y0, title, ha="left", va="center", fontsize=sf.SIZE)


def figure():
    d = json.loads(JSON.read_text())
    rs, cuts = rows(d)
    with fd.rc(sf.SIZE):
        fig, (axs, ax) = plt.subplots(1, 2, figsize=(6.6, 2.2), gridspec_kw={"width_ratios": [0.9, 2.0], "wspace": 0.8})
        # sketch: axial headings, so a corridor is one axis whatever the direction of flight
        rng = np.random.default_rng(3)
        rose(axs, 0.55, np.linspace(0, np.pi, 9)[:-1] + rng.normal(0, 0.12, 8), f"open\nS < {cuts[0]:.2f}")
        rose(axs, -0.6, np.pi / 3 + rng.normal(0, 0.16, 8), f"corridor\nS > {cuts[1]:.2f}")
        axs.text(-0.45, 1.1, "headings of\nother days' flights", ha="left", va="bottom", fontsize=sf.SIZE)
        axs.set_xlim(-0.5, 1.9)
        axs.set_ylim(-1.1, 1.75)
        axs.set_aspect("equal")
        axs.axis("off")
        # forest
        ys = [0, -1, -2, -3.5, -4.5, -5.5]
        ax.axvspan(-10, 10, color=f2.GREY_BAND, zorder=0, lw=0)
        ax.axvline(0, color=f2.fs.GUIDE, lw=0.9, zorder=0)
        ax.axhline(-2.75, color="#b0b0b0", lw=0.8, ls=(0, (3, 2)))
        for y, (lab, name, v, lo, hi, col, filled) in zip(ys, rs):
            print(f"{lab} {name:22s} {v:6.1f} [{lo:6.1f}, {hi:6.1f}] %")
            sf.dot(ax, y, v, lo, hi, col, "o" if filled else "D", filled=filled)
        for y, lab, col in ((-1, rs[0][0], sf.GA), (-4.5, rs[3][0], sf.GP)):
            ax.text(16.5, y, lab, color=col, ha="left", va="center", fontsize=sf.SIZE, fontweight="bold")
        ax.set_yticks(ys)
        ax.set_yticklabels([r[1] for r in rs])
        ax.set_ylim(-6.1, 0.6)
        ax.set_xlim(-16, 22)
        ax.set_xticks([-10, 0, 10])
        ax.set_xlabel(f"% of the relief contrast, {abs(d['yardstick']['2000']['HM-LL'][OUT]['value']):.1f} km/h", labelpad=1)
        ax.set_title("net speed difference", fontsize=sf.SIZE, pad=3)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.spines["top"].set_visible(False)
        sf.fits(fig, "freedom_slide", 0.64)


if __name__ == "__main__":
    figure()
