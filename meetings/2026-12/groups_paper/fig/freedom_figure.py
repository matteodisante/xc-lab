"""Freedom-of-choice slide of the groups deck: does company help more where the pilot can choose the direction?
Left, a sketch of the place anisotropy S (headings of 5 km chords of OTHER days' flights in the 15 km block around the window):
isotropic places (lowest tercile of S) against corridors (highest tercile). Right, the net-speed difference in isotropic places, in corridors,
and isotropic minus corridor (the interaction), for G-A and G-P, as % of the size of the relief contrast HM-LL. High mountains,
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


JSON_ALPHA = JSON.parent / "freedom_alpha.json"
ROWS = [("t1", "isotropic"), ("t3", "corridor"), (None, "isotropic " + MINUS + " corridor")]


def rows(d):
    """net-speed rows (label, name, value, lo, hi, colour, filled) as % of |HM - LL|, G-A then G-P; and the cuts of S."""
    c = d["cells"][CELL]
    assert d["params"]["freeze"] and d["params"]["n_boot"] == 1000, "freedom.json is not the frozen run"
    s = 100.0 / abs(d["yardstick"]["2000"]["HM-LL"][OUT]["value"])
    out = []
    for comp, col in (("GA", sf.GA), ("GP", sf.GP)):
        lab = comp[0] + MINUS + comp[1]
        for t, name in ROWS:
            node = c["interaction"][comp][OUT] if t is None else c["strata"][t][comp]["diff"][OUT]
            v, (a, b) = node["value"] * s, node["b95"]
            out.append((lab, name, v, a * s, b * s, col, t is not None))
    return out, c["cuts"]


def rows_alpha(d):
    """the same rows for the route persistence alpha* (headline object, key lag), as % of the relief contrast LL - HM of alpha*."""
    c = d["cells"][CELL]
    assert d["params"]["freeze"] and d["params"]["n_boot"] == 1000, "freedom_alpha.json is not the frozen run"
    obj = c["headline_object"]
    s = 100.0 / abs(c["relief_contrast"]["alpha"]["value"])
    out = []
    for comp, col in (("GA", sf.GA), ("GP", sf.GP)):
        for t, name in ROWS:
            node = c["interaction"][comp]["alpha"][obj] if t is None else c["strata"][t][comp]["alpha"]["gap"][obj]
            v, (a, b) = node["value"] * s, node["b95"]
            out.append((comp, name, v, a * s, b * s, col, t is not None))
    return out, abs(c["relief_contrast"]["alpha"]["value"])


def panel(ax, rs, title, xlabel, ys, xlim):
    ax.axvspan(-10, 10, color=f2.GREY_BAND, zorder=0, lw=0)
    ax.axvline(0, color=f2.fs.GUIDE, lw=0.9, zorder=0)
    ax.axhline(-2.75, color="#b0b0b0", lw=0.8, ls=(0, (3, 2)))
    for y, (lab, name, v, lo, hi, col, filled) in zip(ys, rs):
        print(f"{title[:12]:12s} {lab} {name:22s} {v:6.1f} [{lo:6.1f}, {hi:6.1f}] %")
        sf.dot(ax, y, v, lo, hi, col, "o" if filled else "D", filled=filled)
    ax.set_ylim(-6.1, 0.6)
    ax.set_xlim(*xlim)
    ax.set_xticks([-10, 0, 10])
    ax.set_xlabel(xlabel, labelpad=1)
    ax.set_title(title, fontsize=sf.SIZE, pad=3)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)


def figure():
    d = json.loads(JSON.read_text())
    rs, cuts = rows(d)
    ra, a_size = rows_alpha(json.loads(JSON_ALPHA.read_text()))
    ys = [0, -1, -2, -3.5, -4.5, -5.5]
    with fd.rc(sf.SIZE):
        fig, (ax, axa) = plt.subplots(1, 2, figsize=(5.2, 2.2), sharey=True, gridspec_kw={"wspace": 0.12})
        panel(ax, rs, "net speed", f"% of contrast ({abs(d['yardstick']['2000']['HM-LL'][OUT]['value']):.1f} km/h)", ys, (-20, 22))
        panel(axa, ra, "route persistence " + "α*", f"% of contrast ({a_size:.3f})", ys, (-20, 22))
        ax.set_yticks(ys)
        ax.set_yticklabels(["isotropic", "corridor", "isotropic " + MINUS + " corridor"] * 2)
        for y, lab, col in ((-1, rs[0][0], sf.GA), (-4.5, rs[3][0], sf.GP)):
            axa.text(23.5, y, lab, color=col, ha="left", va="center", fontsize=sf.SIZE, fontweight="bold")
        sf.fits(fig, "freedom_slide", 0.64)


def arrows(ax, angles, flip):
    """unit headings from the centre; flip: every other arrow turned by 180 degrees (a ridge flown both ways)"""
    for k, a in enumerate(angles):
        a = a + (np.pi if flip and k % 2 else 0.0)
        ax.annotate("", xy=(0.42 * np.cos(a), 0.42 * np.sin(a)), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#4a4a4a", lw=1.5, mutation_scale=11))
    ax.add_patch(plt.Circle((0, 0), 0.47, fc="none", ec="#b0b0b0", lw=0.9))
    ax.set_xlim(-0.6, 0.6)
    ax.set_ylim(-0.6, 0.6)
    ax.set_aspect("equal")
    ax.axis("off")


def block(ax, tracks, chord=None):
    """3 x 3 block of 5 km cells with other days' routes (grey) and the window start (star) in the centre cell"""
    for k in range(4):
        ax.plot([0, 3], [k, k], color="#c8c8c8", lw=0.8)
        ax.plot([k, k], [0, 3], color="#c8c8c8", lw=0.8)
    t = np.linspace(0, 1, 60)
    for x0, y0, x1, y1, w in tracks:
        ax.plot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t + w * np.sin(9 * t), color="#9a9a9a", lw=1.3)
    if chord is not None:
        p0, p1 = chord
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=sf.GA, lw=1.8, mutation_scale=12))
        ax.plot([p0[0], p0[0] + 0.75], [p0[1], p0[1]], color=sf.GA, lw=0.9, ls=(0, (2, 2)))
        ax.text(p0[0] + 0.8, p0[1] + 0.02, "\u03b8", color=sf.GA, fontsize=sf.SIZE, va="bottom")
        ax.text(p0[0] - 0.05, p0[1] + 0.35, "5 km", color=sf.GA, fontsize=sf.SIZE, ha="right")
    ax.plot([1.5], [1.5], marker="*", ms=11, color="black", zorder=4)
    ax.set_xlim(-0.1, 3.2)
    ax.set_ylim(-0.1, 3.1)
    ax.set_aspect("equal")
    ax.axis("off")


def sketch():
    """Schematic of S: an isotropic block (other days' routes cross in every direction, headings everywhere, S near 0) and a corridor
    block (routes along one valley, flown both ways, headings on one axis, S near 1). Star: the window start. A sketch, not data."""
    with fd.rc(sf.SIZE):
        fig, axs = plt.subplots(1, 4, figsize=(6.6, 1.95), gridspec_kw={"width_ratios": [1.2, 0.85, 1.2, 0.85], "wspace": 0.12})
        def tr(x0, y0, x1, y1, w):
            return (x0, y0, x1, y1, w)
        f = lambda t: (0.1 + 2.8 * t, 0.4 + 2.1 * t + 0.25 * np.sin(9 * t))
        block(axs[0], [tr(0.1, 0.4, 2.9, 2.5, 0.25), tr(0.2, 2.8, 2.8, 0.3, 0.2), tr(0.0, 1.6, 3.0, 1.2, 0.3), tr(1.1, 0.0, 1.9, 3.0, 0.2)],
              chord=(f(0.72), f(0.98)))
        block(axs[2], [tr(0.0, 0.3, 3.0, 2.6, 0.12), tr(0.1, 0.6, 2.9, 2.75, 0.1), tr(0.0, 0.05, 3.0, 2.35, 0.08)])
        rng = np.random.default_rng(5)
        arrows(axs[1], np.linspace(0, 2 * np.pi, 11)[:-1] + rng.normal(0, 0.15, 10), False)
        arrows(axs[3], np.arctan2(2.3, 3.0) + rng.normal(0, 0.08, 10), True)
        for a, txt in ((axs[0], "isotropic"), (axs[2], "corridor")):
            a.set_title(txt, fontsize=sf.SIZE, fontweight="bold", pad=3)
        axs[1].set_title("S \u2248 0", fontsize=sf.SIZE, pad=3)
        axs[3].set_title("S \u2248 1", fontsize=sf.SIZE, pad=3)
        axs[1].text(0, -0.62, "every direction", ha="center", va="top", fontsize=sf.SIZE)
        axs[3].text(0, -0.62, "one axis", ha="center", va="top", fontsize=sf.SIZE)
        fig.text(0.5, -0.04, "\u2605 window start   grey: other days' routes in the 15 km block", ha="center", va="top", fontsize=sf.SIZE)
        sf.fits(fig, "freedom_S_slide", 0.55)


if __name__ == "__main__":
    sketch()
    figure()
