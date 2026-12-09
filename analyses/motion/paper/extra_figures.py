"""Figures of the extra motion analyses, drawn from out/relief80_extra.json only (run_extra.py).

  first_passage   F_r(t) for r = 5 ... 100 km, one panel per r, terrain colours, open solid / closed dashed (log time axis), and the plateau against r (semilog-y)
  range_growth    net displacement D and radius of gyration R of the route against tau and against the path length s (log-log), median with its 90% band and the quartiles
  same_pilots     terrain contrasts of the pilots who fly in both terrains against the contrasts of all pilots (rate ratio, C(10 km), C(30 km), end-to-start / path)
  wind_lowland    turn-back rate and C(u) of open flights of 40-80 km against the day's wind |W|, lowland and high mountains

Colours: common/palette.py (terrain, open solid / closed dashed).

    common/memguard.sh 1 uv run python -m analyses.motion.paper.extra_figures
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs
from common import palette

HERE = Path(__file__).parent
DATA = HERE / "out" / "relief80_extra.json"
FIGURES = HERE / "figures"
TERRAINS = ("lowland", "low mountains", "high mountains")
KEY = {"lowland": "lowland", "low mountains": "low", "high mountains": "high"}
COLOR = {t: palette.TERRAIN[KEY[t]] for t in TERRAINS}
EDGE = COLOR  # lines and bands in the terrain palette (lowland green is light: lines are drawn a little thicker)
LS = palette.COURSE_STYLE
MIN_N = 30  # flights behind a point of a quartile curve or a class
MIN_TAU_S = 1200  # s; below, the displacement sits at the 500 m step of the coarse route
REF = palette.REF["ballistic"]


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def nan(x):
    return np.array([np.nan if v is None else v for v in x], float)


def draw_band(ax, x, q, t, course, label=None, alpha=0.25, lw=fs.LW):
    v, lo, hi = nan(q["value"]), nan(q["band"][0]), nan(q["band"][1])
    ax.fill_between(x, lo, hi, color=COLOR[t], alpha=alpha, lw=0)
    ax.plot(x, v, color=EDGE[t], ls=LS[course], lw=lw, label=label)


def first_passage_full(J):
    """Supplementary: F_r(t) for r = 5 ... 100 km, one panel per r, and the plateau against r."""
    fp = J["first_passage"]
    r_km, t = fp["r_km"], np.array(fp["t_s"])
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN, 4.3), gridspec_kw=dict(hspace=0.5, wspace=0.5))
    for k, r in enumerate(r_km):
        ax = axes.flat[k]
        for terr in TERRAINS:
            for course in ("open", "closed"):
                c = fp["cells"][f"{terr}/{course}"]
                draw_band(ax, t, c["F"][str(r)], terr, course)
        ax.set(xscale="log", xlim=(300, 36000), ylim=(0, 1.02), xlabel="t (s)", ylabel=rf"$F_{{{r}}}(t)$")
        ax.set_title(f"r = {r} km", fontsize=8)
        fs.letter(ax, "abcdef"[k])
    plateau(axes.flat[5], fp)
    fs.letter(axes.flat[5], "f")
    fig.legend(*legend_handles(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.04))
    save(fig, "first_passage_full")


def legend_handles():
    h = [plt.Line2D([], [], color=COLOR[t], lw=fs.LW + 0.4) for t in TERRAINS] + [plt.Line2D([], [], color="k", ls=LS[c], lw=fs.LW) for c in ("open", "closed")]
    return h, list(TERRAINS) + ["open (solid)", "closed, CFD label (dashed)"]


def plateau(ax, fp):
    r_km = fp["r_km"]
    for terr in TERRAINS:
        for course in ("open", "closed"):
            c = fp["cells"][f"{terr}/{course}"]
            v = nan([c["plateau"][str(r)]["value"] for r in r_km])
            lo, hi = nan([c["plateau"][str(r)]["band"][0] for r in r_km]), nan([c["plateau"][str(r)]["band"][1] for r in r_km])
            ok = v > 0
            ax.fill_between(np.array(r_km)[ok], np.where(lo[ok] > 0, lo[ok], np.nan), hi[ok], color=COLOR[terr], alpha=0.25, lw=0)
            ax.plot(np.array(r_km)[ok], v[ok], color=COLOR[terr], ls=LS[course], lw=fs.LW + 0.4, marker="o", ms=2.5)
    ax.set(yscale="log", xlabel="radius r (km)", ylabel=r"plateau $F_r(\infty)$", ylim=(2e-3, 1.3))
    ax.set_xticks([5, 25, 50, 75, 100])


def first_passage(J):
    """Body: the plateau F_r(inf) against r, semilog-y."""
    fig, ax = plt.subplots(figsize=(fs.TEXT_WIDTH_IN * 0.55, 2.7))
    plateau(ax, J["first_passage"])
    ax.legend(*legend_handles(), loc="lower left", frameon=False, fontsize=6.5)
    fig.tight_layout()
    save(fig, "first_passage")


def range_growth(J):
    rg = J["range_growth"]
    fig, axes = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 5.0), gridspec_kw=dict(hspace=0.4, wspace=0.3))
    spec = [("D", "tau", "tau_s", r"$\tau$ (s)", "net displacement D (km)"), ("D", "s", "s_km", "s (km)", "net displacement D (km)"),
            ("R", "tau", "tau_s", r"$\tau$ (s)", "gyration radius R (km)"), ("R", "s", "s_km", "s (km)", "gyration radius R (km)")]
    for k, (obj, ax_name, key, xl, yl) in enumerate(spec):
        ax = axes.flat[k]
        x = np.array(rg[key], float)
        for terr in TERRAINS:
            for course in ("open", "closed"):
                c = rg["cells"][f"{terr}/{course}"][f"{obj}_{ax_name}"]
                n = np.array(c["n"])
                ok = (n >= MIN_N) & (x >= MIN_TAU_S if ax_name == "tau" else True)
                med = nan(c["median"]["value"]) / 1e3
                lo, hi = nan(c["median"]["band"][0]) / 1e3, nan(c["median"]["band"][1]) / 1e3
                q25, q75 = nan(c["q25"]) / 1e3, nan(c["q75"]) / 1e3
                ax.fill_between(x[ok], q25[ok], q75[ok], color=COLOR[terr], alpha=0.10 if course == "open" else 0.0, lw=0)
                ax.fill_between(x[ok], lo[ok], hi[ok], color=COLOR[terr], alpha=0.35, lw=0)
                ax.plot(x[ok], med[ok], color=EDGE[terr], ls=LS[course], lw=fs.LW)
        # reference slopes through the lowland-open median at the first point
        ax.set(xscale="log", yscale="log", xlabel=xl, ylabel=yl)
        y0 = ax.get_ylim()[0] * 2.5  # reference slopes start low on the left, clear of the curves
        i0 = 4 if ax_name == "tau" else 3
        for slope, ls in ((1.0, "--"), (0.5, ":")):
            ax.plot(x[i0:], y0 * (x[i0:] / x[i0]) ** slope, color=REF, lw=0.6, ls=ls, zorder=0)
        ax.set_ylim(bottom=ax.get_ylim()[0])
        if ax_name == "tau":
            ax.set_xticks([1200, 3600, 10800, 28800])
            ax.set_xticklabels(["1200", "3600", "10800", "28800"])
            ax.minorticks_off()
        fs.letter(ax, "abcd"[k])
    h = [plt.Line2D([], [], color=EDGE[t], lw=fs.LW) for t in TERRAINS] + [plt.Line2D([], [], color="k", ls=LS[c], lw=fs.LW) for c in ("open", "closed")]
    h += [plt.Line2D([], [], color=REF, lw=0.6, ls="--"), plt.Line2D([], [], color=REF, lw=0.6, ls=":")]
    fig.legend(h, list(TERRAINS) + ["open", "closed", "slope 1", "slope 1/2"], loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.03))
    save(fig, "range_growth")


def same_pilots(J):
    sp = J["same_pilots"]["pairs"]
    pairs = [("lowland", "low mountains"), ("low mountains", "high mountains"), ("lowland", "high mountains")]
    panels = [("rate_per_100km", "ratio", "turn-back rate ratio B / A", True), ("C_10km", "diff", r"$\Delta$ C(10 km), B $-$ A", False),
              ("C_30km", "diff", r"$\Delta$ C(30 km), B $-$ A", False), ("end_to_start_over_path", "diff", r"$\Delta$ end-to-start / path, B $-$ A", False)]
    fig, axes = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 4.2), gridspec_kw=dict(hspace=0.55, wspace=0.12))
    for k, (stat, kind, xl, log) in enumerate(panels):
        ax = axes.flat[k]
        for i, (a, b) in enumerate(pairs):
            c = sp[f"open/{a}|{b}"]["stats"][stat]
            for off, key, col, mk in ((0.17, "all", "#9a9a9a", "o"), (-0.17, "same", "#000000", "s")):
                q = c[f"{kind}_{key}"] if kind == "ratio" else c[f"diff_{key}"]
                v, lo, hi = q["value"], *q["band"]
                ax.plot([lo, hi], [i + off] * 2, color=col, lw=1.2)
                ax.plot(v, i + off, mk, color=col, ms=4)
        ax.axvline(1.0 if log else 0.0, color=fs.GUIDE, lw=0.6, zorder=0)
        ax.set_yticks(range(3))
        ax.set_yticklabels([f"{a} (A)\nto {b} (B)" if k % 2 == 0 else "" for a, b in pairs], fontsize=7)
        ax.set_ylim(2.6, -0.6)
        ax.set(xscale="log" if log else "linear", xlabel=xl)
        if log:
            ax.set_xticks([1, 2, 3, 5])
            ax.set_xticklabels(["1", "2", "3", "5"])
            ax.minorticks_off()
        fs.letter(ax, "abcd"[k], x=-0.05 if k % 2 else -0.14)
    n = [sp[f"open/{a}|{b}"]["pilots_same"] for a, b in pairs]
    h = [plt.Line2D([], [], color="#9a9a9a", marker="o", lw=1.2, ms=4), plt.Line2D([], [], color="k", marker="s", lw=1.2, ms=4)]
    fig.legend(h, ["all pilots of each terrain", f"same pilots ({n[0]}, {n[1]}, {n[2]} pilots in the three pairs)"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.05))
    save(fig, "same_pilots")


def wind_lowland(J):
    w = J["wind"]
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN * 0.7, 2.5), gridspec_kw=dict(wspace=0.38))
    for k, (stat, yl, log) in enumerate([("rate_per_100km", "turn-back rate (per 100 km)", True), ("C_10km", "C(10 km)", False)]):
        ax = axes[k]
        for terr in ("lowland", "high mountains"):
            cl = w["cells"][terr]["classes"]
            names = [f"{lo}-{hi if hi is not None else 'inf'}" for lo, hi in w["classes_ms"]]
            use = [n for n in names if cl[n]["flights"] >= MIN_N]
            x = np.array([cl[n]["median_W"] for n in use])
            v = np.array([cl[n][stat]["value"] for n in use])
            lo = np.array([cl[n][stat]["band"][0] for n in use])
            hi = np.array([cl[n][stat]["band"][1] for n in use])
            ax.fill_between(x, lo, hi, color=COLOR[terr], alpha=0.3, lw=0)
            ax.plot(x, v, color=COLOR[terr], lw=fs.LW + 0.4, marker="o", ms=3, label=terr)
        ax.set(xlabel=r"day's wind $|W|$ (m/s)", ylabel=yl, yscale="log" if log else "linear")
        if log:
            ax.set_yticks([0.3, 0.5, 1, 2, 4])
            ax.set_yticklabels(["0.3", "0.5", "1", "2", "4"])
            ax.minorticks_off()
        fs.letter(ax, "ab"[k])
    axes[0].legend(frameon=False, loc="lower left", fontsize=7)
    save(fig, "wind_lowland")


def main():
    J = json.loads(DATA.read_text())
    fs.apply()
    for f in (first_passage, first_passage_full, range_growth, same_pilots, wind_lowland):
        f(J)
        print("drawn", f.__name__, flush=True)


if __name__ == "__main__":
    main()
