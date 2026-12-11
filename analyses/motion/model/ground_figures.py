"""The five figures of the model paper from the frozen outputs (phase C ground model, phase B air-frame model, surrogate test), each as a paper version (7 in wide, text >= 7 pt) and a slide version (5.7 in wide, text >= 14 pt, fewer elements).

    common/memguard.sh 2 python -m analyses.motion.model.ground_figures [--only name ...]

surrogate_alpha  alpha*(tau) of all flights, real against the way home replaced by outward legs, per terrain (surrogate.json)
forest_ground    the test observables, model against data, small multiples by observable (targets_ground.json)
ablation_map     shift of each test observable when one ingredient is removed, in units of the data band half-width
alpha_model_data alpha*(tau) of the data, the model and the model without homing, per terrain
inputs_ground    the measured inputs against the calibrated model: S(l), way-home cosine, C_0, mean cosine of the turn-backs

Paper files: analyses/motion/model/out/freeze/figures/<name>.pdf/.png (git-ignored, in the main checkout); slides: meetings/2026-12/model_paper/fig/<name>_slide.pdf.
Nothing is simulated: every curve is read from the JSON or from the *_sums.npz of a frozen run.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import palette
from analyses.motion.model import report_ground as rg

MAIN = Path("/Users/matteodisante/local_master_thesis/xc-lab")
FREEZE = MAIN / "analyses/motion/model/out/freeze"
OUTFIG = FREEZE / "figures"
SLIDES = Path(__file__).resolve().parents[3] / "meetings/2026-12/model_paper/fig"
rg.OUT = FREEZE  # alpha_curves() reads the sums of the frozen runs from the main checkout

TERR = ("LL", "LM", "HM")
PAL = {"LL": palette.TERRAIN["lowland"], "LM": palette.TERRAIN["low"], "HM": palette.TERRAIN["high"]}
LONG = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
SHORT = {"LL": "lowland", "LM": "low mount.", "HM": "high mount."}
MODEL, BMODEL, OFF, GUIDE = "#1a1a1a", "#8a8a8a", "#6a6a6a", "#b8b8b8"
STYLES = {"paper": {"size": 7.5, "width": 7.0}, "slide": {"size": 14, "width": 5.7}}
BAND_ALPHA = 0.28
# observables of the test group: key, short label, unit of the difference
TEST = (("AlphaFlightNineThreeFiveZero", r"$\alpha^*$ (9350 s)", "model $-$ data"), ("ShareRet", "returned share", "model $-$ data (points)"),
        ("ShareBtw", "between share", "model $-$ data (points)"), ("RateTbRet", "turn-back rate, returned", "model / data"),
        ("HalfCrossMinRet", "half-crossing lag", "model / data"), ("RetraceOneDiffAll", "retracing difference", "model $-$ data"),
        ("ReachShareFiveZeroKmOpen", "open reaching 50 km", "model $-$ data (points)"))


def use(style):
    s = STYLES[style]["size"]
    plt.rcParams.update({"font.size": s, "axes.labelsize": s, "axes.titlesize": s, "legend.fontsize": s - (1 if style == "paper" else 2), "xtick.labelsize": s, "ytick.labelsize": s,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "mathtext.default": "regular",
                         "pdf.fonttype": 42, "savefig.bbox": "tight", "lines.linewidth": 1.4 if style == "paper" else 2.0})


def save(fig, name, style):
    if style == "paper":
        OUTFIG.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(OUTFIG / f"{name}.{ext}", dpi=200)
    else:
        SLIDES.mkdir(parents=True, exist_ok=True)
        fig.savefig(SLIDES / f"{name}_slide.pdf")
    plt.close(fig)


def load(name):
    return json.loads((FREEZE / f"{name}.json").read_text())


def arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def letter(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=plt.rcParams["font.size"] + 1, fontweight="bold", va="bottom", ha="right")


def lag_axis(ax, hi=3e4):
    ax.set(xscale="log", xlim=(10, hi))
    ax.set_xticks([100, 1e4])
    ax.set_xticklabels(["$10^2$", "$10^4$"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def slide_legend(fig, handles, ncol):
    """Slide versions: the legend under the panels at the full 14 pt."""
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=ncol, frameon=False, handlelength=1.6, columnspacing=1.2, fontsize=plt.rcParams["font.size"])


def guides(ax):
    ax.axhline(1, color=GUIDE, lw=0.6, ls="--", zorder=0)
    ax.axhline(0.5, color=GUIDE, lw=0.6, ls="--", zorder=0)
    ax.axvline(9350, color=GUIDE, lw=0.6, ls=":", zorder=0)


# ------------------------------------------------------------------------------------------------------------------------------ 1. surrogate
def surrogate_alpha(style):
    d = load("surrogate")["terrains"]
    S = STYLES[style]
    fig, axes = plt.subplots(1, 3, figsize=(S["width"], 2.5 if style == "paper" else 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, t in zip(axes, TERR):
        q = d[t]
        for k, color, ls, lab in (("real", PAL[t], "-", "real tracks"), ("surrogate", MODEL, "--", "way home replaced")):
            r = q[k]
            ok = np.array(r["flights_at_lag"]) >= 100
            x = np.array(r["lags"], float)[ok]
            lo, hi = (arr(b)[ok] for b in r["band"])
            ax.fill_between(x, lo, hi, color=color if k == "real" else BMODEL, alpha=BAND_ALPHA, lw=0)
            ax.plot(x, arr(r["alpha"])[ok], color=color, ls=ls, label=lab, lw=plt.rcParams["lines.linewidth"] * (1.15 if k == "real" else 1.0))
        guides(ax)
        lag_axis(ax)
        ax.set_ylim(-0.7, 1.05)
        ax.set_title(SHORT[t] if style == "paper" else t, pad=3)
        ax.set_xlabel(r"$\tau$ (s)")
    axes[0].set_ylabel(r"$\alpha^*(\tau)$")
    axes[0].set_yticks([-0.5, 0, 0.5, 1])
    if style == "paper":
        for ax, s in zip(axes, "abc"):
            letter(ax, s)
    if style == "paper":
        axes[2].legend(frameon=False, loc="lower left", handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
    else:
        slide_legend(fig, axes[2].get_legend_handles_labels()[0], 2)
    save(fig, "surrogate_alpha", style)


# ------------------------------------------------------------------------------------------------------------------------------ 2. forest
def band_measure(prefix, row):
    """The data band as measures: (lo, hi) of model - data, or None."""
    if not row["data_band"] or row["data"] is None:
        return None
    lo, hi = (rg.measure(prefix, b, row["data"]) for b in row["data_band"])
    return (min(lo, hi), max(lo, hi)) if lo is not None and hi is not None else None


def forest_ground(style, keys=None):
    t = load("targets_ground")["runs"]
    tests = [x for x in TEST if keys is None or x[0] in keys]
    S = STYLES[style]
    n = len(tests)
    ncol = 4 if style == "paper" else 2
    nrow = int(np.ceil((n + (1 if style == "paper" else 0)) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(S["width"], (1.45 * nrow + 0.35) if style == "paper" else 1.9 * nrow + 0.4), gridspec_kw={"wspace": 0.55, "hspace": 0.95 if style == "paper" else 0.9})
    axes = np.atleast_1d(axes).ravel()
    log = {"RateTbRet", "HalfCrossMinRet"}
    for ax, (p, lab, unit) in zip(axes, tests):
        tol = rg.CLOSE[rg.kind(p)]
        ax.axvspan(-tol, tol, color="0.93", zorder=0, lw=0)
        ax.axvline(0, color="k", lw=0.8, zorder=1)
        lim = []
        for y, c in enumerate(TERR):
            r = t["g4"]["rows"][p + c]
            b = t["M5"]["rows"].get(p + c)
            bm = band_measure(p, r)
            if bm:
                ax.fill_betweenx([y - 0.38, y + 0.38], *bm, color=PAL[c], alpha=0.5, lw=0, zorder=2)
                lim += list(bm)
            if r["measure"] is None:
                ax.text(0, y, "no data", ha="center", va="center", color=OFF, fontsize=plt.rcParams["font.size"] - 1)
                continue
            if style == "paper" and b and b["measure"] is not None:
                ax.plot(b["measure"], y + 0.0, "D", ms=3.2, mfc="white", mec=BMODEL, mew=0.8, zorder=3)
                lim.append(b["measure"])
            mb = r["measure_model_band"]
            if mb and None not in mb:
                ax.plot(mb, [y, y], "-", color=MODEL, lw=1.6, zorder=3, solid_capstyle="butt")
                lim += list(mb)
            ax.plot(r["measure"], y, "o", ms=5.0 if style == "paper" else 7, mfc=PAL[c], mec="black", mew=0.7, zorder=4)
            lim.append(r["measure"])
        lim += [-tol, tol]
        m = max(abs(v) for v in lim if v is not None) * 1.15
        ax.set_xlim(-m, m)
        ax.set_ylim(2.6, -0.6)
        ax.set_yticks(range(3))
        ax.set_yticklabels(TERR)
        ax.set_title(lab if style == "paper" else lab.replace("turn-back rate, returned", "return turn-back rate"), pad=3)
        if p in log:
            ticks = [np.log(0.5), 0, np.log(2)] if m > 0.75 else [-np.log(1.5), 0, np.log(1.5)]
            ax.set_xticks(ticks)
            ax.set_xticklabels(["÷2", "1", "×2"] if m > 0.75 else ["÷1.5", "1", "×1.5"])
            ax.set_xlabel("model / data")
        else:
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, prune=None))
            ax.set_xlabel(unit.replace("model $-$ data", r"model $-$ data") if style == "paper" else "model $-$ data")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    for ax in axes[len(tests):]:
        ax.axis("off")
    if style == "paper":
        ax = axes[len(tests)]
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        items = [(plt.Rectangle((0, 0), 1, 1, color="0.5", alpha=0.5, lw=0), "data band (95%)"), (plt.Rectangle((0, 0), 1, 1, color="0.93"), "tolerance: 0.05, 5 points, 15%"),
                 (plt.Line2D([], [], marker="o", ls="-", color=MODEL, mfc="#c08a3e", mec="black", ms=5), "ground model, 95% of input draws (centred)"),
                 (plt.Line2D([], [], marker="D", ls="", mfc="white", mec=BMODEL, ms=3.5), "air-frame model (phase B)")]
        ax.legend(*zip(*items), loc="center left", frameon=False, handlelength=1.4, fontsize=plt.rcParams["legend.fontsize"], labelspacing=0.5)
    save(fig, "forest_ground", style)


# ------------------------------------------------------------------------------------------------------------------------------ 3. ablation
INGR = (("g_loo_bend", "bending"), ("g_loo_rev", "reversals"), ("g_loo_home", "homing"), ("g3", "clock"))
ABL = (("AlphaFlightNineThreeFiveZero", r"$\alpha^*$"), ("ShareRet", "returned"), ("ShareBtw", "between"), ("RateTbRet", "TB rate"), ("HalfCrossMinRet", "half-cross"),
       ("RetraceOneDiffAll", "retrace"), ("ReachShareFiveZeroKmOpen", "reach 50"))


def ablation_matrix(runs, code):
    """(rows ingredient, cols observable): shift of the measure when the ingredient is left out, in units of the half-width of the data band (the declared tolerance where the data have no band);
    also the unit and whether it is a band."""
    M = np.full((len(INGR), len(ABL)), np.nan)
    band = np.zeros(len(ABL), bool)
    unit = np.full(len(ABL), np.nan)
    for j, (p, _) in enumerate(ABL):
        base = runs["g4"]["rows"][p + code]
        bm = band_measure(p, base)
        unit[j], band[j] = ((bm[1] - bm[0]) / 2, True) if bm else (rg.CLOSE[rg.kind(p)], False)
        for i, (k, _) in enumerate(INGR):
            r = runs[k]["rows"].get(p + code)
            if r and r["measure"] is not None and base["measure"] is not None:
                M[i, j] = (r["measure"] - base["measure"]) / unit[j]
    return M, unit, band


def ablation_map(style):
    runs = load("targets_ground")["runs"]
    S = STYLES[style]
    codes = TERR if style == "paper" else ("HM",)
    fig, axes = plt.subplots(len(codes), 1, figsize=(S["width"], 1.55 * len(codes) + 0.75 if style == "paper" else 3.0), sharex=True, gridspec_kw={"hspace": 0.12})
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.9")
    vmax = 6.0
    for ax, c in zip(axes, codes):
        M, unit, band = ablation_matrix(runs, c)
        im = ax.imshow(np.clip(M, -vmax, vmax), cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if np.isnan(v):
                    ax.text(j, i, "–", ha="center", va="center", color=OFF)
                    continue
                s = f"{v:+.0f}" if abs(v) >= 9.5 else f"{v:+.1f}"
                if abs(v) < 0.05:
                    s = "0"
                ax.text(j, i, s.replace("-", "−"), ha="center", va="center", color="white" if abs(v) > 3.6 else "black", fontsize=plt.rcParams["font.size"] - (0.5 if style == "paper" else 1))
        ax.set_yticks(range(len(INGR)))
        ax.set_yticklabels([n for _, n in INGR])
        ax.set_xticks(range(len(ABL)))
        ax.set_xticklabels([lab + ("" if band[j] else "†") for j, (_, lab) in enumerate(ABL)] if c == codes[-1] else [], rotation=0 if style == "paper" else 35, ha="center" if style == "paper" else "right")
        ax.set_title(LONG[c] if len(codes) > 1 else "high mountains", loc="left", pad=2, fontsize=plt.rcParams["font.size"])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes.tolist(), fraction=0.025 if style == "paper" else 0.04, pad=0.015, shrink=0.9)
    cb.set_label("shift when removed\n(data band half-widths)" if style == "paper" else "shift (half-widths)", fontsize=plt.rcParams["font.size"] - (0.5 if style == "paper" else 0))
    cb.set_ticks([-6, -3, 0, 3, 6])
    cb.ax.set_yticklabels(["≤−6", "−3", "0", "3", "≥6"])
    cb.ax.tick_params(labelsize=plt.rcParams["font.size"] - 1)
    save(fig, "ablation_map", style)


# ------------------------------------------------------------------------------------------------------------------------------ 4. alpha model vs data
def alpha_model_data(style):
    T = load("targets_ground")
    cur = T["alpha_curves_g4"]
    nohome = rg.alpha_curves("g_loo_home_full")
    S = STYLES[style]
    fig, axes = plt.subplots(1, 3, figsize=(S["width"], 2.5 if style == "paper" else 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, t in zip(axes, TERR):
        c = cur[t]
        lo, hi = (arr(b) for b in c["data_band"])
        dl = np.array(c["data_lags"], float)
        ax.fill_between(dl, lo, hi, color=PAL[t], alpha=BAND_ALPHA, lw=0)
        ax.plot(dl, arr(c["data"]), color=PAL[t], label="data", lw=plt.rcParams["lines.linewidth"] * 1.15)
        ax.plot(c["lags"], arr(c["model"]), color=MODEL, label="model", lw=plt.rcParams["lines.linewidth"] * 0.95)
        ax.plot(nohome[t]["lags"], arr(nohome[t]["model"]), color=BMODEL, ls="--", label="no homing", lw=plt.rcParams["lines.linewidth"] * 0.95)
        guides(ax)
        lag_axis(ax)
        ax.set_ylim(-0.7, 1.05)
        ax.set_title(SHORT[t] if style == "paper" else t, pad=3)
        ax.set_xlabel(r"$\tau$ (s)")
    axes[0].set_ylabel(r"$\alpha^*(\tau)$")
    axes[0].set_yticks([-0.5, 0, 0.5, 1])
    if style == "paper":
        for ax, s in zip(axes, "abc"):
            letter(ax, s)
    if style == "paper":
        axes[2].legend(frameon=False, loc="lower left", handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
    else:
        slide_legend(fig, axes[2].get_legend_handles_labels()[0], 3)
    save(fig, "alpha_model_data", style)


# ------------------------------------------------------------------------------------------------------------------------------ 5. inputs
KM = (10, 30, 100)
CELL = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}


def inputs_ground(style):
    o = load("outward_legs")["cells"]
    cal = {"all": load("calibration_ground")["terrains"], "open": load("calibration_ground_open")["terrains"]}
    S = STYLES[style]
    paper = style == "paper"
    if paper:
        fig = plt.figure(figsize=(S["width"], 4.6))
        gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42)
        top = [fig.add_subplot(gs[0, i]) for i in range(3)]
        bot = [fig.add_subplot(gs[1, i]) for i in range(3)]
    else:
        fig, top = plt.subplots(1, 3, figsize=(S["width"], 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
        bot = []
    for ax, t in zip(top, TERR):
        for g, ls, lab in (("all", "-", "all flights"), ("open", "--", "open flights")):
            L = o[f"{CELL[t]}/{g}"]["legs"]
            x = np.array(L["x_km"])
            ok = x <= L["x_end_km"]
            lo, hi = (arr(b)[ok] for b in L["S"]["band"])
            if g == "all":
                ax.fill_between(x[ok], lo, hi, color=PAL[t], alpha=BAND_ALPHA, lw=0)
            ax.plot(x[ok], arr(L["S"]["value"])[ok], color=PAL[t], ls=ls, label=lab)
            h = cal[g][t]["fit"]["hazard"][-1]["S_model_at_km"]
            ax.plot(KM, [h[str(k)] for k in KM], "o" if g == "all" else "s", ms=4.5 if paper else 7, mfc=MODEL if g == "all" else "white", mec=MODEL, mew=1.0, ls="", zorder=5,
                    label="model, " + g if False else None)
        ax.set(xscale="log", xlim=(0.3, 300), ylim=(0.15 if t != "LL" else 0.6, 1.0))
        ax.set_xticks([1, 10, 100])
        ax.set_xticklabels(["1", "10", "100"])
        ax.set_xlabel("leg length $\\ell$ (km)" if paper else "$\\ell$ (km)")
        ax.set_title(SHORT[t] if paper else t, pad=3)
        if paper:
            letter(ax, "abc"[TERR.index(t)])
    top[0].set_ylabel("survival $S(\\ell)$")
    if not paper:
        top[0].set_ylim(0.15, 1.0)
    h = [plt.Line2D([], [], color="0.3", ls="-", label="data, all flights"), plt.Line2D([], [], color="0.3", ls="--", label="data, open only"),
         plt.Line2D([], [], marker="o", ls="", mfc=MODEL, mec=MODEL, ms=4.5, label="model, all"), plt.Line2D([], [], marker="s", ls="", mfc="white", mec=MODEL, ms=4.5, label="model, open")]
    if paper:
        top[0].legend(handles=h, frameon=False, loc="lower left", handlelength=1.6, borderaxespad=0.1, labelspacing=0.2, fontsize=plt.rcParams["legend.fontsize"] - 0.5)
    else:
        slide_legend(fig, h, 2)
    if paper:
        xs = np.arange(3)

        def pts(ax, getdata, getmodel, ylabel, title, letter_, **kw):
            for i, t in enumerate(TERR):
                d = getdata(t)
                if d.get("band"):
                    ax.fill_between([i - 0.3, i + 0.3], *d["band"], color=PAL[t], alpha=0.5, lw=0)
                ax.plot([i - 0.3, i + 0.3], [d["value"]] * 2, color=PAL[t], lw=2.2, solid_capstyle="butt", zorder=2)
                for dx, g, mk, fc in ((-0.12, "all", "o", MODEL), (0.12, "open", "s", "white")):
                    ax.plot(i + dx, getmodel(g, t), mk, ms=4.5, mfc=fc, mec=MODEL, mew=1.0, zorder=4)
            ax.set_xticks(xs)
            ax.set_xticklabels(TERR)
            ax.set_ylabel(ylabel)
            ax.set_title(title, pad=3)
            letter(ax, letter_)

        pts(bot[0], lambda t: {"value": o[f"{CELL[t]}/nonopen"]["home_cos"]["value"], "band": o[f"{CELL[t]}/nonopen"]["home_cos"]["band"]},
            lambda g, t: cal[g][t]["fit"]["home"]["model"], "mean cosine", "way home to take-off", "d")
        bot[0].set_ylim(0.4, 0.65)
        pts(bot[1], lambda t: {"value": o[f"{CELL[t]}/all"]["C_0"]["at_km"]["1"]}, lambda g, t: cal[g][t]["fit"]["after_hazard_C_0_1_2km"][0], "$C_0$ at 1 km", "heading memory at 1 km", "e")
        bot[1].set_ylim(0.75, 1.0)
        pts(bot[2], lambda t: {"value": o[f"{CELL[t]}/all"]["C_0"]["mean_cos_turnback"]}, lambda g, t: cal[g][t]["fit"]["after_hazard_mean_cos"], "mean cosine", "outward turn-back angle", "f")
        bot[2].set_ylim(-1.0, -0.7)
        bot[1].text(0.5, -0.36, "data: bar (95% band, where measured); model: filled dot (all-outward inputs), open square (open-only inputs)", transform=bot[1].transAxes, ha="center", fontsize=plt.rcParams["font.size"] - 0.5)
    save(fig, "inputs_ground", style)


FIGS = {"surrogate_alpha": surrogate_alpha, "forest_ground": forest_ground, "ablation_map": ablation_map, "alpha_model_data": alpha_model_data, "inputs_ground": inputs_ground}
SLIDE_KEYS = {"forest_ground": ("AlphaFlightNineThreeFiveZero", "ShareRet", "RateTbRet", "HalfCrossMinRet")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(FIGS))
    ap.add_argument("--styles", nargs="*", default=["paper", "slide"])
    a = ap.parse_args()
    for style in a.styles:
        use(style)
        for n in a.only:
            if n == "forest_ground" and style == "slide":
                forest_ground(style, SLIDE_KEYS[n])
            else:
                FIGS[n](style)
            print(style, n)


if __name__ == "__main__":
    main()
