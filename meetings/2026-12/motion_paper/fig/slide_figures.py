"""Slide-size versions of four motion-paper figures, drawn from the frozen JSON (analyses/motion/paper/out/freeze).

Same quantities as the paper; larger type (11 pt at final size) and fewer elements, so each reads at a glance on a
16:9 slide. Colours from common/palette.py.

    common/memguard.sh 1 uv run python meetings/2026-12/motion_paper/fig/slide_figures.py

alpha_terrain.pdf  alpha*(tau) of all flights per terrain, 95% bands
alpha_class.pdf    alpha*(tau) of open (solid) and returned (dashed) flights per terrain, 95% bands
same_pilots.pdf    open-flight turn-back rate ratio B/A for the same pilots and for all pilots, three terrain pairs
retrace.pdf        retrace index of returning turn-backs (1 km tolerance), data against detector null
thermals.pdf       share of return climbs within 500 m of a climb of a set (a: own outward climbs, corridor null, rotation null; b: same day, same day shifted, other days)
rho_hist.pdf       histogram of the opening rho per terrain
c_route.pdf        heading memory C(u) of the route, open (solid) and returned (dashed) flights per terrain
memory_fits.pdf    C(u) of open routes with the power-law (log-log) and exponential (semilog-y) fits of relief80dep_endless.json
wind_share.pdf     day's wind per terrain and share of flights that are not open (rho <= 0.8) per wind class (relief80_wind_share.json)
memory_wind.pdf    C(30 km) of open flights of 40-80 km per wind class, ground and air (relief80_wind_air.json)
wind.pdf           open flights of 40-80 km: turn-backs per 100 km by the day's wind, over the ground and through the air
split.pdf          terms of -ln alpha* per terrain (route, clock, breaks; factorization error dashed), drawn at 14 pt
crests.pdf         crest lines: share of route length near a crest against the null; C(u) of routes and crest paths (two panels, 14 pt)
legs_air_ground.pdf  survival of the legs, air against ground, lowland and high mountains (two panels, 14 pt)
regime.pdf         regime map: alpha*(tau) by terrain and opening class with the crossover scales (as paper/regime_map.py)
alpha_rescaled.pdf alpha*(tau / t_return) of returned flights per terrain, lag in units of each flight's own t_return, 95% bands (paper/out/returned_rescaled.json)
air_memory.pdf     C(u) of open flights in the air frame (solid) and on the ground (dashed) per terrain (icrw_open.json); air_memory_log: y log; also .png
(every file is written as <name>_slide.pdf)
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

FREEZE = ROOT / "analyses/motion/paper/out/freeze"
T = palette.TERRAIN
TERR = [("lowland", T["lowland"], "lowland"), ("low mountains", T["low"], "low mountains"), ("high mountains", T["high"], "high mountains")]
NULL = "#8a8a8a"
SIZE = 11


def style():
    plt.rcParams.update({"font.size": SIZE, "axes.labelsize": SIZE, "xtick.labelsize": SIZE - 1, "ytick.labelsize": SIZE - 1,
                         "legend.fontsize": SIZE - 1, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.7, "savefig.bbox": "tight", "mathtext.default": "regular", "pdf.fonttype": 42})


def load(name):
    return json.loads((FREEZE / name).read_text())


def alpha_terrain():
    """alpha*(tau) of all flights per terrain (as paper/figures.alpha_terrain, from relief80dep_summary.json)."""
    S = load("relief80dep_summary.json")["terrains"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for (t, c, lab), short in zip(TERR, ("lowland", "low", "high")):
        a = S[short]["alpha"]
        s = a["series"]["flight"]
        lags = np.array(a["lags"], float)
        v = np.array([np.nan if x is None else x for x in s["value"]], float)
        lo = np.array([np.nan if x is None else x for x in s["band"][0]], float)
        hi = np.array([np.nan if x is None else x for x in s["band"][1]], float)
        ax.fill_between(lags, lo, hi, color=c, alpha=0.25, lw=0)
        ax.plot(lags, v, color=c, lw=2.4, label=f"{lab} ({S[short]['counts']['flights']:,})")
    ax.axhline(1, color="#52514e", lw=0.7, ls=":")
    ax.axhline(0.5, color="#52514e", lw=0.9, ls=":")
    ax.text(12, 0.53, "diffusion", color="#52514e", fontsize=SIZE - 1)
    ax.text(12, 1.02, "ballistic", color="#52514e", fontsize=SIZE - 1)
    ax.axvline(3600, color="#b8b8b8", lw=0.7, ls=":")
    ax.text(3600 * 1.08, -0.55, "1 h", color="#777777", fontsize=SIZE - 1)
    ax.set(xscale="log", xlabel=r"lag $\tau$ (s)", ylabel=r"$\alpha^*(\tau)$", ylim=(-0.6, 1.1), xlim=(10, 3e4))
    ax.legend(frameon=False, loc="lower left", title="flights", title_fontsize=SIZE - 1, alignment="left")
    fig.savefig(HERE / "alpha_terrain_slide.pdf")
    plt.close(fig)


def alpha_class():
    d = load("relief80dep_opening.json")["alpha"]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for t, c, lab in TERR:
        for cls, ls in (("open", "-"), ("returned", "--")):
            a = d[f"{t}/{cls}"]
            lags = np.array(a["lags"], float)
            n = np.array(a["flights_at_lag"])
            s = a["alpha_series"]["flight"]
            v = np.array([np.nan if x is None else x for x in s["value"]], float)
            lo = np.array([np.nan if x is None else x for x in s["band"][0]], float)
            hi = np.array([np.nan if x is None else x for x in s["band"][1]], float)
            ok = (n >= 100) & np.isfinite(v)
            ax.fill_between(lags[ok], lo[ok], hi[ok], color=c, alpha=0.25, lw=0)
            ax.plot(lags[ok], v[ok], color=c, ls=ls, lw=2.0)
    ax.axhline(1, color="#52514e", lw=0.7, ls=":")
    ax.axhline(0.5, color="#52514e", lw=0.9, ls=":")
    ax.text(12, 0.53, "diffusion", color="#52514e", fontsize=SIZE - 1)
    ax.axvline(3600, color="#b8b8b8", lw=0.7, ls=":")
    ax.text(3600 * 1.08, -0.95, "1 h", color="#777777", fontsize=SIZE - 1)
    ax.set(xscale="log", xlabel=r"lag $\tau$ (s)", ylabel=r"$\alpha^*(\tau)$", ylim=(-1.08, 1.06), xlim=(10, 3e4))
    hs = [plt.Line2D([], [], color=c, lw=2.5) for _, c, _ in TERR]
    hs += [plt.Line2D([], [], color="k", lw=1.6, ls="-"), plt.Line2D([], [], color="k", lw=1.6, ls="--")]
    ax.legend(hs, [l for *_, l in TERR] + [r"open ($\rho>0.8$)", r"returned ($\rho<0.2$)"], frameon=False,
              loc="lower left", ncol=1, handlelength=2.2)
    fig.savefig(HERE / "alpha_class_slide.pdf")
    plt.close(fig)


def alpha_pair():
    """(a) alpha*(tau) of all flights per terrain; (b) open (solid) and returned (dashed) flights, with an inset that
    zooms on the open curves (same data as alpha_terrain and alpha_class)."""
    S = load("relief80dep_summary.json")["terrains"]
    d = load("relief80dep_opening.json")["alpha"]
    arr = lambda xs: np.array([np.nan if x is None else x for x in xs], float)  # noqa: E731
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for (t, c, lab), short in zip(TERR, ("lowland", "low", "high")):
        al = S[short]["alpha"]
        s = al["series"]["flight"]
        lags = np.array(al["lags"], float)
        a.fill_between(lags, arr(s["band"][0]), arr(s["band"][1]), color=c, alpha=0.25, lw=0)
        a.plot(lags, arr(s["value"]), color=c, lw=2.4, label=lab)
    ins = b.inset_axes([0.09, 0.08, 0.42, 0.34])
    for t, c, lab in TERR:
        for cls, ls in (("open", "-"), ("returned", "--")):
            x = d[f"{t}/{cls}"]
            lags = np.array(x["lags"], float)
            ok = (np.array(x["flights_at_lag"]) >= 100)
            s = x["alpha_series"]["flight"]
            v, lo, hi = arr(s["value"]), arr(s["band"][0]), arr(s["band"][1])
            ok &= np.isfinite(v)
            b.fill_between(lags[ok], lo[ok], hi[ok], color=c, alpha=0.25, lw=0)
            b.plot(lags[ok], v[ok], color=c, ls=ls, lw=2.0)
            if cls == "open":
                ins.fill_between(lags[ok], lo[ok], hi[ok], color=c, alpha=0.25, lw=0)
                ins.plot(lags[ok], v[ok], color=c, lw=1.6)
    for ax in (a, b):
        ax.axhline(1, color="#52514e", lw=0.7, ls=":")
        ax.axhline(0.5, color="#52514e", lw=0.9, ls=":")
        ax.text(12, 0.53, "diffusion", color="#52514e", fontsize=SIZE - 1)
        ax.text(12, 1.02, "ballistic", color="#52514e", fontsize=SIZE - 1)
        ax.axvline(3600, color="#b8b8b8", lw=0.7, ls=":")
        ax.text(3600 * 1.08, -1.0, "1 h", color="#777777", fontsize=SIZE - 1)
        ax.set(xscale="log", xlabel=r"lag $\tau$ (s)", ylim=(-1.08, 1.1), xlim=(10, 3e4))
    a.set_ylabel(r"$\alpha^*(\tau)$")
    a.set_title("(a) all flights", fontsize=SIZE + 2, fontweight="bold", loc="left", pad=6)
    b.set_title("(b) open and returned flights", fontsize=SIZE + 2, fontweight="bold", loc="left", pad=6)
    a.legend(frameon=False, loc="lower left")
    b.legend([plt.Line2D([], [], color="k", lw=1.6, ls="-"), plt.Line2D([], [], color="k", lw=1.6, ls="--")],
             [r"open ($\rho>0.8$)", r"returned ($\rho<0.2$)"], frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.58), handlelength=2.2)
    ins.set(xscale="log", xlim=(10, 3e4), ylim=(0.8, 1.0))
    ins.set_yticks([0.8, 0.9, 1.0])
    ins.tick_params(labelsize=SIZE - 3, length=2, pad=1)
    ins.set_xticks([10, 1000], ["10", "10³"])
    ins.minorticks_off()
    ins.set_title("open, zoom", fontsize=SIZE - 2, pad=2)
    fig.savefig(HERE / "alpha_pair_slide.pdf")
    plt.close(fig)


DECOMP = ROOT / "analyses/motion/decomposition/out/relief80dep3km_freeze"
OPENING = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/opening_decomposition_dep3km_freeze")
CLASSES = (("all", "-", "o"), ("open", "-", "^"), ("returned", "--", "s"))


def chain(short, cls):
    """The chained MSD* and alpha* of one terrain and class (all flights from the decomposition, open/returned from the
    opening decomposition), cut where fewer than 100 flights remain, as alpha_class."""
    p = DECOMP / short / "decomposition.json" if cls == "all" else OPENING / f"{short}_{cls}.json"
    c = json.loads(p.read_text())["chain"]
    arr = lambda xs: np.array([np.nan if x is None else x for x in xs], float)  # noqa: E731
    ok = np.array(c["flights"]) >= 100
    lags = np.array(c["lags"], float)[ok]
    out = {"lags": lags}
    for k in ("msd", "alpha"):
        q = c[k]["flight"]
        out[k] = (arr(q["value"])[ok], arr(q["band"][0])[ok], arr(q["band"][1])[ok])
    return out


def msd_pair():
    """MSD*(tau) in log-log: (a) all flights per terrain, (b) open (solid) and returned (dashed); guides tau^2, tau."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for (t, c, lab), short in zip(TERR, ("lowland", "low", "high")):
        for ax, classes in ((a, ("all",)), (b, ("open", "returned"))):
            for cls in classes:
                ch = chain(short, cls)
                v, lo, hi = (x / 1e6 for x in ch["msd"])
                ls = "--" if cls == "returned" else "-"
                ax.fill_between(ch["lags"], lo, hi, color=c, alpha=0.25, lw=0)
                ax.plot(ch["lags"], v, color=c, ls=ls, lw=2.2, label=lab if cls == "all" else None)
    for ax in (a, b):
        x = np.array([10, 600.0])
        ax.plot(x, 2.5e-3 * (x / 10) ** 2, color="#52514e", lw=0.9, ls=":")
        ax.text(650, 2.5e-3 * 60 ** 2, r"$\propto\tau^2$ ballistic", color="#52514e", fontsize=SIZE - 1, va="center")
        x = np.array([1500, 25000.0])
        ax.plot(x, 4.0 * (x / 1500), color="#52514e", lw=0.9, ls=":")
        ax.text(1500, 4.0 * 0.35, r"$\propto\tau$ diffusive", color="#52514e", fontsize=SIZE - 1)
        ax.axvline(3600, color="#b8b8b8", lw=0.7, ls=":")
        ax.set(xscale="log", yscale="log", xlabel=r"lag $\tau$ (s)", xlim=(10, 3e4), ylim=(1e-3, 1e5))
    a.set_ylabel(r"MSD$^*(\tau)$ (km$^2$)")
    a.set_title("(a) all flights", fontsize=SIZE + 2, fontweight="bold", loc="left", pad=6)
    b.set_title("(b) open and returned flights", fontsize=SIZE + 2, fontweight="bold", loc="left", pad=6)
    a.legend(frameon=False, loc="upper left")
    b.legend([plt.Line2D([], [], color="k", lw=1.6, ls="-"), plt.Line2D([], [], color="k", lw=1.6, ls="--")],
             [r"open ($\rho>0.8$)", r"returned ($\rho<0.2$)"], frameon=False, loc="upper left", handlelength=2.2)
    fig.savefig(HERE / "msd_pair_slide.pdf")
    plt.close(fig)


def hurst_forest():
    """Local Hurst exponent H = alpha*(tau) with its 95% band at three lags, one row per terrain x class."""
    lags = ((580, "10 min"), (3380, "1 h"), (9350, "2.6 h"))
    rows = [(short, t, c, cls, ls, mk) for (t, c, _), short in zip(TERR, ("lowland", "low", "high")) for cls, ls, mk in CLASSES]
    chains = {(r[0], r[3]): chain(r[0], r[3]) for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (lag, name) in zip(axes, lags):
        for i, (short, t, c, cls, ls, mk) in enumerate(rows):
            y = len(rows) - 1 - i - (i // 3) * 0.6
            ch = chains[(short, cls)]
            hit = np.flatnonzero(ch["lags"] == lag)
            if not len(hit) or not np.isfinite(ch["alpha"][0][hit[0]]):
                ax.text(-0.4, y, "no data", fontsize=SIZE - 3, color="#888888", va="center")
                continue
            v, lo, hi = (x[hit[0]] for x in ch["alpha"])
            ax.plot([lo, hi], [y, y], color=c, lw=2.2)
            ax.plot(v, y, marker=mk, color=c, mfc=c if cls != "returned" else "white", mec=c, ms=7, mew=1.4)
        for xv, lab in ((0.5, "diffusion"), (1.0, "ballistic")):
            ax.axvline(xv, color="#52514e", lw=0.8, ls=":")
        ax.set(xlim=(-0.5, 1.1), xlabel=r"$H=\alpha^*$")
        ax.set_title(rf"$\tau$ = {name}", fontsize=SIZE + 1, fontweight="bold")
    ys = [len(rows) - 1 - i - (i // 3) * 0.6 for i in range(len(rows))]
    axes[0].set_yticks(ys, [f"{t.replace(' mountains', ' mtn.')}: {cls}" for _, t, _, cls, _, _ in rows], fontsize=SIZE - 1)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
    fig.savefig(HERE / "hurst_forest_slide.pdf")
    plt.close(fig)


def return_scaling():
    """alpha* of returned flights at tau = 0.5, 1, 2 x t_return (time of the farthest point), one line per t_return
    cohort, one panel per terrain (deciding_returned_duration.json): if the fall is the turn home, the cohorts collapse."""
    d = load("deciding_returned_duration.json")["treturn"]
    cohorts = (("0.75-1.25h", "0.75–1.25 h", 0.45), ("1.25-2h", "1.25–2 h", 0.7), ("2-3.5h", "2–3.5 h", 1.0))
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.0), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (t, col, lab), key in zip(axes, TERR, ("LL", "LM", "HM")):
        for k, (b, blab, shade) in enumerate(cohorts):
            x = d[b][key]["alpha_at_fraction_of_t_return"]
            fr = [f for f in ("0.5", "1", "2") if x.get(f) and x[f].get("value") is not None]
            xs = np.array([float(f) for f in fr]) * (1 + 0.04 * (k - 1))
            v = np.array([x[f]["value"] for f in fr])
            lo = np.array([x[f]["band"][0] for f in fr])
            hi = np.array([x[f]["band"][1] for f in fr])
            ax.errorbar(xs, v, yerr=[v - lo, hi - v], color=col, alpha=shade, marker="o", ms=5, lw=1.6, capsize=2,
                        label=blab)
        ax.axhline(0.5, color="#52514e", lw=0.9, ls=":")
        ax.axhline(0, color="#b8b8b8", lw=0.7)
        ax.axvline(1, color="#b8b8b8", lw=0.7, ls="--")
        ax.text(12 / 10, 1.0, "turn home", color="#777777", fontsize=SIZE - 2, va="top")
        ax.set(xscale="log", xlim=(0.4, 2.5), ylim=(-1.05, 1.05), xlabel=r"$\tau\,/\,t_\mathrm{return}$")
        ax.set_xticks([0.5, 1, 2], ["0.5", "1", "2"])
        ax.minorticks_off()
        ax.set_title(lab, fontsize=SIZE + 1, fontweight="bold", color=col)
        ax.legend(frameon=False, loc="lower left", fontsize=SIZE - 2, title=r"$t_\mathrm{return}$", title_fontsize=SIZE - 2)
    axes[0].set_ylabel(r"$\alpha^*$, returned flights")
    axes[0].text(0.42, 0.53, "diffusion", color="#52514e", fontsize=SIZE - 2)
    fig.savefig(HERE / "return_scaling_slide.pdf")
    plt.close(fig)


def same_pilots():
    d = load("relief80dep_same_pilots_rho.json")["pairs"]
    pairs = [("lowland|low mountains", "lowland → low mountains"), ("low mountains|high mountains", "low → high mountains"),
             ("lowland|high mountains", "lowland → high mountains")]
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    for i, (k, lab) in enumerate(pairs):
        s = d[k]["stats"]["rate_per_100km"]
        y = len(pairs) - 1 - i
        for key, dy, col, mk, ms in (("ratio_same", 0.13, "black", "s", 8), ("ratio_all", -0.13, NULL, "o", 7)):
            v, (lo, hi) = s[key]["value"], s[key]["band"]
            ax.errorbar(v, y + dy, xerr=[[v - lo], [hi - v]], fmt=mk, color=col, ms=ms, capsize=3, lw=1.6)
        ax.text(0.5, y, f"{d[k]['pilots_same']} pilots", ha="left", va="center", fontsize=SIZE - 1, color="#52514e")
    ax.set_yticks(range(len(pairs)), [lab for _, lab in pairs][::-1])
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax.set_xlim(0.45, 40)
    ax.axvline(1, color="#b8b8b8", lw=0.8)
    ax.set_xlabel("turn-back rate ratio, open flights (B / A)")
    hs = [plt.Line2D([], [], color="black", marker="s", ls="", ms=8), plt.Line2D([], [], color=NULL, marker="o", ls="", ms=7)]
    ax.legend(hs, ["same pilots", "all pilots"], frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(HERE / "same_pilots_slide.pdf")
    plt.close(fig)


def retrace():
    c = load("relief80dep_comeback.json")["cells"]
    places = [("lowland", T["lowland"], "lowland"), ("low mountains", T["low"], "low mount."),
              ("high mountains/alps", T["high"], "Alps"), ("high mountains/pyrenees", palette.REGION["pyrenees"], "Pyrenees")]
    fig, ax = plt.subplots(figsize=(4.0, 3.3))
    axes = [ax]
    for ax, key, title in ((axes[0], "idx1", "within 1 km"),):
        for i, (p, col, lab) in enumerate(places):
            cell = c[f"{p}|all|return"]
            dv, (dlo, dhi) = cell[key]["data"]
            nv, (nlo, nhi) = cell[key]["null"]
            ax.errorbar(i - 0.14, dv, yerr=[[dv - dlo], [dhi - dv]], fmt="o", color=col, mec="black", mew=0.6, ms=9, capsize=3, lw=1.4)
            ax.errorbar(i + 0.14, nv, yerr=[[nv - nlo], [nhi - nv]], fmt="s", color=NULL, ms=7, capsize=3, lw=1.4)
        ax.set_xticks(range(len(places)), [lab for *_, lab in places], rotation=0, fontsize=SIZE - 1.5)
        ax.set_title(title, fontsize=SIZE)
        ax.set_xlim(-0.5, len(places) - 0.5)
    axes[0].set_ylabel("share of the way back\nwithin 1 km of the way out")
    axes[0].set_ylim(0, 0.62)
    hs = [plt.Line2D([], [], color="#c08a3e", marker="o", mec="black", ls="", ms=9), plt.Line2D([], [], color=NULL, marker="s", ls="", ms=7)]
    axes[0].legend(hs, ["data", "null (coin toss)"], frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(HERE / "retrace_slide.pdf")
    plt.close(fig)


def retrace_excess():
    """One marker per relief: share of the way back within 1 km of the way out, data minus the coin-toss null (relief80dep_comeback.json, idx1/diff, 95% band)."""
    c = load("relief80dep_comeback.json")["cells"]
    places = [("lowland", T["lowland"], "lowland"), ("low mountains", T["low"], "low mtn."),
              ("high mountains/alps", T["high"], "Alps"), ("high mountains/pyrenees", T["high"], "Pyrenees")]
    with big():
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        ax.axhline(0, color="#999999", lw=1.0)
        for i, (p, col, lab) in enumerate(places):
            v, (lo, hi) = c[f"{p}|all|return"]["idx1"]["diff"]
            ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt="o", color=col, mec="black", mew=0.7, ms=12, capsize=4, lw=1.8, ecolor="black")
        ax.set_xticks(range(len(places)), [lab for *_, lab in places])
        ax.set(xlim=(-0.5, len(places) - 0.5), ylim=(-0.25, 0.25), ylabel="data $-$ null")
        ax.set_title("share after the turn-back within 1 km\nof the route before", fontsize=SIZE + 2)
        ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2])
        ax.text(1.5, 0.012, "null level", ha="center", va="bottom", fontsize=SIZE + 1, color="#777777")
        fig.savefig(HERE / "retrace_excess_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def retrace_pair():
    """Per relief, share of the route after a homeward turn-back within 1 km of the route before: real routes and the coin-toss null
    (relief80dep_comeback.json, idx1 data/null, 95% bands)."""
    c = load("relief80dep_comeback.json")["cells"]
    places = [("lowland", T["lowland"], "lowland"), ("low mountains", T["low"], "low mtn."),
              ("high mountains/alps", T["high"], "Alps"), ("high mountains/pyrenees", T["high"], "Pyrenees")]
    with big():
        fig, ax = plt.subplots(figsize=(5.4, 3.8))
        for i, (p, col, _) in enumerate(places):
            cell = c[f"{p}|all|return"]["idx1"]
            for k, dx, mk, fc, ms in (("data", -0.14, "o", col, 12), ("null", 0.14, "s", "white", 10)):
                v, (lo, hi) = cell[k]
                ax.errorbar(i + dx, v, yerr=[[v - lo], [hi - v]], fmt=mk, mfc=fc, mec="black", mew=1.0, ms=ms, capsize=3, lw=1.6, ecolor="black")
        ax.set_xticks(range(len(places)), [lab for *_, lab in places])
        ax.set(xlim=(-0.5, len(places) - 0.5), ylim=(0, 0.62), ylabel="share")
        ax.set_yticks([0, 0.2, 0.4, 0.6])
        ax.set_title("route after the turn-back within 1 km\nof the route before", fontsize=SIZE + 2)
        hs = [plt.Line2D([], [], marker="o", mfc="#9a7a5a", mec="black", ls="", ms=11), plt.Line2D([], [], marker="s", mfc="white", mec="black", ls="", ms=10)]
        ax.legend(hs, ["real routes", "null: blind reversal"], frameon=False, loc="lower right", fontsize=SIZE + 1, handletextpad=0.2)
        fig.savefig(HERE / "retrace_pair_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def climbs_simple():
    """Per relief, the share of way-back climbs within 500 m of a climb of a set (relief80dep_thermals.json, exclusion/2000, matched sets, 95% bands):
    own way out, other pilots on other days, and chance (own way-out climbs shifted 2-10 km along the track)."""
    d = load("relief80dep_thermals.json")["exclusion"]["2000"]["cells"]
    places = [("low mountains", T["low"], "low mtn."), ("high mountains/alps", T["high"], "Alps"), ("high mountains/pyrenees", T["high"], "Pyrenees")]
    kinds = [("own500", "o", "own climbs before", None), ("other_day500", "D", "other pilots' climbs, other days", "#bdbdbd"), ("shift_own500", "s", "chance: own climbs slid", "white")]
    with big():
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        for i, (p, col, _) in enumerate(places):
            m = d[p]["matched"]
            for (k, mk, _, fc), dx in zip(kinds, (-0.22, 0, 0.22)):
                v, (lo, hi) = m[k]
                ax.errorbar(i + dx, 100 * v, yerr=[[100 * (v - lo)], [100 * (hi - v)]], fmt=mk, mfc=fc or col, mec="black", mew=0.8, ecolor="black",
                            elinewidth=1.4, ms=11, capsize=3)
        ax.set_xticks(range(len(places)), [lab for *_, lab in places])
        ax.set(xlim=(-0.5, len(places) - 0.5), ylim=(0, 32), ylabel="%")
        ax.set_title("climbs after the turn-back within 500 m\nof a climb of the set", fontsize=SIZE + 2)
        hs = [plt.Line2D([], [], marker=mk, mfc=fc or "#777777", mec="black", ls="", ms=10) for _, mk, _, fc in kinds]
        ax.legend(hs, [lb for _, _, lb, _ in kinds], frameon=False, loc="upper left", ncol=1, fontsize=SIZE + 1, handletextpad=0.2, labelspacing=0.3)
        fig.savefig(HERE / "climbs_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def thermals():
    """Return climbs within 500 m of a climb of a set (relief80dep_thermals.json, exclusion/2000, set matched: climbs within 2 km of the turn-back point ignored, as in the text), 95% bands. a: own outward climbs, the same shifted along the track (corridor null), return climbs
    rotated (rotation null). b: other pilots of the same day, the same shifted, other days."""
    d = load("relief80dep_thermals.json")["exclusion"]["2000"]["cells"]
    places = [("low mountains", T["low"], "low mtn."), ("high mountains/alps", T["high"], "Alps"), ("high mountains/pyrenees", T["high"], "Pyr.")]
    panels = [("own way out", [("own500", "o", "data", "data"), ("shift_own500", "s", "corridor null", "null"), ("null500", "^", "rotation null", "rot")]),
              ("other pilots", [("same_day500", "o", "same day", "data"), ("shift_same_day500", "s", "same day, shifted", "null"), ("other_day500", "D", "other days", "data")])]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    off = (-0.25, 0, 0.25)
    for ax, (title, kinds) in zip(axes, panels):
        for i, (p, col, lab) in enumerate(places):
            m = d[p]["matched"]
            for (k, mk, _, role), dx in zip(kinds, off):
                v, (lo, hi) = m[k]
                fc = {"data": col, "null": "white", "rot": "#c8c8c8"}[role]
                ax.errorbar(i + dx, 100 * v, yerr=[[100 * (v - lo)], [100 * (hi - v)]], fmt=mk, mfc=fc, mec="black", mew=0.8, ecolor="black", elinewidth=1.1, ms=9, capsize=3)
        ax.set_xticks(range(len(places)), [f"{lab}\nn={d[p]['matched']['n_turnbacks']}" for p, _, lab in places])
        ax.set_xlim(-0.55, len(places) - 0.45)
        ax.set_title(title, fontsize=SIZE)
        ax.legend([plt.Line2D([], [], marker=mk, mfc={"data": "#777777", "null": "white", "rot": "#c8c8c8"}[role], mec="black", ls="", ms=8) for _, mk, _, role in kinds],
                  [lb for _, _, lb, _ in kinds], frameon=False, loc="upper left", fontsize=SIZE - 1.5, handletextpad=0.2)
    axes[0].set_ylabel("return climbs near\na climb of the set (%)")
    axes[0].set_ylim(0, 32)
    fig.text(0.5, -0.07, "climbs within 2 km of the turn-back point (along the track) ignored", ha="center", va="top", fontsize=SIZE - 2.5, color="0.3")
    fig.savefig(HERE / "thermals_slide.pdf")
    plt.close(fig)



def rho_hist():
    h = load("relief80dep_opening.json")["rho_hist"]
    e = np.array(h["edges"])
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    for t, c, lab in TERR:
        n = np.array(h[t], float)
        ax.step(e, np.r_[n, n[-1]] / n.sum(), where="post", color=c, lw=2.2, label=lab)
    for v in (0.2, 0.8):
        ax.axvline(v, color="#8a8a8a", lw=0.9, ls=":")
    ax.text(0.1, 0.62, "returned", ha="center", fontsize=SIZE, color="#52514e")
    ax.text(0.5, 0.62, "between", ha="center", fontsize=SIZE, color="#52514e")
    ax.text(0.9, 0.62, "open", ha="center", fontsize=SIZE, color="#52514e")
    ax.set(xlabel=r"$\rho=d_{\rm land}/d_{\max}$", ylabel="share of flights", xlim=(0, 1), ylim=(0, 0.92))
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.45))
    fig.savefig(HERE / "rho_hist_slide.pdf")
    plt.close(fig)


def c_route():
    g = load("relief80dep_opening.json")["legs"]["groups"]
    fig, ax = plt.subplots(figsize=(4.2, 3.3))
    for t, c, _ in TERR:
        for cls, ls in (("open", "-"), ("returned", "--")):
            d = g[f"{t}/{cls}"]["decomp_flight"]
            u = np.array(d["u_m"]) / 1e3
            cc = d["curves"]["C_all"]
            k = u <= 60
            ax.fill_between(u[k], np.array(cc["band"][0], float)[k], np.array(cc["band"][1], float)[k], color=c, alpha=0.25, lw=0)
            ax.plot(u[k], np.array(cc["value"], float)[k], color=c, ls=ls, lw=2.0)
    ax.axvline(10, color="#b8b8b8", lw=0.8, ls=":")
    ax.set(yscale="log", xlim=(0, 60), ylim=(0.03, 1.05), xlabel=r"arc length $u$ (km)", ylabel=r"heading memory $C(u)$")
    ax.legend([plt.Line2D([], [], color="k", lw=1.6), plt.Line2D([], [], color="k", lw=1.6, ls="--")], ["open", "returned"],
              frameon=False, loc="lower right")
    fig.savefig(HERE / "c_route_slide.pdf")
    plt.close(fig)


def c_returned():
    """C(u) of the route of returned flights per terrain (same data as c_route, returned only): (a) semilog-y, the decay while
    C > 0; (b) linear, the negative lobe on the way home (a log axis cannot show C < 0)."""
    g = load("relief80dep_opening.json")["legs"]["groups"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.2), gridspec_kw={"wspace": 0.32})
    for t, c, lab in TERR:
        d = g[f"{t}/returned"]["decomp_flight"]
        u = np.array(d["u_m"]) / 1e3
        cc = d["curves"]["C_all"]
        k = u <= 60
        lo, hi, v = (np.array(x, float)[k] for x in (cc["band"][0], cc["band"][1], cc["value"]))
        for ax in (a, b):
            ax.fill_between(u[k], lo, hi, color=c, alpha=0.25, lw=0)
            ax.plot(u[k], v, color=c, lw=2.0, label=lab)
    a.set_yscale("log", nonpositive="mask")
    a.set(xlim=(0, 20), ylim=(0.03, 1.05), xlabel=r"arc length $u$ (km)", ylabel=r"heading memory $C(u)$")
    a.set_title("(a) decay, log scale", fontsize=9, loc="left")
    b.axhline(0, color="#8a8a8a", lw=0.8)
    b.set(xlim=(0, 60), ylim=(-0.4, 1.0), xlabel=r"arc length $u$ (km)")
    b.set_title("(b) negative lobe, linear", fontsize=9, loc="left")
    b.legend(frameon=False, loc="upper right")
    fig.savefig(HERE / "c_returned_slide.pdf")
    plt.close(fig)


def memory_fits():
    """C(u) of open routes per terrain (relief80dep_opening.json, as c_route), semilog-y with 95% bands, no fit: dots and values at
    u = 10 km; grey beyond the start of the selection zone (relief80dep_endless.json, selection_start_km, smallest over the terrains),
    where only routes ending far away remain."""
    g = load("relief80dep_opening.json")["legs"]["groups"]
    rows = load("relief80dep_endless.json")["rows"]
    sel = min(rows[f"{t}/open"]["selection_start_km"] for t, _, _ in TERR)
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for t, c, lab in TERR:
        d = g[f"{t}/open"]["decomp_flight"]
        u = np.array(d["u_m"]) / 1e3
        q = d["curves"]["C_all"]
        v, lo, hi = (np.array(x, float) for x in (q["value"], *q["band"]))
        k = (u > 0) & (u <= 100)
        ax.fill_between(u[k], lo[k], hi[k], color=c, alpha=0.25, lw=0)
        ax.plot(u[k], v[k], color=c, lw=2.0, label=lab)
        i = int(np.argmin(abs(u - 10)))
        ax.plot([u[i]], [v[i]], "o", ms=6, color=c, mec="0.2", mew=0.6, zorder=4)
        ax.text(u[i] + 2, v[i] * 1.04, f"{v[i]:.2f}", fontsize=SIZE - 1, va="bottom")
    ax.axvline(10, color="0.5", lw=0.8, ls=":", zorder=0)
    ax.axvspan(sel, 100, color="0.9", zorder=-1, lw=0)
    ax.text(sel + 2, 0.38, "only the longest routes left", fontsize=SIZE - 2, color="0.4")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 1.05)
    ax.set_yticks([0.1, 0.2, 0.5, 1.0], ["0.1", "0.2", "0.5", "1"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set(xlim=(0, 100), xlabel=r"arc length $u$ (km)", ylabel=r"heading memory $C(u)$")
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(HERE / "memory_fits_slide.pdf")
    plt.close(fig)


WINDS = ["0-2", "2-3", "3-4", ">4"]
WIND_TICKS = ["0–2", "2–3", "3–4", ">4"]
SHORTS = ("LL", "LM", "HM")


def wind_points(ax, cells, key=None, scale=1.0):
    """Points with 95% bands per wind class and terrain, offset by terrain; cells[short][class] -> {value, band} (or [key] of it)."""
    for (t, col, lab), short, off in zip(TERR, SHORTS, (-0.18, 0.0, 0.18)):
        x, v, lo, hi = [], [], [], []
        for i, w in enumerate(WINDS):
            r = cells[short].get(w)
            r = r.get(key) if (r and key) else r
            if not r or r.get("value") is None:
                continue
            x.append(i + off)
            v.append(scale * r["value"])
            lo.append(scale * r["band"][0])
            hi.append(scale * r["band"][1])
        v, lo, hi = map(np.array, (v, lo, hi))
        ax.errorbar(x, v, yerr=[v - lo, hi - v], color=col, fmt="o", ms=6, mec="0.2", mew=0.4, elinewidth=1.6, capsize=2.5, label=lab)
    ax.set_xticks(range(len(WINDS)), WIND_TICKS)
    ax.set_xlim(-0.5, len(WINDS) - 0.5)
    ax.set_xlabel("flight's wind (m/s)")


def wind_share():
    """(a) Day's wind per terrain, share of flights per 0.5 m/s, triangles at the medians; (b) share of flights that are not open
    (rho <= 0.8) per wind class (relief80_wind_share.json, as paper/wind_share.py panels a, b)."""
    J = load("relief80_wind_share.json")["terrains"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.8, 2.9), gridspec_kw={"wspace": 0.32})
    for (t, col, lab), short in zip(TERR, SHORTS):
        h = J[short]["histogram"]
        edges = np.append(h["lower_edges_ms"], h["lower_edges_ms"][-1] + 0.5)
        a.stairs(100 * np.array([c["value"] for c in h["share"]], float), edges, color=col, lw=2.0, label=lab)
        a.plot([J[short]["median_wind"]["value"]], [1.03], marker="v", ms=7, color=col, mec="0.2", mew=0.4,
               transform=a.get_xaxis_transform(), clip_on=False)
    a.set(xlim=(0, edges[-1]), ylim=(0, None), xlabel="flight's wind (m/s)", ylabel="flights per 0.5 m/s (%)")
    a.plot([], [], ls="none", marker="v", ms=7, color="0.5", mec="0.2", mew=0.4, label="median")
    a.legend(frameon=False, loc="upper right", fontsize=SIZE - 2)
    wind_points(b, {s: J[s]["come_home"] for s in SHORTS}, scale=100)
    b.set(ylim=(0, 100), ylabel="share of flights (%)")
    a.set_title("(a) flight's wind", fontsize=SIZE + 1, fontweight="bold", loc="left", pad=14)
    b.set_title("(b) flights not open (ρ ≤ 0.8)", fontsize=SIZE + 1, fontweight="bold", loc="left", pad=8)
    fig.savefig(HERE / "wind_share_slide.pdf")
    plt.close(fig)


def memory_wind():
    """Heading memory C(30 km) of open flights of 40-80 km per wind class, over the ground and through the air at the nominal wind
    (relief80_wind_air.json, cells/<terrain>/open/40-80km, g_C_30km and a_C_30km)."""
    c = load("relief80_wind_air.json")["cells"]
    cells = {s: c[s]["open"]["40-80km"] for s in SHORTS}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, key, title in ((axes[0], "g_C_30km", "over the ground"), (axes[1], "a_C_30km", "through the air")):
        wind_points(ax, cells, key)
        ax.axhline(0, color=NULL, lw=0.8)
        ax.set_title(title, fontsize=SIZE)
    axes[0].set(ylim=(-0.1, 1.0), ylabel=r"heading memory $C(30\,\mathrm{km})$")
    axes[0].legend(frameon=False, loc="upper left", fontsize=SIZE - 2)
    fig.tight_layout()
    fig.savefig(HERE / "memory_wind_slide.pdf")
    plt.close(fig)


def wind():
    c = load("relief80_wind_air.json")["cells"]
    winds = ["0-2", "2-3", "3-4", ">4"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    for ax, key, title in ((axes[0], "g_rate_per_100km", "over the ground"), (axes[1], "a_rate_per_100km", "through the air")):
        for (t, col, lab), short in zip(TERR, ("LL", "LM", "HM")):
            cells = c[short]["open"]["40-80km"]
            x, v, lo, hi = [], [], [], []
            for i, w in enumerate(winds):
                r = cells.get(w, {}).get(key)
                if not r or r["value"] is None:
                    continue
                x.append(i)
                v.append(r["value"])
                lo.append(r["band"][0])
                hi.append(r["band"][1])
            ax.fill_between(x, lo, hi, color=col, alpha=0.25, lw=0)
            ax.plot(x, v, color=col, marker="o", lw=2.2, ms=6, label=lab)
        ax.set_yscale("log")
        ax.set_xticks(range(len(winds)), ["0–2", "2–3", "3–4", ">4"])
        ax.set_xlabel("flight's wind (m/s)")
        ax.set_title(title, fontsize=SIZE)
    axes[0].set_yticks([0.05, 0.1, 0.3, 1, 3], ["0.05", "0.1", "0.3", "1", "3"])
    axes[0].set_ylim(0.03, 6)
    axes[0].set_ylabel("turn-backs per 100 km")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(HERE / "wind_slide.pdf")
    plt.close(fig)


def big(size=14):
    """rc settings for the figures drawn at the final size of a beamer 16:9 frame (about 5.9 in wide, 2.4 in high): every text at `size` pt, so the printed size is that."""
    return plt.rc_context({"font.size": size, "axes.labelsize": size, "axes.titlesize": size, "xtick.labelsize": size, "ytick.labelsize": size, "legend.fontsize": size,
                           "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "mathtext.default": "regular", "pdf.fonttype": 42})


def split():
    S = load("relief80dep_summary.json")["terrains"]
    colors = {"topology": palette.TERM["topology"], "dynamics": palette.TERM["intermittency"], "breaks": palette.TERM["inside breaks"]}
    labels = {"topology": "route", "dynamics": "clock", "breaks": "breaks"}
    with big():
        fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.3), sharey=True)
        for ax, (short, (_, _, lab)) in zip(axes, zip(("lowland", "low", "high"), TERR)):
            # lag regimes: short (< 1 min, inside the breaks), intermediate (transient, 1-20 min), long (asymptotic, > 20 min)
            for (a, b, txt, g) in ((10, 60, "short\nbreaks", "#ececec"), (60, 1200, "transient\n+ clock", "#f7f7f7"), (1200, 2.5e4, "asymptotic\nroute", "#ececec")):
                ax.axvspan(a, b, color=g, zorder=0, lw=0)
                ax.text(np.sqrt(a * b), 3.2, txt, ha="center", va="top", fontsize=7.5, color="0.3", linespacing=0.95)
            tm, al = S[short]["terms"], S[short]["alpha"]
            ok = np.array([v is not None and v >= 0.05 for v in al["series"]["flight"]["value"]])  # -ln alpha* undefined as alpha* -> 0
            lags = np.array(al["lags"], float)[ok]
            fl = al["series"]["flight"]  # the total, -ln alpha*_F; its band flips under -ln
            tot = -np.log(np.array([np.nan if v is None else v for v in fl["value"]], float)[ok])
            flo = np.array([np.nan if b is None else b for b in fl["band"][1]], float)[ok]
            fhi = np.array([np.nan if b is None else b for b in fl["band"][0]], float)[ok]
            ax.fill_between(lags, -np.log(np.clip(flo, 1e-9, None)), -np.log(np.clip(fhi, 1e-9, None)), color="black", alpha=0.15, lw=0)
            ax.plot(lags, tot, color="black", lw=2.0, label="total")
            for k in ("topology", "dynamics", "breaks"):
                s = tm["series"][k]
                p = np.array([np.nan if v is None else v for v in s["value"]], float)[ok]
                band = s.get("band")
                if band:  # stored as [lo_list, hi_list]
                    lo = np.array([np.nan if b is None else b for b in band[0]], float)[ok]
                    hi = np.array([np.nan if b is None else b for b in band[1]], float)[ok]
                    ax.fill_between(lags, lo, hi, color=colors[k], alpha=0.25, lw=0)
                ax.plot(lags, p, color=colors[k], lw=2.4, label=labels[k])
            err = np.abs(np.array([np.nan if v is None else v for v in tm["series"]["composition"]["value"]], float)[ok])
            ax.plot(lags, err, color="black", lw=1.2, ls="--", label="|fact. error|")
            ax.set(xscale="log", yscale="log", xlim=(10, 2.5e4), ylim=(1e-3, 4))
            ax.set_xticks([10, 60, 1200, 1e4], ["10", "60", "1200", "10⁴"])
            ax.set_yticks([1e-3, 1e-2, 1e-1, 1], ["10⁻³", "10⁻²", "10⁻¹", "1"])
            ax.minorticks_off()
            ax.set_title(lab if short != "low" else "low mtn.", pad=3)
            ax.set_xlabel(r"$\tau$ (s)")
        axes[0].set_ylabel(r"$-\ln\alpha^*$")
        h, lb = axes[0].get_legend_handles_labels()
        fig.legend(h, lb, loc="upper center", ncol=5, frameon=False, handlelength=1.1, columnspacing=0.7, handletextpad=0.3, bbox_to_anchor=(0.52, 1.1))
        fig.tight_layout(w_pad=0.5)
        fig.savefig(HERE / "split_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def crests():
    """Crest lines (relief80dep_crests.json): (a) share of route length within d of a main crest line, real routes against the rotated and moved null; (b) heading memory C(u) of the routes
    and of the crest paths. 95% bands; the dots mark the scales quoted in the text."""
    J = load("relief80dep_crests.json")
    sh, mem = J["share"]["all"], J["memory"]["all"]
    c_route, c_null, c_crest = palette.TERRAIN["high"], "#8a8a8a", palette.REGION["pyrenees"]
    with big():
        fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.7))
        ax = axes[0]
        d = np.array(sh["deltas_m"], float)
        for q, col, lab, ls in ((sh["within_real"], c_route, "routes", "-"), (sh["within_null"], c_null, "null: routes turned and moved", "--")):
            ax.fill_between(d, q["band"][0], q["band"][1], color=col, alpha=0.25, lw=0)
            ax.plot(d, q["value"], color=col, lw=2.4, ls=ls, label=lab)
        a = sh["at_250"]
        ax.axvline(250, color="#999999", lw=0.8, ls=":", zorder=0)
        ax.set(xlabel="distance d to a crest (m)", ylabel="share of length within d", xlim=(100, 1000), ylim=(0, 1))
        ax.set_xticks([250, 500, 1000])
        ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
        ax.legend(frameon=False, loc="lower right", handlelength=1.0, bbox_to_anchor=(1.03, 0.0))
        ax = axes[1]
        u = np.array(mem["u_m"], float) / 1e3
        for q, col, lab in ((mem["paths"], c_crest, "crest paths"), (mem["route"], c_route, "routes")):
            ax.fill_between(u, q["band"][0], q["band"][1], color=col, alpha=0.25, lw=0)
            ax.plot(u, q["value"], color=col, lw=2.4, label=lab)
        ax.axhline(0, color="#999999", lw=0.8, zorder=0)
        ax.set(xlabel="distance along the line u (km)", ylabel="C(u)", xlim=(0, u[-1]), ylim=(-0.05, 1.0))
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.legend(frameon=False, loc="upper right", handlelength=1.4)
        fig.tight_layout(w_pad=0.8)
        fig.savefig(HERE / "crests_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def crests_share():
    """Left panel of crests() alone (relief80dep_crests.json, share/all), legend without numbers."""
    sh = load("relief80dep_crests.json")["share"]["all"]
    c_route, c_null = "#E69F00", "#0072B2"  # why: the colours of the maps (null_maps.py)
    with big():
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        d = np.array(sh["deltas_m"], float)
        for q, col, lab, ls in ((sh["within_real"], c_route, "all routes", "-"), (sh["within_null"], c_null, "all their nulls", "--")):
            ax.fill_between(d, q["band"][0], q["band"][1], color=col, alpha=0.25, lw=0)
            ax.plot(d, q["value"], color=col, lw=2.4, ls=ls, label=lab)
        ax.axvline(250, color="#999999", lw=0.8, ls=":", zorder=0)
        ax.set(xlabel="distance d to a crest (m)", ylabel="share of length within d", xlim=(100, 1000), ylim=(0, 1))
        ax.set_xticks([250, 500, 1000])
        ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
        ax.legend(frameon=False, loc="lower right", handlelength=1.4)
        ax.set_title("(c) cumulative: share of length within d", loc="left")
        fig.savefig(HERE / "crests_share_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def crest_memory_two():
    """Heading memory C(u), high mountains, 95% bands, semilog-y. (a) whole lines: open routes and crest paths (relief80dep_crests.json, memory/open).
    (b) the same cut into legs at their turn-backs (W = 3 km, 120 deg, 500 m dropped each side): open legs, returned legs, crest legs
    (lab run, analyses/motion/paper/out/crest_memory_legs.json)."""
    mem = load("relief80dep_crests.json")["memory"]["open"]
    L = json.loads((ROOT / "analyses/motion/paper/out/crest_memory_legs.json").read_text())
    c_route, c_crest = palette.TERRAIN["high"], palette.REGION["pyrenees"]
    with big():
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), sharey=True, gridspec_kw=dict(wspace=0.06))
        panels = [(axes[0], "(a) whole lines", np.array(mem["u_m"], float) / 1e3,
                   [(mem["paths"], c_crest, "-", "crest paths"), (mem["route"], c_route, "-", "open routes")]),
                  (axes[1], "(b) cut at turn-backs", np.array(L["u_m"], float) / 1e3,
                   [(L["crest_legs"], c_crest, "-", "crest legs"), (L["open_legs"], c_route, "-", "open legs"), (L["returned_legs"], c_route, "--", "returned legs")])]
        for ax, title, u, curves in panels:
            for q, col, ls, lab in curves:
                v, lo, hi = (np.array(x, float) for x in (q["value"], *q["band"]))
                ax.fill_between(u, lo, hi, color=col, alpha=0.2, lw=0)
                ax.plot(u, v, color=col, lw=2.4, ls=ls, label=lab)
            ax.set(yscale="log", xlabel="distance along the line u (km)", xlim=(0, 22), ylim=(0.15, 1.0), title=title)
            ax.set_yticks([0.2, 0.3, 0.5, 0.7, 1], ["0.2", "0.3", "0.5", "0.7", "1"])
            ax.minorticks_off()
            ax.legend(frameon=False, loc="lower left", handlelength=1.8)
        axes[0].set_ylabel("heading memory C(u)")
        fig.savefig(HERE / "crest_memory_two_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def crest_memory():
    """Heading memory C(u) of the open high-mountain routes against that of the crest paths (relief80dep_crests.json, memory/open), semilog-y, 95% bands;
    dots at u = 1, 3, 10 km (the quoted scales), the 3-10 km window shaded."""
    mem = load("relief80dep_crests.json")["memory"]["open"]
    c_route, c_crest = palette.TERRAIN["high"], palette.REGION["pyrenees"]
    with big():
        fig, ax = plt.subplots(figsize=(5.6, 3.0))
        u = np.array(mem["u_m"], float) / 1e3
        ax.axvspan(3, 21.5, color="#e8e8e8", zorder=0)
        ax.text(12, 0.93, "same shape as the crests", ha="center", va="top", fontsize=SIZE - 1, color="#52514e")
        for q, col, lab in ((mem["paths"], c_crest, "crest paths"), (mem["route"], c_route, "open routes, high mountains")):
            ax.fill_between(u, q["band"][0], q["band"][1], color=col, alpha=0.25, lw=0)
            ax.plot(u, q["value"], color=col, lw=2.4, label=lab)
            for x in (1, 3, 20):
                ax.plot(x, np.interp(x, u, q["value"]), "o", color=col, ms=5, mec="black", mew=0.5)
        ax.set(yscale="log", xlabel="distance along the line u (km)", ylabel="heading memory C(u)", xlim=(0, 22), ylim=(0.15, 1.0))
        ax.set_yticks([0.2, 0.3, 0.5, 0.7, 1], ["0.2", "0.3", "0.5", "0.7", "1"])
        ax.minorticks_off()
        ax.legend(frameon=False, loc="lower left", handlelength=1.4)
        fig.savefig(HERE / "crest_memory_slide.pdf", bbox_inches="tight")
        plt.close(fig)


CREST_REG = {"alps": "#2166AC", "pyrenees": "#C51B7D"}  # deck only: two distinct colours for the crest-geometry slide (palette.REGION is grey)


def crest_geometry():
    """Geometry of the crest paths alone, no flight data (crests/out/geometry.json, the crest paths of the paper): (a) persistence alpha*_crest(s), (b) heading memory
    C_crest(u), semilog-y, (c) box dimension D(r) of the paths of the longest length class, with 1/alpha*_crest and the watershed of the Alps of Fehr et al. 2009 (1.10)."""
    g = json.loads((ROOT / "analyses/motion/crests/out/geometry.json").read_text())

    def vb(q):
        return (np.array(q["value"], float), *(np.array(b, float) for b in q["band"])) if isinstance(q, dict) else (np.array(q, float), None, None)

    with big():
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(8.4, 3.0))
        for r, lab in (("alps", "Alps"), ("pyrenees", "Pyrenees")):
            col, x = CREST_REG[r], g[r]
            for ax, xs, q in ((a, np.array(x["s"], float) / 1e3, x["alpha"]), (b, np.array(x["u"], float) / 1e3, x["cos"])):
                v, lo, hi = vb(q)
                if lo is not None:
                    ax.fill_between(xs, lo, hi, color=col, alpha=0.25, lw=0)
                ax.plot(xs, v, color=col, lw=2.2, label=lab)
            box = x["box"][max(x["box"], key=float)]
            eps = np.array(box["eps"], float) / 1e3
            for q, ls in ((box["D"], "-"), (box["inv_alpha_cohort"], "--")):
                v, lo, hi = vb(q)
                if lo is not None:
                    c.fill_between(eps, lo, hi, color=col, alpha=0.2, lw=0)
                c.plot(eps, v, color=col, lw=2.2, ls=ls)
        c.axhline(1.10, color="black", lw=1.2, ls=":")
        c.text(0.21, 1.103, "Fehr 2009, fit\n0.1-200 km", color="black", fontsize=SIZE - 2.5, va="bottom")
        a.set(xscale="log", xlabel="s (km)", ylabel=r"$\alpha^*_\mathrm{crest}(s)$", xlim=(0.1, 20))
        a.set_xticks([0.1, 0.5, 2, 10], ["0.1", "0.5", "2", "10"])
        a.minorticks_off()
        a.set_title("(a) persistence", loc="left", fontsize=SIZE, fontweight="bold")
        a.legend(frameon=False, loc="lower left")
        b.set(yscale="log", xlabel="u (km)", ylabel=r"$C_\mathrm{crest}(u)$", ylim=(0.15, 1.0), xlim=(0, 15))
        b.set_xticks([0, 3, 6, 9, 12, 15])
        b.set_yticks([0.2, 0.3, 0.5, 0.7, 1], ["0.2", "0.3", "0.5", "0.7", "1"])
        b.set_title("(b) heading memory", loc="left", fontsize=SIZE, fontweight="bold")
        c.set(xscale="log", xlabel="box size r (km)", ylabel=r"$D(r)$", xticks=[0.2, 0.5, 1, 2, 4], xticklabels=["0.2", "0.5", "1", "2", "4"], ylim=(0.98, 1.24))
        c.set_title("(c) box dimension\n(consistency check)", loc="left", fontsize=SIZE, fontweight="bold")
        c.plot([], [], color="black", lw=2.2, label="box counting")
        c.plot([], [], color="black", lw=2.2, ls="--", label=r"$1/\alpha^*_\mathrm{crest}$")
        c.legend(frameon=False, loc="upper left", fontsize=SIZE - 2.5, ncol=2, handlelength=1.4, columnspacing=0.8)
        for ax in (a, b, c):
            ax.minorticks_off()
        fig.tight_layout(w_pad=1.0)
        fig.savefig(HERE / "crest_geometry_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def dur_laws():
    """Which of the five laws fits the glide and break durations best (durations/out/relief80dep3km/<terrain>/durations.json, censored MLE conditional on x > 15 s, the
    fits of the paper): AIC gap of each law to the best, per relief, log scale (gap + 1); a ring marks the law that wins on the tail score (likelihood above the tail point)."""
    laws = ("exponential", "gamma", "weibull", "lognormal", "lomax")
    names = {"exponential": "exponential", "gamma": "gamma", "weibull": "Weibull", "lognormal": "lognormal", "lomax": "Lomax (power tail)"}
    D = {t: json.loads((ROOT / f"analyses/motion/durations/out/relief80dep3km/{t}/durations.json").read_text())["phases"] for t in ("lowland", "low", "high")}
    with big():
        fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0), sharey=True)
        for ax, ph, title in zip(axes, ("glide", "break"), ("(a) glides", "(b) breaks")):
            for j, ((t, col, lab), short) in enumerate(zip(TERR, ("lowland", "low", "high"))):
                f = D[short][ph]["fits"]["15"]
                y = np.arange(len(laws)) + (j - 1) * 0.22
                gap = np.array([f["laws"][n]["daic"] for n in laws]) + 1.0
                ax.scatter(gap, y, color=col, s=42, edgecolor="black", linewidth=0.5, zorder=3, label=lab)
                bt = f["best_tail"]
                if bt == "lomax" and f["laws"]["lomax"]["params"][0] >= 1000:  # Lomax at its bound (mu -> infinity) is the exponential
                    bt = "exponential"
                k = laws.index(bt)
                ax.scatter(gap[k], y[k], s=150, facecolor="none", edgecolor=col, linewidth=1.6, zorder=2)
            ax.axvline(1, color="#999999", lw=0.8, zorder=0)
            ax.set(xscale="log", xlim=(0.5, 2e5), xlabel="AIC gap to the best + 1")
            ax.set_title(title, loc="left", fontsize=SIZE, fontweight="bold")
            ax.minorticks_off()
        axes[0].set_yticks(range(len(laws)), [names[n] for n in laws])
        axes[0].invert_yaxis()
        h, l = axes[0].get_legend_handles_labels()
        h.append(plt.Line2D([], [], marker="o", ls="", ms=10, mfc="none", mec="0.3", mew=1.4))
        l.append("best on the tail")
        fig.legend(h, l, frameon=False, loc="lower center", ncol=4, fontsize=SIZE - 1.5, bbox_to_anchor=(0.55, -0.02))
        fig.tight_layout(w_pad=1.0, rect=(0, 0.1, 1, 1))
        fig.savefig(HERE / "dur_laws_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def legs_air_ground():
    """Survival of the legs between turn-backs of the open flights, through the air (solid) and over the ground (dashed), lowland and high mountains (model/out/freeze/air_legs.json, 95% bands)."""
    cells = json.loads((ROOT / "analyses/motion/model/out/freeze/air_legs.json").read_text())["cells"]
    with big():
        fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.7), sharey=True)
        for ax, (key, terr, name) in zip(axes, (("LL", "lowland", "lowland"), ("HM", "high", "high mountains"))):
            col = T[terr]
            c = cells[f"{key}/open/all"]
            for frame, ls, lw, al in (("g", "--", 1.8, 0.18), ("a", "-", 2.4, 0.30)):
                leg = c[frame]["legs"]
                x = np.array(leg["x_km"], float)
                k = int(np.searchsorted(x, leg["x_end_km"])) + 1
                S, lo, hi = (np.array(v, float)[:k] for v in (leg["S"]["value"], *leg["S"]["band"]))
                ax.fill_between(x[:k], np.maximum(lo, 1e-3), hi, color=col, alpha=al, lw=0)
                ax.plot(x[:k], S, color=col, ls=ls, lw=lw)
            ax.set_yscale("log")
            ax.set(xlim=(0, 330), ylim=(0.01, 1.05), title=name, xlabel="leg length (km)")
            ax.set_xticks([0, 100, 200, 300])
            ax.set_yticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
            ax.minorticks_off()
            ax.grid(True, which="major", color="#e0e0e0", lw=0.6)
        axes[0].set_ylabel("survival of the leg")
        axes[0].plot([], [], color="0.35", lw=2.4, label="air")
        axes[0].plot([], [], color="0.35", lw=1.8, ls="--", label="ground")
        axes[0].legend(frameon=False, loc="lower left", handlelength=1.8)
        fig.tight_layout(w_pad=0.8)
        fig.savefig(HERE / "legs_air_ground_slide.pdf", bbox_inches="tight")
        plt.close(fig)


def regime():
    from matplotlib.colors import Normalize
    R = load("regime_map.json")
    lag_min, lag_max, lo_hi = 10, 21600, (-0.2, 1.0)
    cmap, norm = plt.get_cmap("viridis"), Normalize(*lo_hi, clip=True)
    marks = {"cycle_s": ("o", "one clock cycle"), "spacing_s": ("^", "mean time between turn-backs (open)"), "flight_s": ("s", "mean flight")}
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    TRET = {t: json.loads((ROOT / "analyses/motion/paper/out/returned_rescaled.json").read_text())["terrains"][k]["median_t_return_s"]
            for t, k in (("lowland", "lowland"), ("low mountains", "low"), ("high mountains", "high"))}
    row_h, strip_h, gap = 1.0, 0.75, 0.3
    y, ytick, ylab, group = 0.0, [], [], {}
    for t, col, lab in TERR:
        top = y
        for cls in ("open", "returned"):
            row = R["rows"][f"{t}/{cls}"]
            l = np.asarray(row["lags"], float)
            e = np.r_[l[0], np.sqrt(l[:-1] * l[1:]), l[-1]]
            until = R["breaks_until_s"][t]
            for i, (lg, v) in enumerate(zip(row["lags"], row["value"])):
                x0, x1 = max(e[i], lag_min), min(e[i + 1], lag_max)
                if x1 <= x0 or v is None:
                    continue
                if until is not None and lg <= until:
                    ax.add_patch(plt.Rectangle((x0, -(y + row_h)), x1 - x0, row_h, facecolor="white", edgecolor=palette.TERM["inside breaks"], hatch="////", lw=0))
                else:
                    ax.add_patch(plt.Rectangle((x0, -(y + row_h)), x1 - x0, row_h, facecolor=cmap(norm(v)), edgecolor="none", lw=0))
            if row["half_edge_s"] is not None:
                ax.plot([row["half_edge_s"]] * 2, [-y, -(y + row_h)], color="k", lw=2.0, solid_capstyle="butt")
            if cls == "returned":  # median t_return of the returned flights (lab run, returned_rescaled.json): where alpha* crosses 1/2
                tr = TRET[t]
                ax.plot([tr], [-(y + row_h / 2)], marker="D", mfc="white", mec="k", mew=1.4, ms=8, ls="none", zorder=5)
            ytick.append(-(y + row_h / 2))
            ylab.append(cls)
            y += row_h
        for key, (m, _) in marks.items():
            v = R["crossovers"][t][key]
            if lag_min <= v <= lag_max:
                ax.plot([v], [-(y + strip_h / 2)], marker=m, color="k", ms=7, ls="none", clip_on=False)
        ax.plot([lag_min, lag_max], [-(y + strip_h / 2)] * 2, color="#b8b8b8", lw=0.6, zorder=0)
        group[t] = (-top, -(y + strip_h), col, lab)
        y += strip_h + gap
    ax.set_xscale("log")
    ax.set_xlim(lag_min, lag_max)
    ax.set_ylim(-(y - gap), 0)
    ax.set_xticks([10, 60, 600, 3600, 21600], ["10 s", "1 min", "10 min", "1 h", "6 h"])
    ax.minorticks_off()
    ax.set_yticks(ytick, ylab)
    ax.tick_params(axis="y", length=0, pad=3)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    for t, (top, bot, col, lab) in group.items():
        ax.plot([-0.16] * 2, [top - 0.05, bot + strip_h + 0.05], transform=ax.get_yaxis_transform(), color=col, lw=5, solid_capstyle="butt", clip_on=False)
        ax.text(-0.18, (top + bot + strip_h) / 2, lab.replace(" mountains", "\nmountains"), transform=ax.get_yaxis_transform(), rotation=90,
                ha="right", va="center", fontsize=SIZE - 1)
    cax = ax.inset_axes([1.03, 0.25, 0.03, 0.7])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(*lo_hi), cmap=cmap), cax=cax, extend="min", ticks=[-0.2, 0, 0.5, 1])
    cb.ax.set_yticklabels(["−0.2", "0", "½", "1"])
    cb.ax.axhline(0.5, color="k", lw=2.0)
    cb.ax.set_title(r"$\alpha^*$", fontsize=SIZE)
    hs = [plt.Line2D([], [], marker=m, color="k", ls="none", ms=7) for m, _ in marks.values()]
    hs += [plt.Line2D([], [], marker="D", mfc="white", mec="k", mew=1.4, ls="none", ms=7)]
    hs += [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=palette.TERM["inside breaks"], hatch="////", lw=0)]
    ax.legend(hs, [lab for _, lab in marks.values()] + [r"$t_{\rm return}$ (median)", "inside breaks"], loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=5,
              frameon=False, fontsize=SIZE - 1.5, handletextpad=0.3, columnspacing=1.0)
    fig.savefig(HERE / "regime_slide.pdf")
    plt.close(fig)


def alpha_rescaled():
    """alpha* of the returned flights against tau / t_return (lag in units of the flight's own t_return), per terrain, 95% bands (paper/returned_rescaled.py)."""
    R = json.loads((ROOT / "analyses/motion/paper/out/returned_rescaled.json").read_text())["terrains"]
    fig, (am, aa) = plt.subplots(2, 1, figsize=(4.8, 4.4), sharex=True, gridspec_kw=dict(hspace=0.28))
    for (t, c, lab), short in zip(TERR, ("lowland", "low", "high")):
        r = R[short]
        f = np.array(r["f"], float)
        v = np.array(r["alpha"]["value"], float)
        lo, hi = (np.array(b, float) for b in r["alpha"]["band"])
        aa.fill_between(f, lo, hi, color=c, alpha=0.25, lw=0)
        aa.plot(f, v, color=c, lw=2.4)
        m = np.array(r["msd"]["value"], float)  # MSD in units of its own maximum, so the three reliefs share one axis
        mlo, mhi = (np.array(b, float) for b in r["msd"]["band"])
        top = np.nanmax(m)
        am.fill_between(f, mlo / top, mhi / top, color=c, alpha=0.25, lw=0)
        am.plot(f, m / top, color=c, lw=2.4, label=f"{lab} ({r['flights']:,})")
    for a in (am, aa):
        a.axvline(1, color=NULL, lw=1.0, ls="--")
    aa.text(1.06, 0.95, "turn home", color="#777777", fontsize=SIZE - 1, va="center", ha="left")
    am.set(xscale="log", yscale="log", ylim=(0.01, 1.6), ylabel="MSD* / its maximum")
    am.set_title("(a) displacement", loc="left", fontsize=SIZE, fontweight="bold")
    am.legend(frameon=False, loc="lower right", title="flights", title_fontsize=SIZE - 1, alignment="left", fontsize=SIZE - 1.5)
    aa.axhline(0.5, color="#52514e", lw=0.9, ls=":")
    aa.axhline(0.0, color="#52514e", lw=0.6)
    aa.text(0.021, 0.53, "diffusion", color="#52514e", fontsize=SIZE - 1)
    aa.text(0.021, 0.03, "MSD* stops growing", color="#52514e", fontsize=SIZE - 1)
    aa.set_title(r"(b) its local slope $\alpha^*$", loc="left", fontsize=SIZE, fontweight="bold")
    aa.set(xlim=(0.02, 2.5), ylim=(-0.7, 1.1), xlabel=r"lag $\tau\,/\,t_\mathrm{return}$", ylabel=r"$\alpha^*$")
    aa.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2], ["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2"])
    aa.minorticks_off()
    fig.savefig(HERE / "alpha_rescaled_slide.pdf", bbox_inches="tight")
    plt.close(fig)


DIAG_AIR = ROOT / "analyses/motion/model/out/icrw_open/diag_air.json"  # model chat, commit 886273a (diag_air.py): 3000 open flights per terrain, 90% flight bootstrap
TCODE = [("LL", T["lowland"], "lowland"), ("LM", T["low"], "low mount."), ("HM", T["high"], "high mount.")]


def _eb(ax, x, d, **kw):
    v, lo, hi = d["value"], d["lo"], d["hi"]
    ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], capsize=3, lw=1.3, **kw)


def tb_angle():
    """Signed turn-back angle (turn mod 360, < 180 left, > 180 right) of the ground turn-backs after the departure, share per 10 deg bin, all flights per terrain,
    95% bands (relief80dep_leg_correlation.json, reversal/signed_*)."""
    c = load("relief80dep_leg_correlation.json")["cells"]
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    w = 2.6
    for k, (t, col, lab) in enumerate(TERR):
        r = c[f"{t}/all"]["reversal"]
        e = np.array(r["signed_edges_deg"]); h = np.array(r["signed_share"]); lo, hi = (np.array(b) for b in r["signed_band"])
        x = 0.5 * (e[1:] + e[:-1]) + (k - 1) * w
        ax.bar(x, h, width=w, color=col, edgecolor="black", lw=0.5, label=lab)
        ax.errorbar(x, h, yerr=[h - lo, hi - h], fmt="none", ecolor="black", elinewidth=0.9, capsize=2)
    ax.axvline(180, color=NULL, lw=1.0, ls="--", zorder=0)
    ax.set_xticks(e[::2], [f"{v:.0f}\u00b0" for v in e[::2]])
    ax.set_xlim(119, 241)
    ax.set_xlabel("turn-back angle (turn mod 360\u00b0)")
    ax.set_ylabel("share of turn-backs")
    top = ax.get_ylim()[1]
    ax.text(150, top * 0.97, "\u2190 turn left", ha="center", va="top", fontsize=SIZE - 0.5)
    ax.text(210, top * 0.97, "turn right \u2192", ha="center", va="top", fontsize=SIZE - 0.5)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    fig.tight_layout()
    fig.savefig(HERE / "tb_angle_slide.pdf")
    plt.close(fig)


def air_breaks():
    """Air frame, open flights (diag_air.json): share of air turn-backs whose +-3 km window is mostly in breaks, against the share of flight time in breaks."""
    r = json.loads(DIAG_AIR.read_text())["terrains"]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for i, (code, col, lab) in enumerate(TCODE):
        d = r[code]["all"]["data"]
        _eb(ax, i - 0.13, d["tb_share_window_mostly_break"], fmt="o", color=col, mec="black", mew=0.6, ms=9)
        _eb(ax, i + 0.13, d["route_break_time_share"], fmt="s", color="white", mec="black", mew=0.8, ecolor="black", ms=7)
    ax.set_xticks(range(3), [lab for *_, lab in TCODE])
    ax.set_ylim(0.3, 0.9)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("share")
    hs = [plt.Line2D([], [], color="#c08a3e", marker="o", mec="black", ls="", ms=9), plt.Line2D([], [], color="white", marker="s", mec="black", ls="", ms=7)]
    ax.legend(hs, ["turn-backs at a break", "flight time in breaks"], frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / "air_breaks_slide.pdf")
    plt.close(fig)


def downwind():
    """Air frame, open flights (diag_air.json): time-weighted mean cos between the glide heading and downwind. (a) first 5 km of air route, whole flight, after 20 km;
    (b) whole flight by the day's wind class."""
    r = json.loads(DIAG_AIR.read_text())["terrains"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True, gridspec_kw=dict(wspace=0.08))
    parts = [("glide_cos_downwind_first5km", "first 5 km"), ("glide_cos_downwind_timeweighted", "whole flight"), ("glide_cos_downwind_after20km", "after 20 km")]
    winds = ["0-2", "2-3", "3-4", ">4"]
    for code, col, lab in TCODE:
        for ax, xs, keys in ((axes[0], range(3), [(k, "all") for k, _ in parts]), (axes[1], range(4), [("glide_cos_downwind_timeweighted", w) for w in winds])):
            v = [r[code][c]["data"][k] for k, c in keys]
            ax.plot(list(xs), [d["value"] for d in v], "-", color=col, lw=1.3)
            for x, d in zip(xs, v):
                _eb(ax, x, d, fmt="o", color=col, mec="black", mew=0.6, ms=8)
    axes[0].set_xticks(range(3), [l for _, l in parts])
    axes[1].set_xticks(range(4), ["0\u20132", "2\u20133", "3\u20134", "> 4"])
    axes[1].set_xlabel("day's wind (m/s)")
    axes[0].set_title("(a) along the flight", fontsize=SIZE)
    axes[1].set_title("(b) by the day's wind", fontsize=SIZE)
    axes[0].set_ylabel("glides aligned downwind\n(mean cosine)")
    for ax in axes:
        ax.axhline(0, color=NULL, lw=0.8)
        ax.text(0.98, 0.02, "0 = no preference", transform=ax.get_yaxis_transform() if False else ax.transAxes, ha="right", va="bottom", fontsize=SIZE - 1.5, color="0.4")
        ax.set_ylim(-0.05, 0.8)
    axes[0].set_xlim(-0.4, 2.4)
    hs = [plt.Line2D([], [], color=col, marker="o", mec="black", ls="-", ms=8) for _, col, _ in TCODE]
    axes[1].legend(hs, [l for *_, l in TCODE], frameon=False, loc="upper left")
    fig.savefig(HERE / "downwind_slide.pdf")
    plt.close(fig)


def dur_survival():
    """Survival of glide and break durations per terrain with the censored-MLE exponential (dashed) and Lomax (dotted) fits from 15 s, as panel (b) of
    paper/main_figures.clock_main (relief80dep_referee_tails.json, durations/out/relief80dep3km/<terrain>/durations.json), slide size."""
    from common import laws
    Tt = load("relief80dep_referee_tails.json")
    LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
    D = {t: json.loads((ROOT / f"analyses/motion/durations/out/relief80dep3km/{t}/durations.json").read_text())["phases"] for t in LONG}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, ph, ttl in ((axes[0], "glide", "glides"), (axes[1], "break", "breaks")):
        for t, lab in LONG.items():
            d = Tt["durations"][lab][ph]
            x, Sv = np.array(d["x_s"]), np.array(d["S"])
            k = x <= d["x_end_s"]
            ax.plot(x[k], Sv[k], color=T[t], lw=2.0, label=lab)
            fit = D[t][ph]["fits"]["15"]
            x0 = fit["x0"]
            s0 = np.interp(x0, D[t][ph]["curve"]["x"], D[t][ph]["curve"]["survival"])
            xx = np.linspace(x0, d["x_end_s"], 300)
            for law, ls in (("exponential", (0, (4, 2))), ("lomax", (0, (1, 1.5)))):
                prm = fit["laws"][law]["params"]
                ax.plot(xx, s0 * np.exp(laws.logsf(law, prm, xx) - laws.logsf(law, prm, x0 + 0.5)), color="black", lw=0.9, ls=ls, zorder=4)
        ax.set_title(ttl, fontsize=SIZE)
        ax.set_xlabel("duration x (s)")
        ax.set_xlim(0, 1700)
    axes[0].set(yscale="log", ylim=(8e-4, 1.3))
    axes[0].set_ylabel("S(x) = P(duration > x)")
    hs = [plt.Line2D([], [], color=T[t], lw=2.0) for t in LONG] + [plt.Line2D([], [], color="black", lw=0.9, ls=(0, (4, 2))), plt.Line2D([], [], color="black", lw=0.9, ls=(0, (1, 1.5)))]
    axes[1].legend(hs, list(LONG.values()) + ["exponential fit", "power-tail fit (Lomax)"], frameon=False, loc="upper right", fontsize=SIZE - 2)
    fig.savefig(HERE / "dur_survival_slide.pdf")
    plt.close(fig)


def rate_matched():
    """alpha*(tau) of open flights (solid), way out (dashed) and way back (dotted) of returned flights grouped by their own turn-back rate per 100 km,
    rows = relief, columns = rate band, 95% bands (analyses/motion/paper/out/rate_matched.json, lab run, 200 draws)."""
    r = json.loads((ROOT / "analyses/motion/paper/out/rate_matched.json").read_text())
    cells, bands = r["cells"], r["params"]["bands"]
    rel = [("lowland", T["lowland"], "lowland"), ("low", T["low"], "low mount."), ("high", T["high"], "high mount.")]
    ls = {"open": "-", "out": "--", "back": ":"}
    fig, axes = plt.subplots(3, 4, figsize=(12.0, 4.9), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.05, hspace=0.14))
    for i, (rk, col, lab) in enumerate(rel):
        for b in range(4):
            ax = axes[i, b]
            for cl in ("open", "out", "back"):
                c = cells.get(f"{rk}/{cl}/b{b}")
                if not c:
                    continue
                x = np.array(c["lags"]); ax.plot(x, c["value"], ls[cl], color=col, lw=1.8)
                ax.fill_between(x, c["lo"], c["hi"], color=col, alpha=0.2, lw=0)
            ax.axhline(0.5, color=NULL, lw=0.7, ls=(0, (1, 2)))
            ax.set_xscale("log"); ax.set_ylim(0.25, 1.02); ax.set_xlim(10, 2.5e4)
            ax.set_xticks([1e1, 1e2, 1e3, 1e4])
            if i == 0:
                ax.set_title(f"{bands[b]} per 100 km", fontsize=SIZE)
            if b == 0:
                ax.set_ylabel(f"{lab}\n\u03b1*(\u03c4)", fontsize=SIZE - 1)
            if i == 2:
                ax.set_xlabel("lag \u03c4 (s)")
    hs = [plt.Line2D([], [], color="0.3", ls=ls[k], lw=1.8) for k in ls]
    fig.legend(hs, ["open", "way out", "way back"], frameon=False, loc="upper right", ncol=3, bbox_to_anchor=(0.9, 1.04))
    fig.savefig(HERE / "rate_matched_slide.pdf")
    plt.close(fig)


def mean_residual(x, S, q=0.1):
    """e(u_q) = E[x - u_q | x > u_q] from a survival curve S(x) on the grid x (Kaplan-Meier, up to its end), u_q where S first drops to q;
    the part beyond the last point is an exponential with the slope of ln S on the last 20% of the curve."""
    m = x >= x[0] + 0.8 * (x[-1] - x[0])
    rate = -np.polyfit(x[m], np.log(S[m]), 1)[0]
    seg = 0.5 * (S[1:] + S[:-1]) * np.diff(x)
    cum = np.r_[np.cumsum(seg[::-1])[::-1], 0.0] + S[-1] / rate
    i = int(np.argmax(S <= q))
    return cum[i] / S[i]


def dur_best():
    """Per relief and phase: survival of the durations (Kaplan-Meier, relief80dep_referee_tails.json) with the best law by AIC (black) and the exponential
    (dotted), both censored MLE conditional on x > 15 s (durations/out/relief80dep3km/<terrain>/durations.json); the winner and its tail written in the panel."""
    from common import laws
    Tt = load("relief80dep_referee_tails.json")
    LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
    NAME = {"exponential": "exponential", "gamma": "gamma", "weibull": "Weibull", "lognormal": "lognormal", "lomax": "Lomax"}
    D = {t: json.loads((ROOT / f"analyses/motion/durations/out/relief80dep3km/{t}/durations.json").read_text())["phases"] for t in LONG}
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.1), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.05, hspace=0.10))
    for i, (ph, phn) in enumerate((("glide", "glides"), ("break", "breaks"))):
        for j, (t, lab) in enumerate(LONG.items()):
            ax = axes[i, j]
            d = Tt["durations"][lab][ph]
            x, Sv = np.array(d["x_s"]), np.array(d["S"])
            k = x <= d["x_end_s"]
            ax.plot(x[k], Sv[k], color=T[t], lw=3.2, alpha=0.9)
            e90 = mean_residual(x[k], Sv[k])
            fit = D[t][ph]["fits"]["15"]
            x0 = fit["x0"]
            s0 = np.interp(x0, D[t][ph]["curve"]["x"], D[t][ph]["curve"]["survival"])
            xx = np.linspace(x0, d["x_end_s"], 300)
            best = fit["best_aic"]
            for law, st, lw in ((best, "-", 1.2), ("exponential", (0, (1, 1.5)), 1.1)):
                if law == "exponential" and best == "exponential":
                    continue
                prm = fit["laws"][law]["params"]
                ax.plot(xx, s0 * np.exp(laws.logsf(law, prm, xx) - laws.logsf(law, prm, x0 + 0.5)), color="black", lw=lw, ls=st, zorder=4)
            mu = fit["laws"]["lomax"]["params"][0]
            bt = fit["best_tail"]
            if bt == "lomax" and mu < 1000:
                tail = f"tail: power, \u03bc = {mu:.0f}"
            else:
                tail = "tail: " + ("exponential" if bt in ("exponential", "lomax") else NAME[bt])
            ax.text(0.97, 0.95, NAME[best], transform=ax.transAxes, ha="right", va="top", fontsize=SIZE + 3, fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2), zorder=10)
            ax.text(0.97, 0.78, tail, transform=ax.transAxes, ha="right", va="top", fontsize=SIZE - 1, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2), zorder=10)
            ax.text(0.97, 0.64, f"e\u2089\u2080 = {e90:.0f} s", transform=ax.transAxes, ha="right", va="top", fontsize=SIZE, color="#b03a2e", fontweight="bold", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2), zorder=10)
            ax.set_yscale("log"); ax.set_ylim(8e-4, 1.3); ax.set_xlim(0, 1700)
            if i == 0:
                ax.set_title(lab, fontsize=SIZE, color=T[t] if t != "lowland" else "#5a8a3a", fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{phn}\nS(x)")
            if i == 1:
                ax.set_xlabel("duration x (s)")
    hs = [plt.Line2D([], [], color="0.5", lw=3.2), plt.Line2D([], [], color="black", lw=1.2), plt.Line2D([], [], color="black", lw=1.1, ls=(0, (1, 1.5)))]
    axes[1, 0].legend(hs, ["data", "best law (AIC)", "exponential"], frameon=False, loc="lower left", fontsize=SIZE - 1.5, handlelength=1.6, labelspacing=0.2, borderaxespad=0.2)
    fig.savefig(HERE / "dur_best_slide.pdf", bbox_inches="tight")
    plt.close(fig)


ICRW_OPEN = ROOT / "analyses/motion/model/out/icrw_open/icrw_open.json"


def air_memory(log=False):
    """C(u) of open flights over the ground (dashed) and in the air frame, wind removed (solid), per terrain
    (icrw_open.json, C_u.<LL|LM|HM>.data_g / data_a, lab run, no bands). Grey beyond the smallest selection start, where only
    routes ending far away remain. Plateau above 0 = ballistic; decay to 0 = diffusive. log=True: y log (air_memory_log_slide)."""
    J = json.loads(ICRW_OPEN.read_text())["C_u"]
    rows = load("relief80dep_endless.json")["rows"]
    sel = min(rows[f"{t}/open"]["selection_start_km"] for t, _, _ in TERR)
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for (t, c, lab), short in zip(TERR, SHORTS):
        for key, ls, lw in (("data_g", "--", 1.6), ("data_a", "-", 2.2)):
            d = J[short][key]
            u, C = np.array(d["u_m"]) / 1e3, np.array(d["C"], float)
            k = (u >= 1) & (u <= 120)
            ax.plot(u[k], C[k], color=c, ls=ls, lw=lw)
            if key == "data_a":
                i = int(np.argmin(abs(u - 30)))
                ax.plot([u[i]], [C[i]], "o", ms=5, color=c, mec="0.2", mew=0.6, zorder=4)
                tr = ax.get_yaxis_transform()
                ax.plot([1.025], [C[i]], "o", ms=5, color=c, mec="0.2", mew=0.6, transform=tr, clip_on=False)
                ax.text(1.05, C[i], f"{C[i]:.2f}", fontsize=SIZE - 1, va="center", ha="left", transform=tr)
    ax.text(1.0, 1.02, "air, 30 km", fontsize=SIZE - 2, ha="left", va="bottom", transform=ax.transAxes)
    ax.axvspan(sel, 120, color="0.9", zorder=-1, lw=0)
    ax.text(sel * 1.06, 1.0 if log else 0.99, "ρ > 0.8 holds\nC up", fontsize=SIZE - 2, color="0.4", va="top")
    ax.set_xscale("log")
    ax.set_xlim(1, 120)
    ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    if log:
        ax.set_yscale("log")
        ax.set_ylim(0.05, 1.05)
        ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0], ["0.05", "0.1", "0.2", "0.5", "1"])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
    else:
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_ylim(-0.03, 1.05)
    ax.set(xlabel=r"path length $u$ (km)", ylabel=r"heading memory $C(u)$")
    hs = [plt.Line2D([], [], color=c, lw=2.2) for _, c, _ in TERR]
    hs += [plt.Line2D([], [], color="0.3", lw=2.2), plt.Line2D([], [], color="0.3", lw=1.6, ls="--")]
    ax.legend(hs, [lab for _, _, lab in TERR] + ["air", "ground"], frameon=False, loc="lower left", ncol=2, fontsize=SIZE - 2,
              handlelength=1.8, labelspacing=0.25, columnspacing=1.0, borderaxespad=0.2)
    name = "air_memory_log_slide" if log else "air_memory_slide"
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png", dpi=200)
    plt.close(fig)


def air_memory_log():
    air_memory(log=True)


def turnbacks_per_flight():
    """Why no flight reaches diffusion: per relief, the mean flight (bar, 0 to flight_s) and the turn-backs it would meet at the mean spacing
    (triangles at k * spacing_s), from regime_map.json crossovers; the number per flight = flight_s / spacing_s is written at the right."""
    R = load("regime_map.json")["crossovers"]
    xmax = 6.0
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    for i, (t, col, lab) in enumerate(TERR):
        y = 2 - i
        fl, sp = R[t]["flight_s"] / 3600, R[t]["spacing_s"] / 3600
        ax.barh(y, fl, height=0.45, color=col, alpha=0.85)
        ax.text(-0.12, y, lab, ha="right", va="center")
        k = 1
        while k * sp <= xmax:
            ax.plot([k * sp], [y + 0.42], marker="v", color="k", ms=9, ls="none")
            k += 1
        if sp > xmax:
            ax.annotate(f"first turn-back at {sp:.0f} h", xy=(xmax, y + 0.42), xytext=(xmax - 2.4, y + 0.42), va="center", fontsize=SIZE - 1,
                        arrowprops=dict(arrowstyle="->", color="k", lw=1.0))
        ax.text(xmax + 0.15, y, f"{fl / sp:.1f} per flight" if fl / sp >= 0.1 else f"{fl / sp:.2f} per flight", va="center", fontsize=SIZE)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.5, 2.8)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("time since take-off (h)")
    hs = [plt.Rectangle((0, 0), 1, 1, color="#999999"), plt.Line2D([], [], marker="v", color="k", ls="none", ms=9)]
    ax.legend(hs, ["mean flight (all flights)", "when an open flight turns back, on average"], loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    fig.savefig(HERE / "turnbacks_per_flight_slide.pdf")
    fig.savefig(HERE / "turnbacks_per_flight_slide.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    style()
    alpha_terrain()
    alpha_class()
    same_pilots()
    retrace()
    thermals()
    rho_hist()
    c_route()
    c_returned()
    memory_fits()
    wind_share()
    memory_wind()
    wind()
    split()
    crests()
    crests_share()
    crest_memory()
    crest_geometry()
    dur_laws()
    legs_air_ground()
    regime()
    alpha_rescaled()
    tb_angle()
    air_breaks()
    downwind()
    dur_survival()
    rate_matched()
    dur_best()
    air_memory()
    air_memory_log()
    print("drawn: all *_slide.pdf")
