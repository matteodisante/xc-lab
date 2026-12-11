"""Redraws for the judges' panel v7 (story/motion/judges/judges_motion_v7/decisions.md, item 7): the figures the cold reader flagged, simplified so that each reads at a
glance (at most 3-4 curves per panel). Drawing only: every curve and point is read from the frozen JSONs of out/freeze/, and nothing is recomputed except the
running integral I(u) of the endless figure, which endless.analyse derives from the frozen C(u) exactly as the frozen run did. Written next to the old
figures in out/freeze/figures/ under new names (the old ones stay):

  alpha_terrain_dep_v3   alpha*(tau) per terrain: (a) all flights, with the value at 9350 s written at the end of each curve; (b) open flights (zoomed y axis).
  below_half_v2          per terrain: (a) open (solid) and returned (dashed) flights and the way out of returned flights (diamonds); (b) open flights against
                         the >= 3 h cohort and the rho-filtered memory walk.
  split_terrain_dep_v3   (a) route, clock and breaks terms of -ln alpha* of all flights and the |factorization error|, per terrain; (b) the term that leads at each
                         lag; (c) open flights: route and clock terms at 1000 and 9350 s.
  memory_split_v2        open flights: (a) p_0(u), (b) C_0(u), one curve per terrain.
  comeback_matrix_v2     (a) C(x1, x2) of Alpine returning turn-backs, (b) the detector null, (c) retrace excess by distance after the turn-back.
  endless_flight_v2      I(u) of open, returned and all flights per terrain, bars at u* where I crosses 0.
  returned_duration      returned flights (deciding_returned_duration.json): (a) alpha* at 2760 s per duration cohort and terrain; (b) the lag where alpha* falls below 1/2
                         against the median time of the farthest point, per t_return cohort and terrain.

    common/memguard.sh 2 uv run python -m analyses.motion.paper.figures_v7 [alpha half split memsplit comeback endless retdur]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion.paper import numbers_tex as nt
from common import palette

HERE = Path(__file__).parent
SRC = HERE / "out" / "freeze"
FIGURES = SRC / "figures"
LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
TERRAINS = tuple(LONG)
COLOR = palette.TERRAIN
ROUTE, CLOCK, BREAKS = palette.TERM["topology"], palette.TERM["intermittency"], palette.TERM["inside breaks"]
WALK_GREY = "0.25"
BAND = 0.2
LEG = 6.5


def load(name):
    return json.loads((SRC / name).read_text())


def at_size(size):
    """Decorator: draw the figure with every text at `size` pt (the printed size of a figure drawn at its printed width), whatever main() applied."""
    def deco(fn):
        def wrapped(*a, **k):
            with plt.rc_context(fs.rc(size)):
                return fn(*a, **k)
        wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
        return wrapped
    return deco


def plain_log_ticks(axis):
    """Tick labels of a log axis as plain numbers (10, 100, 1k, 10k; 0.001, 0.01, ...): a mathtext 10^n prints its exponent at 70% of the text size."""
    def f(v, _):
        if v >= 1000:
            return f"{v / 1000:g}k"
        return f"{v:g}"
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(f))


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def band_curve(ax, x, v, lo, hi, color, ls="-", lw=fs.LW, alpha=BAND, label=None):
    x, v, lo, hi = (np.asarray(a, float) for a in (x, v, lo, hi))
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0)
    ax.plot(x, v, color=color, ls=ls, lw=lw, label=label)


def dot(ax, x, v, lo, hi, color, marker="o", filled=True, ms=5.0):
    ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt=marker, ms=ms, color=color, mec="black" if filled else color, mew=0.6,
                mfc=color if filled else "white", capsize=2.0, lw=0.9, zorder=3)


def guides(ax, half=True):
    ax.axhline(1, color=fs.GUIDE, lw=0.6, ls="--", zorder=0)
    if half:
        ax.axhline(0.5, color=fs.GUIDE, lw=0.6, ls="--", zorder=0)


# ------------------------------------------------------------------------------------------------------------------- persistence by terrain
def alpha_v3():
    S, O = load("relief80dep_summary.json"), load("relief80dep_opening.json")["alpha"]
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.6), gridspec_kw={"wspace": 0.32})
    a, b = axes
    for t in TERRAINS:
        q = S["terrains"][t]["alpha"]
        band_curve(a, q["lags"], q["series"]["flight"]["value"], *q["series"]["flight"]["band"], COLOR[t], lw=1.4,
                   label=f"{LONG[t]} ({S['terrains'][t]['counts']['flights']:,} flights)")
        v = q["at"]["flight"]["9350"]["value"]
        a.plot([9350], [v], "o", ms=3.5, color=COLOR[t], mec="black", mew=0.5, zorder=4)
        a.text(9350 * 1.25, v, f"{v:.3f}".replace("-", "−"), fontsize=6.5, va="center", color="black")
        c = O[f"{LONG[t]}/open"]
        k = np.array(c["flights_at_lag"]) >= 100
        s = c["alpha_series"]["flight"]
        band_curve(b, np.array(c["lags"], float)[k], arr(s["value"])[k], arr(s["band"][0])[k], arr(s["band"][1])[k], COLOR[t], lw=1.4)
    guides(a)
    guides(b, half=False)
    for ax in axes:
        ax.axvline(9350, color=fs.GUIDE, lw=0.6, ls=":", zorder=0)
        ax.set(xscale="log", xlim=(10, 5e4), xlabel=r"lag $\tau$ (s)")
    a.text(9350 / 1.1, 1.0, "2.6 h", color="#777777", fontsize=6.5, ha="right", va="bottom")
    a.set(ylim=(-0.6, 1.05), ylabel=r"persistence $\alpha^*(\tau)$")
    a.text(12, 0.53, "diffusion", fontsize=6, color="#777777", va="bottom")
    a.text(12, 1.0, "ballistic", fontsize=6, color="#777777", va="bottom")
    b.set(ylim=(0.8, 1.01))
    a.set_title("all flights", fontsize=7.5)
    b.set_title(r"open flights ($\rho>0.8$), zoomed", fontsize=7.5)
    a.legend(frameon=False, loc="lower left", fontsize=6.2, handlelength=1.4)
    fs.letter(a, "a", x=-0.2)
    fs.letter(b, "b", x=-0.2)
    save(fig, "alpha_terrain_dep_v3")


# ------------------------------------------------------------------------------------------------------------------- which flights fall below 1/2
@at_size(8)
def half_v2():
    O = load("relief80dep_opening.json")["alpha"]
    Sel = load("relief80dep_selection.json")["alpha"]
    Coh = load("relief80dep_cohort_rho.json")["cohort_3h"]["cells"]
    Wk = load("relief80dep_referee_null.json")["alpha_null"]
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.7), sharex=True, sharey="row", gridspec_kw={"hspace": 0.3, "wspace": 0.08, "left": 0.1, "right": 0.995, "top": 0.93, "bottom": 0.1})  # printed at 0.88 of the text width (449 pt): 8 pt text stays 8 pt
    for j, t in enumerate(TERRAINS):
        L = LONG[t]
        a, b = axes[0, j], axes[1, j]
        guides(a)
        guides(b, half=False)
        for cl, ls in (("open", "-"), ("returned", "--")):
            c = O[f"{L}/{cl}"]
            lags, fl = np.array(c["lags"], float), np.array(c["flights_at_lag"])
            s = c["alpha_series"]["flight"]
            k = fl >= 100
            for ax in (a, b) if cl == "open" else (a,):
                band_curve(ax, lags[k], arr(s["value"])[k], arr(s["band"][0])[k], arr(s["band"][1])[k], COLOR[t], ls, 1.4)
        for v in (v for v in Sel[f"{L}/returned"]["cut"]["outward"].values() if isinstance(v, dict) and "lag" in v):
            dot(a, v["lag"] * 1.0, v["value"], v["band"][0], v["band"][1], COLOR[t], "D", False, ms=5)
        for v in Coh[f"{L}/open"]["alpha"]["flight"].values():
            dot(b, v["lag"] * 1.08, v["value"], v["band"][0], v["band"][1], COLOR[t], "s", True, ms=5)
        for k_, v in Wk[t]["open"].items():
            dot(b, int(k_) * 0.92, v["value"], v["band"][0], v["band"][1], WALK_GREY, "o", False, ms=5)
        a.set_title(L, fontsize=8.5)
    for ax in axes.ravel():
        ax.set(xscale="log", xlim=(10, 4.5e4))
        plain_log_ticks(ax.xaxis)
    axes[0, 0].set_ylim(-0.6, 1.05)
    axes[1, 0].set_ylim(0.55, 1.02)
    for ax in axes[1]:
        ax.set_xlabel(r"lag $\tau$ (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("α*(τ)")  # plain text: the mathtext superscript star would print at 5 pt
    ha = [Line2D([], [], color="0.3", ls="-", lw=1.4, label=r"open ($\rho>0.8$)"), Line2D([], [], color="0.3", ls="--", lw=1.4, label=r"returned ($\rho<0.2$)"),
          Line2D([], [], color="0.3", marker="D", mfc="white", ls="", ms=5, label="returned, way out only")]
    axes[0, 0].legend(handles=ha, frameon=False, fontsize=7.5, loc="lower left", borderaxespad=0.2)
    hb = [Line2D([], [], color="0.3", ls="-", lw=1.4, label="open flights"), Line2D([], [], color="0.3", marker="s", ls="", ms=5, label=r"open, lasting $\geq3$ h"),
          Line2D([], [], color=WALK_GREY, marker="o", mfc="white", ls="", ms=5, label=r"memory walk, filtered by $\rho$")]
    axes[1, 0].legend(handles=hb, frameon=False, fontsize=7.5, loc="lower left", borderaxespad=0.2)
    fs.letter(axes[0, 0], "a", x=-0.36, y=1.06)
    fs.letter(axes[1, 0], "b", x=-0.36, y=1.04)
    save(fig, "below_half_v2")


# ------------------------------------------------------------------------------------------------------------------- route and clock
@at_size(8)
def split_v3():
    S = load("relief80dep_summary.json")
    O = load("relief80dep_opening.json")["alpha"]
    fig = plt.figure(figsize=(5.85, 5.0))  # printed at 0.88 of the text width (449 pt): 8 pt text stays 8 pt
    gs = fig.add_gridspec(2, 3, height_ratios=[1.5, 1.0], hspace=0.62, wspace=0.14, left=0.1, right=0.995, top=0.95, bottom=0.17)
    defined = {t: set(nt.ln_defined_lags(S["terrains"][t])) for t in TERRAINS}
    first = None
    for j, t in enumerate(TERRAINS):
        ax = fig.add_subplot(gs[0, j], sharey=first)
        first = first or ax
        tm, al = S["terrains"][t]["terms"], S["terrains"][t]["alpha"]
        ok = np.array([l in defined[t] for l in al["lags"]])
        lags = np.array(al["lags"], float)[ok]
        for k, col, lab in (("topology", ROUTE, "route"), ("dynamics", CLOCK, "clock"), ("breaks", BREAKS, "breaks")):
            d = tm["series"][k]
            v = np.array(d["value"], float)[ok]
            lo, hi = (np.clip(np.array(d["band"][i], float)[ok], 1e-4, None) for i in (0, 1))
            ax.fill_between(lags, lo, hi, color=col, alpha=0.3, lw=0)
            ax.plot(lags, np.where(v > 0, v, np.nan), color=col, lw=1.6, label=lab)
        d = tm["series"]["composition"]
        ax.plot(lags, np.abs(np.array(d["value"], float)[ok]), color="black", lw=0.7, ls="--", label="|factorization error|")
        ax.set(xscale="log", yscale="log", xlim=(10, 2.2e4), ylim=(1e-3, 5), xlabel=r"lag $\tau$ (s)")
        ax.set_title(LONG[t], fontsize=8.5)
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=6))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        plain_log_ticks(ax.yaxis)
        plain_log_ticks(ax.xaxis)
        ax.grid(axis="y", which="major", color=fs.GUIDE, lw=0.3, alpha=0.6)
        if j == 0:
            ax.set_ylabel("term of −ln α*")
            ax.legend(frameon=False, loc="upper left", fontsize=7.5, handlelength=1.6, borderaxespad=0.1, labelspacing=0.3)
            fs.letter(ax, "a", x=-0.3)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    # (b) the term that leads at each lag, all flights
    ax = fig.add_subplot(gs[1, :2])
    grid = sorted({l for t in TERRAINS for l in S["terrains"][t]["alpha"]["lags"]})
    names = ["topology", "dynamics", "breaks"]
    mat = np.full((len(TERRAINS), len(grid)), np.nan)
    for i, t in enumerate(TERRAINS):
        for l, d in zip(S["terrains"][t]["alpha"]["lags"], S["terrains"][t]["terms"]["dominant"]):
            if d is not None and l in defined[t]:
                mat[i, grid.index(l)] = names.index(d)
    edges = np.r_[grid[0] / 1.1, np.sqrt(np.array(grid[1:]) * np.array(grid[:-1])), grid[-1] * 1.1]
    ax.pcolormesh(edges, np.arange(len(TERRAINS) + 1), np.ma.masked_invalid(mat), cmap=ListedColormap([ROUTE, CLOCK, BREAKS]), vmin=-0.5, vmax=2.5)
    ax.set(xscale="log", xlabel=r"lag $\tau$ (s)", yticks=np.arange(len(TERRAINS)) + 0.5, yticklabels=[LONG[t] for t in TERRAINS])
    ax.invert_yaxis()
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("largest term at each lag, all flights", fontsize=8.5)
    plain_log_ticks(ax.xaxis)
    for col, lab in ((ROUTE, "route"), (CLOCK, "clock"), (BREAKS, "breaks")):
        ax.bar(np.nan, np.nan, color=col, label=lab)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.42), fontsize=7.5)
    fs.letter(ax, "b", x=-0.2, y=1.08)
    # (c) open flights: route and clock at 1000 and 9350 s
    c = fig.add_subplot(gs[1, 2])
    for i, t in enumerate(TERRAINS):
        T = O[f"{LONG[t]}/open"]["terms"]
        for k, col in (("topology", ROUTE), ("dynamics", CLOCK)):
            for lag, mk, filled, dx in (("1000", "o", False, -0.12), ("9350", "s", True, 0.12)):
                q = T[k][lag]
                c.errorbar(i + dx, q["value"], yerr=[[q["value"] - q["band"][0]], [q["band"][1] - q["value"]]], fmt=mk, ms=4.5, color=col,
                           mfc=col if filled else "white", mec=col, mew=0.9, capsize=1.5, lw=0.8)
    c.set(yscale="log", ylim=(2e-3, 0.4), xlim=(-0.5, 2.5), xticks=range(3), xticklabels=["lowland", "low\nmount.", "high\nmount."])
    c.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    plain_log_ticks(c.yaxis)
    c.set_title("open flights", fontsize=8.5)
    c.legend(handles=[Line2D([], [], color="0.3", marker="o", mfc="white", ls="", ms=5, label="1000 s"),
                      Line2D([], [], color="0.3", marker="s", ls="", ms=5, label="9350 s")], frameon=False, fontsize=7.5, loc="upper left", handletextpad=0.2, borderaxespad=0.1)
    fs.letter(c, "c", x=-0.3, y=1.08)
    save(fig, "split_terrain_dep_v3")


# ------------------------------------------------------------------------------------------------------------------- two ways to lose memory
def memsplit_v2():
    G = load("relief80dep_opening.json")["legs"]["groups"]
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN * 0.9, 2.4), gridspec_kw={"wspace": 0.35})
    for t in TERRAINS:
        g = G[f"{LONG[t]}/open"]["decomp_flight"]
        u = np.array(g["u_m"]) / 1e3
        k = u <= 30
        for ax, key in zip(axes, ("p_0", "C_0")):
            c = g["curves"][key]
            band_curve(ax, u[k], arr(c["value"])[k], arr(c["band"][0])[k], arr(c["band"][1])[k], COLOR[t], lw=1.4, label=LONG[t])
    axes[0].set(ylabel="share of pairs with\nno turn-back between, $p_0$", ylim=(0, 1.03))
    axes[1].set(ylabel="memory of those pairs, $C_0$", ylim=(0.2, 1.0))
    for ax in axes:
        ax.set(xlim=(1, 26), xlabel=r"arc length $u$ (km)")
        ax.axvline(10, color=fs.GUIDE, lw=0.6, ls=":", zorder=0)
    axes[0].legend(frameon=False, fontsize=LEG, loc="lower left")
    fs.letter(axes[0], "a", x=-0.3)
    fs.letter(axes[1], "b", x=-0.3)
    save(fig, "memory_split_v2")


# ------------------------------------------------------------------------------------------------------------------- the way back
X_KM = (4, 6, 10, 15)
REGION_CELL = {"lowland": ("lowland", COLOR["lowland"], "o", "-"), "low mountains": ("low mountains", COLOR["low"], "o", "-"),
               "Alps": ("high mountains/alps", COLOR["high"], "o", "-"), "Pyrenees": ("high mountains/pyrenees", COLOR["high"], "s", "--")}


def comeback_v2():
    Cb = load("relief80dep_comeback.json")["cells"]
    alps = Cb["high mountains/alps|all|return"]
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN * 1.1, 2.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.32, 1.5], wspace=0.2)
    im, mats = None, []
    for n, (which, title) in enumerate((("data", "Alps, data"), ("null", "Alps, detector null"))):
        ax = fig.add_subplot(gs[n])
        mats.append(ax)
        M_ = np.array([[alps[f"C_{X_KM[i]}_{X_KM[j]}"][which][0] for j in range(4)] for i in range(4)])
        im = ax.imshow(M_, cmap=plt.get_cmap("Blues_r"), vmin=-1.0, vmax=-0.3, origin="upper", aspect="equal")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{M_[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=6.5, color="white" if M_[i, j] < -0.72 else "black")
        ax.set_xticks(range(4), X_KM)
        ax.set_yticks(range(4), X_KM if n == 0 else [])
        ax.tick_params(length=2, labelsize=7)
        ax.spines[["left", "bottom", "top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xlabel(r"$x_2$ after (km)", fontsize=7.5)
        if n == 0:
            ax.set_ylabel(r"$x_1$ before (km)", fontsize=7.5)
        fs.letter(ax, "ab"[n], x=-0.3 if n == 0 else -0.1, y=1.1)
    cb = fig.colorbar(im, ax=mats, orientation="horizontal", fraction=0.05, pad=0.28, aspect=30)
    cb.set_label(r"heading cross-memory $C(x_1,x_2)$", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_visible(False)
    e = fig.add_subplot(gs[3])
    mid = np.array([2.5, 7.5, 12.5, 17.5])
    for k, (name, (cell, color, mk, ls)) in enumerate(REGION_CELL.items()):
        c = Cb[f"{cell}|all|return"]
        v = np.array([c[f"prof1_{i}"]["diff"][0] for i in range(4)])
        lo = np.array([c[f"prof1_{i}"]["diff"][1][0] for i in range(4)])
        hi = np.array([c[f"prof1_{i}"]["diff"][1][1] for i in range(4)])
        e.errorbar(mid + (k - 1.5) * 0.45, v, yerr=[v - lo, hi - v], fmt=mk, ls=ls, ms=4.5, color=color, mec="black", mew=0.4, capsize=1.8, lw=1.0, label=name, zorder=3)
    e.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
    e.set(xlabel="distance after the turn-back (km)", ylabel="retrace excess at 1 km,\ndata $-$ null", xticks=mid, xlim=(0, 20))
    e.set_ylim(top=e.get_ylim()[1] + 0.09)
    e.legend(frameon=False, fontsize=6.2, loc="upper left", ncol=2)
    fs.letter(e, "c", x=-0.25, y=1.1)
    save(fig, "comeback_matrix_v2")


# ------------------------------------------------------------------------------------------------------------------- the endless flight
def endless_v2():
    from analyses.motion.paper import endless as en

    legs = load("relief80dep_opening_legs.json")
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.4), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, t in zip(axes, en.TERRAINS):
        for cl in ("open", "returned", "all"):
            g = legs["groups"][f"{t}/{cl}"]
            cur = g["decomp_flight"]["curves"]["C_all"]
            u = np.array(g["decomp_flight"]["u_m"], float) / 1e3
            a = en.analyse(u, cur["value"], cur["band"][0], cur["band"][1])
            cv = a["curves"]
            col = "0.35" if cl == "all" else palette.TERRAIN[en.SHORT[t]]
            ls = {"open": "-", "returned": "--", "all": "-"}[cl]
            ax.plot(cv["u"], cv["I"], color=col, ls=ls, lw=0.8 if cl == "all" else 1.4)
            ax.fill_between(cv["u"], cv["I_lo"], cv["I_hi"], color=col, alpha=0.2, lw=0)
            if a["lobe"] and a["lobe_block"]["u_I_crosses_0_km"] is not None:
                ax.plot([a["lobe_block"]["u_I_crosses_0_km"]], [0], marker="|", ms=8, mew=1.3, color=col, ls="none", zorder=5)
            if cl == "open":
                fl = np.array(g["decomp_flight"]["flights"], float)
                below = np.flatnonzero(fl < en.SELECTION_SHARE * fl[0])
                if len(below):
                    ax.axvspan(float(u[below[0]]), 300, color="0.5", alpha=0.08, lw=0)
        ax.axhline(0, color=fs.GUIDE, lw=0.5)
        ax.set(xscale="log", xlim=(1, 300), xlabel=r"arc length $u$ (km)")
        ax.set_yscale("symlog", linthresh=10, linscale=0.6)
        ax.set_ylim(-120, 300)
        ax.set_yticks([-100, -10, 0, 10, 100])
        ax.set_title(t, fontsize=8)
    axes[0].set_ylabel(r"$I(u)=\int_0^u C$ (km)")
    h = [Line2D([], [], color="0.35", ls="-", lw=1.4, label="open"), Line2D([], [], color="0.35", ls="--", lw=1.4, label="returned"),
         Line2D([], [], color="0.35", lw=0.8, label="all flights (grey)"), Line2D([], [], color="0.35", marker="|", ms=8, mew=1.3, ls="none", label="$u^*$: $I$ crosses 0")]
    axes[0].legend(handles=h, frameon=False, fontsize=6, loc="lower left")
    for ax, l in zip(axes, "abc"):
        fs.letter(ax, l, x=-0.12 if l == "a" else -0.04)
    save(fig, "endless_flight_v2")


# ------------------------------------------------------------------------------------------------------------------- returned flights by duration
def returned_duration():
    R = load("deciding_returned_duration.json")
    TT = {"lowland": "LL", "low": "LM", "high": "HM"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.5), gridspec_kw={"wspace": 0.32})
    coh = ("2-3h", "3-4h", "4-6h")
    for j, t in enumerate(TERRAINS):
        for i, c in enumerate(coh):
            q = R["duration"][c][TT[t]]["alpha_2760"]
            dot(a, i + (j - 1) * 0.15, q["value"], q["band"][0], q["band"][1], COLOR[t])
        for q in R["treturn"].values():
            q = q[TT[t]]
            y = q["below_half_lag_s"]
            hi = y["latest_band"] if y["latest_band"] is not None else y["value"]
            dot(b, q["median_t_return_s"] / 60, y["value"] / 60, y["earliest_band"] / 60, hi / 60, COLOR[t])
    a.axhline(0.5, color=fs.GUIDE, lw=0.6, ls="--", zorder=0)
    a.set(xticks=range(3), xticklabels=["2-3 h", "3-4 h", "4-6 h"], xlim=(-0.5, 2.5), ylim=(0.4, 0.9), xlabel="duration after departure",
          ylabel=r"$\alpha^*$ at 2760 s")
    x = np.array([40.0, 180.0])
    b.plot(x, x, color=fs.GUIDE, lw=0.6, ls="--", zorder=0)
    b.fill_between(x, 0.7 * x, 0.9 * x, color="0.5", alpha=0.12, lw=0, zorder=0)
    b.text(150, 150 * 1.03, r"lag $=t_\mathrm{return}$", fontsize=6, color="#777777", ha="right", va="bottom")
    b.text(175, 0.8 * 175, r"0.7–0.9 $t_\mathrm{return}$", fontsize=6, color="#777777", ha="right", va="top")
    b.set(xlim=(40, 180), ylim=(20, 180), xlabel=r"median time of the farthest point $t_\mathrm{return}$ (min)",
          ylabel=r"lag where $\alpha^*<\frac{1}{2}$ (min)")
    h = [Line2D([], [], color=COLOR[t], marker="o", mec="black", mew=0.6, ls="", ms=5, label=LONG[t]) for t in TERRAINS]
    a.legend(handles=h, frameon=False, fontsize=LEG, loc="upper left")
    a.set_title("returned flights by duration", fontsize=7.5)
    b.set_title(r"returned flights by $t_\mathrm{return}$", fontsize=7.5)
    fs.letter(a, "a", x=-0.2)
    fs.letter(b, "b", x=-0.2)
    save(fig, "returned_duration")


STEPS = {"retdur": returned_duration, "alpha": alpha_v3, "half": half_v2, "split": split_v3, "memsplit": memsplit_v2, "comeback": comeback_v2, "endless": endless_v2}


def main():
    fs.apply(7)
    for k in (sys.argv[1:] or STEPS):
        STEPS[k]()
        print("drawn", k, flush=True)


if __name__ == "__main__":
    main()
