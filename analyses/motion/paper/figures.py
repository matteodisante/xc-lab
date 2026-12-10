"""The figures of the motion paper on the relief80 populations, drawn from out/relief80_summary.json only (summary.py).

Colours: common/palette.py (terrain light green / dark green / grey, terms of -ln alpha*, open solid and closed dashed, reference lines).

    common/memguard.sh 1 uv run python -m analyses.motion.paper.figures          # figures/*.pdf and *.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from analyses.motion import figstyle as fs
from analyses.motion import freeze as fz
from common import palette

HERE = Path(__file__).parent
SUMMARY = HERE / "out" / "relief80_summary.json"
FIGURES = fz.FIGURES  # paper/figures, or paper/out/freeze/figures under XC_FREEZE=1
TERRAINS = ("lowland", "low", "high")
COLOR = palette.TERRAIN
LABEL = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
TERM_COLOR = {"topology": palette.TERM["topology"], "dynamics": palette.TERM["intermittency"], "breaks": palette.TERM["inside breaks"]}
TERM_LABEL = {"topology": "topology (route)", "dynamics": "intermittency (clock)", "breaks": "inside breaks"}
REF = palette.REF["ballistic"]
BAND_ALPHA = 0.25
MIN_ALPHA = 0.05  # lags where the flight alpha* is below this are dropped from the split of -ln alpha* (undefined at alpha* -> 0)
HOUR = 3600
AXIS_TAU = r"$\tau$ (s)"
OC_LS = palette.COURSE_STYLE


def band_plot(ax, x, q, color, label=None, ls="-", alpha=BAND_ALPHA, lw=fs.LW):
    ax.fill_between(x, q["band"][0], q["band"][1], color=color, alpha=alpha, lw=0)
    ax.plot(x, q["value"], color=color, lw=lw, ls=ls, label=label)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def alpha_terrain(S):
    fig, ax = plt.subplots(figsize=(fs.TEXT_WIDTH_IN * 0.62, 2.7))
    for t in TERRAINS:
        a = S["terrains"][t]["alpha"]
        band_plot(ax, a["lags"], a["series"]["flight"], COLOR[t], f"{LABEL[t]} ({S['terrains'][t]['counts']['flights']:,} flights)")
    ax.axhline(1.0, color=REF, lw=0.6, ls="--", zorder=0)
    ax.axhline(0.5, color=REF, lw=0.6, ls="--", zorder=0)
    ax.axvline(HOUR, color=fs.GUIDE, lw=0.6, ls=":", zorder=0)
    ax.text(HOUR * 1.08, -0.5, "1 h", color="#777777", fontsize=6.5)
    ax.set(xscale="log", xlabel=AXIS_TAU, ylabel=r"$\alpha^*(\tau)$", ylim=(-0.6, 1.03))
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "alpha_terrain")


def split_terrain(S):
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 4.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.6, 1.0], hspace=0.55, wspace=0.12)
    first = None
    ymax = 0.0
    for j, t in enumerate(TERRAINS):
        ax = fig.add_subplot(gs[0, j], sharey=first)
        first = first or ax
        tm = S["terrains"][t]["terms"]
        al = S["terrains"][t]["alpha"]
        ok = np.array([v is not None and v >= MIN_ALPHA for v in al["series"]["flight"]["value"]])  # -ln alpha* is undefined where alpha* -> 0
        lags = np.array(al["lags"], float)[ok]
        parts = [np.clip(np.nan_to_num(np.array(tm["series"][k]["value"], float)[ok]), 0, None) for k in ("topology", "dynamics", "breaks")]
        base = np.zeros(len(lags))
        for k, p in zip(("topology", "dynamics", "breaks"), parts):
            ax.fill_between(lags, base, base + p, color=TERM_COLOR[k], lw=0, label=TERM_LABEL[k])
            base = base + p
        ymax = max(ymax, base.max())
        ax.plot(lags, np.array(tm["series"]["composition"]["value"], float)[ok], color=palette.TERM["factorization"], lw=0.9, ls="--", label="factorization")
        ax.axhline(0, color=fs.GUIDE, lw=0.5, zorder=0)
        ax.set(xscale="log", xlabel=AXIS_TAU, title=LABEL[t])
        ax.title.set_color("black")
        if j == 0:
            ax.set_ylabel(r"$-\ln\alpha^*$ (absolute)")
            ax.legend(frameon=False, loc="upper left", fontsize=6)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        fs.letter(ax, "a" if j == 0 else "", x=-0.05 if j == 0 else 0)
    first.set_ylim(-0.02, ymax * 1.04)
    ax = fig.add_subplot(gs[1, :])
    grid = sorted({l for t in TERRAINS for l in S["terrains"][t]["alpha"]["lags"]})
    names = list(TERM_COLOR)
    mat = np.full((len(TERRAINS), len(grid)), np.nan)
    for i, t in enumerate(TERRAINS):
        for l, d in zip(S["terrains"][t]["alpha"]["lags"], S["terrains"][t]["terms"]["dominant"]):
            if d is not None:
                mat[i, grid.index(l)] = names.index(d)
    edges = np.r_[grid[0] / 1.1, np.sqrt(np.array(grid[1:]) * np.array(grid[:-1])), grid[-1] * 1.1]
    ax.pcolormesh(edges, np.arange(len(TERRAINS) + 1), np.ma.masked_invalid(mat), cmap=ListedColormap([TERM_COLOR[k] for k in names]), vmin=-0.5, vmax=2.5)
    ax.set(xscale="log", xlabel=AXIS_TAU, yticks=np.arange(len(TERRAINS)) + 0.5, yticklabels=[LABEL[t] for t in TERRAINS])
    ax.invert_yaxis()
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("dominant term at each lag", fontsize=7)
    for k in names:
        ax.bar(np.nan, np.nan, color=TERM_COLOR[k], label=TERM_LABEL[k])
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.45), fontsize=6)
    fs.letter(ax, "b", x=-0.05)
    save(fig, "split_terrain")


def c_series(m, lo_km=0.0, hi_km=1e9):
    """(u in km, C value, band lo, band hi) of a memory block restricted to lo_km <= u <= hi_km."""
    u = np.array(m["u_m"]) / 1e3
    k = (u >= lo_km) & (u <= hi_km)
    c = m["C"]
    return u[k], np.array(c["value"])[k], np.array(c["band"][0])[k], np.array(c["band"][1])[k]


def c_curve(ax, m, color, label=None, ls="-", alpha=BAND_ALPHA, lo_km=0.0, hi_km=1e9, fit=None):
    u, v, lo, hi = c_series(m, lo_km, hi_km)
    ax.fill_between(u, lo, hi, color=color, alpha=alpha, lw=0)
    ax.plot(u, v, color=color, lw=fs.LW, ls=ls, label=label)
    if fit is not None:  # the fitted law over its window, on the panel where it is a straight line
        g = m["regime"]
        x = np.geomspace(g["first_lag_m"], g["break_lag_m"], 30)
        y = np.exp(g["intercept_exp"] - x / g["ell_m"]) if fit == "exp" else np.exp(g["intercept_power"] - g["beta"] * np.log(x))
        ax.plot(x / 1e3, y, color="black", lw=0.8, ls=(0, (3, 1.5)))


def memory_panels(ax_semi, ax_log, ax_lin, items, fit=True):
    """C(u) on semilog-y (exponential: a straight line), log-log (power law: a straight line) and, small, on linear axes for the negative lobe.
    `items`: (memory block, color, label, ls, alpha)."""
    for m, color, label, ls, alpha in items:
        c_curve(ax_semi, m, color, label, ls, alpha, 0, 70, "exp" if fit else None)
        c_curve(ax_log, m, color, None, ls, alpha, 0.01, 190, "power" if fit else None)
        if ax_lin is not None:
            c_curve(ax_lin, m, color, None, ls, alpha)
    ax_semi.set(yscale="log", xlim=(0, 70), ylim=(0.03, 1.05), xlabel=r"$u$ (km)", ylabel=r"$C(u)$")
    ax_log.set(xscale="log", yscale="log", xlim=(0.01, 190), ylim=(0.03, 1.05), xlabel=r"$u$ (km)")
    if ax_lin is not None:
        ax_lin.axhline(0, color=fs.GUIDE, lw=0.6)
        ax_lin.set(xlim=(0, 190), ylim=(-0.3, 0.4), xlabel=r"$u$ (km), linear", ylabel=r"$C(u)$, lobe")


def memory_terrain(S):
    """Body figure: C(u) on semilog-y (exponential), log-log (power law) and the lobe on linear axes, three terrains."""
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.5), gridspec_kw=dict(wspace=0.45))
    items = [(S["terrains"][t]["memory"], COLOR[t], LABEL[t], "-", BAND_ALPHA) for t in TERRAINS]
    memory_panels(axes[0], axes[1], axes[2], items)
    axes[2].set(ylim=(-0.3, 0.85), ylabel=r"$C(u)$")  # lowland stays near 0.6, the mountains show the lobe
    axes[0].legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.63), fontsize=6)
    for a, l in zip(axes, "abc"):
        fs.letter(a, l, x=-0.2)
    save(fig, "memory_terrain")


def memory_terrain_cohort(S):
    """Supplementary: C(u) of the flights with L = 40-80 km, semilog-y and log-log."""
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN * 0.7, 2.5), gridspec_kw=dict(wspace=0.35))
    cohort = []
    for t in TERRAINS:
        c = (S["cohorts"] or {}).get("terrains", {}).get(t, {}).get("40-80")
        if c:
            cohort.append(({"u_m": c["u_m"], "C": {"value": c["C"], "band": c["band"]}}, COLOR[t], f"{LABEL[t]} ({c['flights']:,})", "-", BAND_ALPHA))
    memory_panels(axes[0], axes[1], None, cohort, fit=False)
    axes[0].set(xlim=(0, 40), ylabel=r"$C(u)$, $L$ = 40-80 km")
    axes[1].set(xlim=(0.01, 40))
    axes[0].legend(frameon=False, loc="lower left", fontsize=6)
    for a, l in zip(axes, "ab"):
        fs.letter(a, l, x=-0.2)
    save(fig, "memory_terrain_cohort")


def zeta_terrain(S):
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.7))
    ax = axes[0]
    for t in TERRAINS:
        z = S["terrains"][t]["zeta"]
        band_plot(ax, z["q"], z["dev"], COLOR[t], LABEL[t])
    ax.axhline(0, color="black", lw=0.6, ls="--")
    ax.set(xlabel="moment order $q$", ylabel=r"$\zeta(q)-q\,\zeta(2)/2$")
    ax.legend(frameon=False, loc="lower left")
    fs.letter(ax, "a")
    ax = axes[1]
    for t in TERRAINS:
        z = S["terrains"][t]["zeta"]
        band_plot(ax, z["lags"], z["flatness"], COLOR[t], LABEL[t])
    ax.axhline(3, color="black", lw=0.6, ls="--")
    ax.set(xscale="log", xlabel=AXIS_TAU, ylabel=r"flatness $S_4/S_2^2$")
    ax.text(ax.get_xlim()[0] * 1.2, 3.05, "Gaussian", fontsize=6.5, va="bottom")
    fs.letter(ax, "b")
    fig.tight_layout()
    save(fig, "zeta_terrain")


def clock_terrain(S):
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.6))
    panels = (("rate", "events per hour of flight", axes[0]), ("share", "share of the time in flight", axes[1]))
    for kind, ylabel, ax in panels:
        for i, ph in enumerate(("glide", "search", "climb")):
            for j, t in enumerate(TERRAINS):
                q = S["terrains"][t]["clock"]["quantities"][f"{kind}_{ph}"]
                x = i + (j - 1) * 0.25
                ax.errorbar(x, q["value"], yerr=[[q["value"] - q["band"][0]], [q["band"][1] - q["value"]]], fmt="o", ms=4, color=COLOR[t], mec="black", mew=0.4,
                            capsize=2, lw=0.9, label=LABEL[t] if i == 0 else None)
        ax.set_xticks(range(3), ["glides", "searches", "climbs"])
        ax.set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=6)
    ax = axes[2]
    for j, t in enumerate(TERRAINS):
        q = S["terrains"][t]["clock"]["quantities"]["speed"]
        ax.errorbar(j, q["value"], yerr=[[q["value"] - q["band"][0]], [q["band"][1] - q["value"]]], fmt="o", ms=4, color=COLOR[t], mec="black", mew=0.4, capsize=2, lw=0.9)
    ax.set_xticks(range(3), [t for t in TERRAINS])
    ax.set_ylabel("mean speed of the route (m/s)")
    ax.set_xlim(-0.6, 2.6)
    for a, l in zip(axes, "abc"):
        fs.letter(a, l)
    fig.tight_layout()
    save(fig, "clock_terrain")


def open_closed(S):
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 7.4))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 0.7], hspace=0.6, wspace=0.35)
    for j, t in enumerate(TERRAINS):
        oc = S["open_closed"][t]
        ax = fig.add_subplot(gs[0, j])
        for k in ("open", "closed"):
            a = oc[k]["alpha"]
            band_plot(ax, a["lags"], a["series"]["flight"], COLOR[t], f"{k} ({oc[k]['counts']['flights']:,})", ls=OC_LS[k], alpha=0.2 if k == "open" else 0.12)
        ax.axhline(1, color=REF, lw=0.6, ls="--", zorder=0)
        ax.axhline(0.5, color=REF, lw=0.6, ls="--", zorder=0)
        ax.set(xscale="log", xlabel=AXIS_TAU, title=LABEL[t], ylim=(-0.6, 1.03))
        ax.legend(frameon=False, loc="lower left", fontsize=6)
        if j == 0:
            ax.set_ylabel(r"$\alpha^*(\tau)$")
        semi, log, lin = (fig.add_subplot(gs[r, j]) for r in (1, 2, 3))
        memory_panels(semi, log, lin, [(oc[k]["memory"], COLOR[t], None, OC_LS[k], 0.2 if k == "open" else 0.12) for k in ("open", "closed")], fit=False)
        if j:
            semi.set_ylabel("")
            log.set_ylabel("")
            lin.set_ylabel("")
    first = fig.axes
    for ax, l in zip((first[0], first[1], first[2], first[3]), "abcd"):  # the first column: alpha*, semilog-y, log-log, lobe
        fs.letter(ax, l, x=-0.25)
    save(fig, "open_closed")


def asymptotic_terrain(S):
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.7), sharey=True)
    for ax, t in zip(axes, TERRAINS):
        r = S["terrains"][t]
        a = r["alpha"]
        ext = r["asymptotic"]
        if ext:
            ax.axvspan(ext["last_data_lag_s"], 1.2e6, color=fs.GUIDE, alpha=0.25, lw=0)
            lags = ext["lags"]
            for form, ls, label in (("exp", "-", "exponential tail"), ("power", (0, (4, 2)), "power-law tail")):
                q = ext["positive"][form]["alpha"]
                band_plot(ax, lags, {"value": q["value"], "band": q["band"]}, COLOR[t], label, ls=ls, alpha=0.18, lw=0.9)
        band_plot(ax, a["lags"], a["series"]["route_clock"], "black", "data", lw=1.1, alpha=0.2)
        ax.axhline(0.5, color=REF, lw=0.6, ls="--", zorder=0)
        ax.axhline(1.0, color=REF, lw=0.6, ls="--", zorder=0)
        ax.set(xscale="log", xlim=(10, 1e6), ylim=(-0.6, 1.03), xlabel=AXIS_TAU, title=LABEL[t])
        ax.legend(frameon=False, loc="lower left", fontsize=6)
    axes[0].set_ylabel(r"$\alpha^*(\tau)$ of route + clock")
    fig.tight_layout()
    save(fig, "asymptotic_terrain")


def main():
    S = json.loads(SUMMARY.read_text())
    fs.apply()
    for f in (alpha_terrain, split_terrain, memory_terrain, memory_terrain_cohort, zeta_terrain, clock_terrain, open_closed, asymptotic_terrain):
        f(S)
        print("drawn", f.__name__, flush=True)


if __name__ == "__main__":
    main()
