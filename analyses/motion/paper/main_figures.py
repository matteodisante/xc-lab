"""Main-text figures of the motion paper (2026-12-10), one per results section, drawn from the frozen JSONs (out/freeze/, 95% bands, pigeonhole bootstrap pilot x day)
into out/freeze/figures/. Nothing is recomputed: every curve is read from a frozen output, and the numbers a figure shows go to out/freeze/main_figures.json.

  turnback_rates   (a) turn-backs per 100 km by terrain x opening class (open, between, returned), forest plot, log-x; (b) by the relief class under the route (plains,
                   hills, low mountains, high mountains), flights of every class and open flights.            [relief80dep_opening.json, relief80dep_extra_v2.json]
  memory_split     per terrain: (a) p_0(u), the share of pairs of points with no turn-back between them, (b) C_0(u), their heading memory, (c) C_1(u) of the real routes
                   against the same legs re-joined with random signs; u = 1-30 km.                              [relief80dep_opening.json, relief80dep_null_curves.json]
  below_half       alpha*(tau) per terrain: (top) open, between and returned flights, with the way out of the returned flights (markers); (bottom) open flights against
                   the >= 3 h cohort and the rho-filtered memory walk (markers).  [relief80dep_opening.json, _selection.json, _cohort_rho.json, _referee_null.json]
  clock_main       (a) shares of the flight time in glides, searches and climbs (breaks = searches + climbs), (b) survival of the durations of glides and breaks with the
                   censored maximum-likelihood exponential and Lomax (power-tail) laws, (c) survival of the legs between turn-backs with the exponential beyond 3 km.
                   [relief80dep_summary.json, relief80dep_referee_tails.json, durations/out/relief80dep3km/<terrain>/durations.json]
  comeback_matrix  (a-d) C(x1, x2) of the turn-backs that return in the Alps: data, detector null, mirror and corridor tests, one colour bar; (e) retrace excess
                   (data - null) of the share of the way back that lies within 1 km of the way out, per 5 km slice after the turn-back.
                                                                                [relief80dep_comeback.json, relief80dep_comeback_v2.json]
  fpt_times        median time to reach a distance r from take-off, per terrain and opening class.                  [relief80_fpt_rho.json]
  alps_pyrenees    alpha*(tau) of the high-mountain flights of the Alps and of the Pyrenees.                       [relief80dep_summary.json]

    XC_FREEZE=1 common/memguard.sh 1.5 uv run python -m analyses.motion.paper.main_figures [name ...]      (default: all; the json is merged, so a figure can be redrawn alone)

main_figures.json keys (value, [lo, hi] unless stated; rates per 100 km; terrains lowland, low mountains, high mountains):
  turnback_rates.<terrain>.<class>                       rate of turn-backs after departure, class open / between / returned (relief80dep_opening.json: rate_per_100km)
  turnback_rates.relief.<group>.<relief>                 rate by the relief under the route, group all / rho_open / rho_returned, relief plains / hills / low mountains /
                                                         high mountains (relief80dep_extra_v2.json: flown_rho/per_100km_by_class)
  memory_split.p0_open_10km.<terrain>, .C0_open_10km.<terrain>, .p0_all_10km, .C0_all_10km        p_0 and C_0 at u = 10 km (flights of that class, 95% band)
  memory_split.C1_real_10km.<terrain>, .C1_null_10km.<terrain>                                    C_1 at 10 km, all flights, real and random-sign null
  below_half.<terrain>.<open|between|returned>_9350      alpha* of the class at 9350 s
  below_half.<terrain>.outward_returned_2760             alpha* of the way out of the returned flights at 2760 s
  below_half.<terrain>.cohort_open_9350, .walk_open_9350 open flights of the >= 3 h cohort, and the rho-filtered memory walk, at 9350 s
  below_half.<terrain>.returned_cross_half_s             first lag where the returned curve is below 1/2 (None if it never is), from the figure's own series
  clock_main.share_<phase>.<terrain>                     share of the flight time, phase glide / search / climb
  clock_main.ell_<phase>_s.<terrain>                     exponential scale of the durations (s), phase glide / break (least squares on a window)
  clock_main.dur_mle.<terrain>.<phase>                   censored MLE fits conditional on x0 = 15 s (durations.json, 90% band, 200 draws), phase glide / search / climb / break:
                                                         exp_theta_s, lomax_mu [value, lo, hi], lomax_at_limit (mu >= 2999 or "lomax" in limit), daic_exp, daic_lomax, best_aic
  clock_main.dur_mle_summary                             lomax_mu_min {value, lo, hi, phase, terrain} (smallest mu among cells not at the limit), n_lomax_at_limit, n_cells
  clock_main.leg_ell_km.<terrain>.<class>                exponential scale of the legs beyond 3 km (km); .leg_short_over_exp.<terrain>.<class> = S(x_min)/exp-law at the first point
  comeback_matrix.C_<x1>_<x2>.<alps_data|alps_null|mirror|corridor>   the 4 x 4 matrix, x in 4, 6, 10, 15 km;  comeback_matrix.excess_slices.<region>  the four slice values
  fpt_times.<terrain>.<class>.<r_km>                     median time (h) to reach r among the flights that reach it
  alps_pyrenees.<region>.<lag>                           alpha* of the flights at lag 1000 / 2760 / 9350 s
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion import freeze as fz
from common import laws, palette

HERE = Path(__file__).parent
SRC = HERE / "out" / "freeze"
FIGURES = SRC / "figures"
OUT = SRC / "main_figures.json"
ONE, TWO = 3.4, 7.0  # one- and two-column width (in)
LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
TERRAINS = tuple(LONG)
COLOR = palette.TERRAIN
CLASS_LS = {"open": "-", "between": ":", "returned": "--"}
CLASS_MARK = {"open": "o", "between": "s", "returned": "^"}
BAND = 0.2
LEG = 6.5  # legend font size
DUR_MLE = HERE.parents[0] / "durations" / "out" / "relief80dep3km"  # censored MLE fits of the durations: <terrain>/durations.json
MLE_X0 = "15"  # the fits conditional on exceeding x0 = 15 s


def load(name):
    return json.loads((SRC / name).read_text())


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def vb(q):
    """[value, lo, hi] of a {"value", "band"} block, as floats (None stays None)."""
    return None if q is None or q["value"] is None else [q["value"], q["band"][0], q["band"][1]]


def arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def band_curve(ax, x, v, lo, hi, color, ls="-", lw=fs.LW, label=None, alpha=BAND, zorder=2):
    x, v, lo, hi = (np.asarray(a, float) for a in (x, v, lo, hi))
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0, zorder=zorder - 1)
    ax.plot(x, v, color=color, ls=ls, lw=lw, label=label, zorder=zorder)


def dot(ax, y, v, lo, hi, color, marker="o", filled=True, ms=4.2, vertical=False, lw=0.9):
    """One estimate with its band: horizontal (value on x at row y) or vertical (value on y at column y)."""
    kw = dict(fmt=marker, ms=ms, color=color, mec="black" if filled else color, mew=0.5, mfc=color if filled else "white", capsize=1.8, lw=lw, zorder=3)
    if vertical:
        ax.errorbar(y, v, yerr=[[v - lo], [hi - v]], **kw)
    else:
        ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], **kw)


def letter(ax, s, x=-0.1, y=1.03):
    fs.letter(ax, s, x=x, y=y)


# ---------------------------------------------------------------------------------------------------------------------------------- 1. turn-back rates
def turnback_rates():
    R = load("relief80dep_opening.json")["rate_per_100km"]
    E = load("relief80dep_extra_v2.json")["flown_rho"]["per_100km_by_class"]
    out = {}
    fig, (a, b) = plt.subplots(1, 2, figsize=(TWO, 2.9), sharex=True, gridspec_kw={"wspace": 0.55, "width_ratios": [1, 0.9]})
    # (a) terrain x class
    y, ticks, labels, groups = 0, [], [], []
    for t in TERRAINS:
        top = y
        out[LONG[t]] = {}
        for cl in ("open", "between", "returned"):
            r = R[f"{LONG[t]}/{cl}"]
            v, lo, hi = r["per_100km"], *r["band90"]
            dot(a, y, v, lo, hi, COLOR[t], CLASS_MARK[cl])
            out[LONG[t]][cl] = [v, lo, hi]
            ticks.append(y)
            labels.append(cl)
            y += 1
        groups.append((LONG[t], top))
        y += 1.1
    a.set_yticks(ticks, labels)
    a.set_ylim(y - 1.1 - 0.2, -1.8)
    for name, top in groups:
        a.text(0.0, top - 0.95, name, transform=a.get_yaxis_transform(), ha="left", va="center", fontsize=8, fontweight="bold")
    # (b) relief class under the route
    y, ticks, labels, groups = 0, [], [], []
    relief_color = {"plains": COLOR["lowland"], "hills": COLOR["lowland"], "low mountains": COLOR["low"], "high mountains": COLOR["high"]}
    out["relief"] = {}
    for rl in ("plains", "hills", "low mountains", "high mountains"):
        for grp, lab, mk, filled in (("rho_open", "open", "o", True), ("all", "all flights", "D", False)):
            r = E[grp][rl]
            v, lo, hi = r["per_100km"], *r["band90"]
            dot(b, y, v, lo, hi, relief_color[rl], mk, filled, ms=4.2 if mk == "o" else 3.6)
            out["relief"].setdefault(grp, {})[rl] = [v, lo, hi]
            ticks.append(y)
            labels.append(lab)
            y += 1
        groups.append((rl, y - 2))
        y += 1.1
    b.set_yticks(ticks, labels)
    b.set_ylim(y - 1.1 - 0.2, -1.8)
    for name, top in groups:
        b.text(0.0, top - 0.95, name, transform=b.get_yaxis_transform(), ha="left", va="center", fontsize=8, fontweight="bold")
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_xlim(0.06, 12)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("turn-backs per 100 km")
        ax.grid(axis="x", color=fs.GUIDE, lw=0.4, alpha=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    b.set_xlabel("turn-backs per 100 km")
    a.set_title("by terrain and opening class", fontsize=8, loc="left")
    b.set_title("by relief under the route", fontsize=8, loc="left")
    letter(a, "a", x=-0.3, y=1.08)
    letter(b, "b", x=-0.3, y=1.08)
    save(fig, "turnback_rates")
    return {"turnback_rates": out}


# ---------------------------------------------------------------------------------------------------------------------------------- 2. memory split
def memory_split():
    """Rows: (a) p_0(u), (b) C_0(u), (c) C_1(u); columns: terrains; shared axes by row; 2 curves per panel (open and all flights; real routes and random-sign null)."""
    O = load("relief80dep_opening.json")["legs"]["groups"]
    N = load("relief80dep_null_curves.json")["groups"]
    fig, axes = plt.subplots(3, 3, figsize=(TWO, 5.6), sharex=True, sharey="row", gridspec_kw={"wspace": 0.1, "hspace": 0.25})
    out = {"p0_open_10km": {}, "C0_open_10km": {}, "p0_all_10km": {}, "C0_all_10km": {}, "C1_real_10km": {}, "C1_null_10km": {}}
    km = 1e3
    for j, t in enumerate(TERRAINS):
        for cl, ls, lw in (("open", "-", fs.LW), ("all", "--", 1.0)):
            g = O[f"{LONG[t]}/{cl}"]["decomp_flight"]
            u = np.array(g["u_m"]) / km
            k = u <= 40
            for ax, key in ((axes[0, j], "p_0"), (axes[1, j], "C_0")):
                c = g["curves"][key]
                band_curve(ax, u[k], arr(c["value"])[k], arr(c["band"][0])[k], arr(c["band"][1])[k], COLOR[t], ls, lw, alpha=0.18 if cl == "open" else 0.0)
            at = g["at_km"]
            out["p0_open_10km" if cl == "open" else "p0_all_10km"][LONG[t]] = vb(at["p_0"]["10"])
            out["C0_open_10km" if cl == "open" else "C0_all_10km"][LONG[t]] = vb(at["C_0"]["10"])
        n = N[LONG[t]]
        u = np.array(n["u_m"]) / km
        k = u <= 40
        for which, ls, lw in (("real", "-", fs.LW), ("null", ":", 1.3)):
            c = n["curves"]["C_1"][which]
            band_curve(axes[2, j], u[k], arr(c["value"])[k], arr(c["band"][0])[k], arr(c["band"][1])[k], COLOR[t], ls, lw, alpha=0.2 if which == "real" else 0.0)
        i10 = int(np.argmin(abs(u - 10)))
        for which, key in (("real", "C1_real_10km"), ("null", "C1_null_10km")):
            c = n["curves"]["C_1"][which]
            out[key][LONG[t]] = [c["value"][i10], c["band"][0][i10], c["band"][1][i10]]
        axes[0, j].set_title(LONG[t], fontsize=8)
    a, b, c = axes[:, 0]
    a.set(ylabel="$p_0(u)$: share of pairs with\nno turn-back between", ylim=(0, 1.03))
    b.set(ylabel="$C_0(u)$: memory of pairs with\nno turn-back between", ylim=(0.2, 1.0))
    c.set(ylabel="$C_1(u)$: memory of pairs across\none turn-back, all flights", ylim=(-0.65, 0.2))
    for ax in axes[2]:
        ax.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
    for ax in axes.ravel():
        ax.set(xlim=(1, 30))
    for ax in axes[2]:
        ax.set_xlabel(r"$u$ (km)")
    axes[0, 0].legend(handles=[Line2D([], [], color="0.3", ls="-", lw=fs.LW, label="open flights"), Line2D([], [], color="0.3", ls="--", lw=1.0, label="all flights")],
                      frameon=False, fontsize=LEG, loc="lower left")
    axes[2, 0].legend(handles=[Line2D([], [], color="0.3", ls="-", lw=fs.LW, label="real routes"), Line2D([], [], color="0.3", ls=":", lw=1.3, label="same legs, random signs")],
                      frameon=False, fontsize=LEG, loc="upper right")
    for ax, l in zip(axes[:, 0], "abc"):
        letter(ax, l, x=0.0, y=1.04)
    save(fig, "memory_split")
    return {"memory_split": out}


# ---------------------------------------------------------------------------------------------------------------------------------- 3. below one half
WALK_GREY = "0.25"


def below_half():
    O = load("relief80dep_opening.json")["alpha"]
    Sel = load("relief80dep_selection.json")["alpha"]
    Coh = load("relief80dep_cohort_rho.json")["cohort_3h"]["cells"]
    Wk = load("relief80dep_referee_null.json")["alpha_null"]
    Rm = load("regime_map.json")["rows"]
    fig, axes = plt.subplots(2, 3, figsize=(TWO, 4.6), sharex=True, sharey="row", gridspec_kw={"hspace": 0.32, "wspace": 0.08})
    out = {}
    for j, t in enumerate(TERRAINS):
        L = LONG[t]
        o = out[L] = {}
        a, b = axes[0, j], axes[1, j]
        for ax in (a, b):
            ax.axhline(1, color=fs.GUIDE, lw=0.6, ls="--", zorder=0)
            ax.axhline(0.5, color=fs.GUIDE, lw=0.6, ls="--", zorder=0)
        for cl in ("open", "between", "returned"):
            c = O[f"{L}/{cl}"]
            lags, fl = np.array(c["lags"], float), np.array(c["flights_at_lag"])
            s = c["alpha_series"]["flight"]
            k = fl >= 100  # a curve ends at its last lag with 100 flights
            for ax in (a, b) if cl == "open" else (a,):
                band_curve(ax, lags[k], arr(s["value"])[k], arr(s["band"][0])[k], arr(s["band"][1])[k], COLOR[t], CLASS_LS[cl], fs.LW if cl == "open" else 1.0, alpha=0.15)
            o[f"{cl}_9350"] = vb(c["alpha"]["flight"]["9350"])
        # where the returned curve crosses 1/2 (the edge of the regime map)
        h = Rm[f"{L}/returned"]["half_edge_s"]
        a.plot([h], [0.5], marker="|", color="black", ms=9, mew=1.2, zorder=4)
        o["returned_cross_half_s"] = h
        # the way out of the returned flights (cut at the farthest point), at the lags of the table
        out_q = {k: v for k, v in Sel[f"{L}/returned"]["cut"]["outward"].items() if isinstance(v, dict) and "lag" in v}
        for k, v in out_q.items():
            dot(a, v["lag"] * 1.0, v["value"], v["band"][0], v["band"][1], COLOR[t], "D", False, ms=3.8, vertical=True, lw=0.8)
        o["outward_returned_2760"] = vb(out_q["3000"])
        o["outward_returned_basis"] = Sel[f"{L}/returned"]["cut"]["basis"] if "basis" in Sel[f"{L}/returned"]["cut"] else None
        # open flights: the >= 3 h cohort and the rho-filtered memory walk
        co = Coh[f"{L}/open"]["alpha"]["flight"]
        for k, v in co.items():
            dot(b, v["lag"] * 1.08, v["value"], v["band"][0], v["band"][1], COLOR[t], "s", True, ms=3.6, vertical=True, lw=0.8)
        o["cohort_open_9350"] = vb(co["9350"])
        w = Wk[t]["open"]
        for k, v in w.items():
            dot(b, int(k) * 0.92, v["value"], v["band"][0], v["band"][1], WALK_GREY, "o", False, ms=3.8, vertical=True, lw=0.8)
        o["walk_open_9350"] = vb(w["9350"])
        a.set_title(L, fontsize=8, color="black")
    for ax in axes.ravel():
        ax.set(xscale="log", xlim=(10, 4.5e4))
        ax.axvline(3600, color=fs.GUIDE, lw=0.6, ls=":", zorder=0)
    axes[0, 0].set_ylim(-0.6, 1.03)
    axes[1, 0].set_ylim(0.55, 1.02)
    for ax in axes[1]:
        ax.set_xlabel(r"$\tau$ (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\alpha^*(\tau)$")
    for ax in axes[0, 1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    for ax in axes[1, 1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    ha = [Line2D([], [], color="0.3", ls=CLASS_LS[c], lw=fs.LW if c == "open" else 1.0, label=c) for c in CLASS_LS]
    ha += [Line2D([], [], color="black", marker="|", ls="", ms=9, mew=1.2, label=r"returned: $\alpha^*=\frac{1}{2}$"),
           Line2D([], [], color="0.3", marker="D", mfc="white", ls="", ms=3.8, label="returned, way out only")]
    axes[0, 0].legend(handles=ha, frameon=False, fontsize=LEG, loc="lower left", borderaxespad=0.2)
    hb = [Line2D([], [], color="0.3", ls="-", lw=fs.LW, label="open flights"), Line2D([], [], color="0.3", marker="s", ls="", ms=3.6, label=r"open, flights of $\geq3$ h"),
          Line2D([], [], color=WALK_GREY, marker="o", mfc="white", ls="", ms=3.8, label=r"memory walk filtered by $\rho$")]
    axes[1, 0].legend(handles=hb, frameon=False, fontsize=LEG, loc="lower left", borderaxespad=0.2)
    letter(axes[0, 0], "a", x=-0.28, y=1.1)
    letter(axes[1, 0], "b", x=-0.28, y=1.05)
    save(fig, "below_half")
    return {"below_half": out}


# ---------------------------------------------------------------------------------------------------------------------------------- 4. the clock
def dur_mle(D):
    """The censored MLE exponential and Lomax fits of every terrain x phase (durations.json, conditional on x0 = 15 s, 90% band from 200 draws), for main_figures.json: the exponential scale, the Lomax
    index mu with its band (mu = 3000 is the optimizer bound: the Lomax ran to its exponential limit), the AIC gaps. Returns (cells, summary)."""
    cells, free = {}, []
    for t in TERRAINS:
        for ph in ("glide", "search", "climb", "break"):
            f = D[t][ph]["fits"][MLE_X0]
            L = f["laws"]
            th, mu = L["exponential"], L["lomax"]
            lim = bool(mu["params"][0] >= 2999 or "lomax" in f["limit"])
            cells.setdefault(LONG[t], {})[ph] = {"exp_theta_s": [th["params"][0], *th["band"][0]], "lomax_mu": [mu["params"][0], *mu["band"][0]], "lomax_at_limit": lim,
                                                 "daic_exp": th["daic"], "daic_lomax": mu["daic"], "best_aic": f["best_aic"]}
            if not lim:
                free.append((mu["params"][0], mu["band"][0][0], mu["band"][0][1], ph, LONG[t]))
    v, lo, hi, ph, terr = min(free)
    summary = {"lomax_mu_min": {"value": v, "lo": lo, "hi": hi, "phase": ph, "terrain": terr}, "n_lomax_at_limit": 12 - len(free), "n_cells": 12}
    return cells, summary


def clock_main():
    S = load("relief80dep_summary.json")["terrains"]
    T = load("relief80dep_referee_tails.json")
    fig = plt.figure(figsize=(TWO, 2.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.75, 2.0, 1.15], wspace=0.42)
    a = fig.add_subplot(gs[0])
    gb = gs[1].subgridspec(1, 2, wspace=0.08)
    b1 = fig.add_subplot(gb[0])
    b2 = fig.add_subplot(gb[1], sharey=b1, sharex=b1)
    c = fig.add_subplot(gs[2])
    out = {}
    # (a) shares of the flight time: glides, searches, climbs, and breaks (= searches + climbs)
    for j, t in enumerate(TERRAINS):
        q = S[t]["clock"]["quantities"]
        for i, ph in enumerate(("glide", "search", "climb")):
            v, lo, hi = vb(q[f"share_{ph}"])
            dot(a, i + (j - 1) * 0.25, v, lo, hi, COLOR[t], "o", True, ms=3.6, vertical=True, lw=0.8)
            out.setdefault(f"share_{ph}", {})[LONG[t]] = [v, lo, hi]
        v, lo, hi = vb(q["share_glide"])
        out.setdefault("share_break", {})[LONG[t]] = [1 - v, 1 - hi, 1 - lo]  # breaks = searches + climbs = what is not glide
        dot(a, 3.25 + (j - 1) * 0.25, 1 - v, 1 - hi, 1 - lo, COLOR[t], "o", True, ms=3.6, vertical=True, lw=0.8)
    a.set_xticks([0, 1, 2, 3.25], ["glide", "search", "climb", "break"], rotation=40, ha="right")
    a.set(ylabel="share of the flight time", ylim=(0, 0.7), xlim=(-0.6, 3.9))
    a.axvline(2.65, color=fs.GUIDE, lw=0.5, ls=":")
    a.text(3.25, 0.03, "search\n+ climb", ha="center", va="bottom", fontsize=6, color="0.35", linespacing=0.9)
    # (b) survival of the durations of glides and breaks, with the censored MLE exponential (dashed) and Lomax (dotted), both conditional on x0
    D = {t: json.loads((DUR_MLE / t / "durations.json").read_text())["phases"] for t in TERRAINS}
    for ax, ph, ttl in ((b1, "glide", "glides"), (b2, "break", "breaks")):
        for t in TERRAINS:
            d = T["durations"][LONG[t]][ph]
            x, Sv = np.array(d["x_s"]), np.array(d["S"])
            k = x <= d["x_end_s"]
            ax.plot(x[k], Sv[k], color=COLOR[t], lw=fs.LW)
            fit = D[t][ph]["fits"][MLE_X0]
            x0 = fit["x0"]
            s0 = np.interp(x0, D[t][ph]["curve"]["x"], D[t][ph]["curve"]["survival"])  # S_KM(x0) (the curve starts at x0 + 1 s)
            xx = np.linspace(x0, d["x_end_s"], 300)
            for law, ls in (("exponential", (0, (3, 2))), ("lomax", (0, (1, 1.5)))):
                prm = fit["laws"][law]["params"]
                ax.plot(xx, s0 * np.exp(laws.logsf(law, prm, xx) - laws.logsf(law, prm, x0 + 0.5)), color="black", lw=0.7, ls=ls, zorder=4)
            e = d["fit"]["exp"]
            out.setdefault(f"ell_{ph}_s", {})[LONG[t]] = e["ell"]
            out.setdefault(f"kept_{ph}", {})[LONG[t]] = d["fit"]["kept"]
        ax.set_title(ttl, fontsize=8, color="black")
        ax.set_xlabel("duration $x$ (s)")
    b1.set(yscale="log", ylim=(8e-4, 1.3), xlim=(0, 1700), ylabel=r"$S(x)$")
    plt.setp(b2.get_yticklabels(), visible=False)
    # (c) legs between turn-backs, high mountains: the exponential beyond 3 km extended back to short legs
    t = "high"
    for cl in ("open", "between", "returned"):
        d = T["legs"][f"{LONG[t]}/{cl}"]
        x, Sv, (lo, hi) = np.array(d["x_km"]), np.array(d["S"]["value"]), np.array(d["S"]["band"])
        k = x <= d["x_end_km"]
        band_curve(c, x[k], Sv[k], lo[k], hi[k], COLOR[t], CLASS_LS[cl], fs.LW if cl == "open" else 1.0, alpha=0.15)
        e, w = d["fit"]["exp"], d["fit"]["x_window"]
        xx = np.linspace(0.3, min(w[1], 120), 400)
        yy = np.exp(e["ln_a"] + e["slope"] * xx)
        c.plot(xx[xx >= w[0]], yy[xx >= w[0]], color="black", lw=0.6, zorder=4)
        c.plot(xx[xx <= w[0]], yy[xx <= w[0]], color="black", lw=0.6, ls=(0, (1, 1.5)), zorder=4)
    for terr in TERRAINS:
        for cl in ("open", "between", "returned"):
            d = T["legs"][f"{LONG[terr]}/{cl}"]
            e, w = d["fit"]["exp"], d["fit"]["x_window"]
            out.setdefault("leg_ell_km", {}).setdefault(LONG[terr], {})[cl] = e["ell"]
            out.setdefault("leg_kept", {}).setdefault(LONG[terr], {})[cl] = d["fit"]["kept"]
            out.setdefault("leg_rms", {}).setdefault(LONG[terr], {})[cl] = {"exp": e["rms"], "power": d["fit"]["power"]["rms"]}
            out.setdefault("leg_short_over_exp", {}).setdefault(LONG[terr], {})[cl] = d["S"]["value"][0] / np.exp(e["ln_a"] + e["slope"] * d["x_km"][0])
    c.axvline(3, color=fs.GUIDE, lw=0.6, ls=":", zorder=0)
    c.set(xlim=(0, 40), yscale="log", ylim=(0.08, 1.1), xlabel="leg length (km)", ylabel=r"$S(x)$", title="legs, high mountains")
    c.title.set_color("black")
    c.legend(handles=[Line2D([], [], color=COLOR["high"], ls=CLASS_LS[k], lw=fs.LW, label=k) for k in CLASS_LS]
             + [Line2D([], [], color="black", lw=0.6, label="exponential beyond 3 km"), Line2D([], [], color="black", lw=0.6, ls=(0, (1, 1.5)), label="its extension")],
             frameon=False, fontsize=LEG - 0.5, loc="lower left", borderaxespad=0.2)
    b1.legend(handles=[Line2D([], [], color=COLOR[t], lw=2.4, label=LONG[t]) for t in TERRAINS], frameon=False, fontsize=LEG - 0.5, loc="lower left", borderaxespad=0.2)
    b2.legend(handles=[Line2D([], [], color="black", lw=0.7, ls=(0, (3, 2)), label="exponential (MLE)"), Line2D([], [], color="black", lw=0.7, ls=(0, (1, 1.5)), label="power tail,\nLomax (MLE)")],
              frameon=False, fontsize=LEG - 1, loc="upper right", borderaxespad=0.2, handlelength=1.3, handletextpad=0.4)
    out["dur_mle"], out["dur_mle_summary"] = dur_mle(D)
    for ax, l, x in ((a, "a", -0.3), (b1, "b", -0.2), (c, "c", -0.25)):
        letter(ax, l, x=x, y=1.06)
    save(fig, "clock_main")
    return {"clock_main": out}


# ---------------------------------------------------------------------------------------------------------------------------------- 5. how a route comes back
X_KM = (4, 6, 10, 15)
REGION_CELL = {"lowland": ("lowland", COLOR["lowland"], "o", "-"), "low mountains": ("low mountains", COLOR["low"], "o", "-"),
               "Alps": ("high mountains/alps", COLOR["high"], "o", "-"), "Pyrenees": ("high mountains/pyrenees", COLOR["high"], "s", "--")}


def comeback_matrix():
    Cb = load("relief80dep_comeback.json")["cells"]
    V = load("relief80dep_comeback_v2.json")["mirror"]
    alps = Cb["high mountains/alps|all|return"]
    mats = {
        "alps_data": ("data, Alps", lambda i, j: alps[f"C_{X_KM[i]}_{X_KM[j]}"]["data"][0]),
        "alps_null": ("detector null", lambda i, j: alps[f"C_{X_KM[i]}_{X_KM[j]}"]["null"][0]),
        "mirror": ("mirror test", lambda i, j: V["synthetic"]["mirror"][f"C_{X_KM[i]}_{X_KM[j]}"][0]),
        "corridor": ("corridor test", lambda i, j: V["synthetic"]["corridor"][f"C_{X_KM[i]}_{X_KM[j]}"][0]),
    }
    fig = plt.figure(figsize=(TWO, 3.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 0.8], wspace=0.5)
    gl = gs[0].subgridspec(2, 3, width_ratios=[1, 1, 0.06], wspace=0.1, hspace=0.45)
    out = {}
    cmap = plt.get_cmap("Blues_r")
    im = None
    for n, (key, (title, f)) in enumerate(mats.items()):
        ax = fig.add_subplot(gl[n // 2, n % 2])
        M_ = np.array([[f(i, j) for j in range(4)] for i in range(4)])
        im = ax.imshow(M_, cmap=cmap, vmin=-1.0, vmax=-0.3, origin="upper", aspect="equal")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{M_[i, j]:.2f}".replace("-", "\u2212"), ha="center", va="center", fontsize=5.5, color="white" if M_[i, j] < -0.72 else "black")
        ax.set_xticks(range(4), X_KM)
        ax.set_yticks(range(4), X_KM if n % 2 == 0 else [])
        ax.tick_params(length=2, labelsize=7)
        ax.spines[["left", "bottom", "top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=7.5, color="black", pad=3)
        if n % 2 == 0:
            ax.set_ylabel(r"$x_1$ before (km)", fontsize=7.5)
        if n // 2 == 1:
            ax.set_xlabel(r"$x_2$ after (km)", fontsize=7.5)
        out[f"C_{key}"] = {f"{X_KM[i]}_{X_KM[j]}": float(M_[i, j]) for i in range(4) for j in range(4)}
        letter(ax, "abcd"[n], x=-0.3, y=1.12)
    cax = fig.add_subplot(gl[:, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$C(x_1,x_2)$", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    # (e) retrace excess per 5 km slice after the turn-back
    e = fig.add_subplot(gs[1])
    mid = np.array([2.5, 7.5, 12.5, 17.5])
    out["excess_slices"] = {}
    for k, (name, (cell, color, mk, ls)) in enumerate(REGION_CELL.items()):
        c = Cb[f"{cell}|all|return"]
        v = np.array([c[f"prof1_{i}"]["diff"][0] for i in range(4)])
        lo = np.array([c[f"prof1_{i}"]["diff"][1][0] for i in range(4)])
        hi = np.array([c[f"prof1_{i}"]["diff"][1][1] for i in range(4)])
        x = mid + (k - 1.5) * 0.45
        e.errorbar(x, v, yerr=[v - lo, hi - v], fmt=mk, ls=ls, ms=4, color=color, mec="black", mew=0.4, capsize=1.8, lw=1.0, label=name, zorder=3)
        out["excess_slices"][name] = {"value": v.tolist(), "lo": lo.tolist(), "hi": hi.tolist(), "n_turnbacks": c["n_kept"]}
    e.axhline(0, color=fs.GUIDE, lw=0.6, zorder=0)
    e.set(xlabel="distance after the turn-back (km)", ylabel="retrace excess, data $-$ null", xticks=mid, xlim=(0, 20))
    e.set_ylim(top=e.get_ylim()[1] + 0.09)
    e.legend(frameon=False, fontsize=LEG, loc="upper left", ncol=2)
    e.set_title("share of the way back within 1 km of the way out", fontsize=7.5, loc="left", color="black")
    letter(e, "e", x=-0.2, y=1.12)
    # the diagonal against the off-diagonal (D), for the text
    out["D"] = {"alps_data": vb({"value": V["real_and_null"]["high mountains/alps"]["D"]["data"][0], "band": V["real_and_null"]["high mountains/alps"]["D"]["data"][1]}),
                "alps_null": vb({"value": V["real_and_null"]["high mountains/alps"]["D"]["null"][0], "band": V["real_and_null"]["high mountains/alps"]["D"]["null"][1]}),
                "mirror": [V["synthetic"]["mirror"]["D"][0], *V["synthetic"]["mirror"]["D"][1]], "corridor": [V["synthetic"]["corridor"]["D"][0], *V["synthetic"]["corridor"]["D"][1]]}
    save(fig, "comeback_matrix")
    return {"comeback_matrix": out}


# ---------------------------------------------------------------------------------------------------------------------------------- 6. time to reach a distance
def fpt_times():
    """Two panels (open, returned), one curve per terrain, shared axes."""
    F = load("relief80_fpt_rho.json")
    r = np.array(F["r_km"], float)
    fig, axes = plt.subplots(1, 2, figsize=(TWO * 0.8, 2.7), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    out = {}
    ytop = 0.0
    for ax, (cl, ls) in zip(axes, (("open", "-"), ("returned", "--"))):
        for t in reversed(TERRAINS):  # lowland last: it lies under the low-mountain curve at short r, so it is drawn on top as open squares
            c = F["cells"][f"{LONG[t]}/{cl}"]
            m = [c["median_s"][str(k)] for k in F["r_km"]]
            v = arr([q["value"] for q in m]) / 3600
            lo = arr([q["band"][0] for q in m]) / 3600
            hi = arr([q["band"][1] for q in m]) / 3600
            ok = (np.array([c["n_reach"][str(k)] for k in F["r_km"]]) >= F["min_reach"]) & ~np.isnan(v)
            ytop = max(ytop, hi[ok].max())
            band_curve(ax, r[ok], v[ok], lo[ok], hi[ok], COLOR[t], ls, fs.LW, alpha=0.25)
            if t == "lowland":
                ax.plot(r[ok], v[ok], color=COLOR[t], ls="none", marker="s", ms=3.6, mfc="white", mew=0.9, zorder=6)
            else:
                ax.plot(r[ok], v[ok], color=COLOR[t], ls="none", marker="o", ms=2.3, zorder=3)
            out.setdefault(LONG[t], {})[cl] = {str(int(k)): [float(a), float(b), float(d)] for k, a, b, d in zip(r[ok], v[ok], lo[ok], hi[ok])}
        ax.set(xlabel="distance $r$ from take-off (km)", xlim=(0, 205))
        ax.set_title(r"open ($\rho>0.8$)" if cl == "open" else r"returned ($\rho<0.2$)", fontsize=8)
    axes[0].set(ylabel="median time to reach $r$ (h)", ylim=(0, 1.04 * ytop))
    axes[0].legend(handles=[Line2D([], [], color=COLOR[t], lw=2.4, label=LONG[t]) for t in TERRAINS], frameon=False, fontsize=LEG, loc="upper left")
    for ax, l in zip(axes, "ab"):
        letter(ax, l, x=-0.2 if l == "a" else -0.06, y=1.03)
    save(fig, "fpt_times")
    return {"fpt_times": out}


# ---------------------------------------------------------------------------------------------------------------------------------- 7. Alps and Pyrenees
def alps_pyrenees():
    S = load("relief80dep_summary.json")
    fig, ax = plt.subplots(figsize=(ONE, 2.7))
    out = {}
    for reg, name, ls, color in (("high/alps", "Alps", "-", COLOR["high"]), ("high/pyrenees", "Pyrenees", "--", COLOR["high"])):
        a = S["regions"][reg]["alpha"]
        s = a["series"]["flight"]
        lags = np.array(a["lags"], float)
        fl = np.array(a["flights_at_lag"]) if "flights_at_lag" in a else np.full(len(lags), 1000)
        k = fl >= 100
        band_curve(ax, lags[k], arr(s["value"])[k], arr(s["band"][0])[k], arr(s["band"][1])[k], color, ls, fs.LW + 0.2, label=f"{name} ({S['populations'][reg]['flights']:,} flights)", alpha=0.25)
        out[name] = {str(l): vb(a["at"]["flight"][str(l)]) if "at" in a else None for l in (1000, 9350)}
    ax.axhline(1.0, color=fs.GUIDE, lw=0.6, ls="--", zorder=0)
    ax.axhline(0.5, color=fs.GUIDE, lw=0.6, ls="--", zorder=0)
    ax.axvline(3600, color=fs.GUIDE, lw=0.6, ls=":", zorder=0)
    ax.set(xscale="log", xlabel=r"$\tau$ (s)", ylabel=r"$\alpha^*(\tau)$", ylim=(-0.6, 1.03), xlim=(10, 4e4))
    ax.text(3600 * 1.08, -0.55, "1 h", color="#777777", fontsize=6.5)
    ax.legend(frameon=False, fontsize=LEG, loc="lower left")
    save(fig, "alps_pyrenees")
    return {"alps_pyrenees": out}


FIGS = {"turnback_rates": turnback_rates, "memory_split": memory_split, "below_half": below_half, "clock_main": clock_main, "comeback_matrix": comeback_matrix,
        "fpt_times": fpt_times, "alps_pyrenees": alps_pyrenees}



def main(names=None):
    fs.apply(8)
    names = names or list(FIGS)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["params"] = {"level": fz.LEVEL / 100, "n_boot": fz.N_FREEZE, "population": "relief80, route after the departure cut (dep3km) unless a source says otherwise", "departure": "dep3km"}
    for n in names:
        res.update(FIGS[n]())
        print("drawn", n, flush=True)
    fz.stamp(res, res["params"]["population"], bootstrap="none (every number is read from a frozen JSON, with its band)")
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
