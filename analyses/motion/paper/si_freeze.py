"""The Supplementary figures of the motion paper, drawn from the frozen outputs (relief80 populations, route after the departure cut at the first exit beyond 3 km,
XC_FREEZE=1: pigeonhole bootstrap pilot x day, 1000 draws, 95% bands) into out/freeze/figures/ under the file names the paper includes (\\IncFig), and the numbers their
captions and text need into out/freeze/si_freeze.json.

Figure (file)            source JSON (out/freeze/)
  memory_terrain         relief80dep_summary.json  terrains/*/memory (pooled C(u) and its fits); drawn by figures.memory_terrain
  memory_terrain_cohort  relief80dep_summary.json  cohorts/terrains/*/40-80
  zeta_terrain           relief80dep_summary.json  terrains/*/zeta (a, b) and ../../../decomposition/out/relief80dep3km_freeze/<terrain>/decomposition.json collapse (c)
  clock_terrain          relief80dep_summary.json  terrains/*/clock
  selection              relief80dep_selection.json (a), relief80dep_opening_legs.json route_cohorts + relief80dep_referee_null.json test2b (b)
  departure_radius       relief80_departure_radius.json
  thermal_reuse          relief80dep_thermals.json exclusion/2000 (set `matched`; climbs within 2 km of the turn-back point ignored)
  same_pilots            relief80dep_same_pilots_rho.json (rho > 0.8 flights, turn-backs after departure; the end-to-start / path panel of the older figure is not in the frozen file)
  legs_terrain           relief80dep_opening_legs.json groups/<terrain>/all
  memory_axial           relief80dep_opening_legs.json groups/<terrain>/<open|returned>
  range_growth           relief80dep_range_growth.json   (si_compute.py --stage range)
  detector_null          relief80dep_null_curves.json    (si_compute.py --stage null)
  turnback_outcome       relief80dep_outcome.json        (si_compute.py --stage outcome)

Numbers (si_freeze.json, one block per figure; a pair is [value, [lo, hi]] with the 95% band; km and s as in the key):
  memory_terrain        {terrain: {C_10km, C_60km, ell_km (exponential memory length), beta (power-law exponent), better ("exp" or "power" by rms)}}
  memory_terrain_cohort {terrain: {flights, C_10km, C_20km (cohort of routes of 40-80 km)}}
  zeta_terrain          {terrain: {flatness_320s, flatness_3380s (lags of the structure functions nearest to 300 and 3600 s), dev_q4 (zeta(4) - 2 zeta(2)), ks_300_3600 (largest gap between the distribution functions of the rescaled
                        |dx| at 300 and 3600 s; 0 = one shape), ks_three_lags (the same over 300, 1200, 3600 s)}}
  clock_terrain         {terrain: {rate_glide, rate_search, rate_climb (events per hour of flight), share_glide, share_search, share_climb, speed (m/s)}}
  selection             {"alpha_2760": {cell: {whole, outward}}, "cohort_C20": {terrain: {all, open, walk_open}} (C at 20 km of the 40-80 km cohort)}
  departure_radius      {radius_km: {cell: {alpha_9350, rate_per_100km}}}
  thermal_reuse         {region: {own500, same_day500, other_day500, null500, n_turnbacks}}
  same_pilots           {pair: {pilots, ratio_same, ratio_all, dC10_same, dC10_all, dC30_same, dC30_all}}
  legs_terrain          {terrain: {C0_10km (heading memory of the legs), C_all_10km, flights, min_C_all}}
  memory_axial          {terrain/class: {C2_route_10km, C2_legs_10km, C_route_10km}}
  range_growth          {terrain/class: {D_tau_3h, R_tau_3h (median, m), slope_D_tau, slope_D_s (log-log slope of the median D on the fit window of run_extra.WINDOWS)}}
  detector_null         {group: {C1_real_10km, C1_null_10km, diff_10km}}
  turnback_outcome      {terrain/class: {share_detour, share_return, share_other, n_turnbacks}}

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 1 uv run python -m analyses.motion.paper.si_freeze [name ...]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analyses.motion import figstyle as fs
from analyses.motion import freeze as fz
from analyses.motion.paper import figures
from common import palette

HERE = Path(__file__).parent
SRC = HERE / "out" / "freeze"
DECOMP = HERE.parent / "decomposition" / "out" / "relief80dep3km_freeze"
OUT = fz.out("si_freeze.json")
TERRAINS = ("lowland", "low", "high")
LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
COLOR = palette.TERRAIN
CLASS_LS = {"open": "-", "between": ":", "returned": "--"}
BAND = 0.25


def load(name):
    return json.loads((SRC / name).read_text())


def save(fig, name):
    fz.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fz.FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def pair(q):
    """[value, [lo, hi]] of a {"value", "band"} item."""
    return [q["value"], list(q["band"])]


def item(q, i):
    """[value, [lo, hi]] at index i of a {"value": [...], "band": [[lo...], [hi...]]} curve."""
    return [q["value"][i], [q["band"][0][i], q["band"][1][i]]]


def xy(c, u_m, positive=False):
    y, lo, hi = arr(c["value"]), arr(c["band"][0]), arr(c["band"][1])
    if positive:
        y, lo, hi = (np.where(v > 0, v, np.nan) for v in (y, lo, hi))
    return np.asarray(u_m, float) / 1e3, y, lo, hi


def at_u(c, u_m, km):
    """[value, [lo, hi]] of a curve interpolated linearly in u at km (the band of the curve interpolated the same way)."""
    u = np.asarray(u_m, float) / 1e3
    f = lambda y: float(np.interp(km, u, arr(y)))
    return [f(c["value"]), [f(c["band"][0]), f(c["band"][1])]]


# ----------------------------------------------------------------------------------------------------------------------------- summary figures
def memory_terrain(S):
    figures.memory_terrain(S)
    out = {}
    for t in TERRAINS:
        m = S["terrains"][t]["memory"]
        g = m["regime"]
        out[t] = {"C_10km": pair(m["at"]["10"]), "C_60km": pair(m["at"]["60"]), "ell_km": g["ell_m"] / 1e3, "beta": g["beta"], "better": g["better"]}
    return out


def memory_terrain_cohort(S):
    figures.memory_terrain_cohort(S)
    out = {}
    for t in TERRAINS:
        c = S["cohorts"]["terrains"][t]["40-80"]
        out[t] = {"flights": c["flights"], "C_10km": pair(c["at"]["10"]), "C_20km": pair(c["at"]["20"])}
    return out


def clock_terrain(S):
    figures.clock_terrain(S)
    return {t: {k: pair(q) for k, q in S["terrains"][t]["clock"]["quantities"].items() if k != "time_h"} for t in TERRAINS}


def width_collapse(c):
    """aggregate.width_collapse (decomposition/aggregate.py): the densities of log10(|d|/v) rescaled by the measured width w(tau) = sqrt(<(|d|/v)^2>), on a common grid, and the
    largest gap between the distribution functions of two lags. Copied so that this script does not import the pipeline (its environment switches)."""
    step = 0.01
    x, f = np.asarray(c["x"]), np.asarray(c["density"])
    shift = 0.5 * np.log10((f * 10.0 ** (2 * x)).sum(1) * step)
    grid = np.arange(np.floor(x[0] - shift.max()), np.ceil(x[-1] - shift.min()) + step, step)
    g = np.array([np.interp(grid, x - s, d, left=0, right=0) for s, d in zip(shift, f)])
    return grid, g, np.cumsum(g, 1) * step


def ks_of(F, idx):
    return float(max(np.abs(F[i] - F[j]).max() for k, i in enumerate(idx) for j in idx[k + 1:]))


LAGS_C = (300, 1200, 3600)  # lags of panel c: those of sums.HIST_TAUS that the 1 h cohort reaches (60, 300, 1200, 3600 s)


def zeta_terrain(S):
    """(a) zeta(q) deviation, (b) flatness against the lag (figures.zeta_terrain), (c) per terrain the densities of |dx| / its own rms at 300, 1200 and 3600 s, log-y."""
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN, 4.9))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1], hspace=0.55, wspace=1.0)
    ax = fig.add_subplot(gs[0, :3])
    for t in TERRAINS:
        z = S["terrains"][t]["zeta"]
        figures.band_plot(ax, z["q"], z["dev"], COLOR[t], figures.LABEL[t])
    ax.axhline(0, color="black", lw=0.6, ls="--")
    ax.set(xlabel="moment order $q$", ylabel=r"$\zeta(q)-q\,\zeta(2)/2$")
    ax.legend(frameon=False, loc="lower left")
    fs.letter(ax, "a")
    ax = fig.add_subplot(gs[0, 3:])
    for t in TERRAINS:
        z = S["terrains"][t]["zeta"]
        figures.band_plot(ax, z["lags"], z["flatness"], COLOR[t], figures.LABEL[t])
    ax.axhline(3, color="black", lw=0.6, ls="--")
    ax.set(xscale="log", xlabel=figures.AXIS_TAU, ylabel=r"flatness $S_4/S_2^2$")
    ax.text(ax.get_xlim()[0] * 1.2, 3.05, "Gaussian", fontsize=6.5, va="bottom")
    fs.letter(ax, "b")
    out = {}
    first = None
    for j, t in enumerate(TERRAINS):
        d = json.loads((DECOMP / t / "decomposition.json").read_text())["collapse"]["flight"]
        grid, g, F = width_collapse(d)
        taus = list(d["taus"])
        idx = [taus.index(l) for l in LAGS_C]
        ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2], sharey=first)
        first = first or ax
        for i, ls, lw in zip(idx, ("-", "--", ":"), (1.2, 1.2, 1.5)):
            ax.plot(grid, g[i], color=COLOR[t], ls=ls, lw=lw)
        ax.set(yscale="log", ylim=(1e-4, 2), xlim=(-2.6, 1.2), xlabel=r"$\log_{10}(|\Delta x|/\mathrm{rms})$")
        ax.set_title(figures.LABEL[t], fontsize=7)
        if j == 0:
            ax.set_ylabel("density")
            ax.legend([Line2D([], [], color="0.3", ls=ls, lw=1.2) for ls in ("-", "--", ":")], [f"{l} s" for l in LAGS_C], frameon=False, fontsize=6, loc="upper left")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        fs.letter(ax, "c" if j == 0 else "", x=-0.05 if j == 0 else 0)
        zt = S["terrains"][t]["zeta"]
        k4 = list(zt["q"]).index(4.0)
        lg = list(zt["lags"])
        out[t] = {"flatness_320s": item(zt["flatness"], lg.index(320)), "flatness_3380s": item(zt["flatness"], lg.index(3380)),
                  "dev_q4": item(zt["dev"], k4),
                  "ks_300_3600": ks_of(F, [idx[0], idx[2]]), "ks_three_lags": ks_of(F, idx)}
    save(fig, "zeta_terrain")
    return out


# ----------------------------------------------------------------------------------------------------------------------------- selection
CLASSES = ("returned", "between", "open")


def selection():
    A = load("relief80dep_selection.json")["alpha"]
    L = load("relief80dep_opening_legs.json")["groups"]
    N = load("relief80dep_referee_null.json")
    fig = plt.figure(figsize=(fs.TEXT_WIDTH_IN * 1.25, 3.1))
    gs = fig.add_gridspec(1, 5, width_ratios=[2.0, 0.35, 1, 1, 1], wspace=0.2)
    ax = fig.add_subplot(gs[0, 0])
    axes = [ax]
    x, ticks, out = 0.0, [], {"alpha_2760": {}, "cohort_C20": {}}
    for t in TERRAINS:
        for c in CLASSES:
            cell = A[f"{LONG[t]}/{c}"]["cut"]
            for part, dx, fill in (("whole", -0.17, True), ("outward", 0.17, False)):
                q = cell[part]["3000"]
                col = COLOR[t]
                ax.errorbar(x + dx, q["value"], yerr=[[q["value"] - q["band"][0]], [q["band"][1] - q["value"]]], color=col, lw=fs.LW, marker="o", ms=4.5, mfc=col if fill else "white",
                            mec=col, capsize=0)
                out["alpha_2760"].setdefault(f"{LONG[t]}/{c}", {})[part] = pair(q)
                lag = q["lag"]
            ticks.append((x, c))
            x += 1
        x += 0.6
    ax.set_xticks([p for p, _ in ticks])
    ax.set_xticklabels([c for _, c in ticks], rotation=45, ha="right", rotation_mode="anchor")
    ax.set(ylabel=rf"$\alpha^*$ of the flight at {lag} s", ylim=(0.4, 1.0))
    for i, t in enumerate(TERRAINS):
        ax.text(i * 3.6 + 1, 0.405, figures.LABEL[t], ha="center", va="bottom", fontsize=5.5, color=COLOR[t] if t != "lowland" else "#4f8a3a")
    ax.legend(handles=[Line2D([], [], color="0.3", marker="o", ls="", mfc="0.3", label="whole flight"), Line2D([], [], color="0.3", marker="o", ls="", mfc="white", label="before the farthest point")],
              frameon=False, fontsize=6, loc="lower right", bbox_to_anchor=(1.0, 0.07))
    for i, t in enumerate(TERRAINS):  # (b): one panel per terrain, shared axes
        ax = fig.add_subplot(gs[0, 2 + i], sharey=axes[1] if i else None)
        axes.append(ax)
        col = COLOR[t]
        out["cohort_C20"][t] = {}
        for cl, ls in (("all", "--"), ("open", "-")):
            c = L[f"{LONG[t]}/{cl}"]["route_cohorts"]["40-80"]
            u, y, lo, hi = xy(c["C"], c["u_m"])
            k = u <= 40
            ax.fill_between(u[k], lo[k], hi[k], color=col, alpha=0.2, lw=0)
            ax.plot(u[k], y[k], color=col, ls=ls, lw=fs.LW)
            out["cohort_C20"][t][cl] = at_u(c["C"], c["u_m"], 20)
        w = N["test2b_filtered_walk"][t]
        ax.plot(w["u_km"], w["open"]["value"], color=col, ls=":", lw=fs.LW + 0.4)
        k_ = int(np.argmin(np.abs(np.array(w["u_km"]) - 20)))
        out["cohort_C20"][t]["walk_open"] = [w["open"]["value"][k_], [w["open"]["band"][0][k_], w["open"]["band"][1][k_]]]
        ax.set(yscale="log", xlim=(0, 40), ylim=(0.03, 1.05), xlabel=r"$u$ (km)")
        ax.set_title(figures.LABEL[t], fontsize=7)
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(r"$C(u)$ of the route, 40-80 km routes")
            ax.legend(handles=[Line2D([], [], color="0.3", ls="--", lw=fs.LW, label="all flights"), Line2D([], [], color="0.3", ls="-", lw=fs.LW, label=r"$\rho>0.8$"),
                               Line2D([], [], color="0.3", ls=":", lw=fs.LW + 0.4, label=r"random walk, $\rho>0.8$")], frameon=False, fontsize=5.5, loc="lower left")
    for a, l in zip(axes, "abcd"):
        fs.letter(a, l, x=-0.2 if l in "ab" else -0.04)
    save(fig, "selection")
    return out


# ----------------------------------------------------------------------------------------------------------------------------- departure radius
def departure_radius():
    S = load("relief80_departure_radius.json")
    radii = S["params"]["radii_km"]
    cells = ("lowland", "low mountains", "high mountains")
    style = {"open": "-", "returned": "--"}
    fig, axes = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 4.6), sharex=True, sharey="row", gridspec_kw={"wspace": 0.1, "hspace": 0.3})
    out = {}
    for ai, (get, ylabel, log) in enumerate(((lambda e: e["alpha_9350"] if e["alpha_9350"] and e["alpha_9350"]["lag"] == 9350 else None, r"$\alpha^*$ of the flight at 9350 s", False),
                                              (lambda e: {"value": e["turnbacks_per_100km"]["per_100km"], "band": e["turnbacks_per_100km"]["band"]}, "turn-backs / 100 km\nafter departure", True))):
        for t, cell in zip(TERRAINS, cells):
            for ci, c in enumerate(("open", "returned")):
                xs, v, lo, hi = [], [], [], []
                for r in radii:
                    e = S["radii"][str(r)].get(f"{cell}/{c}")
                    q = get(e) if e else None
                    if q is None or q["value"] is None:
                        continue
                    xs.append(r), v.append(q["value"]), lo.append(q["band"][0]), hi.append(q["band"][1])
                    out.setdefault(str(r), {}).setdefault(f"{cell}/{c}", {})["alpha_9350" if ai == 0 else "rate_per_100km"] = [q["value"], list(q["band"])]
                col = COLOR[t]
                axes[ai, ci].errorbar(xs, v, yerr=[[a - b for a, b in zip(v, lo)], [h - a for a, h in zip(v, hi)]], color=col, ls=style[c], lw=fs.LW, marker="o", ms=4,
                                      mfc=col if c == "open" else "white", mec=col, capsize=0, elinewidth=0.8)
        axes[ai, 0].set_ylabel(ylabel)
        if log:
            axes[ai, 0].set_yscale("log")
    for ax in axes.ravel():
        ax.set(xticks=radii)
    for ax in axes[1]:
        ax.set_xlabel("departure radius (km)")
    for ci, c in enumerate(("open", "returned")):
        axes[0, ci].set_title(f"{c} (rho of the flight)", fontsize=7)
    axes[0, 0].legend(handles=[Line2D([], [], color=COLOR[t], lw=fs.LW, label=figures.LABEL[t]) for t in TERRAINS], frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(0.0, 0.5))
    for a, l in zip(axes.ravel(), "abcd"):
        fs.letter(a, l, x=-0.3 if l in "ac" else -0.05)
    save(fig, "departure_radius")
    return out


# ----------------------------------------------------------------------------------------------------------------------------- thermal reuse, same pilots
def thermal_reuse(sname="matched", zone="2000"):
    """Share of the return climbs within 500 m of a climb of a set, per terrain and range (relief80dep_thermals.json, exclusion/<zone>/cells, set `matched`: the climbs within `zone` m of the
    turn-back point along the track are ignored on both sides, 2 km as in the text, macros ...ExTwo), 95% bands. Panel a: the pilot's own outward climbs, the same
    climbs shifted along the track (corridor-keeping null) and the return climbs rotated about the turn-back (rotation null). Panel b: other pilots' climbs of the same day in the corridor,
    the same shifted along the track, and the climbs of other days."""
    res = load("relief80dep_thermals.json")["exclusion"][zone]
    cells = ("lowland", "low mountains", "high mountains/alps", "high mountains/pyrenees")
    tc = {"lowland": COLOR["lowland"], "low mountains": COLOR["low"], "high mountains/alps": COLOR["high"], "high mountains/pyrenees": COLOR["high"]}
    lab = {"lowland": "lowland", "low mountains": "low mtn.", "high mountains/alps": "Alps", "high mountains/pyrenees": "Pyr."}
    panels = [
        ("a", "the pilot's own way out", [("own", "o", "data: own outward climbs", "data"), ("shift_own", "s", "corridor null: outward climbs shifted along the track", "null"),
                                         ("null", "^", "rotation null: return climbs rotated", "rot")]),
        ("b", "other pilots", [("same_day", "o", "same day, same corridor", "data"), ("shift_same_day", "s", "same day, shifted along the track", "null"),
                               ("other_day", "D", "other days, same corridor", "data")])]
    off = (-0.24, 0, 0.24)
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.9), sharey=True, gridspec_kw=dict(wspace=0.06))
    out = {c: {"n_turnbacks": res["cells"][c][sname]["n_turnbacks"]} for c in cells}
    for ax, (letter, title, kinds) in zip(axes, panels):
        for ci, c in enumerate(cells):
            e = res["cells"][c][sname]
            for (k, mk, lb, role), dx in zip(kinds, off):
                v, (lo, hi) = e[f"{k}500"]
                out[c][f"{k}500"] = [v, [lo, hi]]
                fc = {"data": tc[c], "null": "white", "rot": "0.78"}[role]
                ax.errorbar(ci + dx, 100 * v, [[100 * (v - lo)], [100 * (hi - v)]], fmt=mk, mfc=fc, mec="k", mew=0.6, ecolor="k", elinewidth=0.8, capsize=1.8, ms=5.5)
        ax.set_xticks(range(len(cells)), [f"{lab[c]}\n$n$={res['cells'][c][sname]['n_turnbacks']}" for c in cells], fontsize=7)
        ax.set_xlim(-0.55, len(cells) - 0.45)
        ax.set_title(title, fontsize=8, pad=14)
        fs.letter(ax, letter, x=-0.02 if letter == "b" else -0.14, y=1.02)
        ax.legend(handles=[Line2D([], [], marker=mk, ls="", mfc={"data": "0.45", "null": "white", "rot": "0.78"}[role], mec="k", mew=0.6, ms=5, label=lb) for _, mk, lb, role in kinds],
                  frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=6.5, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)
    axes[0].set_ylabel("return climbs within 500 m\nof a climb of the set (%)")
    axes[0].set_ylim(0, 36)
    fig.text(0.5, -0.07, f"climbs within {int(zone) // 1000} km of the turn-back point (along the track) ignored, on both sides", ha="center", va="top", fontsize=6.5, color="0.3")
    save(fig, "thermal_reuse")
    return out




def same_pilots():
    P = load("relief80dep_same_pilots_rho.json")["pairs"]
    pairs = [("lowland", "low mountains"), ("low mountains", "high mountains"), ("lowland", "high mountains")]
    panels = [("rate_per_100km", "ratio", "turn-back rate ratio B / A", True), ("C_10km", "diff", r"$\Delta$ C(10 km), B $-$ A", False), ("C_30km", "diff", r"$\Delta$ C(30 km), B $-$ A", False)]
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.5), gridspec_kw=dict(wspace=0.12))
    out = {}
    for k, (stat, kind, xl, log) in enumerate(panels):
        ax = axes[k]
        for i, (a, b) in enumerate(pairs):
            c = P[f"{a}|{b}"]["stats"][stat]
            out.setdefault(f"{a}|{b}", {"pilots": P[f"{a}|{b}"]["pilots_same"]})
            for off, key, col, mk in ((0.17, "all", "#9a9a9a", "o"), (-0.17, "same", "#000000", "s")):
                q = c[f"{kind}_{key}"]
                v, lo, hi = q["value"], *q["band"]
                ax.plot([lo, hi], [i + off] * 2, color=col, lw=1.2)
                ax.plot(v, i + off, mk, color=col, ms=4)
                out[f"{a}|{b}"][f"{'ratio' if kind == 'ratio' else 'd' + stat.replace('_', '').replace('km', '')}_{key}"] = [v, [lo, hi]]
        ax.axvline(1.0 if log else 0.0, color=fs.GUIDE, lw=0.6, zorder=0)
        ax.set_yticks(range(3))
        ax.set_yticklabels([f"{a} (A)\nto {b} (B)" for a, b in pairs] if k == 0 else ["", "", ""], fontsize=7)
        ax.set_ylim(2.6, -0.6)
        ax.set(xscale="log" if log else "linear", xlabel=xl)
        if log:
            ax.set_xticks([1, 2, 5, 10, 20])
            ax.set_xticklabels(["1", "2", "5", "10", "20"])
            ax.minorticks_off()
        fs.letter(ax, "abc"[k], x=-0.05 if k else -0.35)
    n = [P[f"{a}|{b}"]["pilots_same"] for a, b in pairs]
    fig.legend([Line2D([], [], color="#9a9a9a", marker="o", lw=1.2, ms=4), Line2D([], [], color="k", marker="s", lw=1.2, ms=4)],
               ["all pilots of each terrain", f"same pilots ({n[0]}, {n[1]}, {n[2]} pilots in the three pairs)"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.22))
    save(fig, "same_pilots")
    return out


# ----------------------------------------------------------------------------------------------------------------------------- legs, axial memory
def legs_logy(ax, loglog, xmax=150.0):
    ax.set_yscale("log")
    ax.set_ylim(0.01, 1.15)
    if loglog:
        ax.set_xscale("log")
        ax.set_xlim(1, 300)
    else:
        ax.set_xlim(0, xmax)
    ax.set_xlabel("u (km)")


def legs_terrain():
    L = load("relief80dep_opening_legs.json")["groups"]
    fig, ax = plt.subplots(3, 3, figsize=(7.4, 6.6))
    out = {}
    for r, t in enumerate(TERRAINS):
        g = L[f"{LONG[t]}/all"]
        d = g["decomp_flight"]
        u, cv, c = d["u_m"], d["curves"], COLOR[t]
        for k in range(2):
            a = ax[r, k]
            for key, ls, lab in (("C_all", "-", "C(u), all pairs"), ("C_0", (0, (6, 3)), "C_0(u), no turn-back between"), ("C_pred", (3, (1, 2)), "C_pred(u), independent reversals")):
                x, y, lo, hi = xy(cv[key], u, True)
                a.plot(x, y, ls=ls, color=c, lw=1.6 if key == "C_all" else 1.1, label=lab)  # distinct dashes: where they coincide (lowland) the three read as agreeing
                if key == "C_all":
                    a.fill_between(x, lo, hi, color=c, alpha=0.3, lw=0)
            legs_logy(a, k == 1)
        a = ax[r, 2]
        for key, ls, col, lab in (("C_all", "-", "#222222", "C(u)"), ("C_pred", ":", "#222222", "C_pred(u)"), ("C_1", "-.", palette.OUTCOME["return"], "C_1(u), one turn-back between")):
            x, y, lo, hi = xy(cv[key], u)
            a.plot(x, y, ls=ls, color=col, lw=1.0, label=lab)
            if key in ("C_all", "C_1"):
                a.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        a.axhline(0, color=fs.GUIDE, lw=0.6)
        a.set_xlim(0, 150)
        a.set_xlabel("u (km)")
        ax[r, 0].set_ylabel(f"{figures.LABEL[t]}\nC(u)")
        out[t] = {"C0_10km": at_u(cv["C_0"], u, 10), "C_all_10km": at_u(cv["C_all"], u, 10),
                  "flights": g["n_flights"], "min_C_all": d.get("min_C_all")}
    ax[0, 0].set_title("semilog-y", fontsize=7)
    ax[0, 1].set_title("log-log", fontsize=7)
    ax[0, 2].set_title("linear", fontsize=7)
    ax[0, 0].legend(frameon=False, fontsize=5.5, loc="lower left")
    ax[0, 2].legend(frameon=False, fontsize=5.5, loc="upper right", bbox_to_anchor=(1.0, 0.62))
    for i, a in enumerate(ax.ravel()):
        fs.letter(a, "abcdefghi"[i])
    fig.tight_layout()
    save(fig, "legs_terrain")
    return out


def memory_axial():
    """Rows: route open, legs open, route returned, legs returned; columns: terrains; semilog-y, shared axes; C(u) solid and C_2(u) dotted (2 curves per panel).
    The log-log versions of the same curves (previous layout) are in relief80dep_opening_legs.json only."""
    L = load("relief80dep_opening_legs.json")["groups"]
    fig, ax = plt.subplots(4, 3, figsize=(fs.TEXT_WIDTH_IN * 1.05, 6.6), sharex=True, sharey=True, gridspec_kw={"wspace": 0.14, "hspace": 0.3})
    out = {}
    rows = [(oc, sect, lab) for oc in ("open", "returned") for sect, lab in (("axial_route", "route"), ("axial_legs", "legs"))]
    for r, (oc, sect, lab) in enumerate(rows):
        for j, t in enumerate(TERRAINS):
            a = ax[r, j]
            g = L.get(f"{LONG[t]}/{oc}")
            if g and g.get(sect):
                c1 = g["decomp_flight"]["curves"]["C_all"] if sect == "axial_route" else g["legs"]["C"]
                u1 = g["decomp_flight"]["u_m"] if sect == "axial_route" else g["legs"]["u_m"]
                x, y, lo, hi = xy(c1, u1, True)
                a.fill_between(x, lo, hi, color=COLOR[t], alpha=0.2, lw=0)
                a.plot(x, y, "-", color=COLOR[t], lw=1.3, label="C(u)" if (r, j) == (0, 0) else None)
                x, y, lo, hi = xy(g[sect]["C"], g[sect]["u_m"], True)
                a.plot(x, y, ":", color=COLOR[t], lw=1.6, label="C_2(u)" if (r, j) == (0, 0) else None)
                o = out.setdefault(f"{LONG[t]}/{oc}", {})
                o[f"C2_{lab}_10km"] = at_u(g[sect]["C"], g[sect]["u_m"], 10)
                o[f"C_{lab}_10km"] = at_u(c1, u1, 10)
            legs_logy(a, False)
            a.set_xlabel("u (km)" if r == 3 else "")
            a.set_xticks([0, 50, 100])
            if j == 0:
                a.set_ylabel(f"{lab}, {oc}\nC(u), C_2(u)", fontsize=7)
            if r == 0:
                a.set_title(figures.LABEL[t], fontsize=7)
            fs.letter(a, "abcdefghijkl"[3 * r + j], x=-0.04 if j else -0.2)
    ax[0, 0].legend(frameon=False, fontsize=6, loc="lower left")
    save(fig, "memory_axial")
    return out


# ----------------------------------------------------------------------------------------------------------------------------- computed by si_compute.py
def range_growth():
    """Rows: D, R; columns: against tau (open, returned), against s (open, returned); one curve per terrain (3 per panel), shared axes by row."""
    J = load("relief80dep_range_growth.json")
    cells = [(t, c) for t in TERRAINS for c in ("open", "returned")]
    fig, axes = plt.subplots(2, 4, figsize=(fs.TEXT_WIDTH_IN * 1.2, 4.0), sharey="row", gridspec_kw=dict(hspace=0.75, wspace=0.1))
    spec = [("D", "tau", "tau_s", r"$\tau$ (s)", "net displacement D (km)"), ("D", "s", "s_km", "s (km)", "net displacement D (km)"),
            ("R", "tau", "tau_s", r"$\tau$ (s)", "gyration radius R (km)"), ("R", "s", "s_km", "s (km)", "gyration radius R (km)")]
    col_of = {("tau", "open"): 0, ("tau", "returned"): 1, ("s", "open"): 2, ("s", "returned"): 3}
    out = {}
    min_n, min_tau = 30, 1200
    for k, (obj, axn, key, xl, yl) in enumerate(spec):
        row = 0 if obj == "D" else 1
        x = np.array(J[key], float)
        for t, course in cells:
            ax = axes[row, col_of[(axn, course)]]
            c = J["cells"][f"{LONG[t]}/{course}"][f"{obj}_{axn}"]
            n = np.array(c["n"])
            ok = (n >= min_n) & (x >= min_tau if axn == "tau" else True)
            med, lo, hi = arr(c["median"]["value"]) / 1e3, arr(c["median"]["band"][0]) / 1e3, arr(c["median"]["band"][1]) / 1e3
            q25, q75 = arr(c["q25"]) / 1e3, arr(c["q75"]) / 1e3
            ax.fill_between(x[ok], q25[ok], q75[ok], color=COLOR[t], alpha=0.10 if course == "open" else 0.0, lw=0)
            ax.fill_between(x[ok], lo[ok], hi[ok], color=COLOR[t], alpha=0.35, lw=0)
            ax.plot(x[ok], med[ok], color=COLOR[t], ls=CLASS_LS[course], lw=fs.LW)
            o = out.setdefault(f"{LONG[t]}/{course}", {})
            o[f"slope_{obj}_{axn}"] = [c["slope"]["value"], list(c["slope"]["band"])]
            if axn == "tau":
                j = list(J[key]).index(10800)
                o[f"{obj}_tau_3h"] = [c["median"]["value"][j], [c["median"]["band"][0][j], c["median"]["band"][1][j]]]
        for course in ("open", "returned"):
            ax = axes[row, col_of[(axn, course)]]
            ax.set(xscale="log", yscale="log", xlabel=xl)
            if row == 0:
                ax.set_title(f"{course}, against {'τ' if axn == 'tau' else 's'}", fontsize=7)
    for r_ in range(2):
        lo_y = min(a.get_ylim()[0] for a in axes[r_])
        hi_y = max(a.get_ylim()[1] for a in axes[r_])
        for ax in axes[r_]:
            ax.set_ylim(lo_y, hi_y)
        axes[r_, 0].set_ylabel(spec[2 * r_][4])
    for k, (obj, axn, key, xl, yl) in enumerate(spec):
        x = np.array(J[key], float)
        row = 0 if obj == "D" else 1
        i0 = 4 if axn == "tau" else 3
        for course in ("open", "returned"):
            ax = axes[row, col_of[(axn, course)]]
            y0 = ax.get_ylim()[0] * 2.5
            for slope, ls in ((1.0, "--"), (0.5, ":")):
                ax.plot(x[i0:], y0 * (x[i0:] / x[i0]) ** slope, color=palette.REF["ballistic"], lw=0.6, ls=ls, zorder=0)
            ax.set_ylim(bottom=ax.get_ylim()[0])
            if axn == "tau":
                ax.set_xticks([1200, 3600, 10800, 28800])
                ax.set_xticklabels(["1200", "3600", "10800", "28800"], fontsize=6, rotation=45)
                ax.minorticks_off()
    for ax, l in zip(axes.ravel(), "abcdefgh"):
        fs.letter(ax, l, x=-0.04 if l not in "ae" else -0.2)
    h = [Line2D([], [], color=COLOR[t], lw=fs.LW) for t in TERRAINS]
    h += [Line2D([], [], color=palette.REF["ballistic"], lw=0.6, ls="--"), Line2D([], [], color=palette.REF["ballistic"], lw=0.6, ls=":")]
    fig.legend(h, [figures.LABEL[t] for t in TERRAINS] + ["slope 1", "slope 1/2"], loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.1))
    save(fig, "range_growth")
    return out


def detector_null():
    N = load("relief80dep_null_curves.json")["groups"]
    names = [g for g in ("lowland", "low mountains", "high mountains", "high mountains/alps", "high mountains/pyrenees") if g in N]
    lab = {"lowland": "lowland", "low mountains": "low mountains", "high mountains": "high mountains", "high mountains/alps": "Alps", "high mountains/pyrenees": "Pyrenees"}
    col = {"lowland": COLOR["lowland"], "low mountains": COLOR["low"], "high mountains": COLOR["high"], "high mountains/alps": palette.REGION["alps"], "high mountains/pyrenees": palette.REGION["pyrenees"]}
    fig, axs = plt.subplots(4, 3, figsize=(6.8, 6.6), squeeze=False, gridspec_kw={"hspace": 0.8, "wspace": 0.7})  # two blocks of (C_1, real minus null) rows: terrains, then the two ranges
    out = {}
    for j, g in enumerate(names):
        d = N[g]
        u, c = d["u_m"], col[g]
        top, bot, cj = axs[2 * (j // 3), j % 3], axs[2 * (j // 3) + 1, j % 3], j % 3
        for key, ls, cc in (("real", "-", c), ("null", "--", "#222222")):
            x, y, lo, hi = xy(d["curves"]["C_1"][key], u)
            top.plot(x, y, ls=ls, color=cc, lw=1.3, label=key)
            top.fill_between(x, lo, hi, color=cc, alpha=0.2, lw=0)
        x, y, lo, hi = xy(d["curves"]["C_1"]["diff"], u)
        bot.plot(x, y, color=c, lw=1.3)
        bot.fill_between(x, lo, hi, color=c, alpha=0.3, lw=0)
        for a_ in (top, bot):
            a_.axhline(0, color=fs.GUIDE, lw=0.6)
            a_.set_xlim(0, 150)
            a_.set_xticks([0, 50, 100, 150])
        top.set_title(lab[g], fontsize=8)
        bot.set_xlabel("u (km)")
        fs.letter(top, "abcde"[j], x=-0.3)
        top.set_ylabel("C_1(u)")
        bot.set_ylabel("real minus null")
        cv = d["curves"]["C_1"]
        out[g] = {f"C1_{k}_10km": at_u(cv[k], u, 10) for k in ("real", "null", "diff")}
    axs[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
    for a_ in axs[2:, 2]:
        a_.set_visible(False)
    save(fig, "detector_null")
    return out


def turnback_outcome():
    O = load("relief80dep_outcome.json")["cells"]
    colors = {"detour": palette.OUTCOME["detour"], "return": palette.OUTCOME["return"], "other": "#dddddd"}
    keys = [f"{LONG[t]}/{c}" for t in TERRAINS for c in ("open", "between", "returned")]
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.9), gridspec_kw={"width_ratios": [1.3, 1]})
    out = {}
    for i, k in enumerate(keys):
        d = O[k]
        bot = 0
        for s in ("detour", "return", "other"):
            v = d[f"share_{s}"]["value"]
            axes[0].bar(i, v, 0.8, bottom=bot, color=colors[s], edgecolor="#222222", lw=0.3, label=s if i == 0 else None)
            bot += v
        out[k] = {f"share_{s}": pair(d[f"share_{s}"]) for s in ("detour", "return", "other")} | {"n_turnbacks": d["n_turnbacks"]}
        t = [t for t in TERRAINS if LONG[t] == k.split("/")[0]][0]
        q = d["share_return"]
        axes[1].errorbar(i, q["value"], yerr=[[q["value"] - q["band"][0]], [q["band"][1] - q["value"]]], fmt="o", ms=4, color=COLOR[t], mec="black", mew=0.4, capsize=2, lw=0.9)
    for a in axes:
        a.set_xticks(range(len(keys)), [k.split("/")[1][0].upper() for k in keys], fontsize=7)
        for gi, tn in enumerate(("LL", "LM", "HM")):
            a.text(gi * 3 + 1, -0.17, tn, ha="center", va="top", fontsize=7.5, transform=a.get_xaxis_transform())
    axes[0].set_ylabel("share of turn-backs")
    axes[0].legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.text(0.5, -0.04, "O = open, B = between, R = returned; LL lowland, LM low mountains, HM high mountains", ha="center", fontsize=7)
    axes[1].set_ylabel("share of returns")
    axes[1].set_ylim(0, None)
    for a, l in zip(axes, "ab"):
        fs.letter(a, l, x=-0.12)
    fig.tight_layout()
    save(fig, "turnback_outcome")
    return out


STEPS = {"memory_terrain": lambda S: memory_terrain(S), "memory_terrain_cohort": lambda S: memory_terrain_cohort(S), "zeta_terrain": lambda S: zeta_terrain(S),
         "clock_terrain": lambda S: clock_terrain(S), "selection": lambda S: selection(), "departure_radius": lambda S: departure_radius(), "thermal_reuse": lambda S: thermal_reuse(),
         "same_pilots": lambda S: same_pilots(), "legs_terrain": lambda S: legs_terrain(), "memory_axial": lambda S: memory_axial(), "range_growth": lambda S: range_growth(),
         "detector_null": lambda S: detector_null(), "turnback_outcome": lambda S: turnback_outcome()}


def main(names):
    assert fz.FREEZE, "si_freeze draws the frozen figures: run with XC_FREEZE=1"
    S = load("relief80dep_summary.json")
    fs.apply()
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for n in names or STEPS:
        res[n] = STEPS[n](S)
        print("drawn", n, flush=True)
    res["params"] = {"band": f"{fz.LEVEL}%", "bootstrap": "pigeonhole pilot x day, 1000 draws (XC_FREEZE=1)", "population": "relief80, route after the 3 km departure"}
    fz.stamp(res, "relief80, route after the 3 km departure", departure="dep3km")  # explicit: the default reads MOTION_DEPARTURE and writes None when it is unset
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(OUT)


if __name__ == "__main__":
    main(sys.argv[1:])
