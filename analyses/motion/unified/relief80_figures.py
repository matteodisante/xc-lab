"""Figures and the numbers file of the relief80 turn-back study, from the JSONs of unified/out/relief80/ (relief80_rates, _legs, _returns, _outcome, _where, _flown,
_course, _legstats, _compare_null, _collapse).

Figures (analyses/motion/paper/figures/): turnback_rate, legs_terrain, memory_axial, detector_null, returns, turnback_outcome, collapse, turnback_where, turnback_gallery.
Numbers: analyses/motion/paper/out/relief80_turns.json (the tables of values the outline quotes; the curves stay in unified/out/relief80/*.json).
Colours: common/palette.py (terrain, region, course style: open solid / closed dashed, outcome: detour / return). Scales: C(u), C_0, C_n, C_2 never semilog-x: semilog-y and log-log
panels for the positive parts, a linear panel for the negative parts; rates and shares linear. Labels: u (km), C(u), C_n(u), C_2(u), r (turn-backs per 100 km), L.

    common/memguard.sh 2 uv run python -m analyses.motion.unified.relief80_figures [--only name ...]
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle
from analyses.motion import freeze as fz
from analyses.motion.unified import relief80_common as rc
from common import palette as pal

FIG = rc.PAPER / "figures"
OUTJ = rc.PAPER / "out"
T2K = {"lowland": "lowland", "low mountains": "low", "high mountains": "high"}
LAB = {"lowland": "lowland", "low mountains": "low mountains", "high mountains": "high mountains", "high mountains/alps": "Alps", "high mountains/pyrenees": "Pyrenees"}
OUTC = {"resume": pal.OUTCOME["detour"], "return": pal.OUTCOME["return"], "other": "#dddddd"}
TYPE_LAB = {"Dist libre": "free", "Dist 1 pt": "1 pt", "Dist 2 pts": "2 pts", "Dist 3 pts": "3 pts", "triangle": "triangle", "triangle FAI": "FAI", "Aller-Retour": "out&back",
            "Quadrilatère": "quad."}
GROUPS4 = ("lowland", "low mountains", "high mountains/alps", "high mountains/pyrenees")
INK = "#222222"


def J(name):
    return json.load(open(rc.OUT / f"{name}.json"))


def color(group):
    if group.startswith("high mountains/alps"):
        return pal.REGION["alps"]
    if group.startswith("high mountains/pyrenees"):
        return pal.REGION["pyrenees"]
    return pal.TERRAIN[T2K[group.split("/")[0]]]


def oc_of(group):
    return "closed" if group.endswith("/closed") else "open"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def xy(c, u, positive=False):
    y, lo, hi = (np.array(v, float) for v in (c["value"], c["band"][0], c["band"][1]))
    x = np.array(u, float) / 1e3
    if positive:
        y, lo, hi = (np.where(v > 0, v, np.nan) for v in (y, lo, hi))
    return x, y, lo, hi


def logy_axes(ax, loglog, xmax=150.0):
    ax.set_yscale("log")
    ax.set_ylim(0.01, 1.15)
    if loglog:
        ax.set_xscale("log")
        ax.set_xlim(1, 300)
    else:
        ax.set_xlim(0, xmax)
    ax.set_xlabel("u (km)")


# --- rates ------------------------------------------------------------------------------------------------------------------------------------

def fig_rate():
    R = J("rates")
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.6, 1.2, 1.0]})
    types = list(TYPE_LAB)
    for j, t in enumerate(rc.TERRAINS):
        for i, typ in enumerate(types):
            r = R["by_type"].get(f"{t}/{typ}")
            if r:
                ax[0].errorbar(i + 0.22 * (j - 1), r["per_100km"], [[r["per_100km"] - r["band90"][0]], [r["band90"][1] - r["per_100km"]]], fmt="o", ms=3,
                               color=pal.TERRAIN[T2K[t]], mec=INK, mew=0.3, capsize=1.5, ecolor=INK, elinewidth=0.6, label=LAB[t] if i == 0 else None)
    ax[0].set_xticks(range(len(types)), [TYPE_LAB[t] for t in types], rotation=40, ha="right")
    ax[0].set_ylabel("r (turn-backs per 100 km)")
    ax[0].axvline(3.5, color=figstyle.GUIDE, lw=0.6)
    ax[0].legend(frameon=False, fontsize=6.5)
    figstyle.letter(ax[0], "a")
    for i, g in enumerate(GROUPS4):
        for oc, dx in (("open", -0.18), ("closed", 0.18)):
            r = R["rate"][f"{g}/{oc}"]
            ax[1].bar(i + dx, r["per_100km"], 0.34, color=color(g), hatch="" if oc == "open" else "///", edgecolor=INK, lw=0.4,
                      yerr=[[r["per_100km"] - r["band90"][0]], [r["band90"][1] - r["per_100km"]]], error_kw={"lw": 0.6, "capsize": 1.5})
    ax[1].set_xticks(range(4), ["lowland", "low m.", "Alps", "Pyr."], rotation=40, ha="right")
    ax[1].set_ylabel("r (open: plain, closed: hatched)")
    figstyle.letter(ax[1], "b")
    for g in GROUPS4:
        for oc in ("open", "closed"):
            xs, ys = [], []
            for i, (lo, hi) in enumerate(rc.LENGTH_CLASSES_KM):
                r = R["by_length"].get(f"{g}/{oc}|{lo}-{hi}")
                if r:
                    xs.append(i), ys.append(r["per_100km"])
            ax[2].plot(xs, ys, "o", ls=pal.COURSE_STYLE[oc], ms=2.5, color=color(g), mec=INK, mew=0.3, lw=1.0)
    ax[2].set_xticks(range(4), [f"{lo}-{hi}" for lo, hi in rc.LENGTH_CLASSES_KM], rotation=40, ha="right")
    ax[2].set_xlabel("L (km)")
    ax[2].set_ylabel("r")
    figstyle.letter(ax[2], "c")
    fig.tight_layout()
    save(fig, "turnback_rate")


# --- legs, prediction, lobe --------------------------------------------------------------------------------------------------------------------

def fig_legs():
    L = J("legs")["groups"]
    fig, ax = plt.subplots(3, 3, figsize=(7.4, 6.6))
    for r, t in enumerate(rc.TERRAINS):
        d = L[t]["decomp_flight"]
        u, cv, c = d["u_m"], d["curves"], pal.TERRAIN[T2K[t]]
        for k in range(2):
            a = ax[r, k]
            for key, ls, lab in (("C_all", "-", "C(u), all pairs"), ("C_0", "--", "C_0(u), no turn-back between"), ("C_pred", ":", "C_pred(u), independent reversals")):
                x, y, lo, hi = xy(cv[key], u, True)
                a.plot(x, y, ls=ls, color=c, lw=1.6 if t == "lowland" else 1.3, label=lab)
                if key == "C_all":
                    a.fill_between(x, lo, hi, color=c, alpha=0.3, lw=0)
            logy_axes(a, k == 1)
        a = ax[r, 2]
        for key, ls, col, lab in (("C_all", "-", INK, "C(u)"), ("C_pred", ":", INK, "C_pred(u)"), ("C_1", "-.", pal.OUTCOME["return"], "C_1(u), one turn-back between")):
            x, y, lo, hi = xy(cv[key], u)
            a.plot(x, y, ls=ls, color=col, lw=1.0, label=lab)
            if key in ("C_all", "C_1"):
                a.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        a.axhline(0, color=figstyle.GUIDE, lw=0.6)
        a.set_xlim(0, 150)
        a.set_xlabel("u (km)")
        ax[r, 0].set_ylabel(f"{LAB[t]}\nC(u)")
    ax[0, 0].set_title("semilog-y", fontsize=7)
    ax[0, 1].set_title("log-log", fontsize=7)
    ax[0, 2].set_title("linear", fontsize=7)
    ax[0, 0].legend(frameon=False, fontsize=5.5, loc="lower left")
    ax[0, 2].legend(frameon=False, fontsize=5.5, loc="lower left")
    for i, a in enumerate(ax.ravel()):
        figstyle.letter(a, "abcdefghi"[i])
    fig.tight_layout()
    save(fig, "legs_terrain")


def fig_axial():
    L = J("legs")["groups"]
    fig, ax = plt.subplots(2, 4, figsize=(7.4, 4.0))
    for r, oc in enumerate(("open", "closed")):
        for j, (sect, lab) in enumerate((("axial_route", "route"), ("axial_legs", "legs"))):
            for k in range(2):
                a = ax[r, 2 * j + k]
                for t in rc.TERRAINS:
                    g = L.get(f"{t}/{oc}")
                    if not g or not g.get(sect):
                        continue
                    base = g["decomp_flight"] if sect == "axial_route" else g["legs"]
                    c1 = base["curves"]["C_all"] if sect == "axial_route" else g["legs"]["C"]
                    u1 = g["decomp_flight"]["u_m"] if sect == "axial_route" else g["legs"]["u_m"]
                    x, y, lo, hi = xy(c1, u1, True)
                    a.plot(x, y, "-", color=pal.TERRAIN[T2K[t]], lw=1.3, label=f"C(u) {LAB[t]}" if (r, j, k) == (0, 0, 0) else None)
                    x, y, lo, hi = xy(g[sect]["C"], g[sect]["u_m"], True)
                    a.plot(x, y, ":", color=pal.TERRAIN[T2K[t]], lw=1.6, label="C_2(u)" if (t, r, j, k) == ("lowland", 0, 0, 0) else None)
                logy_axes(a, k == 1)
                a.set_title(f"{lab}, {oc}, {'log-log' if k else 'semilog-y'}", fontsize=6.5)
                figstyle.letter(a, "abcdefgh"[4 * r + 2 * j + k])
    ax[0, 0].legend(frameon=False, fontsize=5.5, loc="lower left")
    ax[0, 0].set_ylabel("C(u) solid, C_2(u) dotted")
    fig.tight_layout()
    save(fig, "memory_axial")


def fig_null():
    N = J("null_compare")["groups"]
    names = [g for g in ("lowland", "low mountains", "high mountains", "high mountains/pyrenees", "high mountains/free") if g in N]
    fig, ax = plt.subplots(2, len(names), figsize=(1.7 * len(names) + 0.4, 3.9), squeeze=False)
    for j, g in enumerate(names):
        d = N[g]
        u = d["u_m"]
        c = color(g)
        for key, ls, col, lab in (("real", "-", c, "real"), ("null", "--", INK, "null")):
            x, y, lo, hi = xy(d["curves"]["C_1"][key], u)
            ax[0, j].plot(x, y, ls=ls, color=col, lw=1.3, label=lab)
            ax[0, j].fill_between(x, lo, hi, color=col, alpha=0.2, lw=0)
        x, y, lo, hi = xy(d["curves"]["C_1"]["diff"], u)
        ax[1, j].plot(x, y, color=c, lw=1.3)
        ax[1, j].fill_between(x, lo, hi, color=c, alpha=0.3, lw=0)
        for i in range(2):
            ax[i, j].axhline(0, color=figstyle.GUIDE, lw=0.6)
            ax[i, j].set_xlim(0, 150)
        ax[0, j].set_title(LAB.get(g, g.replace("high mountains/", "HM ")), fontsize=7)
        ax[1, j].set_xlabel("u (km)")
        figstyle.letter(ax[0, j], "abcde"[j])
    ax[0, 0].set_ylabel("C_1(u)")
    ax[1, 0].set_ylabel("real minus null")
    ax[0, 0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "detector_null")


# --- returns, outcome, collapse ----------------------------------------------------------------------------------------------------------------

def fig_returns():
    Rt, L = J("returns"), J("legs")["groups"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    edges = np.linspace(0, 1, 21)
    mid = 0.5 * (edges[1:] + edges[:-1])
    for g in GROUPS4:
        for oc in ("open", "closed"):
            d = Rt["all_lengths"].get(f"{g}/{oc}")
            if d:
                h = np.array(d["hist"], float)
                ax[0].plot(mid, h / h.sum() / 0.05, ls=pal.COURSE_STYLE[oc], color=color(g), lw=1.2)
    ax[0].set_xlabel("end-to-start distance / path length")
    ax[0].set_ylabel("density (L >= 20 km)")
    figstyle.letter(ax[0], "a")
    for g in GROUPS4:
        for oc in ("open", "closed"):
            xs, ys, ys2, lo, hi = [], [], [], [], []
            for i, (a, b) in enumerate(rc.LENGTH_CLASSES_KM):
                c = L.get(f"{g}/{oc}", {}).get("route_cohorts", {}).get(f"{a}-{b}")
                if c:
                    xs.append(i)
                    ys.append(c["min"]["C"]["value"])
                    lo.append(c["min"]["C"]["band"][0])
                    hi.append(c["min"]["C"]["band"][1])
                    ys2.append(c["min"]["u_over_L"]["value"])
            ax[1].plot(xs, ys, "o", ls=pal.COURSE_STYLE[oc], ms=2.8, lw=1.0, color=color(g), mec=INK, mew=0.3)
            ax[1].fill_between(xs, lo, hi, color=color(g), alpha=0.2, lw=0)
            ax[2].plot(xs, ys2, "o", ls=pal.COURSE_STYLE[oc], ms=2.8, lw=1.0, color=color(g), mec=INK, mew=0.3)
    for a in ax[1:]:
        a.set_xticks(range(4), [f"{lo}-{hi}" for lo, hi in rc.LENGTH_CLASSES_KM], rotation=40, ha="right")
        a.set_xlabel("L (km)")
    ax[1].axhline(0, color=figstyle.GUIDE, lw=0.6)
    ax[1].set_ylabel("minimum of C(u) (lobe)")
    hs = [plt.Line2D([], [], color=color(g), lw=2, label=LAB[g]) for g in GROUPS4] + [plt.Line2D([], [], color=INK, ls=pal.COURSE_STYLE[oc], label=oc) for oc in ("open", "closed")]
    ax[0].legend(handles=hs, frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.55, 0.98))
    ax[2].set_ylabel("u / L of the minimum")
    figstyle.letter(ax[1], "b")
    figstyle.letter(ax[2], "c")
    fig.tight_layout()
    save(fig, "returns")


def fig_outcome():
    O = J("outcome")
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    names = [f"{g}/{oc}" for g in GROUPS4 for oc in ("open", "closed")]
    for i, g in enumerate(names):
        d = O["groups"].get(g)
        if not d:
            continue
        bot = 0
        for k in ("resume", "return", "other"):
            v = d[f"share_{k}"]["value"]
            ax[0].bar(i, v, 0.8, bottom=bot, color=OUTC[k], edgecolor=INK, lw=0.3, label={"resume": "detour", "return": "return", "other": "other"}[k] if i == 0 else None)
            bot += v
    ax[0].set_xticks(range(len(names)), [("L" if g.startswith("lowland") else "LM" if g.startswith("low") else "A" if "alps" in g else "P") + ("o" if g.endswith("open") else "c")
                                         for g in names], fontsize=6.5)
    ax[0].set_ylabel("share of turn-backs")
    ax[0].legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    figstyle.letter(ax[0], "a")
    lt = O["lobe_test"]["open_closed_split"] if O.get("lobe_test") else None
    for j, (key, lab) in enumerate((("rate_return", "rate of returns per 100 km"), ("rate_tb", "r (turn-backs per 100 km)"))):
        a = ax[1 + j]
        if lt:
            for p in lt["points"]:
                a.plot(p[key], p["lobe_min"], "o" if not p["group"].endswith("closed") else "s", ms=3.5, color=color(p["group"]), mec=INK, mew=0.3)
            a.set_title(f"Spearman {lt['spearman_' + key]:.2f}", fontsize=7)
        a.axhline(0, color=figstyle.GUIDE, lw=0.6)
        if j == 0:
            a.legend(handles=[plt.Line2D([], [], marker=m, ls="", color="#bbbbbb", mec=INK, label=n) for m, n in (("o", "open"), ("s", "closed"))], frameon=False, fontsize=6, loc="upper right")
        a.set_xlabel(lab)
        a.set_ylabel("lobe minimum of C(u)" if j == 0 else "")
        figstyle.letter(a, "bc"[j])
    fig.tight_layout()
    save(fig, "turnback_outcome")


def collapse_curves(cls="40-80"):
    """The six curves (terrain x open/closed) of one length class: dict name -> (u km, C, lo, hi, r per km), and the pooled mean cosine m of the turn-back angles."""
    L, O, R = J("legs")["groups"], J("outcome"), J("rates")
    out = {}
    for t in rc.TERRAINS:
        for oc in ("open", "closed"):
            g = f"{t}/{oc}"
            c = L.get(g, {}).get("route_cohorts", {}).get(cls)
            ob = O["by_length"].get(f"{g}|{cls}")
            if c and ob:
                out[g] = (np.array(c["u_m"]) / 1e3, np.array(c["C"]["value"]), np.array(c["C"]["band"][0]), np.array(c["C"]["band"][1]), ob["rate_tb"]["value"] / 100.0)
    m = R["angle"]["all"]["mean_cos"]
    return out, m


def _draw_curves(a, curves, scaled, positive):
    for g, (u, C, lo, hi, r) in curves.items():
        x = u * r if scaled else u
        t = g.split("/")[0]
        y, l, h = (np.where(v > 0, v, np.nan) for v in (C, lo, hi)) if positive else (C, lo, hi)
        a.plot(x, y, ls=pal.COURSE_STYLE[g.split("/")[1]], color=pal.TERRAIN[T2K[t]], lw=1.5)
        a.fill_between(x, l, h, color=pal.TERRAIN[T2K[t]], alpha=0.25, lw=0)


def _collapse_legend(a):
    hs = [plt.Line2D([], [], color=pal.TERRAIN[T2K[t]], lw=2, label=LAB[t]) for t in rc.TERRAINS]
    hs += [plt.Line2D([], [], color=INK, ls="-", lw=1.2, label="open"), plt.Line2D([], [], color=INK, ls="--", lw=1.2, label="closed")]
    a.legend(handles=hs, frameon=False, fontsize=6, loc="lower left", title="colour: terrain, solid: open, dashed: closed", title_fontsize=5.5)


def collapse_numbers(cls="40-80"):
    """Spread across the six curves in u and in r u, and the offset of each curve from the reference at r u = 0.5."""
    curves, m = collapse_curves(cls)
    res = {"class_km": cls, "m": m, "reference": "exp(-(1 - m) r u)"}
    for name, scaled in (("u", False), ("r u", True)):
        xs = [(u * r if scaled else u) for u, C, lo, hi, r in curves.values()]
        lo_, hi_ = np.median([x[x > 0].min() for x in xs]), np.median([x.max() for x in xs])
        grid = np.geomspace(lo_, hi_, 40)
        Y = np.array([np.interp(grid, x, C[1 if False else 0:], left=np.nan, right=np.nan) if False else np.interp(grid, x, C, left=np.nan, right=np.nan)
                      for x, (u, C, _, _, r) in zip(xs, curves.values())])
        ok = np.sum(~np.isnan(Y), axis=0) >= len(curves)
        res[f"spread_mean_sd_{name.replace(' ', '_')}"] = float(np.nanstd(Y[:, ok], axis=0).mean()) if ok.any() else None
        res[f"x_range_{name.replace(' ', '_')}"] = [float(lo_), float(hi_)]
    ref = lambda x: np.exp(-(1 - m) * x)
    res["at_ru_0.5"] = {g: {"C": float(np.interp(0.5, u * r, C, left=np.nan, right=np.nan)), "reference": float(ref(0.5)),
                            "offset": float(np.interp(0.5, u * r, C, left=np.nan, right=np.nan) - ref(0.5)), "r_per_km": r} for g, (u, C, lo, hi, r) in curves.items()}
    return res


def fig_collapse():
    curves, m = collapse_curves("40-80")
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.9))
    xr = np.linspace(0, 1.2, 100)
    ref = np.exp(-(1 - m) * xr)
    _draw_curves(ax[0], curves, False, True)
    _draw_curves(ax[1], curves, True, True)
    ax[1].plot(xr, ref, color="k", lw=0.8)
    ax[1].text(1.19, np.exp(-(1 - m) * 1.19) * 0.85, f"exp(-(1-m) r u), m = {m:.2f}", fontsize=6, ha="right", va="top")
    for a in ax:
        a.set_yscale("log")
        a.set_ylim(0.03, 1.1)
    ax[0].set_xlim(0, 40)
    ax[1].set_xlim(0, 1.2)
    ax[0].set_xlabel("u (km)")
    ax[1].set_xlabel("r u (mean number of turn-backs along u)")
    ax[0].set_ylabel("C(u)")
    # legend: colour = terrain, solid = open, dashed = closed, with the subset's r (turn-backs per 100 km)
    hs = [plt.Line2D([], [], color=pal.TERRAIN[T2K[g.split("/")[0]]], ls=pal.COURSE_STYLE[g.split("/")[1]], lw=1.5,
                     label=f"{LAB[g.split('/')[0]]} {g.split('/')[1]}, r = {100 * r:.1f}") for g, (u, C, lo, hi, r) in curves.items()]
    ax[0].legend(handles=hs, frameon=False, fontsize=5.8, loc="lower right", title="r: turn-backs per 100 km", title_fontsize=5.8)
    # inset: the lobe, closed flights only, linear y
    ins = ax[1].inset_axes([0.58, 0.64, 0.38, 0.32])
    closed = {g: v for g, v in curves.items() if g.endswith("/closed")}
    _draw_curves(ins, closed, True, False)
    ins.plot(xr, ref, color="k", lw=0.6)
    ins.axhline(0, color=figstyle.GUIDE, lw=0.6)
    ins.set_xlim(0, 1.2)
    ins.set_ylim(-0.4, 1.0)
    ins.tick_params(labelsize=5, length=2)
    ins.set_title("closed flights, linear C", fontsize=5.5, pad=1)
    for i, a in enumerate(ax):
        figstyle.letter(a, "ab"[i])
    fig.tight_layout()
    save(fig, "collapse")
    n = collapse_numbers("40-80")
    off = {g: v for g, v in n["at_ru_0.5"].items()}
    txt = (f"Caption draft (collapse.pdf). Heading memory C of routes 40-80 km long, by terrain (colour) and open (solid) or closed (dashed) flights, {fz.LEVEL}% bands (pilots x days). "
           f"The legend gives each subset's turn-back rate r per 100 km. (a) C against the distance u. (b) C against r u, with r the turn-back rate per km of each subset, so r u is the mean "
           f"number of turn-backs along u; the thin black line is the reference for independent reversals of mean cosine m = {n['m']:.2f} and perfectly straight legs, exp(-(1-m) r u). "
           f"Inset: the closed flights on a linear axis, where the negative lobe shows. Scaling by r brings the open flights together; the closed flights fall faster and go into the lobe.\n"
           f"Spread (mean standard deviation of C across the six curves, over the common range): {n['spread_mean_sd_u']:.3f} against u (u in {n['x_range_u'][0]:.1f}-{n['x_range_u'][1]:.1f} km), "
           f"{n['spread_mean_sd_r_u']:.3f} against r u (r u in {n['x_range_r_u'][0]:.2f}-{n['x_range_r_u'][1]:.2f}).\n"
           f"At r u = 0.5 the reference is {np.exp(-(1 - n['m']) * 0.5):.2f}; the curves are " + ", ".join(f"{g} {v['C']:.2f}" if np.isfinite(v["C"]) else f"{g} not reached" for g, v in off.items()) + ".\n")
    (FIG / "collapse_caption.txt").write_text(txt)
    json.dump(n, open(rc.OUT / "collapse_40_80.json", "w"), indent=1)


def fig_collapse_cohorts():
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.4), sharey=True)
    for a, (lo, hi) in zip(ax, rc.LENGTH_CLASSES_KM):
        curves, m = collapse_curves(f"{lo}-{hi}")
        _draw_curves(a, curves, True, True)
        x = np.linspace(0, 3.0, 100)
        a.plot(x, np.exp(-(1 - m) * x), color="k", lw=0.7)
        a.set_yscale("log")
        a.set_ylim(0.03, 1.1)
        a.set_xlim(0, 1.6)
        a.set_xlabel("r u")
        a.set_title(f"{lo}-{hi} km", fontsize=7)
    ax[0].set_ylabel("C (semilog-y)")
    _collapse_legend(ax[0])
    fig.tight_layout()
    save(fig, "collapse_cohorts")


# --- where -------------------------------------------------------------------------------------------------------------------------------------

def fig_where():
    W = J("where")["groups"]
    names = ["low mountains", "high mountains/alps", "high mountains/pyrenees", "high mountains/open", "high mountains/closed"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for i, g in enumerate(names):
        d = W.get(g)
        if not d:
            continue
        tgt = d["lowland"] if g.startswith("low") else d["lower"]
        for k, (sect, key) in enumerate(((tgt, "median_km"), (tgt, "share_within_5km"), (d["take_off"], "median_km"))):
            for lab, dx, hatch in (("turnback", -0.18, ""), ("null", 0.18, "///")):
                v = sect[lab][key]
                val = v["value"] if isinstance(v, dict) else v
                band = v["band"] if isinstance(v, dict) else sect[lab]["median_band"]
                ax[k].bar(i + dx, val, 0.34, color=color(g) if lab == "turnback" else "white", edgecolor=INK, lw=0.4, hatch=hatch,
                          yerr=[[val - band[0]], [band[1] - val]], error_kw={"lw": 0.6, "capsize": 1.5})
    for a, t in zip(ax, ("median distance to lower relief (km)", "share within 5 km of lower relief", "median distance to the take-off (km)")):
        a.set_xticks(range(len(names)), ["low m.", "Alps", "Pyr.", "HM open", "HM closed"], rotation=40, ha="right")
        a.set_ylabel(t, fontsize=6.5)
    for i, a in enumerate(ax):
        figstyle.letter(a, "abc"[i])
    fig.tight_layout()
    save(fig, "turnback_where")


# --- gallery -----------------------------------------------------------------------------------------------------------------------------------

ROWS = (("lowland", "lowland", None), ("low mountains", "low mountains", None), ("high mountains, open", "high mountains", False), ("high mountains, closed", "high mountains", True))


def pick_flights(fl, seed=20261209, n=3):
    """3 typical flights per row: route length 40-120 km, turn-back count equal to the median of the row (lowland: the median among flights with at least one)."""
    rng = np.random.default_rng(seed)
    out = {}
    for lab, prof, closed in ROWS:
        m = (fl["profile_80"] == prof) & (fl["L_c"] >= 40e3) & (fl["L_c"] <= 120e3)
        if closed is not None:
            m &= fl["closed"] == closed
        d = fl[m]
        med = int(np.median(d.loc[d["n_tb"] > 0, "n_tb"])) if lab == "lowland" else int(np.median(d["n_tb"]))
        cand = d.index[d["n_tb"] == med].to_numpy()
        out[lab] = (med, rng.choice(cand, n, replace=False))
    return out


def fig_gallery():
    import pandas as pd
    from common import populations as pop

    fl = rc.load_flights(with_profile90=False)
    picks = pick_flights(fl)
    ev = pd.read_parquet(rc.CACHE / "outcomes.parquet")
    files = rc.chunk_files()
    base, o = {}, 0
    for f in files:
        base[f] = o
        o += len(np.load(f)["i"])
    starts = np.array(list(base.values()))
    terrain = pop.load_map()
    cmap_cols = {0: "#ffffff", 1: "#f4f1ea", 2: "#e6dfcf", 3: "#d2c6aa", 4: "#b5a583", 5: "#ffffff"}
    fig, ax = plt.subplots(4, 3, figsize=(7.4, 9.0))
    info = {}
    for r, (lab, prof, closed) in enumerate(ROWS):
        med, idx = picks[lab]
        info[lab] = {"median_turnbacks": med, "flights": []}
        for c, i in enumerate(idx):
            f = files[np.searchsorted(starts, i, side="right") - 1]
            z = np.load(f)
            row = i - base[f]
            oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
            a_, b_ = oc[row], oc[row + 1]
            lx, ly, cs = z["lx"][a_:b_], z["ly"][a_:b_], z["cs"][a_:b_].astype(float)
            e = ev[ev["flight"] == i].sort_values("s")
            a = ax[r, c]
            pad = 6000.0
            x0, x1, y0, y1 = lx.min() - pad, lx.max() + pad, ly.min() - pad, ly.max() + pad
            half = max(x1 - x0, y1 - y0) / 2
            xc, yc = (x0 + x1) / 2, (y0 + y1) / 2
            j0, j1 = int((xc - half - terrain["x0"]) / terrain["cell"]), int((xc + half - terrain["x0"]) / terrain["cell"])
            i0, i1 = int((terrain["y0"] - (yc + half)) / terrain["cell"]), int((terrain["y0"] - (yc - half)) / terrain["cell"])
            cls = np.where(terrain["valid"], terrain["cls"], 5)[max(i0, 0):i1, max(j0, 0):j1]
            rgb = np.zeros(cls.shape + (3,))
            for k, hexc in cmap_cols.items():
                rgb[cls == k] = matplotlib.colors.to_rgb(hexc)
            a.imshow(rgb, extent=[terrain["x0"] + max(j0, 0) * terrain["cell"], terrain["x0"] + j1 * terrain["cell"], terrain["y0"] - i1 * terrain["cell"],
                                  terrain["y0"] - max(i0, 0) * terrain["cell"]], interpolation="nearest")
            a.plot(lx, ly, "-", color=INK, lw=0.9)
            for _, t in e.iterrows():
                px, py = np.interp(t["s"], cs, lx), np.interp(t["s"], cs, ly)
                oc_ = "resume" if t["resume"] else "return" if t["return"] else "other"
                a.plot(px, py, "o", ms=5, color=OUTC[oc_], mec=INK, mew=0.5, zorder=5)
            a.plot(lx[0], ly[0], "^", ms=6, color="white", mec=INK, mew=0.8, zorder=6)
            a.set_xlim(xc - half, xc + half)
            a.set_ylim(yc - half, yc + half)
            a.set_aspect("equal")
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(True)
                s.set_linewidth(0.4)
            sb = 10000.0 if half > 15000 else 5000.0
            a.plot([xc - half + 0.06 * 2 * half, xc - half + 0.06 * 2 * half + sb], [yc - half + 0.05 * 2 * half] * 2, color=INK, lw=1.6)
            a.text(xc - half + 0.06 * 2 * half, yc - half + 0.065 * 2 * half, f"{sb / 1e3:.0f} km", fontsize=5.5)
            fid = int(fl["flight_id"].iat[i])
            a.set_title(f"{fid}: {len(e)} turn-back{'s' if len(e) != 1 else ''}, {cs[-1] / 1e3:.0f} km", fontsize=5.5)
            info[lab]["flights"].append({"flight_id": fid, "n_turnbacks": int(len(e)), "length_km": float(cs[-1] / 1e3), "type": str(fl["type"].iat[i])})
        ax[r, 0].set_ylabel(lab, fontsize=7)
    handles = [plt.Line2D([], [], marker="o", ls="", color=OUTC["resume"], mec=INK, label="detour"), plt.Line2D([], [], marker="o", ls="", color=OUTC["return"], mec=INK, label="return"),
               plt.Line2D([], [], marker="^", ls="", color="white", mec=INK, label="take-off")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    save(fig, "turnback_gallery")
    json.dump(info, open(rc.OUT / "gallery.json", "w"), indent=1)


# --- numbers -----------------------------------------------------------------------------------------------------------------------------------

def numbers():
    """relief80_turns.json: the tables of values the outline quotes."""
    R, L, O, Rt = J("rates"), J("legs"), J("outcome"), J("returns")
    out = {"populations": {"n_flights": R["n_flights"], "note": fz.label("profile_80 terrains, open and closed; rates per 100 km of coarse route, bands 90% two-way bootstrap (pilots x days)")},
           "rates": {k: {"per_100km": v["per_100km"], "band90": v["band90"], "n_flights": v["n_flights"], "n_turnbacks": v["n_turnbacks"], "share_with_turnback": v["share_with_turnback"],
                         "median_length_km": v["median_length_km"]} for k, v in R["rate"].items()},
           "rates_by_type": {k: {"per_100km": v["per_100km"], "band90": v["band90"], "n_flights": v["n_flights"]} for k, v in R["by_type"].items()},
           "rates_by_length": {k: {"per_100km": v["per_100km"], "band90": v["band90"], "n_flights": v["n_flights"]} for k, v in R["by_length"].items()},
           "rates_grid_W_thr": R["grid"], "rates_purity90": R.get("purity90"), "position_median_u_over_L": {k: v["median"] for k, v in R["position"].items()},
           "angle": {k: {"median_deg": v["median_deg"], "mean_cos": v["mean_cos"]} for k, v in R["angle"].items()},
           "end_to_start": {k: {"median": v["median"], "share_return": v["share_return"], "n": v["n"]} for k, v in Rt["all_lengths"].items()},
           "outcome": {k: {kk: v[kk] for kk in v if kk.startswith(("share_", "rate_"))} | {"n_flights": v["n_flights"]} for k, v in O["groups"].items()},
           "outcome_by_length": {k: {kk: v[kk]["value"] for kk in v if kk.startswith(("share_return", "rate_"))} for k, v in O["by_length"].items()},
           "angle_correlation": O["angle_corr"], "lobe_test": {k: {kk: vv for kk, vv in v.items() if kk != "points"} for k, v in (O["lobe_test"] or {}).items()},
           "lobe_test_points": {k: v["points"] for k, v in (O["lobe_test"] or {}).items()}}
    legs = {}
    for g, v in L["groups"].items():
        d = v["decomp_flight"]
        if not d:
            continue
        legs[g] = {"n_flights": v["n_flights"], "n_pilots": v["n_pilots"], "m_mean_cos": d["m"],
                   "at_km_flight_weighted": {k: {km: (x["value"] if x else None) for km, x in d["at_km"][k].items()} for k in ("C_all", "C_sum", "C_pred", "C_0", "C_1", "C_2", "C_3p", "p_0", "p_1")},
                   "pred_minus_C_at_km": {km: (x["value"] if x else None) for km, x in d["pred_minus_C_at_km"].items()},
                   "pred_minus_sum_at_km": {km: (x["value"] if x else None) for km, x in d["pred_minus_sum_at_km"].items()},
                   "first_nonpositive_u_km": {k: (x["value"] / 1e3 if x["value"] is not None else None) for k, x in d["first_nonpositive_u_m"].items()},
                   "lobe_start_u_km": (d["lobe_start_u_m"]["value"] / 1e3 if d["lobe_start_u_m"]["value"] is not None else None),
                   "pair_pooled_at_km": {k: {km: (x["value"] if x else None) for km, x in v["decomp_pair"]["at_km"][k].items()} for k in ("C_pred", "C_0", "C_1")} if v["decomp_pair"] else None,
                   "legs_C_at_km": {km: (x["value"] if x else None) for km, x in (v["legs"] or {}).get("C_at_km", {}).items()},
                   "axial_route_at_km": {km: (x["value"] if x else None) for km, x in (v["axial_route"] or {}).get("C_at_km", {}).items()},
                   "axial_legs_at_km": {km: (x["value"] if x else None) for km, x in (v["axial_legs"] or {}).get("C_at_km", {}).items()},
                   "leg_cohorts_C_at_km": {k: {km: (x["value"] if x else None) for km, x in c["C_at_km"].items()} for k, c in v["leg_cohorts"].items()},
                   "route_cohorts": {k: {"mean_L_km": c["mean_L_km"], "n": c["n_units"], "lobe_min": c["min"]["C"], "lobe_min_u_over_L": c["min"]["u_over_L"],
                                         "C_at_km": {km: (x["value"] if x else None) for km, x in c["C_at_km"].items()}} for k, c in v["route_cohorts"].items()}}
    out["legs_and_decomposition"] = legs
    for name, f in (("where", "where"), ("flown", "flown"), ("course", "course"), ("legstats", "legstats"), ("collapse", "collapse")):
        try:
            j = J(f)
        except FileNotFoundError:
            continue
        if f == "collapse":
            j = {s: {k: v for k, v in d.items() if k != "curves"} for s, d in j.items()}
        out[name] = j
    try:
        N = J("null_compare")["groups"]
        out["detector_null_C1"] = {g: {k: {km: {kk: (vv["value"] if vv else None) for kk, vv in x.items()} for km, x in v["at_km"][k].items()} for k in ("C_1",)} for g, v in N.items()}
    except FileNotFoundError:
        pass
    try:
        out["gallery"] = json.load(open(rc.OUT / "gallery.json"))
    except FileNotFoundError:
        pass
    OUTJ.mkdir(parents=True, exist_ok=True)
    rc.OUT.mkdir(parents=True, exist_ok=True)
    clean = json.loads(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (OUTJ / "relief80_turns.json").write_text(json.dumps(clean, indent=1))
    print("numbers ->", OUTJ / "relief80_turns.json")


FIGS = {"turnback_rate": fig_rate, "legs_terrain": fig_legs, "memory_axial": fig_axial, "detector_null": fig_null, "returns": fig_returns,
        "turnback_outcome": fig_outcome, "collapse": fig_collapse, "collapse_cohorts": fig_collapse_cohorts, "turnback_where": fig_where, "turnback_gallery": fig_gallery}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--numbers", action="store_true")
    a = ap.parse_args()
    figstyle.apply(7)
    for name, f in FIGS.items():
        if a.only and name not in a.only:
            continue
        try:
            f()
            print("figure", name)
        except FileNotFoundError as e:
            print("skipped", name, e)
    if a.numbers or not a.only:
        numbers()
