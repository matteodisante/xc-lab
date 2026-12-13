"""Figures of the groups paper v2 (story/groups/judges/judges_groups_v6/decision_v2.md), from the frozen JSONs of v7_clock, v8_lead, v8_thermal and v9_decisive. Colours and symbols: common/palette.py.

  F_v2_source   "Where the apparent group gain comes from": HM, L = 1000 s, D = 10 min; mean search duration and landing within L; G - A, P - A (place), G - P (company beyond place), follower - leader
                (company within a pair). The grey band is +-10% of the relief contrast HM - LL of the same L (only where the outcome has one: search duration).
  F_v2_lead     role swap and DiD of the leader and follower of a contact pair, with the side-by-side check; HM (F_v2_lead_LM for the SI); L = 2000 s; each panel in the fraction of the relief contrast
  F_v2_thermal  arrival at a hotspot where another pilot climbs (occupied), has just left (recent) or nobody was (cold): MH estimate with its band, arrival-weighted and equal-weight beside it; HM and LM
  F_v2_clock    the clock of the past-only label, G - A (and P - A where a cell has at least 100 flights) as a fraction of the relief contrast; D = tau* (2285 s), L = 2000 s; HM and LM

A band (95%, three-factor pigeonhole bootstrap, 1000 draws) is divided by the point value of the relief contrast (the contrast is taken as fixed; this is the `gap_over_contrast` of v7_clock). A panel is
drawn in raw units, and says so, when the band of its relief contrast contains 0 (a fraction of nothing). Figures go to out/figures_v2/ and are copied to story/groups/fig/ (pdf + png).

    common/memguard.sh 1 uv run python -m analyses.motion.group.figures_v2
"""

import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyses.motion import figstyle as fs
from analyses.motion.group import numbers_v2_tex as nv
from common import palette

GA, PA, GP, FL = (palette.GAP[k] for k in ("G-A", "P-A", "G-P", "F-L"))
MK = palette.GAP_MARKER
FIG_DIR = nv.SRC / "figures_v2"
STORY_DIR = nv.HERE.parents[2] / "story" / "groups" / "fig"
MIN_FLIGHTS = 100  # paired flights of a near-miss cell to be drawn (v9: params/min_flights)
MINUS = "−"
GREY_BAND = "#e4e4e4"


def J(file, *path):
    return nv.at(file, *path)


def dot(ax, y, v, lo, hi, color, marker="o", filled=True, ms=4.2, lw=1.3, zorder=3, clip=None):
    """A point with its band on row y; with `clip` the band is cut at +-clip and an arrow head marks the cut end."""
    a, b = (lo, hi) if clip is None else (max(lo, -clip), min(hi, clip))
    ax.plot([a, b], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=zorder - 1)
    if clip is not None:
        if hi > clip:
            ax.plot([clip], [y], marker=">", ms=3.2, color=color, ls="", zorder=zorder - 1, clip_on=False)
        if lo < -clip:
            ax.plot([-clip], [y], marker="<", ms=3.2, color=color, ls="", zorder=zorder - 1, clip_on=False)
    ax.plot([v], [y], marker=marker, ms=ms, mfc=color if filled else "white", mec=color, mew=1.0, ls="", zorder=zorder)


def q(node, scale=1.0):
    """(value, lo, hi) of {"value" | "est", "band"} times `scale` (a negative scale swaps the ends)."""
    v = node.get("value", node.get("est")) * scale
    a, b = node["band"][0] * scale, node["band"][1] * scale
    return v, min(a, b), max(a, b)


def contrast(file, L, terr, outcome, yard_path):
    """The relief contrast (point, usable): usable when its 95% band does not contain 0."""
    y = J(file, *yard_path)
    if y is None:
        return None, False
    return y["value"], y["band"][0] * y["band"][1] > 0


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    STORY_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=220)
        shutil.copy(FIG_DIR / f"{name}.{ext}", STORY_DIR / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", FIG_DIR / f"{name}.pdf")


# ------------------------------------------------------------------------------------------------------------------------------ the key figure
def source_rows():
    """The four rows of both panels: (label, key, search (value, lo, hi) in s, landing (value, lo, hi) in pp)."""
    D, L = "600", "1000"
    s = {c: q(J(nv.DCLOCK, "search", L, "high", D, spec, "w", "mean_search", "diff")) for c, spec in (("G-A", "nostr_real"), ("P-A", "nostr_near"), ("G-P", "nostr_GP"))}
    s["F-L"] = q(J(nv.LEAD, "all", "high", L, "lead", "role_swap", "mean_search"))
    g = {c: q(J(nv.DCLOCK, "landing", L, "high", D, k, "w", "landed", "diff"), 100) for c, k in (("G-A", "G_past-A_past"), ("P-A", "P_past-A_past"), ("G-P", "G_past-P_past"))}
    g["F-L"] = q(J(nv.DLEAD, L, "high", "role_swap"), 100)
    labels = {"G-A": "group vs alone\n(G" + MINUS + "A)", "P-A": "near miss vs alone\n(P" + MINUS + "A): place", "G-P": "group vs near miss\n(G" + MINUS + "P): company beyond place",
              "F-L": "follower vs leader of a pair:\ncompany within a pair"}
    return [(labels[c], c, s[c], g[c]) for c in ("G-A", "P-A", "G-P", "F-L")]


def fig_source():
    rows = source_rows()
    contrast_s = J(nv.CLOCK, "1000", "yardstick", "HM-LL", "mean_search", "value")
    fs.apply(7.5)
    fig, axes = plt.subplots(2, 1, figsize=(3.7, 4.8), sharey=True, gridspec_kw=dict(hspace=0.68))
    ys = {c: -i for i, (_, c, _, _) in enumerate(rows)}
    for ax, idx, title, unit in ((axes[0], 2, "mean search duration", "difference, seconds per search"), (axes[1], 3, "landing within 1000 s after t", "difference, percentage points")):
        ax.axvline(0, color=fs.GUIDE, lw=0.7, zorder=0)
        if idx == 2:
            ax.axvspan(-0.1 * contrast_s, 0.1 * contrast_s, color=GREY_BAND, zorder=0, lw=0)
        for lab, c, s, g in rows:
            v, lo, hi = (s if idx == 2 else g)
            dot(ax, ys[c], v, lo, hi, {"G-A": GA, "P-A": PA, "G-P": GP, "F-L": FL}[c], MK[c], filled=(c != "P-A"))
        ax.set_yticks(list(ys.values()))
        ax.set_yticklabels([r[0] for r in rows], fontsize=6.6, linespacing=0.95)
        ax.set_ylim(-3.6, 0.6)
        ax.set_xlabel(unit, fontsize=7)
        ax.set_title(title, fontsize=8, fontweight="bold", loc="left")
        ax.tick_params(axis="y", length=0)
    axes[0].text(0.99, 0.97, "grey: $\\pm$10% of the\nrelief contrast", transform=axes[0].transAxes, ha="right", va="top", fontsize=5.8, color="0.35")
    fig.suptitle("The apparent group gain is matched by near misses and absent inside a pair", fontsize=8, fontweight="bold", x=0.02, ha="left", y=0.995)
    fig.text(0.02, 0.005, "High mountains, past-only label, $D$ = 10 min, $L$ = 1000 s (the cells where near misses are thick enough); 95% bands.\n"
             "Search: cells without the straightness filter. Relief contrast: high mountains vs lowland, same $L$.", fontsize=5.4, color="0.3", ha="left", va="bottom")
    fig.subplots_adjust(left=0.40, right=0.97, top=0.89, bottom=0.17)
    save(fig, "F_v2_source")


# ------------------------------------------------------------------------------------------------------------------------------ the leader and the follower
# no climb rate: both pilots of a pair share the thermal, so its strength sets the climb rate (2026-12-13)
LEAD_PANELS = [("net_speed", "net speed (km/h)"), ("mean_search", "mean search duration (s)"), ("glide_loss", "height lost per km glided (m/km)"),
               ("tb_rate", "turn-backs per hour")]


def fig_lead(terr="high", name="F_v2_lead", L="2000"):
    tt = nv.TERR[terr]
    yk = nv.YARD_KEY[terr]
    fs.apply(7)
    fig = plt.figure(figsize=(7.0, 4.1))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.12)
    panel_axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]
    lax = fig.add_subplot(gs[:, 2])  # the legend column
    series = [("role_swap", "lead", GA, "o", True, "role swap, leader and follower"), ("did", "lead", palette.POP["S"], "s", True, "before and after, leader and follower"),
              ("role_swap", "side", GA, "o", False, "check: role swap, side by side"), ("did", "side", palette.POP["S"], "s", False, "check: before and after, side by side")]
    cons = {o: contrast(nv.LEAD, L, terr, o, ("yardstick", L, yk, o)) for o, _ in LEAD_PANELS}
    fracs = [max(abs(b) for b in q(J(nv.LEAD, "all", terr, L, kind, est, o), 100.0 / cons[o][0])[1:]) for o, _ in LEAD_PANELS if cons[o][1] for est, kind, *_ in series]
    lim = min(60.0, float(np.ceil(max(fracs) / 10.0) * 10.0)) if fracs else 30.0  # wider bands are cut at the edge and carry an arrow head
    for ax, (o, title) in zip(panel_axes, LEAD_PANELS):
        cv, ok = cons[o]
        sc = (100.0 / cv) if ok else 1.0
        ax.axvline(0, color=fs.GUIDE, lw=0.7, zorder=0)
        if ok:
            ax.axvspan(-10, 10, color=GREY_BAND, zorder=0, lw=0)
        for i, (est, kind, col, mk, filled, lab) in enumerate(series):
            v, lo, hi = q(J(nv.LEAD, "all", terr, L, kind, est, o), sc)
            dot(ax, -i, v, lo, hi, col, mk, filled, clip=lim if ok else None)
        ax.set_ylim(-3.6, 0.6)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(title + ("" if ok else "\nraw units: no relief contrast"), fontsize=7, fontweight="bold" if ok else "normal", loc="left", linespacing=1.0, color="black" if ok else "#8c2f0f")
        ax.set_xlabel("% of the relief contrast" if ok else {"net_speed": "km/h", "mean_search": "s", "glide_loss": "m/km", "tb_rate": "per hour"}[o], fontsize=6.6)
        ax.tick_params(axis="x", labelsize=6.4)
        ax.ok = ok
    for ax in panel_axes:
        if ax.ok:
            ax.set_xlim(-lim, lim)
    # the legend panel
    lax.axis("off")
    handles = [plt.Line2D([], [], color=col, marker=mk, mfc=col if filled else "white", mec=col, ms=4.2, lw=1.3, label=lab) for _, _, col, mk, filled, lab in series]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=GREY_BAND, label="$\\pm$10% of the relief contrast"))
    lax.legend(handles=handles, loc="center left", frameon=False, fontsize=6.6, bbox_to_anchor=(-0.02, 0.5), handlelength=1.8)
    fig.suptitle(f"No detectable difference between the follower and the leader of a pair, in {'high' if terr == 'high' else 'low'} mountains",
                 fontsize=7.8, fontweight="bold", x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.005, f"Contact pairs, $L$ = {L} s, 95% bands. Rows follow the legend; an arrow marks a cut band; positive = same direction as the relief contrast. Relief contrast: {tt} vs lowland, same $L$.", fontsize=5.8, color="0.3", ha="left", va="bottom")
    fig.subplots_adjust(left=0.03, right=0.985, top=0.88, bottom=0.12)
    save(fig, name)


# ------------------------------------------------------------------------------------------------------------------------------ thermals
THERM_SERIES = {"oc": ("occupied vs cold", "G-S", "o"), "or": ("occupied vs recent", "G-A", "s"), "rc": ("recent vs cold", "A-S", "D")}


def fig_thermal():
    fs.apply(7)
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 3.6), gridspec_kw=dict(hspace=0.55, wspace=0.08))
    outs = (("found", "share of arrivals that find a climb (pp)", 100.0), ("t_climb", "time to start climbing (s)", 1.0))
    for i, t in enumerate(("HM", "LM")):
        for j, (o, xlab, sc) in enumerate(outs):
            ax = axes[i, j]
            ax.axvline(0, color=fs.GUIDE, lw=0.7, zorder=0)
            for r, (ct, (lab, col, mk)) in enumerate(THERM_SERIES.items()):
                y = -r * 1.0
                color = palette.GAP[col]
                node = J(nv.DTHERM, t, "full", "subsets", "all", "contrasts", ct, o)
                v, lo, hi = q(node["mh"], sc)
                dot(ax, y, v, lo, hi, color, "o", True)
                ax.plot([node["arrival"]["est"] * sc], [y + 0.24], marker="s", ms=3.0, mfc="white", mec=color, mew=0.8, ls="", zorder=3)
                ax.plot([node["equal"]["est"] * sc], [y - 0.24], marker="^", ms=3.4, mfc="white", mec=color, mew=0.8, ls="", zorder=3)
            ax.set_ylim(-2.6, 0.6)
            ax.set_yticks([-r for r in range(3)])
            ax.set_yticklabels([v[0] for v in THERM_SERIES.values()] if j == 0 else [], fontsize=7)
            ax.set_xmargin(0.06)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            if i == 0:
                ax.set_title(xlab.split(" (")[0], fontsize=7.6, fontweight="bold", loc="left")
            if i == 1:
                ax.set_xlabel(xlab, fontsize=6.8)
            if j == 0:
                ax.text(-0.52, 0.5, {"HM": "high mountains", "LM": "low mountains"}[t], transform=ax.transAxes, ha="center", va="center", fontsize=7.5, fontweight="bold", color="0.3", rotation=90)
    handles = [plt.Line2D([], [], color="0.25", marker="o", ms=4.2, lw=1.3, label="MH estimate and 95% band"), plt.Line2D([], [], color="0.25", marker="s", ms=3.0, mfc="white", ls="", label="arrival-weighted"),
               plt.Line2D([], [], color="0.25", marker="^", ms=3.4, mfc="white", ls="", label="equal weight")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.6, bbox_to_anchor=(0.55, 0.0))
    fig.suptitle("A marked thermal gives no established gain in finding the climb; the sign depends on the weighting", fontsize=7.8, fontweight="bold", x=0.01, ha="left", y=0.995)
    fig.subplots_adjust(left=0.21, right=0.985, top=0.86, bottom=0.17)
    save(fig, "F_v2_thermal")


# ------------------------------------------------------------------------------------------------------------------------------ the past-only clock
CLOCK_PANELS = [("share_search", "share of time in searches"), ("mean_search", "mean search duration (s)"), ("search_found", "searches from a glide that end in a climb"),
                ("climb_rate", "climb rate (m/s)"), ("glide_speed", "glide ground speed (km/h)"), ("glide_loss", "height lost per km glided (m/km)")]
UNIT = {"share_search": "share", "mean_search": "s", "search_found": "share", "climb_rate": "m/s", "glide_speed": "km/h", "glide_loss": "m/km"}


def fig_clock(L="2000", D="2285"):
    fs.apply(7)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.0), gridspec_kw=dict(hspace=0.62, wspace=0.12))
    cons = {qn: {t: contrast(nv.CLOCK, L, t, qn, (L, "yardstick", yk, qn)) for t, yk in (("high", "HM-LL"), ("low", "LM-LL"))} for qn, _ in CLOCK_PANELS}
    ok = {qn: all(c[1] for c in cons[qn].values()) for qn in cons}
    scale = {(qn, t): (100.0 / cons[qn][t][0] if ok[qn] else 1.0) for qn in cons for t in ("high", "low")}
    # the axis of the fraction panels follows the high-mountain bands (the low mountains are thin and are cut at the edge)
    hm = [max(abs(b) for b in q(J(nv.CLOCK, L, "high", D, "real", "w", qn, "diff"), scale[(qn, "high")])[1:]) for qn in cons if ok[qn]]
    lim = max(40.0, float(np.ceil(max(hm) / 20.0) * 20.0)) if hm else 40.0
    drawn_near = False
    for ax, (qn, title) in zip(axes.flat, CLOCK_PANELS):
        ax.axvline(0, color=fs.GUIDE, lw=0.7, zorder=0)
        if ok[qn]:
            ax.axvspan(-10, 10, color=GREY_BAND, zorder=0, lw=0)
            ax.set_xlim(-lim, lim)
        for r, t in enumerate(("high", "low")):
            sc = scale[(qn, t)]
            y = -r * 1.2
            v, lo, hi = q(J(nv.CLOCK, L, t, D, "real", "w", qn, "diff"), sc)
            dot(ax, y + 0.12, v, lo, hi, GA, "o", True, clip=lim if ok[qn] else None)
            cell = J(nv.CLOCK, L, t, D, "near")
            if cell and cell["counts"]["flights"] >= MIN_FLIGHTS:
                v, lo, hi = q(cell["w"][qn]["diff"], sc)
                dot(ax, y - 0.2, v, lo, hi, PA, "s", False, clip=lim if ok[qn] else None)
                drawn_near = True
        ax.set_ylim(-1.9, 0.7)
        ax.set_yticks([0, -1.2])
        ax.set_yticklabels(["high\nmountains", "low\nmountains"] if ax in (axes[0, 0], axes[1, 0]) else [], fontsize=6.4, linespacing=0.95)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.set_title(title + ("" if ok[qn] else "\nraw units: no relief contrast"), fontsize=6.9, fontweight="bold" if ok[qn] else "normal", loc="left", linespacing=1.0, color="black" if ok[qn] else "#8c2f0f")
        ax.set_xlabel("% of the relief contrast" if ok[qn] else UNIT[qn], fontsize=6.5)
        ax.tick_params(axis="x", labelsize=6.4)
    handles = [plt.Line2D([], [], color=GA, marker="o", ms=4.2, lw=1.3, label="group vs alone (G" + MINUS + "A), past-only label"),
               plt.Rectangle((0, 0), 1, 1, color=GREY_BAND, label="$\\pm$10% of the relief contrast")]
    if drawn_near:
        handles.insert(1, plt.Line2D([], [], color=PA, marker="s", mfc="white", ms=4.2, lw=1.3, label="near miss vs alone (P" + MINUS + "A)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, 0.0))
    bound = int(np.ceil(max(hm) / 10.0) * 10) if hm else 0
    fig.suptitle(f"No clock quantity moves detectably with a past-only group label; in high mountains the bounds stay within {bound}% of the relief contrast", fontsize=7.6, fontweight="bold", x=0.01, ha="left", y=0.995)
    near_note = "" if drawn_near else f" No near-miss cell has {MIN_FLIGHTS} flights at this $D$, so none is drawn."
    fig.text(0.01, 0.075, f"$L$ = {L} s, $D$ = $\\tau^*$ = 38.1 min, 95% bands, weighted; an arrow marks a band cut at the edge.{near_note}", fontsize=5.8, color="0.3", ha="left", va="bottom")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.87, bottom=0.2)
    save(fig, "F_v2_clock")


def main():
    fig_source()
    fig_lead("high", "F_v2_lead")
    fig_lead("low", "F_v2_lead_LM")
    fig_thermal()
    fig_clock()


if __name__ == "__main__":
    main()
