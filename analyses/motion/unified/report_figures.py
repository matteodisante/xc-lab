"""Figures of the report report/unified_model.tex, rebuilt from the stored outputs (one PDF each, in report/figures/, text width 6.3 in).

    common/memguard.sh 3 uv run python -m analyses.motion.unified.report_figures [name ...]     (no name: all figures)

  tracks      real open flights of the coarse routes of the turn-back cache (Alps: one per declared type; plain: one), with the scored turn points of the
              best course (squares) and the detected turn-backs (crosses). Rule of the choice (deterministic): among the flights of the type with a coarse
              route (L_c > 0), keep those whose number of turn-backs equals the median of the type (rounded down); of those take the one whose route
              length L_c is closest to the median L_c of the flights of the type (ties: smallest flight_id). Plain: the type with most flights (3 pts).
  turnbacks   (a) turn-back rate per 100 km, data with the 90% band over pilots and model M4; (b) position u/L of the turn-backs, data and model M4.
  cohort_C    cohort direction memory C(u) of the classes of the piece length, data, analytic M3 and M4 (M3 recomputed from the fit and cached in out/cohort_C_M3.json).
  ladder      the fact x model grid, M0 to M4 (compare_ladder.fig_ladder without M4_b0 and M5).
  alpha       alpha*_flight(tau), data with its band and kinetic MC M1 to M4.
  levels      alpha*_flight: kinetic MC M3 (band) and M4, data, telegraph and isotropic drift-diffusion (telegraph.draw, M3 parameters).
  fit_v4      Appendix: cohort C of the Alps, classes 80-160 and 160-320 km: data, v3 M4 and the v4 fit (p grows with the flight length).

Population order everywhere: Alps, Pyrenees, hill, plain.
"""

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from analyses.motion import figstyle as fs
from analyses.motion.unified import compare_ladder as cl
from analyses.motion.unified import run_turnbacks as rt
from analyses.motion.unified import turnbacks as tb

HERE = Path(__file__).parent
OUT = HERE / "out"
FIG = HERE / "report" / "figures"
MC = OUT / "mc_v3"
POPS = ["alps", "pyrenees", "hill", "plain"]
NAME = {"alps": "Alps", "pyrenees": "Pyrenees", "hill": "hill", "plain": "plain"}
POP_COLOR = {"alps": "#332288", "pyrenees": "#999933", "hill": "#44AA99", "plain": "#AA4499"}
MCOL = cl.COLOR  # M1 ... M5
TYPE_LABEL = {0: "Free distance (no turn point)", 1: "1 turn point", 2: "2 turn points", 3: "3 turn points"}
LETTERS = "abcdefghijkl"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf", flush=True)


def jload(p):
    return json.loads(Path(p).read_text())


# --- 1. tracks -------------------------------------------------------------------------------------------------------------------------

def choose_flights(fl):
    """The typical flights of the rule of the docstring: list of (label, row of fl)."""
    fl = fl[fl["L_c"] > 0]
    picks = []
    for pop, K in [("alps", 0), ("alps", 1), ("alps", 2), ("alps", 3), ("plain", None)]:
        d = fl[fl["population"] == pop]
        if K is None:
            K = int(d["K"][d["K"] >= 0].value_counts().idxmax())
        d = d[d["K"] == K]
        target = int(np.floor(d["n_tb"].median()))
        e = d[d["n_tb"] == target]
        med = d["L_c"].median()
        e = e.assign(gap=(e["L_c"] - med).abs()).sort_values(["gap", "flight_id"])
        picks.append((pop, K, int(e.index[0]), float(med), target))
    return picks


def chunk_index():
    """For the rows of load_all (chunks in sorted order): (chunk file, local index) of every flight row."""
    rows = []
    for f in sorted(glob.glob(str(rt.CACHE / "chunk_*.npz"))):
        n = len(np.load(f)["i"])
        rows += [(f, j) for j in range(n)]
    return rows


def read_track(f, j):
    z = np.load(f)
    nc, nt = z["n_coarse"], z["n_tb"]
    a, b = int(nc[:j].sum()), int(nc[: j + 1].sum())
    c, d = int(nt[:j].sum()), int(nt[: j + 1].sum())
    s, x, y = z["cs"][a:b].astype(float), z["cx"][a:b].astype(float), z["cy"][a:b].astype(float)
    return s, x, y, z["tb_s"][c:d].astype(float), z["tb_ang"][c:d].astype(float)


def fig_tracks():
    fl, _ = rt.load_all()
    picks = choose_flights(fl)
    index = chunk_index()
    fs.apply(7)
    fig, axes = plt.subplots(2, 3, figsize=(fs.TEXT_WIDTH_IN, 4.5))
    info = []
    for ax, (pop, K, row, med, target), let in zip(axes.ravel(), picks, LETTERS):
        r = fl.loc[row]
        s, x, y, ts, ang = read_track(*index[row])
        x, y = (x - x[0]) / 1e3, (y - y[0]) / 1e3
        ax.plot(x, y, color="k", lw=0.7, zorder=1)
        ax.plot(x[0], y[0], "o", ms=5, mfc="w", mec="k", mew=1.0, zorder=3)
        ax.plot(x[-1], y[-1], "^", ms=5.5, mfc="k", mec="k", zorder=3)
        if K >= 1:
            course = tb.best_course(np.column_stack([x, y]), K)
            ax.plot(x[course], y[course], "s", ms=5, mfc="#E69F00", mec="k", mew=0.5, zorder=4)
        if len(ts):
            ax.plot(np.interp(ts, s, x), np.interp(ts, s, y), "x", ms=6, mew=1.4, color="#D55E00", zorder=5)
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        mx, my = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
        h = 0.55 * max(x.max() - x.min(), y.max() - y.min()) + 1.0
        ax.set_xlim(mx - h, mx + h)
        ax.set_ylim(my - h, my + h)
        ax.set_aspect("equal")
        who = f"Alps, {TYPE_LABEL[K].lower()}" if pop == "alps" else f"plain, {TYPE_LABEL[K].lower()}"
        who = who[0].upper() + who[1:]
        ax.set_title(f"{who}\nL = {r['L_c'] / 1e3:.0f} km, {int(r['n_tb'])} turn-back{'s' if r['n_tb'] != 1 else ''}", fontsize=6.5)
        ax.set_xlabel("east (km)")
        ax.set_ylabel("north (km)")
        fs.letter(ax, let, x=-0.3, y=1.12)
        info.append((r["flight_id"], pop, K, r["L_c"] / 1e3, int(r["n_tb"]), med / 1e3, target))
    leg = axes[1, 2]
    leg.axis("off")
    leg.legend(handles=[Line2D([], [], color="k", lw=0.7, label="flight (coarse route)"),
                        Line2D([], [], marker="o", ls="", mfc="w", mec="k", ms=5, label="start"),
                        Line2D([], [], marker="^", ls="", mfc="k", mec="k", ms=5.5, label="end"),
                        Line2D([], [], marker="s", ls="", mfc="#E69F00", mec="k", mew=0.5, ms=5, label="turn points of the\nbest course"),
                        Line2D([], [], marker="x", ls="", color="#D55E00", mew=1.4, ms=6, label="detected turn-backs")],
               loc="center", frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "tracks")
    for i in info:
        print("  flight", i[0], i[1], "K", i[2], f"L {i[3]:.1f} km", "turn-backs", i[4], f"(type median L {i[5]:.1f} km, turn-backs {i[6]})")


# --- 2. turn-backs ---------------------------------------------------------------------------------------------------------------------

def fig_turnbacks():
    tbj = jload(OUT / "turnbacks.json")
    fs.apply(7)
    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.5), gridspec_kw={"width_ratios": [1, 1.25]})
    for i, pop in enumerate(POPS):
        r = tbj["rate"][f"{pop}/all"]
        lo, hi = r["band90"]
        a.errorbar(i, r["per_100km"], [[r["per_100km"] - lo], [hi - r["per_100km"]]], fmt="o", color="k", ms=4, capsize=2, lw=1)
        m = jload(MC / f"{pop}_M4.json")["turnbacks"]["all"]["per_100km"]
        a.plot(i, m, "o", ms=6, mfc="w", mec=MCOL["M4"], mew=1.3)
    a.set_xticks(range(4), [NAME[p] for p in POPS])
    a.set_xlim(-0.5, 3.5)
    a.set_ylim(0, None)
    a.set_ylabel("turn-backs per 100 km of route")
    a.legend(handles=[Line2D([], [], marker="o", ls="-", color="k", ms=4, label="data (90% band)"),
                      Line2D([], [], marker="o", ls="", mfc="w", mec=MCOL["M4"], mew=1.3, ms=6, label="model M4")], frameon=False, loc="upper right")
    fs.letter(a, "a", x=-0.2)
    edges = np.linspace(0, 1, 21)
    for pop in ("alps", "pyrenees"):
        h = np.array(tbj["position"][f"{pop}/all"]["hist"], float)
        hm = np.array(jload(MC / f"{pop}_M4.json")["turnbacks"]["all"]["hist_u"], float)
        b.step(edges, np.r_[h, h[-1]] / h.sum() * 20, where="post", color=POP_COLOR[pop], lw=fs.LW, label=f"{NAME[pop]}, data")
        b.step(edges, np.r_[hm, hm[-1]] / hm.sum() * 20, where="post", color=POP_COLOR[pop], lw=fs.LW, ls="--", label=f"{NAME[pop]}, model M4")
    b.axhline(1, color=fs.GUIDE, lw=0.5)
    b.set_xlabel("position along the flight, u / L")
    b.set_ylabel("density of turn-backs")
    b.set_ylim(0, 2.2)
    b.legend(frameon=False, fontsize=6, loc="upper center", ncol=2)
    fs.letter(b, "b", x=-0.14)
    fig.tight_layout()
    save(fig, "turnbacks")


# --- 3. cohort C -----------------------------------------------------------------------------------------------------------------------

M3_CACHE = OUT / "cohort_C_M3.json"
CLASSES = ("40-80", "80-160", "160-320")


def m3_cohort():
    """Analytic cohort C of M3 (fit_route_v3.Population3.model at the M3 parameters of fits_v3.json ladder), cached: {pop: {class: C}}."""
    if M3_CACHE.exists():
        return jload(M3_CACHE)
    import gc

    from analyses.motion.lowland import cohort_memory as cm
    from analyses.motion.unified import fit_route as fr
    from analyses.motion.unified import fit_route_v3 as f3

    fits = jload(OUT / "fits_v3.json")
    frac = f3.load_fractions()
    out = {}
    for mode in ("lowland", "mountain"):
        todo = [p for p in POPS if cm.POPULATIONS[p] == mode]
        fid, piece, rng, L, numer, cnt = f3.load3(mode)
        built = [f3.Population3(n, fid, piece, rng, L, numer, cnt, frac, fits["route"]["m_psi"]) for n in todo]
        del fid, piece, rng, L, numer, cnt
        gc.collect()
        for pop in built:
            par = {k: (np.inf if v is None else v) for k, v in fits["ladder"]["M3"][pop.name]["par"].items()}
            one = pop.multiplicity()
            mod = pop.model(par, pop.weights(one))
            out[pop.name] = {c["key"]: m.tolist() for c, m in zip(pop.classes, mod)}
    M3_CACHE.write_text(json.dumps(out))
    return out


def fig_cohort():
    fits = jload(OUT / "fits_v3.json")["route"]["populations"]
    m3 = m3_cohort()
    fs.apply(7)
    fig, axes = plt.subplots(3, 4, figsize=(fs.TEXT_WIDTH_IN, 5.3), sharex=True, sharey=True)
    for j, pop in enumerate(POPS):
        for i, k in enumerate(CLASSES):
            ax = axes[i, j]
            c = fits[pop]["classes"].get(k)
            if c is None:
                ax.text(0.5, 0.5, "no flights\nin this class", ha="center", va="center", transform=ax.transAxes, color="0.5", fontsize=6)
                ax.set_xscale("log")
                ax.spines[["left", "bottom"]].set_visible(False)
                ax.tick_params(length=0, labelleft=False, labelbottom=False)
                if i == 0:
                    ax.set_title(NAME[pop])
                continue
            u = np.array(c["u_m"]) / 1e3
            ax.axhline(0, color=fs.GUIDE, lw=0.6)
            ax.plot(u, m3[pop][k], color=MCOL["M3"], lw=2.6, label="M3 (no turn-backs)")
            ax.plot(u, c["C_model"], color=MCOL["M4"], lw=0.9, label="M4 (with turn-backs)")
            ax.plot(u, c["C_data"], "o", color="k", ms=1.8, mew=0, label="data")
            ax.set_xscale("log")
            ax.set_ylim(-0.25, 1.02)
            if i == 0:
                ax.set_title(NAME[pop])
            if j == 0:
                ax.set_ylabel("C(u)")
            ax.text(0.04, 0.05, f"{k} km", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5)
    for j in range(4):
        # the lowest visible axis of each column carries the label
        last = max(i for i in range(3) if CLASSES[i] in fits[POPS[j]]["classes"])
        ax = axes[last, j]
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("lag u (km)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=7, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005))
    k = 0
    for i in range(3):
        for j in range(4):
            if CLASSES[i] in fits[POPS[j]]["classes"]:
                fs.letter(axes[i, j], LETTERS[k], x=-0.2 if j else -0.34, y=1.02)
                k += 1
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "cohort_C")
    for pop in POPS:
        for k in CLASSES[1:]:
            c = fits[pop]["classes"].get(k)
            if c:
                print("  min C", pop, k, "data", round(min(c["C_data"]), 3), "M3", round(min(m3[pop][k]), 3), "M4", round(min(c["C_model"]), 3))


# --- 4. ladder -------------------------------------------------------------------------------------------------------------------------

FACT_WORDS = {"F1": "alpha* from 1 to 10 min", "F2": "exponent H of the flight", "F3": "alpha* beyond 1 h", "F4": "cohort memory C(u), lobe",
              "F5": "turn-back rate", "F6": "turn-back position u/L", "F7": "pooled memory C(u)"}
LADDER_MODELS = ("M0", "M1", "M2", "M3", "M4")


def fig_ladder():
    res = jload(MC / "ladder.json")["facts"]
    fs.apply(7)
    fig, axes = plt.subplots(1, 4, figsize=(fs.TEXT_WIDTH_IN, 2.7), sharey=True)
    nf = len(cl.FACTS)
    for ax, pop, let in zip(axes, POPS, LETTERS):
        for i, f in enumerate(cl.FACTS):
            for j, m in enumerate(LADDER_MODELS):
                ok = res[pop][m][f]["pass"]
                ax.add_patch(Rectangle((j, nf - 1 - i), 0.92, 0.92, color="#2ca02c" if ok else "#D9D9D9", lw=0))
        ax.set_xlim(0, len(LADDER_MODELS))
        ax.set_ylim(0, nf)
        ax.set_xticks(np.arange(len(LADDER_MODELS)) + 0.46, LADDER_MODELS)
        ax.set_title(NAME[pop])
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
        fs.letter(ax, let, x=-0.05)
    axes[0].set_yticks(np.arange(nf) + 0.46, [FACT_WORDS[f].replace("alpha*", r"$\alpha^*$") for f in reversed(cl.FACTS)])
    fig.legend(handles=[Patch(color="#2ca02c", label="within tolerance"), Patch(color="#D9D9D9", label="not reproduced")], loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.6, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "ladder")


# --- 5. alpha --------------------------------------------------------------------------------------------------------------------------

MODEL_WORDS = {"M1": "M1 clock", "M2": "M2 + detours", "M3": "M3 + course wander", "M4": "M4 + turn-backs"}


def data_chain(pop):
    return jload(cl.DEC / cl.MODE[pop] / pop / "decomposition.json")["chain"]


def fig_alpha():
    fs.apply(7)
    fig, axes = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 4.6), sharex=True, sharey=True)
    for ax, pop, let in zip(axes.ravel(), POPS, LETTERS):
        d = data_chain(pop)
        lag = np.array(d["lags"])
        a = d["alpha"]["flight"]
        ax.fill_between(lag, *a["band"], color="k", alpha=0.2, lw=0)
        ax.plot(lag, a["value"], color="k", lw=fs.LW, label="data")
        for m in ("M1", "M2", "M3", "M4"):
            r = jload(MC / f"{pop}_{m}.json")["chain"]
            ax.plot(r["lags"], r["alpha"]["flight"]["value"], color=MCOL[m], lw=fs.LW, ls="--", label=MODEL_WORDS[m])
        ax.axhline(0.5, color=fs.GUIDE, lw=0.6)
        ax.axvline(60, color=fs.GUIDE, lw=0.5, ls=":")
        ax.set_xscale("log")
        ax.set_title(NAME[pop])
        ax.set_ylim(0.2, 1.05)
        fs.letter(ax, let)
    for ax in axes[1]:
        ax.set_xlabel(r"lag $\tau$ (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\alpha^*_{\rm flight}(\tau)$")
    axes[1, 1].legend(frameon=True, facecolor="w", edgecolor="none", framealpha=1, fontsize=6, loc="lower left")
    fig.tight_layout()
    save(fig, "alpha")


# --- 6. levels -------------------------------------------------------------------------------------------------------------------------

def fig_levels():
    tel = jload(OUT / "telegraph" / "telegraph_v3.json")["models"]["M3"]
    fs.apply(7)
    fig, axes = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 4.6), sharex=True, sharey=True)
    for ax, pop, let in zip(axes.ravel(), POPS, LETTERS):
        t = tel[pop]
        d = data_chain(pop)
        lag = np.array(d["lags"])
        ax.plot(lag, d["alpha"]["flight"]["value"], color="k", lw=fs.LW, label="data")
        m3 = jload(MC / f"{pop}_M3.json")["chain"]
        m4 = jload(MC / f"{pop}_M4.json")["chain"]
        ax.fill_between(m3["lags"], *m3["alpha"]["flight"]["band"], color=MCOL["M3"], alpha=0.25, lw=0)
        ax.plot(m3["lags"], m3["alpha"]["flight"]["value"], color=MCOL["M3"], lw=fs.LW, label="kinetic MC, M3")
        ax.plot(m4["lags"], m4["alpha"]["flight"]["value"], color=MCOL["M4"], lw=fs.LW, label="kinetic MC, M4")
        for lvl, ls, col, lab in (("telegraph", "--", "#0072B2", "telegraph (M3 parameters)"), ("drift_diffusion", "-.", "#009E73", "isotropic drift-diffusion")):
            rec = t["levels"][lvl]["flight"]["alpha_mc_lags"]["M3"]
            lg, a = np.array(rec["lags"]), np.array(rec["alpha"])
            if lvl == "telegraph":
                ok = lg >= t["assumption_lag_min_telegraph_s"]
            else:
                ok = lg >= t["assumption_lag_min_drift_diffusion_s"]
            ax.plot(lg[ok], a[ok], ls, color=col, lw=fs.LW + 0.2, label=lab)
        ax.axhline(0.5, color=fs.GUIDE, lw=0.6)
        ax.set_xscale("log")
        ax.set_title(NAME[pop])
        ax.set_ylim(0.3, 1.05)
        fs.letter(ax, let)
    for ax in axes[1]:
        ax.set_xlabel(r"lag $\tau$ (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\alpha^*_{\rm flight}(\tau)$")
    axes[1, 1].legend(frameon=True, facecolor="w", edgecolor="none", framealpha=1, fontsize=6, loc="lower left")
    fig.tight_layout()
    save(fig, "levels")


# --- 7. fit v4 -------------------------------------------------------------------------------------------------------------------------

def fig_fit_v4():
    v3 = jload(OUT / "fits_v3.json")["route"]["populations"]["alps"]["classes"]
    f4 = jload(OUT / "fits_v4.json")["populations"]["alps"]
    best = f4[f4["best"]]
    fs.apply(7)
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN, 2.5), sharey=True)
    for ax, k, let in zip(axes, ("80-160", "160-320"), LETTERS):
        c3, c4 = v3[k], best["classes"][k]
        u = np.array(c4["u_m"]) / 1e3
        ax.axhline(0, color=fs.GUIDE, lw=0.6)
        ax.plot(u, c3["C_model"], color=MCOL["M4"], lw=fs.LW, label="M4 (constant turn-back probability)")
        ax.plot(u, c4["C_model"], color=MCOL["M5"], lw=fs.LW, ls="--", label="M5 (probability grows with flight length)")
        ax.plot(u, c4["C_data"], "o", color="k", ms=2, mew=0, label="data")
        ax.set_xscale("log")
        ax.set_title(f"Alps, pieces of {k} km")
        ax.set_xlabel("lag u (km)")
        fs.letter(ax, let, x=-0.2 if let == "b" else -0.2)
    axes[0].set_ylabel("C(u)")
    axes[0].legend(frameon=False, fontsize=5.5, loc="lower left")
    fig.tight_layout()
    save(fig, "fit_v4")
    print("  minimum of C (80-160, 160-320): data", [round(min(v3[k]["C_data"]), 3) for k in ("80-160", "160-320")], "M4",
          [round(min(v3[k]["C_model"]), 3) for k in ("80-160", "160-320")], "M5", [round(min(best["classes"][k]["C_model"]), 3) for k in ("80-160", "160-320")])


FIGURES = {"tracks": fig_tracks, "turnbacks": fig_turnbacks, "cohort_C": fig_cohort, "ladder": fig_ladder, "alpha": fig_alpha, "levels": fig_levels, "fit_v4": fig_fit_v4}


def main(names):
    for n in names or FIGURES:
        FIGURES[n]()


if __name__ == "__main__":
    main(sys.argv[1:])
