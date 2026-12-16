"""Didactic figures of the FINAL minimal walk (K4-loiter), same flights and seeds, no recalibration.

1. Build-up ladder, one piece added per step, every other value at the final one:
   B0 clock only (glide / break with ground speeds v_g, v_b, fixed course, no wiggle, no flips, no wind, no home)
   B1 + wiggle (final kappa, l_d)   B2 + flips (final lambda)   B3 + wind (air speeds + drift; = rung K4-nohome)   B4 + way home (= final model K4-loiter).
   Figures step_B0 ... step_B4 (data band, previous step grey dashed, this step red) and target (data only).
2. Classes open / between / returned (rho > 0.8 / 0.2-0.8 / < 0.2): alpha*(tau) of the final model with a 90% bootstrap band against the data of
   opening_decomposition_dep3km_freeze/<terrain>_<class>.json; figure classes; flights per class, sim vs data.
3. Heading memory C(u) of the open flights, final model against the data (90% band of relief80dep_opening_legs.json), calibration points at 1 and 10 km marked.
4. out/minimal/didactic/didactic.json with every number.

Stages (run from the repo root, MOTION_POPULATION=relief80 PYTHONPATH=.):
    common/memguard.sh 8 .venv/bin/python -m analyses.motion.model.minimal.didactic --stage sim --workers 7      # rungs B0, B1, B2 (B3 = K4-nohome, B4 = K4-loiter come from round 5)
    common/memguard.sh 4 .venv/bin/python -m analyses.motion.model.minimal.didactic --stage analysis
    common/memguard.sh 3 .venv/bin/python -m analyses.motion.model.minimal.didactic --stage figure
"""

import argparse
import json
import os
import resource
import sys
import time
from multiprocessing import get_context

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

from analyses.motion.decomposition import aggregate as agg
from analyses.motion.decomposition import objects as ob
from analyses.motion.model import estimate as es
from analyses.motion.model import ladder as ld
from analyses.motion.model.minimal import minimal as mm
from analyses.motion.model.minimal import minimal_r5 as m5
from analyses.motion.unified import relief80_legs as rl

G = mm.G
TERR = mm.TERR
OUT = mm.OUT / "didactic"
KAPPA_INF = 1.0e6  # wiggle std 1 / sqrt(kappa) = 1e-3 rad: a fixed course
CLASSES = ("open", "between", "returned")
CLASS_DIR = mm.DATA_OPEN
LEGS = mm.OUT_BACK.parent / "relief80dep_opening_legs.json"
MIN_CLASS = 20  # simulated flights a lag must keep in a class cell
BOOT = 200
RED = "#b0303a"
# step name: (rung directory in the cache, label, what is added)
STEPS = {"B0": ("B0", "clock only"), "B1": ("B1", "+ wiggle"), "B2": ("B2", "+ turn-backs"), "B3": ("K4-nohome", "+ wind"), "B4": ("K4-loiter", "+ way home (final)")}
# rung: (parameter family, home mode (-1: none, 1: loiter), wind)
NEW_RUNGS = {"B0": ("B0", -1, 0), "B1": ("B1", -1, 0), "B2": ("K4", -1, 0)}


def add_families():
    """B0: no wiggle (kappa huge), no flips; B1: final kappa, no flips; B2 and later use the final family K4 (kappa, lambda)."""
    fin = G["par5"]["K4"]
    G["par5"]["B0"] = {c: {"kappa": KAPPA_INF, "ld": fin[c]["ld"], "lam": 0.0} for c in TERR}
    G["par5"]["B1"] = {c: {"kappa": fin[c]["kappa"], "ld": fin[c]["ld"], "lam": 0.0} for c in TERR}
    m5.RUNG5.update(NEW_RUNGS)


def stage_sim(workers):
    cache, pop = m5.setup()
    add_families()
    sub = ld.subsample(pop, mm.FRAC)
    rungs = list(NEW_RUNGS)
    jobs = [(r, k, sub[a:a + mm.BATCH]) for r in rungs for k, a in enumerate(range(0, len(sub), mm.BATCH))]
    jobs = [j for j in jobs if not (cache / "sim" / j[0] / f"chunk_{j[1]:05d}.npz").exists()]
    print(f"{len(sub)} flights, rungs {rungs}, {len(jobs)} chunks to do", flush=True)
    m5.kmc4(1, 1000.0, 10.0, 2.0, 3.0, 1.0, 0.01, np.nan, G["clock_exp"]["LL"][0], G["clock_exp"]["LL"][1], 0.1, 3.0, 0.0, 0.0, False)
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(m5.sim_chunk5, jobs), 1):
            if n % 20 == 0 or n == len(jobs):
                print(f"sim [{n}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------------------ data
def class_data(code, cls):
    """{lags, alpha, lo, hi} (finite entries only) and the flight count of the data of a terrain and class."""
    z = json.loads((mm.DATA_OPEN / f"{mm.TERR_DIR[code]}_{cls}.json").read_text())
    a = z["chain"]["alpha"]["flight"]
    lags, v, lo, hi = (np.array(x, float) for x in (z["chain"]["lags"], a["value"], a["band"][0], a["band"][1]))
    ok = np.isfinite(v) & np.isfinite(lo) & np.isfinite(hi)
    return {"lags": lags[ok], "alpha": v[ok], "lo": lo[ok], "hi": hi[ok], "flights": int(z["counts"]["flights"]), "file": str(mm.DATA_OPEN / f"{mm.TERR_DIR[code]}_{cls}.json")}


def compare(lags, a, d):
    """mm.compare on the lags where both curves have a value; None if fewer than 3."""
    ok = np.isfinite(a)
    lg, aa = lags[ok], a[ok]
    have = set(lg.tolist())
    if sum(1 for t in d["lags"] if t in have and mm.TAU_MIN <= t <= mm.LAG_HI) < 3:
        return None
    return mm.compare(lg, aa, d)


def boot_class(rung, min_f, masks):
    """{cell: {lags, alpha, lo, hi}} for the cells {name: (terrain index, function(cls) -> mask)}: alpha*(tau) of the flights of the terrain resampled with replacement (BOOT draws), 5-95 percentile
    (as minimal_r5.bootstrap_band, with the class as the cell)."""
    cache = mm.cache_dir()
    zs = [np.load(f) for f in sorted((cache / "sim" / rung).glob("chunk_?????.npz"))]
    fi, ti, cls = (np.concatenate([z[k] for z in zs]) for k in ("fi", "ti", "cls"))
    pf, pn, ps, pT = (np.concatenate([z[k] for z in zs]) for k in ("pf", "pn", "ps", "pT"))
    K, NO = len(es.LAGS), es.NOBJ
    out = {}
    for t, c in enumerate(TERR):
        sel = np.flatnonzero((ti == t) & (cls >= 0))
        fl = fi[sel]
        pos = {int(f): j for j, f in enumerate(fl)}
        keep = np.array([int(f) in pos for f in pf])
        cell = np.array([pos[int(f)] for f in pf[keep]])
        chunk = {"flight_id": pf[keep], "n": pn[keep], "sum2": ps[keep], "T": pT[keep]}
        M, _, _, _, _ = agg.stream([chunk], cell, np.empty(0, int), np.inf, agg.SUPPORT, len(fl), n_objects=NO, load=lambda f: f)
        okp = (pn[keep] > 0) & (pT[keep][:, None] >= es.LAGS / agg.SUPPORT)
        Fl = np.zeros((len(fl), K))
        np.add.at(Fl, cell, okp)
        rng = np.random.default_rng(np.random.SeedSequence([mm.SEED0, 92, t]))
        W = rng.multinomial(len(fl), np.full(len(fl), 1.0 / len(fl)), size=BOOT).astype(np.float64)
        for name, fn in masks.items():
            mask = fn(cls[sel]).astype(float)
            rows = np.vstack([mask @ M, (W * mask) @ M])
            logs = agg.chain(rows, mask @ Fl, min_f, NO)
            al = agg.alpha_of(logs)[:, :, ob.OBJECTS.index("flight")]
            lo, hi = np.nanpercentile(al[1:], [5, 95], axis=0)
            out[f"{c}/{name}"] = {"lags": es.LAGS[:logs.shape[1]].tolist(), "alpha": al[0].tolist(), "lo": lo.tolist(), "hi": hi.tolist(), "n_flights": int(mask.sum())}
    return out


def clean(v):
    return [None if not np.isfinite(x) else float(x) for x in v]


def heading_curve(rung):
    """{code: {u_m, C, flights}} of the simulated open flights (flight vectors summed over the chunks)."""
    cache = mm.cache_dir()
    zs = [np.load(f) for f in sorted((cache / "sim" / rung).glob("chunk_?????.npz"))]
    V = sum(z["V"] for z in zs)
    rl._STATE["minf"] = 100
    out = {}
    for t, c in enumerate(TERR):
        v = V[es.cell(t, 0)]
        d = rl.safe(rl.decomp_summary, np.vstack([v, v, v]), True)
        out[c] = {"u_m": d["u_m"], "C": d["curves"]["C_all"]["value"], "flights": d["flights"]}
    return out


def stage_analysis():
    cache = mm.cache_dir()
    min_f = int(round(agg.MIN_FLIGHTS * mm.FRAC))
    res = {"definition": __doc__.split("\n\n")[0], "tau_min_s": mm.TAU_MIN, "lag_max_s": mm.LAG_HI, "min_flights_per_lag_cells": min_f, "min_flights_per_lag_classes": MIN_CLASS,
           "steps": {}, "classes": {}, "class_share": {}, "memory": {}, "data": {}}
    data = {(c, w): mm.data_curve(c, w) for c in TERR for w in ("all", "open")}
    for (c, w), d in data.items():
        res["data"][f"{c}/{w}"] = {"lags": d["lags"].tolist(), "alpha": d["alpha"].tolist(), "lo": d["lo"].tolist(), "hi": d["hi"].tolist(), "file": d["file"]}
    for step, (rung, lab) in STEPS.items():
        r = mm.read_rung(cache, rung)
        res["steps"][step] = {"rung": rung, "label": lab, "flights": int(r["cnt"].sum()), "cells": {}}
        for t, c in enumerate(TERR):
            for w, rows in (("all", [es.cell(t, 0), es.cell(t, 1), es.cell(t, 2)]), ("open", [es.cell(t, 0)])):
                lags, a = mm.alpha_flight(r["M"], r["F"], rows, min_f)
                res["steps"][step]["cells"][f"{c}/{w}"] = {"lags": lags.tolist(), "alpha": clean(a), "vs_data": mm.compare(lags, a, data[(c, w)])}
    # classes of the final model
    r = mm.read_rung(cache, "K4-loiter")
    band = boot_class("K4-loiter", MIN_CLASS, {k: (lambda cl, i=i: cl == i) for i, k in enumerate(CLASSES)})
    for t, c in enumerate(TERR):
        n_sim = np.array([int((r["cls"][r["ti"] == t] == i).sum()) for i in range(3)])
        dd = {k: class_data(c, k) for k in CLASSES}
        n_dat = np.array([dd[k]["flights"] for k in CLASSES])
        res["class_share"][c] = {"classes": list(CLASSES), "sim_flights": n_sim.tolist(), "sim_share": (n_sim / n_sim.sum()).tolist(), "data_flights": n_dat.tolist(), "data_share": (n_dat / n_dat.sum()).tolist()}
        for i, k in enumerate(CLASSES):
            lags, a = mm.alpha_flight(r["M"], r["F"], [es.cell(t, i)], MIN_CLASS)
            d = dd[k]
            res["classes"][f"{c}/{k}"] = {"lags": lags.tolist(), "alpha": clean(a), "band": band[f"{c}/{k}"], "data": {x: d[x].tolist() for x in ("lags", "alpha", "lo", "hi")}, "data_flights": d["flights"],
                                          "sim_flights": int(n_sim[i]), "vs_data": compare(lags, a, d), "data_file": d["file"]}
    # heading memory
    sim = heading_curve("K4-loiter")
    legs = json.loads(LEGS.read_text())["groups"]
    tg = m5.m4.data_c()
    for c in TERR:
        g = legs[f"{mm.TERR_LONG[c]}/open"]["decomp_flight"]
        cv = g["curves"]["C_all"]
        interp = lambda u, km: float(np.interp(km * 1e3, u, sim[c]["C"])) if km * 1e3 <= u[-1] else None
        res["memory"][c] = {"data": {"u_m": g["u_m"], "C": cv["value"], "lo": cv["band"][0], "hi": cv["band"][1], "flights": g["flights"][0], "file": str(LEGS)}, "sim": sim[c],
                            "calibration_target": {k: tg[c][k] for k in ("1.0", "10.0")}, "sim_at_km": {k: interp(sim[c]["u_m"], float(k)) for k in ("1", "3", "10", "20")},
                            "data_at_km": {k: {"value": g["at_km"]["C_all"][k]["value"], "band": g["at_km"]["C_all"][k]["band"]} for k in ("3", "10", "20")}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "didactic.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------ figures
def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 10, "axes.linewidth": 0.8,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.6})
    return plt


def _tcol():
    from common import palette as pal

    return (pal.TERRAIN["lowland"], pal.TERRAIN["low"], pal.TERRAIN["high"])


LW = 1.6
TITLES = {"LL": "lowland", "LM": "low mts", "HM": "high mts"}


def _axes(plt, nrow, wh_cm, ylim=(0.0, 1.05), yticks=(0, 0.5, 1)):
    """nrow x 3 panels of a figure of wh_cm = (width, height) in cm, semilog-x from 300 s, ticks y 0 / 0.5 / 1 (or yticks), x 10^3 / 10^4."""
    fig, axs = plt.subplots(nrow, 3, figsize=(wh_cm[0] / 2.54, wh_cm[1] / 2.54), sharex=True, sharey=True)
    for ax in axs.ravel():
        ax.set_xscale("log")
        ax.set_xlim(300, 3e4)
        ax.set_ylim(*ylim)
        ax.set_xticks([1e3, 1e4])
        ax.set_yticks(list(yticks))
        ax.set_yticklabels([f"{v:g}" for v in yticks])
        ax.minorticks_off()
        ax.grid(alpha=0.25)
    return fig, axs


def _data_band(ax, d, col, label="data"):
    ax.fill_between(d["lags"], d["lo"], d["hi"], color=col, alpha=0.35, lw=0, label=label)
    ax.plot(d["lags"], d["alpha"], color=col, lw=LW)


def _finish(fig, plt, name, bottom=0.1, **kw):
    h, lab = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, handlelength=1.3, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.1)
    fig.tight_layout(rect=(0, bottom, 1, 1), h_pad=0.5, w_pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def _label(axs, nrow, labels, short_titles=False, star=True):
    for j, c in enumerate(TERR):
        axs[0, j].set_title(TITLES[c] if short_titles else mm.TERR_LONG[c])
        axs[nrow - 1, j].set_xlabel(r"$\tau$ (s)")
    for i, lab in enumerate(labels):
        axs[i, 0].set_ylabel((r"$\alpha^*$ " if star else "") + lab, labelpad=1)


def stage_figure():
    res = json.loads((OUT / "didactic.json").read_text())
    plt = _style()
    tcol = _tcol()
    names = list(STEPS)
    for k, step in enumerate(["target"] + names):
        target = step == "target"
        fig, axs = _axes(plt, 2, (12, 7) if target else (8.5, 7.8))
        for j, c in enumerate(TERR):
            for i, w in enumerate(("all", "open")):
                ax = axs[i, j]
                _data_band(ax, res["data"][f"{c}/{w}"], tcol[j])
                if not target:
                    if k > 1:
                        p = res["steps"][names[k - 2]]["cells"][f"{c}/{w}"]
                        ax.plot(p["lags"], [np.nan if v is None else v for v in p["alpha"]], color="0.45", ls="--", lw=LW, label="previous step")
                    s = res["steps"][step]["cells"][f"{c}/{w}"]
                    ax.plot(s["lags"], [np.nan if v is None else v for v in s["alpha"]], color=RED, lw=LW, label="this step")
        _label(axs, 2, ("all", "open"), short_titles=not target)
        _finish(fig, plt, "target" if target else f"step_{step}", bottom=0.09 if target else 0.12)
    # classes
    fig, axs = _axes(plt, 3, (8, 8.5), ylim=(-1.0, 1.05), yticks=(-1, 0, 1))
    for j, c in enumerate(TERR):
        for i, k in enumerate(CLASSES):
            ax = axs[i, j]
            z = res["classes"][f"{c}/{k}"]
            _data_band(ax, z["data"], tcol[j])
            b = z["band"]
            ax.fill_between(b["lags"], b["lo"], b["hi"], color=RED, alpha=0.25, lw=0)
            ax.plot(b["lags"], [np.nan if v is None else v for v in b["alpha"]], color=RED, lw=LW, label="final")
    _label(axs, 3, ("open", "between", "returned"), short_titles=True, star=False)
    _finish(fig, plt, "classes", bottom=0.08)
    # memory
    fig, axs = plt.subplots(1, 3, figsize=(13 / 2.54, 5 / 2.54), sharey=True)
    for j, c in enumerate(TERR):
        ax = axs[j]
        z = res["memory"][c]
        d = z["data"]
        u = np.array(d["u_m"]) / 1e3
        ax.fill_between(u, d["lo"], d["hi"], color=tcol[j], alpha=0.35, lw=0, label="data")
        ax.plot(u, d["C"], color=tcol[j], lw=LW)
        s = z["sim"]
        ax.plot(np.array(s["u_m"]) / 1e3, s["C"], color=RED, lw=LW, label="final")
        for km in ("1.0", "10.0"):
            ax.plot([float(km)], [z["calibration_target"][km]], marker="o", ms=4, mfc="none", mec="k", mew=1.0, ls="none", label="calibration points" if km == "1.0" else None)
        ax.set_xscale("log")
        ax.set_xlim(0.9, 60)
        ax.set_ylim(0.0, 1.05)
        ax.set_xticks([1, 10])
        ax.set_xticklabels(["1", "10"])
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.minorticks_off()
        ax.set_xlabel("u (km)")
        ax.set_title(mm.TERR_LONG[c])
        ax.grid(alpha=0.25)
    axs[0].set_ylabel("C(u)")
    _finish(fig, plt, "memory", bottom=0.14)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("sim", "analysis", "figure"))
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    {"sim": lambda: stage_sim(a.workers), "analysis": stage_analysis, "figure": stage_figure}[a.stage]()
    print(f"{a.stage} done, {time.time() - t0:.0f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
