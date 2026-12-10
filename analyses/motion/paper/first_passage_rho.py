"""First passage by opening class: share of flights that reach a distance r from the take-off before landing, per terrain x rho class (open, returned).

Same estimator and the same two-way bootstrap (pilots x days, 90% band) as `first_passage` of run_extra.py, on the whole relief80 flights (take-off to landing, no
departure cut: the question starts at the take-off). Classes are those of opening.py: open rho > 0.8, returned rho < 0.2 (rho = chord / dmax from opening_rho02_08.parquet);
the flights in between are left out. A returned flight reaches r only up to its d_max, so its curve ends where the flights come home: that is expected.

Stages (each skips what it has):
  times   first time the coarse route is at least r km from the take-off, for r in R_KM (3 ... 200 km), per flight of the cache -> out/first_passage_rho_T.parquet
  stats   plateau F_r(inf) and median time to r among the flights that reach it, per cell and r -> out/relief80_fpt_rho.json
  figure  figures/first_passage_rho.pdf / png

    common/memguard.sh 2 uv run python -m analyses.motion.paper.first_passage_rho [--stage times|stats|figure|all]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion import figstyle as fs
from analyses.motion.paper import extra_features as ef
from analyses.motion.paper import opening
from analyses.motion.paper import run_extra as rx
from analyses.motion.unified import relief80_common as rc
from common import palette

HERE = Path(__file__).parent
TIMES = HERE / "out" / "first_passage_rho_T.parquet"
OUT = fz.out("relief80_fpt_rho.json")
FIGURES = fz.FIGURES
R_KM = (3, 5, 10, 20, 30, 50, 75, 100, 150, 200)
CLASSES = ("open", "returned")
TERRAINS = rc.TERRAINS
MIN_REACH = 10  # flights (unweighted) that must reach r for the point to be drawn
QUOTE_KM = (10, 50)
N_BOOT = rc.N_BOOT
COLOR = {t: palette.TERRAIN[opening.SHORT[t]] for t in TERRAINS}
STYLE = {"open": palette.COURSE_STYLE["open"], "returned": palette.COURSE_STYLE["closed"]}  # open solid, returned dashed


# ---------------------------------------------------------------------------------------------------------------- times
def route_times(t, x, y, r_km=R_KM):
    """First time (t of the coarse point) at which the route is at least r km from its first point, per r (NaN if never)."""
    d = np.hypot(np.asarray(x, float) - x[0], np.asarray(y, float) - y[0])
    out = []
    for r in r_km:
        hit = np.flatnonzero(d >= r * 1e3)
        out.append(float(t[hit[0]]) if len(hit) else np.nan)
    return out


def build_times():
    rows = []
    for f in rc.chunk_files():
        z = np.load(f)
        oc = np.r_[0, np.cumsum(z["n_coarse"])]
        cx, cy, ct = z["cx"].astype(float), z["cy"].astype(float), z["ct"].astype(float)
        rows += [route_times(ct[a:b], cx[a:b], cy[a:b]) for a, b in zip(oc[:-1], oc[1:])]
    T = pd.DataFrame(rows, columns=[f"T_{r}km" for r in R_KM])
    T.insert(0, "flight_id", rc.load_flights(with_profile90=False)["flight_id"].to_numpy())
    TIMES.parent.mkdir(parents=True, exist_ok=True)
    T.to_parquet(TIMES)
    return T


# ---------------------------------------------------------------------------------------------------------------- stats
def load_table():
    """Flights of the relief80 cache with the class (opening table, same order), pilot / date for the bootstrap, and T_r."""
    fl = rc.load_flights(with_profile90=False)[["flight_id", "profile_80", "pilot", "date"]]
    op = pd.read_parquet(opening.TABLE, columns=["flight_id", "rho", "opening_class"])
    T = pd.read_parquet(TIMES)
    assert (fl["flight_id"].to_numpy() == op["flight_id"].to_numpy()).all() and (fl["flight_id"].to_numpy() == T["flight_id"].to_numpy()).all()
    return pd.concat([fl, op[["rho", "opening_class"]], T.drop(columns="flight_id")], axis=1)


def cells(fl):
    return {f"{t}/{c}": ((fl["profile_80"] == t) & (fl["opening_class"] == c)).to_numpy() for t in TERRAINS for c in CLASSES}


def compute(fl, n_boot=N_BOOT):
    tw = rc.TwoWay(fl, n_boot=n_boot)
    ms = cells(fl)
    grid = np.array([1.0])  # F(t) is not needed: only the plateau and the median time
    prep = {name: {r: rx.fp_prepare(fl[f"T_{r}km"].to_numpy(), np.flatnonzero(m)) for r in R_KM} for name, m in ms.items()}
    pt = {name: {r: rx.fp_stats(*prep[name][r], float(m.sum()), np.ones(len(fl)), grid=grid) for r in R_KM} for name, m in ms.items()}
    draws = {name: {r: [np.empty(n_boot), np.empty(n_boot)] for r in R_KM} for name in ms}
    for b in range(n_boot):
        w = tw.w(b)
        for name, m in ms.items():
            tot = w[m].sum()
            for r in R_KM:
                _, pl, md = rx.fp_stats(*prep[name][r], tot, w, grid=grid)
                draws[name][r][0][b], draws[name][r][1][b] = pl, md
    out = {"r_km": list(R_KM), "min_reach": MIN_REACH, "cells": {}}
    for name, m in ms.items():
        cell = {"flights": int(m.sum()), "pilots": int(fl.loc[m, "pilot"].nunique()), "n_reach": {}, "plateau": {}, "median_s": {}}
        for r in R_KM:
            cell["n_reach"][str(r)] = int(len(prep[name][r][0]))
            cell["plateau"][str(r)] = rx.band(draws[name][r][0], float(pt[name][r][1]))
            cell["median_s"][str(r)] = rx.band(draws[name][r][1], float(pt[name][r][2]))
        out["cells"][name] = cell
    out["params"] = {"boots": n_boot, "bootstrap": fz.label("two-way (pilots x days), 90% band"), "seed": rc.SEED, "classes": f"returned rho < {opening.LOW}, open rho > {opening.HIGH}",
                     "population": "relief80, whole flights from take-off (no departure cut)", "n_flights": int(len(fl))}
    fz.stamp(out, "relief80, whole flights from take-off (no departure cut)", departure=None)
    return out


def write(res):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    s = json.dumps(res, indent=1, default=lambda o: float(o))
    OUT.write_text(s.replace("NaN", "null").replace("Infinity", "null"))


# ---------------------------------------------------------------------------------------------------------------- figure
def nan(x):
    return np.array([np.nan if v is None else v for v in x], float)


def draw(J):
    """Two panels (open, returned), one curve per terrain, shared axes."""
    r = np.array(J["r_km"], float)
    fig, axes = plt.subplots(1, 2, figsize=(fs.TEXT_WIDTH_IN * 0.9, 2.6), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, c in zip(axes, CLASSES):
        for t in TERRAINS:
            cell = J["cells"][f"{t}/{c}"]
            v = nan([cell["plateau"][str(k)]["value"] for k in J["r_km"]])
            lo = nan([cell["plateau"][str(k)]["band"][0] for k in J["r_km"]])
            hi = nan([cell["plateau"][str(k)]["band"][1] for k in J["r_km"]])
            ok = (np.array([cell["n_reach"][str(k)] for k in J["r_km"]]) >= J["min_reach"]) & (v > 0)
            ax.fill_between(r[ok], np.where(lo[ok] > 0, lo[ok], np.nan), hi[ok], color=COLOR[t], alpha=0.25, lw=0)
            ax.plot(r[ok], v[ok], color=COLOR[t], ls=STYLE[c], lw=fs.LW + 0.4, marker="o", ms=2.5)
        ax.set(yscale="log", xlabel="radius r (km)", ylim=(1e-3, 1.3), xlim=(0, 205))
        ax.set_title(r"open ($\rho>0.8$)" if c == "open" else r"returned ($\rho<0.2$)", fontsize=7)
    axes[0].set_ylabel(r"share reaching r, $F_r(\infty)$")
    axes[0].legend([plt.Line2D([], [], color=COLOR[t], lw=fs.LW + 0.4) for t in TERRAINS], list(TERRAINS), loc="lower left", frameon=False, fontsize=6.5)
    for a_, l in zip(axes, "ab"):
        fs.letter(a_, l, x=-0.14 if l == "a" else -0.04)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"first_passage_rho.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("times", "stats", "figure", "all"), default="all")
    p.add_argument("--boots", type=int, default=N_BOOT)
    a = p.parse_args()
    if a.stage in ("times", "all") and not TIMES.exists():
        build_times()
        print("times", TIMES, flush=True)
    if a.stage in ("stats", "all"):
        write(compute(load_table(), a.boots))
        print("stats", OUT, flush=True)
    if a.stage in ("figure", "all"):
        fs.apply()
        draw(json.loads(OUT.read_text()))
        print("figure", flush=True)


if __name__ == "__main__":
    main()
