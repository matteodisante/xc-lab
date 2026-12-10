"""The three frozen outputs that the Supplementary figures need and the frozen pipeline did not write (relief80 populations, routes after the 3 km departure cut,
XC_FREEZE=1: pigeonhole bootstrap pilot x day, 1000 draws, 95% bands). Drawn by si_freeze.py.

  range     out/freeze/relief80dep_range_growth.json: net displacement D and radius of gyration R of the route after departure against the elapsed time since departure
            (tau) and the path length after departure (s), per terrain x opening class (open rho > 0.8, returned rho < 0.2; the class of the whole flight, as relief80dep_opening.py).
            Same layout as run_extra.range_growth (that function, on the cut chunks): quartiles over the flights that reach the lag, median with its band, log-log slope of the
            median. The per-flight features are cached in relief80_extra/features_range_dep3km.parquet (extra_features.flight_features on the cut routes, the clock restarting at the
            departure).
  null      out/freeze/relief80dep_null_curves.json: the curves C_1(u) of the real routes after departure, of the detector null (legs re-joined with random-sign headings) and
            their paired difference, per group, from the cells of relief80dep_rest.py (legs_cells_{legs,null}_dep3km_freeze.npz); the `at_km` values are in relief80dep_null_compare.json.
  outcome   out/freeze/relief80dep_outcome.json: shares of the turn-backs after departure by what follows (detour = `resume`, return, other: relief80_outcome.py, the cut events table
            turnbacks_events_dep3km.parquet) per terrain x opening class, ratio of sums over the turn-backs of the cell with the two-way bootstrap (rc.TwoWay).

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 3 uv run python -m analyses.motion.paper.si_compute --stage range|null|outcome [--workers 2]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import argparse
import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import extra_features as ef
from analyses.motion.paper import relief80dep_chunks as ch
from analyses.motion.paper import relief80dep_rest as rest
from analyses.motion.paper import run_extra as rex
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_compare_null as cn
from analyses.motion.unified import relief80_legs as rl

OPENING = ch.EXTRA / "opening_rho02_08.parquet"
RANGE_FEATURES = ch.EXTRA / "features_range_dep3km.parquet"
RANGE_OUT = fz.out("relief80dep_range_growth.json")
NULL_OUT = fz.out("relief80dep_null_curves.json")
OUTCOME_OUT = fz.out("relief80dep_outcome.json")
LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
CLASSES = ("open", "returned")
N_BOOT = fz.nboot(200)


def dump(path, obj):
    fz.stamp(obj, "relief80, routes after the departure cut (dep3km)", n_boot=N_BOOT)
    path.write_text(json.dumps(json.loads(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))), indent=1)
                    .replace("NaN", "null"))
    print("->", path, flush=True)


def flights_with_class():
    """The flight table of the cache with the opening class of the whole flight (opening_rho02_08.parquet)."""
    fl = rc.load_flights(with_profile90=False)
    op = pd.read_parquet(OPENING, columns=["flight_id", "opening_class"])
    assert (op["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    return fl.assign(opening_class=op["opening_class"].to_numpy())


# ----------------------------------------------------------------------------------------------------------------------------- range
def chunk_range_features(path):
    """Feature rows (extra_features.COLUMNS) of a cut chunk, one per flight; flights without a route after departure are NaN. Time since departure: ct - ct[0]."""
    z = np.load(path)
    oc = np.r_[0, np.cumsum(z["n_coarse"])]
    cs, cx, cy, ct = z["cs"].astype(float), z["cx"].astype(float), z["cy"].astype(float), z["ct"].astype(float)
    rows = [ef.flight_features(cs[a:b], cx[a:b], cy[a:b], ct[a:b] - ct[a]) if b - a >= 2 else dict.fromkeys(ef.COLUMNS, np.nan) for a, b in zip(oc[:-1], oc[1:])]
    return pd.DataFrame(rows, columns=list(ef.COLUMNS)).astype(np.float64)


def build_range_features(workers):
    if RANGE_FEATURES.exists():
        return
    files = sorted(str(p) for p in ch.CUT_CHUNKS.glob("chunk_*.npz"))
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        parts = pool.map(chunk_range_features, files, chunksize=4)
    f = pd.concat(parts, ignore_index=True)
    fl = rc.load_flights(with_profile90=False)
    assert len(f) == len(fl)
    f.insert(0, "flight_id", fl["flight_id"].to_numpy())
    f.to_parquet(RANGE_FEATURES)
    print(f"{len(f)} flights, {time.time() - t0:.0f} s -> {RANGE_FEATURES}", flush=True)


def stage_range(workers):
    build_range_features(workers)
    fl = flights_with_class()
    f = pd.read_parquet(RANGE_FEATURES)
    assert (f["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    fl = pd.concat([fl, f.drop(columns="flight_id")], axis=1)
    has = np.isfinite(f["D_t300"].to_numpy()) | np.isfinite(f["D_s1"].to_numpy())  # flights with a route after departure
    masks = {f"{LONG[t]}/{c}": (fl["profile_80"] == LONG[t]).to_numpy() & (fl["opening_class"] == c).to_numpy() & has for t in LONG for c in CLASSES}
    tw = rc.TwoWay(fl, n_boot=N_BOOT)
    res = rex.range_growth(fl, tw, masks, N_BOOT)
    res["params"] = {"population": "relief80, route after the 3 km departure, clock from departure", "classes": "rho of the whole flight: open > 0.8, returned < 0.2",
                     "band": f"{fz.LEVEL}%, two-way bootstrap pilots x days, {N_BOOT} draws", "min_flights_per_lag": "30 (run_extra.range_growth)"}
    dump(RANGE_OUT, res)


# ----------------------------------------------------------------------------------------------------------------------------- null
def stage_null():
    ch.use_cut_cache()
    real = rest.load_cells(rest.CELLS / f"legs_cells_legs_dep3km{rest.FZ}.npz")
    null = rest.load_cells(rest.CELLS / f"legs_cells_null_dep3km{rest.FZ}.npz")
    preds = rl.cell_groups()
    out = {}
    for g in ("lowland", "low mountains", "high mountains", "high mountains/alps", "high mountains/pyrenees"):
        sr, sn = rl.group_sums(real, preds[g]), rl.group_sums(null, preds[g])
        rl._STATE["minf"] = int(min(rest.nm.MIN_FLIGHTS, rl.feat(sr, "flights")[0, 0] // 4))
        ur, cr, ir = cn.curves(sr)
        un, cnn, inn = cn.curves(sn)
        nl = min(len(ur), len(un))
        a, b = cr["C_1"][:, :nl], cnn["C_1"][:, :nl]
        out[g] = {"u_m": ur[:nl].tolist(), "real": ir, "null": inn,
                  "curves": {"C_1": {"real": rl.curve(a), "null": rl.curve(b), "diff": rl.curve(a - b)}}}
    dump(NULL_OUT, {"groups": out, "params": {"null": "legs re-joined with random-sign headings, same detector; paired draws; two-way bootstrap, 1000 draws, 95% band"}})


# ----------------------------------------------------------------------------------------------------------------------------- outcome
def stage_outcome():
    fl = flights_with_class()
    ev = pd.read_parquet(rest.EVENTS_CUT, columns=["flight_id", "k", "outcome"])
    cnt = pd.crosstab(ev["flight_id"], ev["outcome"]).reindex(fl["flight_id"]).fillna(0)
    n = {k: cnt[k].to_numpy(float) if k in cnt else np.zeros(len(fl)) for k in ("resume", "return", "other")}
    n_tb = n["resume"] + n["return"] + n["other"]
    tw = rc.TwoWay(fl, n_boot=rc.N_BOOT)
    res = {"cells": {}, "params": {"outcomes": "relief80_outcome.py: detour (resume: the heading is taken back inside the leg or by the next turn-back), return (not resume and closer to the take-off "
                                   "at the end of the leg), other", "events": rest.EVENTS_CUT.name, "band": f"{fz.LEVEL}%, two-way bootstrap pilots x days, {rc.N_BOOT} draws"}}
    for t in LONG:
        for c in ("open", "between", "returned"):
            m = (fl["profile_80"] == LONG[t]).to_numpy() & (fl["opening_class"] == c).to_numpy() & (n_tb > 0)
            m_all = (fl["profile_80"] == LONG[t]).to_numpy() & (fl["opening_class"] == c).to_numpy()
            W = np.vstack([np.ones(len(fl))[m]] + [tw.w(b)[m] for b in range(tw.n_boot)])
            cell = {"n_flights": int(m_all.sum()), "n_turnbacks": int(n_tb[m].sum())}
            den = W @ n_tb[m]
            for k, K in (("resume", "detour"), ("return", "return"), ("other", "other")):
                cell[f"n_{K}"] = int(n[k][m].sum())
                v = (W @ n[k][m]) / den
                cell[f"share_{K}"] = {"value": float(v[0]), "band": [float(np.nanpercentile(v[1:], fz.PCT[0])), float(np.nanpercentile(v[1:], fz.PCT[1]))]}
            res["cells"][f"{LONG[t]}/{c}"] = cell
    dump(OUTCOME_OUT, res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("range", "null", "outcome"), required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    assert fz.FREEZE, "run with XC_FREEZE=1"
    {"range": lambda: stage_range(a.workers), "null": stage_null, "outcome": stage_outcome}[a.stage]()
