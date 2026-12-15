"""Does the turn-back rate alone fix how a flight spreads? v2: alpha*(tau) of units of equal turn-back rate, compared ACROSS reliefs (main) and open vs way inside a relief.

Claim tested: "same turn-back rate, same alpha*". Units: open flights (rho > 0.8, after the departure) and the way out / way back of returned flights (rho < 0.2, cut at the farthest
fix, as out_back.py), pooled into one class "way" (kept apart in the JSON as `out` and `back`).

  units   Rate = turn-backs / route length x 100 km, from out_back_turns.flight_table(): open = `whole` (after the departure), way out = `out_ex`, way back = `back_ex` (turn-backs within
          EXCL_KM of the farthest fix and that stretch of route left out). Only units with route >= MIN_ROUTE_KM (20 km): the rate is measured over enough route.
  bands   same edges in every relief and class: EDGES per 100 km, band 0 = rate <= 1, then (1, 3], (3, 6], > 6; `counts` prints units, median route and median rate per cell.
  alpha   per cell with >= MIN_UNITS units: the aggregator (opening_alpha.run_one logic, labels `<relief>/<class>|b<k>`; class way = the way-out and way-back folders read together, each piece
          labelled by its own unit's band) with the pigeonhole bootstrap of the freeze (XC_FREEZE=1, 95% band), N_BOOT draws (200; the freeze has 1000).
  cap     finite length: a curve is compared and drawn only up to the last lag <= the 20th percentile of the unit durations of the cell (80% of the units still flying), and with >= 100
          flights (aggregate.MIN_FLIGHTS). The cap of each cell is in the JSON (`cap_lag`, `p20_duration_s`).
  json    out/rate_matched_v2.json; figure out/rate_matched_v2.pdf (rows open / way, columns bands, the three reliefs overlaid).

    XC_ALLOW_DIRTY=1 XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 4 uv run python -m analyses.motion.paper.rate_matched --stage units|counts|alpha|json|figure
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUTDIR = HERE / "out"
UNITS = OUTDIR / "rate_matched_v2_units.parquet"
CELLS = OUTDIR / "rate_matched_v2_cells"
OUT = OUTDIR / "rate_matched_v2.json"
FIG = OUTDIR / "rate_matched_v2.pdf"

RELIEFS = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}  # short label -> name in the flight table
EDGES = (1.0, 3.0, 6.0)  # turn-backs per 100 km; band 0 = rate <= 1, then (1, 3], (3, 6], > 6
BAND_NAMES = ("$\\leq$ 1", "(1, 3]", "(3, 6]", "> 6")
NB = len(EDGES) + 1
MIN_ROUTE_KM = 20.0
CELL_CLASSES = ("open", "way", "out", "back")  # way = out + back pooled
FIG_CLASSES = ("open", "way")
CLASS_NAMES = {"open": "open flights", "way": "returned flights, way out and way back", "out": "way out", "back": "way back"}
MIN_UNITS = 100
MIN_FLIGHTS = 100  # a curve stops before the first lag with fewer flights (aggregate.MIN_FLIGHTS)
N_BOOT = 200
# flight_table columns per unit kind: (turn-backs, route length in m, class of the departure table)
SOURCE = {"open": ("n_whole", "L_whole", "open"), "out": ("n_out_ex", "L_out_ex", "returned"), "back": ("n_back_ex", "L_back_ex", "returned")}


# --- units and bands -----------------------------------------------------------------------------------------------------------------------------

def rate_per_100km(n, L_m):
    """Turn-backs per 100 km of route; NaN where the route length is not positive."""
    n, L_m = np.asarray(n, float), np.asarray(L_m, float)
    out = np.full(n.shape, np.nan)
    ok = L_m > 0
    out[ok] = n[ok] / (L_m[ok] / 1e5)
    return out


def band_of(rate, edges=EDGES):
    """Band index of a rate: the number of edges strictly below it (an edge belongs to the band under it, band 0 = rate <= edges[0]); -1 for NaN."""
    rate = np.asarray(rate, float)
    b = np.searchsorted(np.asarray(edges, float), rate, side="left")
    return np.where(np.isnan(rate), -1, b)


def unit_table(d, min_route_km=MIN_ROUTE_KM, edges=EDGES):
    """DataFrame of units (flight_id, relief short label, kind open/out/back, n, L_m, rate, band) from the flight table of out_back_turns.flight_table: only flights with a departure
    (`dep`), open flights from class open, way out / back from class returned; units with a route under `min_route_km` are dropped."""
    rows = []
    for kind, (nc, Lc, oc) in SOURCE.items():
        m = d["dep"].to_numpy() & (d["opening_class"] == oc).to_numpy()
        sub = d[m]
        rate = rate_per_100km(sub[nc], sub[Lc])
        rows.append(pd.DataFrame({"flight_id": sub["flight_id"].to_numpy(), "terrain": sub["terrain"].to_numpy(), "kind": kind, "n": sub[nc].to_numpy(float),
                                  "L_m": sub[Lc].to_numpy(float), "rate": rate}))
    u = pd.concat(rows, ignore_index=True)
    u = u[u["L_m"] >= min_route_km * 1e3].copy()
    u["band"] = band_of(u["rate"], edges)
    inv = {v: k for k, v in RELIEFS.items()}
    u["relief"] = u["terrain"].map(inv)
    return u[u["relief"].notna()].reset_index(drop=True)


def cell_units(u, cls):
    """Units of a cell class: open, out, back, or way (out and back together)."""
    return u[u["kind"].isin(("out", "back") if cls == "way" else (cls,))]


def count_table(u):
    """DataFrame, index (relief, class), columns band 0..NB-1: number of units (class way = out + back)."""
    idx = pd.MultiIndex.from_product([list(RELIEFS), list(CELL_CLASSES)])
    out = pd.DataFrame(0, index=idx, columns=range(NB))
    for r in RELIEFS:
        for c in CELL_CLASSES:
            s = cell_units(u[u["relief"] == r], c).groupby("band").size()
            for b, n in s.items():
                out.loc[(r, c), b] = int(n)
    return out


def cell_label(relief, cls, band):
    return f"{relief}/{cls}|b{band}"


def labels_for(u, kind, cls):
    """Series flight_id -> `<relief>/<cls>|b<k>` of the units of `kind` (open/out/back), labelled as cell class `cls` (the `range` label of the aggregator)."""
    s = u[u["kind"] == kind]
    return pd.Series([cell_label(r, cls, b) for r, b in zip(s["relief"], s["band"])], index=s["flight_id"].to_numpy())


# --- comparison ----------------------------------------------------------------------------------------------------------------------------------

def capped(c):
    """(lags, value, lo, hi) arrays of a stored cell, cut at its cap_lag (the last lag <= the 20th percentile of the unit durations); NaN for a missing number."""
    lags = np.array(c["lags"], float)
    k = lags <= c["cap_lag"]
    nan = lambda x: np.array([np.nan if v is None else v for v in x], float)[k]
    return lags[k], nan(c["value"]), nan(c["lo"]), nan(c["hi"])


def compare(a, b):
    """Two curves (lags, value, lo, hi) at their common lags: lags_compared [first, last], n, overlap_all, n_separated, first_separated_lag, max_abs_diff and its lag, max_ratio
    (|difference| / sqrt of the squared half-widths) and its lag. The bands overlap at a lag if lo_a <= hi_b and lo_b <= hi_a."""
    la, va, loa, hia = a
    lb, vb, lob, hib = b
    common, ia, ib = np.intersect1d(la, lb, return_indices=True)
    if len(common) == 0:
        return {"lags_compared": None, "n": 0}
    va, loa, hia, vb, lob, hib = va[ia], loa[ia], hia[ia], vb[ib], lob[ib], hib[ib]
    over = (loa <= hib) & (lob <= hia)
    hw = np.sqrt(((hia - loa) / 2) ** 2 + ((hib - lob) / 2) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.abs(va - vb) / hw
    diff = va - vb
    k, kr = int(np.nanargmax(np.abs(diff))), int(np.nanargmax(ratio))
    sep = np.where(~over)[0]
    return {"lags_compared": [int(common[0]), int(common[-1])], "n": int(len(common)), "overlap_all": bool(over.all()), "n_separated": int((~over).sum()),
            "first_separated_lag": int(common[sep[0]]) if len(sep) else None, "max_abs_diff": float(abs(diff[k])), "lag_at_max_abs_diff": int(common[k]), "signed_diff_at_max": float(diff[k]),
            "max_ratio": float(ratio[kr]), "lag_at_max_ratio": int(common[kr])}


def compare_all(curves):
    """Pairwise comparison of the curves of a dict name -> (lags, v, lo, hi), plus whether the bands of all of them share a value at every common lag (1-D intervals: pairwise overlap
    of all pairs is the same as a common point)."""
    out = {f"{x} vs {y}": compare(curves[x], curves[y]) for x, y in itertools.combinations(curves, 2)}
    names = list(curves)
    if len(names) >= 2:
        common = curves[names[0]][0]
        for n in names[1:]:
            common = np.intersect1d(common, curves[n][0])
        if len(common):
            sel = [np.searchsorted(curves[n][0], common) for n in names]
            lo = np.max([curves[n][2][i] for n, i in zip(names, sel)], axis=0)
            hi = np.min([curves[n][3][i] for n, i in zip(names, sel)], axis=0)
            out["all_overlap"] = {"lags_compared": [int(common[0]), int(common[-1])], "n": int(len(common)), "all_share_a_value_at_every_lag": bool((lo <= hi).all()),
                                  "n_lags_without_common_value": int((lo > hi).sum())}
    return out


# --- stages --------------------------------------------------------------------------------------------------------------------------------------

def stage_units():
    from analyses.motion.paper import out_back_turns as obt

    d, _ = obt.flight_table()
    u = unit_table(d)
    OUTDIR.mkdir(exist_ok=True)
    u.to_parquet(UNITS)
    print("units ->", UNITS, len(u), flush=True)


def stage_counts():
    u = pd.read_parquet(UNITS)
    print(f"units with route >= {MIN_ROUTE_KM:.0f} km per relief x class x band {BAND_NAMES} (edges {EDGES} per 100 km)")
    print(count_table(u).to_string())
    rows = []
    for r in RELIEFS:
        for c in CELL_CLASSES:
            for b in range(NB):
                s = cell_units(u[u["relief"] == r], c)
                s = s[s["band"] == b]
                rows.append((r, c, b, len(s), s["L_m"].median() / 1e3 if len(s) else np.nan, s["rate"].median() if len(s) else np.nan))
    m = pd.DataFrame(rows, columns=["relief", "cls", "band", "n", "median_km", "median_rate"])
    print("median route (km) / median rate (per 100 km)")
    print(m.pivot(index=["relief", "cls"], columns="band", values=["median_km", "median_rate"]).round(1).to_string())


def run_cell(job):
    """One cell: the aggregator on the right folders. job = (relief, cls, band)."""
    import resource

    from analyses.motion.decomposition import aggregate as agg
    from analyses.motion.decomposition import run_objects as ro, selection
    from analyses.motion.paper import out_back as ob

    relief, cls, band = job
    f = CELLS / f"{relief}_{cls}_b{band}.json"
    if f.exists():
        return job, None
    u = pd.read_parquet(UNITS)
    open_files = sorted((ro.CACHE / ro.NAME).glob("chunk_*.npz"))
    out_files, back_files = (sorted(ob.FOLDERS[p].glob("chunk_*.npz")) for p in ("way_out", "way_back"))
    # groups: (origin, files, labels of the flights of that origin)
    groups = {"open": [("open", open_files, labels_for(u, "open", "open"))],
              "out": [("out", out_files, labels_for(u, "out", "out"))],
              "back": [("back", back_files, labels_for(u, "back", "back"))],
              "way": [("out", out_files, labels_for(u, "out", "way")), ("back", back_files, labels_for(u, "back", "way"))]}[cls]
    files = [x for g in groups for x in g[1]]
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda x: x["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    orig, seen = agg.read_meta, {}

    def read_meta(files_, extra=()):
        if "range" not in extra:
            return orig(files_, extra)
        assert list(files_) == files
        parts = []
        for origin, fl, lab in groups:
            m = orig(fl, extra)
            m["range"] = lab.reindex(m["flight_id"]).fillna("none/none").to_numpy().astype(str)
            m["origin"] = np.full(len(m["range"]), origin)
            parts.append(m)
        m = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        seen.update(m)
        return m

    agg.read_meta = read_meta
    try:
        res = agg.aggregate(files, takeoff, size=N_BOOT, subset=cell_label(relief, cls, band))
    finally:
        agg.read_meta = orig
    # unit durations: the pieces of one unit (flight x origin) kept by the aggregator (>= MIN_GLIDES glides) and in the cell
    ok = (seen["range"] == cell_label(relief, cls, band)) & (seen["n_glides"] >= agg.MIN_GLIDES)
    dur = pd.Series(seen["T"][ok].astype(float)).groupby([seen["flight_id"][ok], seen["origin"][ok]]).sum()
    p20 = float(np.percentile(dur.to_numpy(), 20))
    ch = res["chain"]
    keep = [i for i, n in enumerate(ch["flights"]) if n >= MIN_FLIGHTS]
    ser = ch["alpha"]["flight"]
    pick = lambda x: [None if (v is None or v != v) else float(v) for v in np.asarray(x, float)[keep]]
    lags = [int(ch["lags"][i]) for i in keep]
    under = [l for l in lags if l <= p20]
    s = cell_units(u[u["relief"] == relief], cls)
    s = s[s["band"] == band]
    out = {"relief": relief, "cls": cls, "band": band, "lags": lags, "flights_at_lag": [int(ch["flights"][i]) for i in keep], "value": pick(ser["value"]), "lo": pick(ser["band"][0]),
           "hi": pick(ser["band"][1]), "chain_end_lag": lags[-1], "p20_duration_s": p20, "cap_lag": under[-1] if under else None, "units": int(len(s)), "units_aggregated": int(len(dur)),
           "median_route_km": float(s["L_m"].median() / 1e3), "median_rate_per_100km": float(s["rate"].median()),
           "counts": {k: res["counts"][k] for k in ("flights", "pieces", "pilots")}, "n_boot": N_BOOT, "seconds": res["seconds"],
           "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
    CELLS.mkdir(exist_ok=True, parents=True)
    f.write_text(json.dumps(out))
    return job, out


def stage_alpha(workers):
    from multiprocessing import Pool

    u = pd.read_parquet(UNITS)
    c = count_table(u)
    jobs = [(r, k, b) for k in CELL_CLASSES for r in RELIEFS for b in range(NB) if c.loc[(r, k), b] >= MIN_UNITS]
    jobs.sort(key=lambda j: -c.loc[(j[0], j[1]), j[2]])  # biggest first
    print(len(jobs), "cells with >=", MIN_UNITS, "units", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for job, out in pool.imap_unordered(run_cell, jobs):
            if out is None:
                print(job, "exists", flush=True)
            else:
                print(job, f"{out['units']} units, {out['counts']['flights']} flights, cap {out['cap_lag']} (p20 {out['p20_duration_s']:.0f} s, chain end {out['chain_end_lag']}), "
                           f"{out['seconds']:.0f} s, peak {out['peak_rss_mb']:.0f} MB, {(time.time() - t0) / 60:.1f} min", flush=True)


def load_cells():
    cells = {}
    for f in sorted(CELLS.glob("*.json")):
        c = json.loads(f.read_text())
        if c["cap_lag"] is not None:
            cells[(c["relief"], c["cls"], c["band"])] = c
    return cells


def stage_json():
    u = pd.read_parquet(UNITS)
    cells = load_cells()
    ct = count_table(u)
    res = {"params": {"edges_per_100km": list(EDGES), "bands": ["<= 1", "(1, 3]", "(3, 6]", "> 6"], "min_route_km": MIN_ROUTE_KM, "min_units": MIN_UNITS, "min_flights_at_lag": MIN_FLIGHTS,
                      "n_boot": N_BOOT,
                      "bootstrap": "pigeonhole (pilots x days x take-off sites), 95% band, 200 draws (the freeze has 1000)" if os.environ.get("XC_FREEZE") == "1" else "pilots x days, 90% band, 200 draws",
                      "rate": "turn-backs per 100 km of route of the unit: open = after the departure; way out / way back = turn-backs within 5 km of the farthest fix and that route left out",
                      "cap": "a curve is compared up to the last lag <= the 20th percentile of the unit durations of the cell (and with >= 100 flights)",
                      "way": "way out and way back read together, each piece labelled by the band of its own unit",
                      "overlap": "bands overlap at a lag if lo_a <= hi_b and lo_b <= hi_a; ratio = |difference| / sqrt(halfwidth_a^2 + halfwidth_b^2)"},
           "units": {r: {k: [int(x) for x in ct.loc[(r, k)]] for k in CELL_CLASSES} for r in RELIEFS},
           "cells": {f"{r}/{k}/b{b}": {kk: v for kk, v in c.items() if kk not in ("relief", "cls", "band")} for (r, k, b), c in cells.items()},
           "across_reliefs": {}, "within_relief": {}}
    for k in CELL_CLASSES:
        for b in range(NB):
            cur = {r: capped(cells[(r, k, b)]) for r in RELIEFS if (r, k, b) in cells}
            if len(cur) >= 2:
                res["across_reliefs"][f"{k}/b{b}"] = {"reliefs": list(cur), **compare_all(cur)}
    for r in RELIEFS:
        for b in range(NB):
            for pair in (("open", "way"), ("out", "back"), ("open", "out"), ("open", "back")):
                if all((r, k, b) in cells for k in pair):
                    res["within_relief"][f"{r}/b{b}/{pair[0]} vs {pair[1]}"] = compare(capped(cells[(r, pair[0], b)]), capped(cells[(r, pair[1], b)]))
    OUT.write_text(json.dumps(res, indent=1))
    print("->", OUT, flush=True)
    summarize(res)


def summarize(res):
    print("\ncells: units, median route km, median rate, cap lag (p20 duration, chain end)")
    for key, c in res["cells"].items():
        print(f"{key:18s} units {c['units']:6d} route {c['median_route_km']:5.1f} km rate {c['median_rate_per_100km']:5.2f} cap {c['cap_lag']:6d} (p20 {c['p20_duration_s']:6.0f}, end {c['chain_end_lag']})")
    print("\nacross reliefs (same class and band)")
    for key, v in res["across_reliefs"].items():
        for pair, c in v.items():
            if pair in ("reliefs", "all_overlap") or not c.get("n"):
                continue
            print(f"{key:9s} {pair:24s} lags {c['lags_compared']} n={c['n']:2d} overlap_all={c['overlap_all']} sep={c['n_separated']} first={c['first_separated_lag']} "
                  f"max gap {c['signed_diff_at_max']:+.3f} at {c['lag_at_max_abs_diff']}, max ratio {c['max_ratio']:.2f} at {c['lag_at_max_ratio']}")
        ao = v.get("all_overlap")
        if ao:
            print(f"{key:9s} all reliefs: {ao}")
    print("\nwithin relief")
    for key, c in res["within_relief"].items():
        if c.get("n"):
            print(f"{key:36s} lags {c['lags_compared']} n={c['n']:2d} overlap_all={c['overlap_all']} sep={c['n_separated']} first={c['first_separated_lag']} "
                  f"max gap {c['signed_diff_at_max']:+.3f} at {c['lag_at_max_abs_diff']}, max ratio {c['max_ratio']:.2f}")


def stage_figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from common import palette

    cells = load_cells()
    with plt.rc_context({"font.size": 11, "axes.linewidth": 0.8, "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10}):
        fig, axes = plt.subplots(len(FIG_CLASSES), NB, figsize=(12, 5), sharex=True, sharey=True)
        for i, k in enumerate(FIG_CLASSES):
            for b in range(NB):
                ax = axes[i, b]
                for r in RELIEFS:
                    if (r, k, b) not in cells:
                        continue
                    lags, v, lo, hi = capped(cells[(r, k, b)])
                    col = palette.TERRAIN[r]
                    ax.fill_between(lags, lo, hi, color=col, alpha=0.22, lw=0)
                    ax.plot(lags, v, color=col, lw=2.0)
                for y in (1.0, 0.5):
                    ax.axhline(y, color="0.6", lw=0.7, ls=(0, (4, 3)), zorder=0)
                ax.set_xscale("log")
                ax.set_xlim(10, 2e4)
                ax.set_ylim(0.25, 1.02)
                if i == 0:
                    ax.set_title(f"{BAND_NAMES[b]} per 100 km")
                if i == len(FIG_CLASSES) - 1:
                    ax.set_xlabel(r"lag $\tau$ (s)")
                if b == 0:
                    ax.set_ylabel(("open flights" if k == "open" else "way out / way back") + "\n" + r"$\alpha^*(\tau)$")
        handles = [Line2D([], [], color=palette.TERRAIN[r], lw=2.4, label=RELIEFS[r]) for r in RELIEFS]
        axes[0, 0].legend(handles=handles, loc="lower left", frameon=False, fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG)
        plt.close(fig)
    print("->", FIG, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("units", "counts", "alpha", "json", "figure"))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    {"units": stage_units, "counts": stage_counts, "alpha": lambda: stage_alpha(a.workers), "json": stage_json, "figure": stage_figure}[a.stage]()


if __name__ == "__main__":
    main()
