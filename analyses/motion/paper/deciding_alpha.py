"""Deciding tests returned_duration and (alpha part of) takeoff_cluster of the judges' panel v7 (2026-12-10).

Both run decomposition.aggregate on the pieces of the cut cache (MOTION_DEPARTURE=dep3km), as opening_alpha.py / alpha_cohort_rho.py: the `range` label of a piece is replaced by
`<terrain>/<class>` for the flights of a selection and `none/none` for the others; the aggregator keeps a lag while >= 100 flights reach it. Results are kept per run in
out/freeze/deciding_alpha_parts.json (resumable: a run that is there is skipped).

returned_duration  returned flights (rho < 0.2) of each terrain in cohorts of the duration after departure (duration - t_dep): 2-3 h, 3-4 h, 4-6 h (and >= 3 h, the cohort of the paper, as a check),
                   and in cohorts of t_return = time of the maximum distance after departure (bins fixed on the pooled returned flights, same for the three terrains). Quoted: alpha* of the flight at 2760 s
                   and the first lag where it is below 1/2 (the point value, and the earliest / latest lag of the 95% band: the first lag where the lower / upper band is below 1/2), and alpha* at
                   the lags nearest to 0.5, 1 and 2 times the median t_return of the cohort.
takeoff_cluster    alpha* at 9350 s of three headline numbers (all high-mountain flights; open lowland; open high mountains) with the bootstrap pilots x days (frozen), take-off site x days and
                   pilots x take-off site (sites = clusters of take-offs within 2 km, deciding_common). Done by replacing, in the aggregator, the pilot code of a piece by its site code
                   (site x days) or the day code of a cell by its site code (pilots x site).

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 3 uv run python -m analyses.motion.paper.deciding_alpha --part duration|treturn|takeoff
"""

import os

import sys

for _k, _v in (("XC_FREEZE", "1"), ("MOTION_POPULATION", "relief80"), ("MOTION_DEPARTURE", "dep3km")):
    os.environ.setdefault(_k, _v)
if "takeoff" in sys.argv:  # the schemes compared in the take-off part are the two-factor ones; the duration and t_return parts take the default three-factor freeze (pilot, day, site)
    os.environ.setdefault("XC_FREEZE_FACTORS", "pilot,day")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate as agg
from analyses.motion.decomposition import selection, twoway
from analyses.motion.paper import deciding_common as dc
from analyses.motion.paper import deciding_variants as dv
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.paper import opening_alpha as oa

assert selection.DEP == "dep3km" and fz.FREEZE, "run with MOTION_DEPARTURE=dep3km XC_FREEZE=1"
PARTS = fz.out("deciding_alpha_parts.json")
TERR = oa.TERR
LONG = oa.LONG
LAG_QUOTE = 2760  # grid lag nearest to 3000 s
H = 3600.0
MIN_COHORT = 30  # a cohort with fewer flights is not run; one with fewer than 100 keeps a lag while >= MIN_COHORT flights reach it (the paper keeps 100): its bands are wide and it is flagged
DURATION_COHORTS_H = ((2, 3), (3, 4), (4, 6), (3, np.inf))
TRETURN_EDGES_H = (0.75, 1.25, 2.0, 3.5)  # bins of t_return after departure: [0.75, 1.25), [1.25, 2), [2, 3.5)


# ------------------------------------------------------------------------------------------------------------ the aggregator with another bootstrap
def run_agg(files, takeoff, subset, labels, mode="pilot_day", min_flights=agg.MIN_FLIGHTS):
    """decomposition.aggregate on `subset`; `labels`: Series flight_id -> range label (None: the labels of the cache); mode: pilot_day (frozen), site_day, pilot_site."""
    orig_meta, orig_days = agg.read_meta, agg.cell_days
    site = dc.sites()

    def code(fid):
        return site.reindex(fid).fillna(-1).to_numpy().astype(np.int64)

    def read_meta(files_, extra=()):
        m = orig_meta(files_, extra)
        if labels is not None and "range" in extra:
            m["range"] = labels.reindex(m["flight_id"]).fillna("none/none").to_numpy().astype(str)
        if mode == "site_day":
            m["pilot"] = code(m["flight_id"])
        return m

    def cell_days(meta, cell):
        if mode == "pilot_site":
            return twoway.cell_first(cell, code(meta["flight_id"]))
        return orig_days(meta, cell)

    agg.read_meta, agg.cell_days = read_meta, cell_days
    try:
        return agg.aggregate(files, takeoff, subset=subset, min_flights=min_flights)
    finally:
        agg.read_meta, agg.cell_days = orig_meta, orig_days


def files_takeoff():
    from analyses.motion.decomposition.run_objects import CACHE, NAME
    files = sorted((CACHE / NAME).glob("chunk_*.npz"))
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    return files, takeoff


# ------------------------------------------------------------------------------------------------------------ quotes
def crossing(q, lags, level=0.5):
    """First lag where alpha* of the point estimate is below `level`; and where the lower band, the upper band is (the earliest and latest crossing consistent with the band). None if never."""
    def first(v):
        i = np.flatnonzero(np.asarray(v, float) < level)
        return int(lags[i[0]]) if len(i) else None
    return {"value": first(q["value"]), "earliest_band": first(q["band"][0]), "latest_band": first(q["band"][1])}


def at(q, lags, lag):
    """{"lag", "value", "band"} of alpha* at the grid lag nearest to `lag` (None if lag is beyond the last lag by more than a grid step)."""
    lags = np.asarray(lags)
    i = int(np.argmin(np.abs(np.log(lags / lag))))
    if lag > lags[-1] * 1.25:
        return None
    return {"lag": int(lags[i]), "value": q["value"][i], "band": [q["band"][0][i], q["band"][1][i]]}


def quote(dec, extra_lags=()):
    lags = dec["chain"]["lags"]
    q = dec["chain"]["alpha"]["flight"]
    fl = dict(zip(lags, dec["chain"]["flights"]))
    out = {"counts": {k: dec["counts"][k] for k in ("flights", "pieces", "pilots", "blocks")}, "last_lag_s": lags[-1], "flights_at_lag": {str(l): fl.get(l) for l in (1000, LAG_QUOTE, 9350)},
           "alpha": {str(l): at(q, lags, l) for l in (1000, LAG_QUOTE, 9350)}, "below_half": crossing(q, lags), "alpha_series": {"lags": lags, **q}}
    for l in extra_lags:
        out["alpha"][f"{l:g}"] = at(q, lags, l)
    out["factors"] = list(fz.FACTORS)
    return out


def load_parts():
    return json.loads(PARTS.read_text()) if PARTS.exists() else {}


def save_parts(p):
    if "params" not in p:  # the duration and t_return entries are the three-factor freeze; the take-off entries compare two-factor schemes, named in their keys (pilot_day, site_day, pilot_site)
        p["params"] = fz.stamp({}, "relief80, dep3km, returned flights and take-off comparison (deciding_alpha.py parts)", rewrite=False, factors=["pilot", "day", "site"], site_km=fz.SITE_KM,
                               site_snap_m=fz.SNAP_M, takeoff_entries="keys takeoff/*: each scheme is two-factor (pilot_day, site_day, pilot_site), as in deciding_takeoff_cluster.json")["params"]
    PARTS.write_text(json.dumps(p))


def do(parts, key, files, takeoff, subset, labels, mode="pilot_day", extra_lags=(), min_flights=agg.MIN_FLIGHTS):
    if key in parts and "alpha" in parts[key] and tuple(parts[key].get("factors", ("pilot", "day"))) == tuple(fz.FACTORS):  # a run with other factors (an older freeze) is redone
        return
    t0 = time.time()
    try:
        dec = run_agg(files, takeoff, subset, labels, mode, min_flights)
    except Exception as e:  # a tiny cohort can fail in the structure part of the aggregator: recorded, not fatal
        parts[key] = {"status": f"failed: {type(e).__name__}: {e}"}
        save_parts(parts)
        print(key, parts[key], flush=True)
        return
    parts[key] = quote(dec, extra_lags) | {"seconds": time.time() - t0, "min_flights": min_flights}
    save_parts(parts)
    print(key, parts[key]["counts"], f"{time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------------------ cohorts
def returned_table():
    """DataFrame indexed by flight_id: terrain short name, opening class, time after departure (duration - t_dep), t_return after departure (t_dmax - t_dep; NaN where not returned or no cache)."""
    d = pd.read_parquet(opening.TABLE, columns=["flight_id", "profile_80", "opening_class"])
    t = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep", "duration"])
    d = d.merge(t, on="flight_id", how="left")
    d["terr"] = d["profile_80"].map(opening.SHORT)
    d["after"] = d["duration"] - d["t_dep"]
    b = dv.read_cache()
    b = b[b["kind"] == "B"].set_index("flight_id")["t_dmax"]
    d["t_ret"] = d["flight_id"].map(b) - d["t_dep"]
    return d.set_index("flight_id")


def cohort_labels(d, keep):
    """Series flight_id -> `<terr>/returned` for the returned flights in `keep` (boolean over d), `none/none` for the others."""
    lab = pd.Series("none/none", index=d.index)
    m = keep & (d["opening_class"] == "returned") & d["terr"].notna()
    lab[m] = d.loc[m, "terr"] + "/returned"
    return lab


def run_duration(parts, files, takeoff):
    d = returned_table()
    for lo, hi in DURATION_COHORTS_H:
        keep = ((d["after"] >= lo * H) & (d["after"] < hi * H)).to_numpy()
        lab = cohort_labels(d, keep)
        for t in TERR:
            n = int((lab == f"{t}/returned").sum())
            key = f"duration/{lo:g}-{hi:g}h/{t}"
            if n < MIN_COHORT:
                parts.setdefault(key, {"status": f"not run: {n} flights (< {MIN_COHORT})", "counts": {"flights": n}})
                save_parts(parts)
                continue
            do(parts, key, files, takeoff, f"{t}/returned", lab, min_flights=agg.MIN_FLIGHTS if n >= agg.MIN_FLIGHTS else MIN_COHORT)


def treturn_bins(d):
    """Bin edges (h) of t_return and the number of returned flights per terrain and bin."""
    ret = d[(d["opening_class"] == "returned") & d["t_ret"].notna()]
    return {f"{lo:g}-{hi:g}h": {t: int(((ret["terr"] == t) & (ret["t_ret"] >= lo * H) & (ret["t_ret"] < hi * H)).sum()) for t in TERR} for lo, hi in zip(TRETURN_EDGES_H[:-1], TRETURN_EDGES_H[1:])}


def run_treturn(parts, files, takeoff):
    d = returned_table()
    parts["treturn_bins"] = treturn_bins(d)
    save_parts(parts)
    for lo, hi in zip(TRETURN_EDGES_H[:-1], TRETURN_EDGES_H[1:]):
        keep = ((d["t_ret"] >= lo * H) & (d["t_ret"] < hi * H)).to_numpy()
        lab = cohort_labels(d, keep)
        for t in TERR:
            n = int((lab == f"{t}/returned").sum())
            key = f"treturn/{lo:g}-{hi:g}h/{t}"
            med = float(d.loc[lab.index[lab == f"{t}/returned"], "t_ret"].median()) if n else None
            if n < MIN_COHORT:
                parts.setdefault(key, {"status": f"not run: {n} flights (< {MIN_COHORT})", "counts": {"flights": n}, "median_t_return_s": med})
                save_parts(parts)
                continue
            do(parts, key, files, takeoff, f"{t}/returned", lab, extra_lags=(0.5 * med, med, 2 * med), min_flights=agg.MIN_FLIGHTS if n >= agg.MIN_FLIGHTS else MIN_COHORT)
            parts[key]["median_t_return_s"] = med
            save_parts(parts)


TARGETS = {"headline_HM": ("high", None, "AlphaFlightNineThreeFiveZeroHM"), "open_LL": ("lowland/open", "labels", "AlphaOpenNineThreeFiveZeroLL"), "open_HM": ("high/open", "labels", "AlphaOpenNineThreeFiveZeroHM")}


def run_takeoff(parts, files, takeoff):
    labels = oa.class_labels()
    for name, (subset, lab, _) in TARGETS.items():
        for mode in ("pilot_day", "site_day", "pilot_site"):
            do(parts, f"takeoff/{name}/{mode}", files, takeoff, subset, labels if lab else None, mode)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=("duration", "treturn", "takeoff"), required=True)
    a = p.parse_args()
    files, takeoff = files_takeoff()
    parts = load_parts()
    {"duration": run_duration, "treturn": run_treturn, "takeoff": run_takeoff}[a.part](parts, files, takeoff)


if __name__ == "__main__":
    main()
