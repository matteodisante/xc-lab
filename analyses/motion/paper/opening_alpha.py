"""alpha* and the route / clock split of the motion paper per terrain x measured-opening class (returned / between / open).

The per-piece cache of run_objects.py carries the flight id, so no rerun: decomposition/aggregate.py is called on the pieces whose flight is in the class
(the `range` label of a piece is replaced by `<terrain>/<class>` from opening_rho02_08.parquet). Full aggregator JSONs go to
/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/opening_decomposition/<terrain>_<class>.json (skipped when they exist);
the quotes go to out/relief80_opening_alpha.json: alpha* (flight, route + clock, route, clock) and the terms of -ln alpha* (topology = route,
dynamics = clock, breaks) at 60 s, 1000 s, 9350 s and the longest lag with enough flights, with 90% bands (pilots x blocks, as every other alpha*).

    MOTION_POPULATION=relief80 common/memguard.sh 2.3 uv run python -m analyses.motion.paper.opening_alpha [--only high/returned]
"""

import argparse
import json
import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate as agg
from analyses.motion.decomposition import selection
from analyses.motion.paper import opening, summary

FOLDER = opening.EXTRA / "opening_decomposition"
OUT = opening.ALPHA_JSON
CLASSES = opening.CLASSES
TERR = ("lowland", "low", "high")
LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}


def class_labels():
    """Series flight_id -> `<terrain short>/<class>`."""
    d = pd.read_parquet(opening.TABLE, columns=["flight_id", "profile_80", "opening_class"])
    return pd.Series(d["profile_80"].map(opening.SHORT).to_numpy() + "/" + d["opening_class"].to_numpy(), index=d["flight_id"].to_numpy())


def run_one(subset, labels, files, takeoff):
    """Aggregator on the pieces of the flights of `subset` ('high/returned'); returns the JSON dict."""
    orig = agg.read_meta

    def read_meta(files_, extra=()):
        m = orig(files_, extra)
        if "range" in extra:
            m["range"] = labels.reindex(m["flight_id"]).fillna("none/none").to_numpy().astype(str)
        return m

    agg.read_meta = read_meta
    try:
        return agg.aggregate(files, takeoff, subset=subset)
    finally:
        agg.read_meta = orig


def at_lags(q, lags):
    """summary.at_lags, but a lag that the subset does not reach (fewer than 100 flights) is None; plus the longest lag."""
    out = {str(l): (summary.at(q, lags, l) if l in lags else None) for l in summary.LAGS_S}
    out["longest"] = summary.at(q, lags, lags[-1])
    return out


def quotes(dec):
    """The numbers of one subset: alpha* and terms at the quoted lags, counts, first lag where the flight's alpha* is under 1/2."""
    lags = dec["chain"]["lags"]
    out = {"counts": dec["counts"], "lags": lags, "flights_at_lag": dec["chain"]["flights"], "alpha": {}, "terms": {}, "shares": {}}
    for k in summary.OBJECTS:
        out["alpha"][k] = at_lags(dec["chain"]["alpha"][k], lags)
    for k in (*summary.TERMS, "composition", "flight"):
        out["terms"][k] = at_lags(dec["terms"][k], lags)
    for k in ("topology_share", "dynamics_share", "breaks_share"):
        out["shares"][k] = at_lags(dec[k], lags)
    out["flight_below_half_lag_s"] = dec["chain"]["flight_below_half_lag"]
    out["alpha_series"] = {k: dec["chain"]["alpha"][k] for k in ("flight", "route")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated subsets, e.g. high/returned")
    a = ap.parse_args()
    from analyses.motion.decomposition.run_objects import CACHE, NAME
    files = sorted((CACHE / NAME).glob("chunk_*.npz"))
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    labels = class_labels()
    FOLDER.mkdir(parents=True, exist_ok=True)
    subsets = a.only.split(",") if a.only else [f"{t}/{c}" for t in TERR for c in CLASSES]
    for s in subsets:
        f = FOLDER / (s.replace("/", "_") + ".json")
        if f.exists():
            continue
        res = run_one(s, labels, files, takeoff)
        f.write_text(json.dumps(res))
        print(f"{s}: {res['counts']['flights']} flights, {res['counts']['pieces']} pieces, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)
    out = {}
    for t in TERR:
        for c in CLASSES:
            f = FOLDER / f"{t}_{c}.json"
            if f.exists():
                out[f"{LONG[t]}/{c}"] = quotes(json.loads(f.read_text()))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(fz.stamp(out, "relief80, alpha* of the opening classes (the per-subset aggregates of this folder)"), indent=1))


if __name__ == "__main__":
    main()
