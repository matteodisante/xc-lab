"""alpha* per terrain x opening class on a fixed-duration cohort, next to the all-flights headline (referee fix 2: survivorship).

The longest lags are reached only by the long flights, so the alpha*(tau) of a class at 9350 s is the one of the flights that survive to that lag. Here the flights are the same at every
lag: the cohort of flights whose time after departure (duration - t_dep of the departure table) is at least H = 3 h (and 2 h as a check). decomposition.aggregate is run on the
pieces of the cut cache (MOTION_DEPARTURE=dep3km) of the flights of the cohort with the opening_alpha.py machinery (the `range` label of a piece = `<terrain>/<class>` for the flights of
the cohort, `none/none` for the others); the aggregator keeps a lag while >= 100 flights reach it, so a cohort that is too small stops earlier or is not run (`status`).
paper/cohort.py is not this: it splits C(u) by route length, not alpha* by duration.

Quoted at the lags 1000, 2760 (the grid lag nearest to 3000 s: the decomposition grid has no 3000), 9350 s and the last supported lag: alpha* of flight, route + clock, route, clock, with the
90% band (pilots x blocks), and the number of flights that reach the lag. `headline` = the same numbers on all flights of the class (relief80dep_opening.json, alpha_series for flight and route,
the quoted lags for the other objects at 1000 and 9350 s). Full aggregator JSONs in /Volumes/SSD_DATA/xc-lab/motion/relief80_extra/opening_decomposition_dep3km_cohort<H>h/.
Output out/relief80dep_cohort_rho.json.

    MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 3 uv run python -m analyses.motion.paper.alpha_cohort_rho
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import selection
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening, summary
from analyses.motion.paper import opening_alpha as oa

assert selection.DEP == "dep3km", "run with MOTION_DEPARTURE=dep3km"
HERE = Path(__file__).parent
OUT = fz.out("relief80dep_cohort_rho.json")
HEADLINE = fz.out("relief80dep_opening.json")
HOURS = (3,) if fz.FREEZE else (3, 2)  # the outline quotes the 3 h cohort only
LAGS_QUOTED = (1000, 2760, 9350)
OBJECTS = summary.OBJECTS
MIN_FLIGHTS = 100  # aggregate.MIN_FLIGHTS: flights a lag must keep


def folder(h):
    return opening.EXTRA / f"opening_decomposition_dep3km{'_freeze' if fz.FREEZE else ''}_cohort{h}h"


def cohort_labels(h):
    """Series flight_id -> `<terrain short>/<class>` for the flights with a departure and at least h hours after it, `none/none` for the others."""
    lab = oa.class_labels()
    t = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep", "duration"])
    after = pd.Series((t["duration"] - t["t_dep"]).to_numpy(float), index=t["flight_id"].to_numpy())
    ok = (after.reindex(lab.index) >= h * 3600).to_numpy()  # NaN (no departure) compares False
    return lab.where(ok, "none/none")


def cell_flights(lab):
    """{`<terrain>/<class>`: number of flights of the cohort}."""
    vc = lab.value_counts()
    return {f"{t}/{c}": int(vc.get(f"{t}/{c}", 0)) for t in oa.TERR for c in oa.CLASSES}


def at(q, lags, lag):
    """{"lag", "value", "band"} of a chain quote at `lag` (None when the chain stops before it)."""
    return summary.at(q, lags, lag) if lag in lags else None


def quote(dec):
    """alpha* of the four objects at LAGS_QUOTED and at the last supported lag, with the flights that reach each."""
    lags = dec["chain"]["lags"]
    fl = dict(zip(lags, dec["chain"]["flights"]))
    out = {"counts": dec["counts"], "last_lag_s": lags[-1], "alpha": {}, "flights_at_lag": {str(l): fl.get(l) for l in LAGS_QUOTED}}
    out["flights_at_lag"]["longest"] = fl[lags[-1]]
    for k in OBJECTS:
        q = dec["chain"]["alpha"][k]
        out["alpha"][k] = {**{str(l): at(q, lags, l) for l in LAGS_QUOTED}, "longest": summary.at(q, lags, lags[-1])}
    return out


def headline(cell):
    """The same quotes for all flights of the class, from relief80dep_opening.json (alpha_series carries flight and route at every lag; the others only at 1000 and 9350 s)."""
    lags = cell["lags"]
    fl = dict(zip(lags, cell["flights_at_lag"]))
    out = {"counts": cell["counts"], "last_lag_s": lags[-1], "flights_at_lag": {str(l): fl.get(l) for l in LAGS_QUOTED}, "alpha": {}}
    out["flights_at_lag"]["longest"] = fl[lags[-1]]
    for k in OBJECTS:
        if k in cell["alpha_series"]:
            q = cell["alpha_series"][k]
            out["alpha"][k] = {**{str(l): at(q, lags, l) for l in LAGS_QUOTED}, "longest": summary.at(q, lags, lags[-1])}
        else:
            a = cell["alpha"][k]
            out["alpha"][k] = {str(l): a.get(str(l)) for l in (1000, 9350)} | {"longest": a["longest"]}
    return out


def run(h):
    lab = cohort_labels(h)
    n = cell_flights(lab)
    from analyses.motion.decomposition.run_objects import CACHE, NAME
    files = sorted((CACHE / NAME).glob("chunk_*.npz"))
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    folder(h).mkdir(parents=True, exist_ok=True)
    res = {"cohort_hours": h, "flights_in_cohort": n, "cells": {}}
    for s, nf in n.items():
        key = oa.LONG[s.split("/")[0]] + "/" + s.split("/")[1]
        if nf < MIN_FLIGHTS:
            res["cells"][key] = {"status": f"not run: {nf} flights in the cohort (< {MIN_FLIGHTS})"}
            continue
        f = folder(h) / (s.replace("/", "_") + ".json")
        if not f.exists():
            f.write_text(json.dumps(oa.run_one(s, lab, files, takeoff)))
        res["cells"][key] = {"status": "ok", **quote(json.loads(f.read_text()))}
        print(h, s, nf, "flights; last lag", res["cells"][key]["last_lag_s"], flush=True)
    return res


def main():
    head = json.loads(HEADLINE.read_text())["alpha"]
    LONG = oa.LONG
    out = {"params": {"hours": HOURS, "lags_s": LAGS_QUOTED, "note": "2760 s is the grid lag nearest to 3000 s; cohort = flights with a departure and >= H h after it; "
                      "aggregate keeps a lag while >= 100 flights reach it", "headline": HEADLINE.name},
           "headline": {f"{LONG[t]}/{c}": headline(head[f"{LONG[t]}/{c}"]) for t in oa.TERR for c in oa.CLASSES}}
    for h in HOURS:
        out[f"cohort_{h}h"] = run(h)
    fz.stamp(out, "relief80, routes after the departure cut (dep3km), cohorts of flights with at least H h after departure")
    OUT.write_text(json.dumps(out, indent=1))
    print("->", OUT)


if __name__ == "__main__":
    main()
