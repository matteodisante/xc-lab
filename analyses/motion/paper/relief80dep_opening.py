"""The rho-class numbers of the motion paper after the departure cut: out/relief80dep_opening.json (same layout as relief80_opening.json).

rho of a flight and its class are those of the whole flight (opening_rho02_08.parquet); only the part of the flight after the departure (first exit beyond 3 km from the
first fix, departure_3km.parquet) enters. Stages (each skips what exists):
  alpha   alpha* and the route / clock split per terrain x class: opening_alpha.py on the cut decomposition cache (MOTION_DEPARTURE=dep3km), folders
          relief80_extra/opening_decomposition_dep3km/, quotes out/relief80dep_opening_alpha.json
  legs    C(u) and lobe per terrain x class: opening_legs.py on the coarse routes cut at s_dep (relief80_legs.cut_route), cells
          relief80_extra/opening_legs_cells_dep3km.npz, out/relief80dep_opening_legs.json
  rates   turn-backs per 100 km after departure per terrain x class (events with t >= t_dep over the route after s_dep; flights with a departure only), two-way 90% band
  merge   out/relief80dep_opening.json: counts and rho histogram of the flights with a departure, `rate_per_100km` = after departure, legs, alpha

    MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 2.3 uv run python -m analyses.motion.paper.relief80dep_opening [--stage alpha|legs|rates|merge|all] [--workers 2]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import selection
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.unified import relief80_common as rc

assert selection.DEP == "dep3km", "run with MOTION_DEPARTURE=dep3km"
HERE = Path(__file__).parent
FZ = "_freeze" if fz.FREEZE else ""  # the number freeze (XC_FREEZE=1) has its own caches: bootstrap draws differ
FOLDER = opening.EXTRA / f"opening_decomposition_dep3km{FZ}"
CELLS = opening.EXTRA / f"opening_legs_cells_dep3km{FZ}.npz"
ALPHA_JSON = fz.out("relief80dep_opening_alpha.json")
LEGS_JSON = fz.out("relief80dep_opening_legs.json")
RATES_JSON = fz.out("relief80dep_opening_rates.json")
OUT = fz.out("relief80dep_opening.json")


def stage_alpha():
    from analyses.motion.paper import opening_alpha as oa

    oa.FOLDER, oa.OUT = FOLDER, ALPHA_JSON
    sys.argv = ["opening_alpha"]
    oa.main()


def stage_legs(workers):
    from analyses.motion.paper import opening_legs as ol
    from analyses.motion.unified import relief80_legs as rl

    t = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep"])
    assert (t["flight_id"].to_numpy() == rc.load_flights(with_profile90=False)["flight_id"].to_numpy()).all()
    rl._STATE["sdep"] = t["s_dep"].to_numpy(float)
    ol.CELLS, ol.OUT = CELLS, LEGS_JSON
    sys.argv = ["opening_legs", "--workers", str(workers)]
    ol.main()


def rates_after(t, events, n_boot=opening.N_BOOT):
    """Turn-backs per 100 km after departure per terrain x opening class of the departure table `t` (with columns terrain, opening_class, pilot, date, closed, s_dep,
    t_dep, L, flight_id): events at or after t_dep over the route after s_dep, flights with a departure only. Keys `<terrain>/<class|all>` as opening.rate_by_class."""
    nb, na = dp.tb_counts(t, events)
    fl = rc.load_flights(with_profile90=False)
    assert (fl["flight_id"].to_numpy() == t["flight_id"].to_numpy()).all()
    tw = rc.TwoWay(fl, n_boot=n_boot, seed=opening.SEED)
    dep = t["t_dep"].notna().to_numpy()
    L_after = np.where(dep, t["L"].to_numpy(float) - np.nan_to_num(t["s_dep"].to_numpy(float)), 0.0)
    out = {}
    for terr in opening.TERRAINS:
        for cl in ("all",) + opening.CLASSES:
            m = (t["terrain"] == terr).to_numpy() & dep & ((t["opening_class"] == cl).to_numpy() if cl != "all" else True) & (L_after > 0)
            if m.sum() < 30:
                continue
            r, lo, hi = rc.boot_rate(na, L_after, m, tw)
            out[f"{terr}/{cl}"] = {"n_flights": int(m.sum()), "n_turnbacks": int(na[m].sum()), "length_km": float(L_after[m].sum() / 1e3), "per_100km": r, "band90": [lo, hi],
                                   "share_with_turnback": float((na[m] > 0).mean())}
    return out


def stage_rates():
    t = pd.read_parquet(dp.TABLE)
    ev = pd.read_parquet(rc.CACHE.parent / "turnbacks_events.parquet", columns=["flight_id", "t_since_start_s"])
    RATES_JSON.write_text(json.dumps(fz.stamp(rates_after(t, ev), "relief80, routes after the departure cut (dep3km): turn-back rates per terrain x opening class"), indent=1))


def stage_merge():
    t = pd.read_parquet(dp.TABLE)
    d = pd.read_parquet(opening.TABLE)
    assert (d["flight_id"].to_numpy() == t["flight_id"].to_numpy()).all()
    d = d[t["t_dep"].notna().to_numpy()]
    rates = json.loads(RATES_JSON.read_text())
    rates.pop("params", None)  # the provenance of the stage file; the merged file has its own
    res = {"counts": opening.counts(d), "rho_hist": opening.rho_histogram(d), "rate_per_100km": rates,
           "params": {"low": opening.LOW, "high": opening.HIGH, "n_boot": opening.N_BOOT, "seed": opening.SEED, "bootstrap": fz.label("two-way, pilots x days, 90% band"),
                      "rho": "chord / dmax_m of the whole flight", "table": str(opening.TABLE), "departure_table": str(dp.TABLE), "cut": "flights from departure (3 km from the first fix) on",
                      "rate_per_100km": "turn-backs at t >= t_dep per 100 km of route after s_dep, flights with a departure"}}
    for key, path in (("legs", LEGS_JSON), ("alpha", ALPHA_JSON)):
        if path.exists():
            res[key] = json.loads(path.read_text())
            if key == "alpha":
                res[key].pop("params", None)  # keyed by terrain / class: the provenance stays in the stage file and in the merged params
    fz.stamp(res, "relief80, routes after the departure cut (dep3km)")
    OUT.write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=("alpha", "legs", "rates", "merge", "all"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.stage in ("rates", "all"):
        stage_rates()
    if a.stage in ("legs", "all"):
        stage_legs(a.workers)
    if a.stage in ("alpha", "all"):
        stage_alpha()
    if a.stage in ("merge", "all"):
        stage_merge()


if __name__ == "__main__":
    main()
