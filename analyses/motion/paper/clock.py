"""The clock per terrain: rates per hour and time shares of the phases of a flight, means over flights with pilot x block bands.

From the phases of durations/phases.py (glide = a `transition` run, climb, search) and the pieces of the decomposition cache (T, L).
Per flight: T = the time of its kept pieces, rate of a phase = its count per hour of T, share of a phase = its summed duration over the
summed duration of the three phases (the durations carry the logger interval, so the three add up to a little over T), speed = route length
over T. The estimate is the mean over the flights; the band is the 90% interval of the pilot, block and cell bootstraps of the pieces (twoway.counts; the 95% pigeonhole pilot x day percentile band under XC_FREEZE):
a draw weights the (pilot, block) cells and the flights of a cell are summed, so every flight keeps weight one.

    common/memguard.sh 3 uv run python -m analyses.motion.paper.clock [--subset high/all/closed ...]    # out/clock/<subset>.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate, selection, twoway
from analyses.motion.decomposition.run_objects import CACHE as STEP1
from analyses.motion.decomposition.run_objects import NAME as STEP1_NAME
from analyses.motion.durations import phases

OUT = fz.out("x.json").parent / ("clock_" + selection.DEP if selection.DEP else "clock")  # MOTION_DEPARTURE=dep3km: the run cut at departure
KINDS = ("glide", "search", "climb")
N_BOOT = fz.nboot(200)
QUANTITIES = ([f"rate_{k}" for k in KINDS] + [f"share_{k}" for k in KINDS] + ["speed", "time_h"])


def read_pieces(folder):
    """flight_id, piece, range, T, L, n_glides of every piece of a decomposition cache folder."""
    cols = ("flight_id", "piece", "range", "T", "L", "n_glides", "date")
    parts = []
    for f in sorted(Path(folder).glob("chunk_*.npz")):
        with np.load(f) as z:
            parts.append(pd.DataFrame({k: z[k] for k in cols}))
    return pd.concat(parts, ignore_index=True)


def flight_table(pieces, ph):
    """One row per flight of the kept pieces `pieces` (flight_id, piece, T, L) and phases `ph` (flight_id, piece, kind, duration, pilot, block):
    T_s, L_m, n_<kind>, d_<kind> (s) and the pilot and block codes."""
    pieces = pieces[pieces["n_glides"] >= aggregate.MIN_GLIDES]
    f = pieces.groupby("flight_id").agg(T_s=("T", "sum"), L_m=("L", "sum"))
    ph = ph[ph["kind"].isin(KINDS)].merge(pieces[["flight_id", "piece"]], on=["flight_id", "piece"])
    n = ph.groupby(["flight_id", "kind"], observed=True)["duration"].agg(["size", "sum"]).unstack("kind", fill_value=0)
    for k in KINDS:
        f[f"n_{k}"] = n[("size", k)].reindex(f.index).fillna(0)
        f[f"d_{k}"] = n[("sum", k)].reindex(f.index).fillna(0)
    who = ph.groupby("flight_id")[["pilot", "block"]].first()
    f = f.join(who, how="inner")
    if "date" in pieces.columns:  # the pigeonhole freeze draws calendar days
        f["date"] = pieces.groupby("flight_id")["date"].first().reindex(f.index)
    return f.reset_index()


def per_flight(f):
    """The quantities of QUANTITIES per flight (DataFrame)."""
    d = pd.DataFrame(index=f.index)
    hours = f["T_s"] / 3600
    total = sum(f[f"d_{k}"] for k in KINDS)
    for k in KINDS:
        d[f"rate_{k}"] = f[f"n_{k}"] / hours
        d[f"share_{k}"] = f[f"d_{k}"] / total
    d["speed"] = f["L_m"] / f["T_s"]
    d["time_h"] = hours
    return d


def stats(f, size=N_BOOT, seed=twoway.SEED):
    """{quantity: {"value", "band": [lo, hi]}} of the mean over the flights of `f` (table of flight_table), and the counts."""
    d = per_flight(f)
    cell, pilot, blk = twoway.cell_codes(f["pilot"].to_numpy(), f["block"].to_numpy())
    n_cells = cell.max() + 1
    cnt = np.bincount(cell, minlength=n_cells).astype(float)
    sums = np.stack([np.bincount(cell, d[q].to_numpy(), minlength=n_cells) for q in QUANTITIES], 1)  # (cells, quantities)
    day = twoway.cell_first(cell, twoway.day_codes(f["date"].to_numpy(), f["flight_id"].to_numpy())) if fz.FREEZE else None
    w = np.vstack([np.ones((1, n_cells)), twoway.counts(pilot, blk, np.random.default_rng(seed), size, day=day).astype(float)])
    boot = (w @ sums) / (w @ cnt)[:, None]
    out = {}
    for j, q in enumerate(QUANTITIES):
        r = twoway.quote(boot[:, j])
        out[q] = {"value": r["value"], "band": r["band"]}
    return out, {"flights": int(len(f)), "pilots": int(pilot.max() + 1), "blocks": int(blk.max() + 1), "cells": int(n_cells)}


def run(subset, size=N_BOOT):
    t0 = time.time()
    pieces = read_pieces(STEP1 / STEP1_NAME)
    pieces = pieces[selection.in_subset(pieces["range"], subset)]
    ph = pd.read_parquet(phases.CACHE / phases.NAME / "phases.parquet", columns=["flight_id", "piece", "kind", "duration", "pilot", "block"])
    ph = ph.merge(pieces[["flight_id", "piece"]], on=["flight_id", "piece"])
    f = flight_table(pieces, ph)
    res, counts = stats(f, size)
    return {"subset": subset, "counts": counts, "quantities": res, "n_boot": size, "seconds": time.time() - t0}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset", action="append", help="repeatable; default: the subsets of run_relief80")
    args = p.parse_args()
    from analyses.motion.paper import run_relief80 as rr
    OUT.mkdir(parents=True, exist_ok=True)
    for s in args.subset or (rr.MAIN + rr.ROBUST):
        r = fz.stamp(run(s), "relief80, phase clock of the pieces after the departure cut (dep3km)" if selection.DEP else "relief80, phase clock of whole flights", n_boot=N_BOOT)
        (OUT / (s.replace("/", "_") + ".json")).write_text(json.dumps(r))
        c = r["counts"]
        print(f"{s}: {c['flights']} flights, glide share {r['quantities']['share_glide']['value']:.3f}, {r['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
