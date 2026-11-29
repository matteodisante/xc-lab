"""The cache of run_group.py for the analyses of the group step: its files, the stretches' columns, the pilot x block cells of
the bands (shared by the three populations, so that a gap between two of them has its own band) and the draws.
"""

import json
import sys
from pathlib import Path

import numpy as np

from analyses.motion.decomposition import aggregate, twoway
from analyses.motion.group import populations as pop
from analyses.motion.group.run_group import CACHE, NAME

SAMPLE = "--sample" in sys.argv  # the trial cache of run_group.py and out/sample
OUT = Path(__file__).parent / "out" / ("sample" if SAMPLE else "full")
SUPPORT, MIN_FLIGHTS = aggregate.SUPPORT, aggregate.MIN_FLIGHTS  # as step 1: a stretch enters the lag tau when T >= tau / 0.8; a lag keeps 100 flights
N_BOOT = 200  # draws of each one-way bootstrap (600 in all); why: as the model and durations steps
META = ("flight_id", "pilot", "block", "population", "piece", "T", "L", "v", "n_glides", "n_breaks")


def files(cache=CACHE / NAME / ("sample" if SAMPLE else "")):
    return sorted(cache.glob("chunk_*.npz"))


def read_meta(files):
    """The columns META of the stretches over the chunks, in their order."""
    parts = {k: [] for k in META}
    for f in files:
        z = np.load(f)
        for k in META:
            parts[k].append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def cells(meta):
    """(cell of every stretch, pilot and block code of every cell, the draws of twoway.counts on them)."""
    cell, pilot, block = aggregate.cells(meta, meta["block"])
    counts = twoway.counts(pilot, block, np.random.default_rng(twoway.SEED), N_BOOT)
    return cell, pilot, block, counts


def only(meta, cell, population):
    """The cell of each stretch of `population` (index in pop.NAMES), -1 for the others."""
    return np.where(meta["population"] == population, cell, -1)


def counts_by_population(meta):
    """Stretches, flights, pilots and hours of each population."""
    out = {}
    for i, k in enumerate(pop.NAMES):
        m = meta["population"] == i
        out[k] = {"stretches": int(m.sum()), "flights": int(np.unique(meta["flight_id"][m]).size),
                  "pilots": int(np.unique(meta["pilot"][m]).size), "hours": float(meta["T"][m].sum() / 3600),
                  "median_s": float(np.median(meta["T"][m])), "over_one_hour": int((meta["T"][m] >= 3600).sum())}
    return out


def read(name):
    return json.loads((OUT / name).read_text())


def write(name, result):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(result))
