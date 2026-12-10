"""The cache of run_group.py for the analyses of the group step: its files, the stretches' columns, the pilot x block cells of
the bands (shared by the three populations, so that a gap between two of them has its own band) and the draws.

`--opening <returned|between|open>` keeps the stretches of the flights of that measured-opening class (rho of paper/opening.py, joined by flight_id), on top of
`--subset`, and writes to out/<mode>/<subset>_<class>/.

`--team without|only` drops or keeps the flights of the team proxy (team_proxy.py); the output folder gets the suffix `_noteam` / `_team`.

`--subset <prefix>` (read from the command line at import, as `--sample`) keeps the stretches of the pieces whose `range` label is the prefix
or under it, and writes to out/<mode>/<subset>/. The cache has no label: it is taken from the decomposition cache of the mode by
(flight_id, piece), where the stretch's piece of step 1 is.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate, selection, twoway
from analyses.motion.decomposition.run_objects import CACHE as STEP1
from analyses.motion.decomposition.run_objects import NAME as STEP1_NAME
from analyses.motion.group import populations as pop
from analyses.motion.group.run_group import CACHE, NAME

SAMPLE = "--sample" in sys.argv  # the trial cache of run_group.py and out/sample
SUBSET = selection.subset_arg()


def option(name, argv=None):
    """The value of `--name` on the command line, or None."""
    argv = sys.argv if argv is None else argv
    for i, a in enumerate(argv):
        if a == f"--{name}" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
    return None


OPENING = option("opening")  # returned, between, open or None
OPENING_TABLE = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/opening_rho02_08.parquet")
TEAM = option("team")  # without, only or None
assert TEAM in (None, "without", "only"), "--team is without or only"
_TAG = "/".join([x for x in (OPENING, {"without": "noteam", "only": "team"}.get(TEAM)) if x])
OUT = selection.out_dir(Path(__file__).parent / "out", f"{SUBSET or 'all'}/{_TAG}" if _TAG else SUBSET, SAMPLE)
if fz.FREEZE:  # the number freeze (XC_FREEZE=1): out/freeze/relief80/<subset>, not out/relief80_freeze/<subset>
    OUT = Path(__file__).parent / "out" / "freeze" / "relief80" / OUT.name


def opening_flights(cls=None):
    """Array of the flight ids whose measured opening class is `cls` (default: the --opening class)."""
    d = pd.read_parquet(OPENING_TABLE, columns=["flight_id", "opening_class"])
    return d.loc[d["opening_class"] == (cls or OPENING), "flight_id"].to_numpy(np.int64)
SUPPORT, MIN_FLIGHTS = aggregate.SUPPORT, aggregate.MIN_FLIGHTS  # as step 1: a stretch enters the lag tau when T >= tau / 0.8; a lag keeps 100 flights
N_BOOT = fz.nboot(200)  # draws of each one-way bootstrap (600 in all); why: as the model and durations steps. Under XC_FREEZE: 1000 pigeonhole draws (pilot x calendar day)
META = ("flight_id", "pilot", "date", "block", "population", "piece", "T", "L", "v", "n_glides", "n_breaks")
PIECE_KEY = 100_000  # as durations/phases.py


def files(cache=CACHE / NAME / ("sample" if SAMPLE else "")):
    return sorted(cache.glob("chunk_*.npz"))


def in_population(flight_id):
    """Boolean array: the flights that are in motion's population (departure.population(): both departures; the manifest of analyses/motion/manifest.py). The group cache was built on the
    raw-fix departure alone, so it keeps ~200 flights that motion dropped; every number of the groups paper counts only the flights of the manifest."""
    from analyses.motion.paper import departure as dp
    return np.isin(np.asarray(flight_id, np.int64), np.fromiter(dp.population(), np.int64))


def read_meta(files):
    """The columns META of the stretches over the chunks, in their order, and `inside`: the stretches of the subset (all without one)."""
    parts = {k: [] for k in META}
    for f in files:
        z = np.load(f)
        for k in META:
            parts[k].append(z[k])
    meta = {k: np.concatenate(v) for k, v in parts.items()}
    meta["inside"] = in_population(meta["flight_id"])
    if SUBSET:
        ranges = selection.piece_ranges(STEP1 / STEP1_NAME)
        label = pd.Series(ranges["range"].to_numpy(), index=ranges["flight_id"].to_numpy(np.int64) * PIECE_KEY + ranges["piece"].to_numpy(np.int64))
        got = label.reindex(meta["flight_id"].astype(np.int64) * PIECE_KEY + meta["piece"].astype(np.int64))
        assert got.notna().all(), "a stretch has a piece that the decomposition cache lacks"
        meta["inside"] &= selection.in_subset(got.to_numpy(), SUBSET)
    if OPENING:
        meta["inside"] &= np.isin(meta["flight_id"], opening_flights())
    if TEAM:
        from analyses.motion.group import team_proxy
        meta["inside"] &= np.isin(meta["flight_id"], team_proxy.team_flights()) == (TEAM == "only")
    return meta


def cells(meta):
    """(cell of every stretch, pilot and block code of every cell, the draws of twoway.counts on them)."""
    cell, pilot, block = aggregate.cells_inside(meta, meta["block"], meta["inside"])
    day = aggregate.cell_days(meta, cell) if fz.FREEZE else None  # the pigeonhole draws pilots and calendar days
    counts = twoway.counts(pilot, block, np.random.default_rng(twoway.SEED), N_BOOT, day=day)
    return cell, pilot, block, counts


def flight_dates():
    """Series by flight_id of the calendar date of the flights of the cache chunks."""
    parts = [pd.DataFrame({"flight_id": z["flight_id"], "date": z["date"]}) for z in map(np.load, files())]
    return pd.concat(parts).drop_duplicates("flight_id").set_index("flight_id")["date"]


def only(meta, cell, population):
    """The cell of each stretch of `population` (index in pop.NAMES), -1 for the others (those outside the subset have -1 already)."""
    return np.where(meta["population"] == population, cell, -1)


def counts_by_population(meta):
    """Stretches, flights, pilots and hours of each population."""
    out = {}
    for i, k in enumerate(pop.NAMES):
        m = (meta["population"] == i) & meta["inside"]
        out[k] = {"stretches": int(m.sum()), "flights": int(np.unique(meta["flight_id"][m]).size),
                  "pilots": int(np.unique(meta["pilot"][m]).size), "hours": float(meta["T"][m].sum() / 3600),
                  "median_s": float(np.median(meta["T"][m])), "over_one_hour": int((meta["T"][m] >= 3600).sum())}
    return out


def read(name):
    return json.loads((OUT / name).read_text())


def write(name, result):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(result))
