"""The phases of the pieces of the decomposition, from the runs of the refit labels: glides, searches, climbs and breaks,
each with its duration and whether a gap cut it.

Population: the pieces kept in step 1 (decomposition cache: declared open, logger up to 5 s, at least 90% of the route
in the masks, at least one glide). A piece is a label piece: its runs are the rows of `phase_segments.parquet` from one
`left_censored` run to the next, so the j-th piece of a flight in the cache is the j-th run sequence of that flight in
the file (checked: the first run starts at t0 of the cache minus one shift per flight, the last ends at t0 + T, and the
glides are the cache's n_glides).

Phases: a glide is a `transition` run, a climb a `climb` run, a break a maximal stretch of search and climb runs of a
piece (before the first glide and after the last included). A search is classified by its neighbours in the piece, as
phase_terms.py: found (glide, climb), refound (climb, climb), failed (glide, glide), exit (climb, glide); a search at
take-off or landing is `unknown`, as in phase_terms.py the one at the end of a segment. Duration of a run: t_end -
t_start + the logger interval of its flight (phase_terms.py); a break: from the start of its first run to the end of its
last run, plus the interval.

Censoring: a run meets the end of its piece where the file flags `left_censored` or `right_censored`. That end is the
take-off or the landing when it is the first or the last fix of the flight (the first t_start and the last t_end of
`phase_coverage.parquet`), not censored; any other end is a gap and the phase is cut there: its duration is a lower
bound, `censored`. A cut search is `cut` whatever its neighbours; a break is cut when its first run is cut at the start
or its last at the end.

Writes CACHE / NAME / phases.parquet (one row per phase: flight_id, piece, kind, cls, duration, censored, pilot, block)
and PARAMETERS.md; `--sample G` reads the first G row groups of the runs and writes to CACHE / NAME / sample.

    common/memguard.sh 3 uv run python -m analyses.motion.durations.phases
"""

import argparse
import json
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analyses.motion.decomposition import aggregate, selection
from analyses.motion.decomposition.run_objects import CACHE as STEP1
from analyses.motion.decomposition.run_objects import NAME as STEP1_NAME

LAB = Path(__file__).resolve().parents[3]
CACHE = selection.cache_root("durations")  # mountain: SSD_DISANTE, lowland: SSD_DATA/xc-lab/motion/lowland
NAME = selection.cache_name("refit_declared_dt5_mask90_glide1")  # the pieces of step 1 with at least MIN_GLIDES glides
RUNS = selection.REFIT / "phase_segments.parquet"
COVERAGE = selection.REFIT / "phase_coverage.parquet"
CODE = {"climb": 0, "search": 1, "transition": 2}
KINDS = ("climb", "search", "glide")
EDGE = -1  # the neighbour of a run at the end of its piece
PIECE_KEY = 100_000  # the key of a piece is flight_id * PIECE_KEY + its number in the flight
COLUMNS = ["flight_id", "segment_id", "phase", "t_start", "t_end", "left_censored", "right_censored"]


def kept_pieces():
    """The pieces of step 1 with MIN_GLIDES glides, one row each: flight_id, piece, segment, t0, dt, T, n_glides, and the
    dense codes pilot and block (blocks of the flights outside the grouping run as aggregate.fill_blocks)."""
    names = ("flight_id", "piece", "segment", "t0", "dt", "T", "n_glides", "pilot", "date", "block")
    parts = []
    for f in sorted((STEP1 / STEP1_NAME).glob("chunk_*.npz")):
        with np.load(f) as z:
            parts.append({k: z[k] for k in names})
    meta = {k: np.concatenate([p[k] for p in parts]) for k in names}
    keep = meta["n_glides"] >= aggregate.MIN_GLIDES
    meta = {k: v[keep] for k, v in meta.items()}
    cat = pd.read_csv(selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    block, _ = aggregate.fill_blocks(meta, takeoff)
    out = pd.DataFrame({k: meta[k] for k in ("flight_id", "piece", "segment", "t0", "dt", "T", "n_glides")})
    out["pilot"] = np.unique(meta["pilot"], return_inverse=True)[1].ravel()
    out["block"] = np.unique(block, return_inverse=True)[1].ravel()
    return out


def flight_ends(flights):
    """The first and the last fix of each of `flights` (viewer clock), from the segments of the coverage file."""
    c = pq.read_table(COVERAGE, columns=["flight_id", "t_start", "t_end"]).to_pandas()
    c["flight_id"] = c["flight_id"].astype(np.int64)
    c = c[c["flight_id"].isin(flights)].groupby("flight_id").agg(first=("t_start", "min"), last=("t_end", "max"))
    return c


def number_pieces(r):
    """The runs `r` (sorted by flight, segment, time) with `piece`, the number of their label piece in the flight."""
    left = r["left_censored"].to_numpy()
    flight = r["flight_id"].to_numpy()
    head = np.r_[True, flight[1:] != flight[:-1]]
    assert left[head].all(), "a flight does not start with a piece"
    piece = np.cumsum(left) - 1
    return r.assign(piece=piece - np.maximum.accumulate(np.where(head, piece, 0)))


def classify(r):
    """The phases of the runs `r`, all of kept pieces, sorted by flight and time, with the columns of COLUMNS, `piece`,
    `dt`, `first` and `last` (the ends of the flight): one row per glide, search, climb and break with kind, cls,
    duration, censored and t_start (the start of the phase, viewer clock)."""
    left, right = r["left_censored"].to_numpy(), r["right_censored"].to_numpy()
    cut_left = left & (r["t_start"].to_numpy() != r["first"].to_numpy())
    cut_right = right & (r["t_end"].to_numpy() != r["last"].to_numpy())
    code = r["phase"].map(CODE).to_numpy()
    before, after = np.where(left, EDGE, np.r_[EDGE, code[:-1]]), np.where(right, EDGE, np.r_[code[1:], EDGE])
    duration = r["t_end"].to_numpy() - r["t_start"].to_numpy() + r["dt"].to_numpy()
    glide, climb = CODE["transition"], CODE["climb"]
    search = code == CODE["search"]
    cls = np.select([search & (cut_left | cut_right), search & ((before == EDGE) | (after == EDGE)),
                     search & (before == glide) & (after == climb), search & (before == climb) & (after == climb),
                     search & (before == glide) & (after == glide), search & (before == climb) & (after == glide)],
                    ["cut", "unknown", "found", "refound", "failed", "exit"], "")
    runs = pd.DataFrame({"flight_id": r["flight_id"].to_numpy(), "piece": r["piece"].to_numpy(), "kind": np.array(KINDS)[code],
                         "cls": cls, "duration": duration, "censored": cut_left | cut_right, "t_start": r["t_start"].to_numpy()})
    # a break: the search and climb runs between two glides, or between a glide and the end of the piece
    rest = code != glide
    start = rest & (left | (before == glide))
    number = np.cumsum(start)[rest]
    g = pd.DataFrame({"b": number, "flight_id": r["flight_id"].to_numpy()[rest], "piece": r["piece"].to_numpy()[rest],
                      "t_start": r["t_start"].to_numpy()[rest], "t_end": r["t_end"].to_numpy()[rest], "dt": r["dt"].to_numpy()[rest],
                      "cut_left": cut_left[rest], "cut_right": cut_right[rest]}).groupby("b").agg(
        flight_id=("flight_id", "first"), piece=("piece", "first"), t_start=("t_start", "first"), t_end=("t_end", "last"),
        dt=("dt", "first"), cut_left=("cut_left", "first"), cut_right=("cut_right", "last"))
    breaks = pd.DataFrame({"flight_id": g["flight_id"], "piece": g["piece"], "kind": "break", "cls": "",
                           "duration": g["t_end"] - g["t_start"] + g["dt"], "censored": g["cut_left"] | g["cut_right"], "t_start": g["t_start"]})
    return pd.concat([runs, breaks], ignore_index=True)


def check(r, pieces):
    """Which of the pieces of `pieces` (indexed by key) that the runs `r` reach do not fit the cache: the span of the runs
    against T, the shift between the clocks against the one of the flight, the glides against n_glides. A boolean Series
    by key for each."""
    g = r.groupby("key")
    first, span = g["t_start"].first(), g["t_end"].last() - g["t_start"].first()
    p = pieces.loc[span.index]
    shift = (p["t0"] - first).groupby(p["flight_id"].to_numpy())
    return {"span": (span - p["T"]).abs() > 1e-6, "shift": (shift.transform("max") - shift.transform("min")) > 1e-6,
            "glides": (r["phase"] == "transition").groupby(r["key"]).sum() != p["n_glides"]}


def phases_of(runs, pieces, ends):
    """The phases of the kept pieces in the runs of one row group (pandas), and the counters of the group: the pieces
    reached, those dropped for not fitting the cache (check), those with no runs."""
    runs = runs.assign(flight_id=runs["flight_id"].astype(np.int64))
    runs = runs[runs["flight_id"].isin(pieces["flight_id"])].sort_values(["flight_id", "segment_id", "t_start"], kind="stable", ignore_index=True)
    r = number_pieces(runs)
    r["key"] = r["flight_id"] * PIECE_KEY + r["piece"]
    mine = pieces[pieces["flight_id"].isin(r["flight_id"])]
    r = r[r["key"].isin(mine.index)]
    bad = check(r, mine)
    wrong = set().union(*(set(v[v].index) for v in bad.values()))
    r = r[~r["key"].isin(wrong)].join(mine[["dt"]], on="key").join(ends, on="flight_id")
    out = classify(r)
    out[["pilot", "block"]] = mine[["pilot", "block"]].reindex(out["flight_id"] * PIECE_KEY + out["piece"]).to_numpy()
    return out, {"pieces": len(mine), "no_runs": len(mine) - r["key"].nunique() - len(wrong), **{f"dropped_{k}": int(v.sum()) for k, v in bad.items()}}


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()


def write_parameters(folder, counts, seconds):
    (folder / "PARAMETERS.md").write_text(f"""# Phases of the pieces (motion plan, step 2)

Written by `xc-lab/analyses/motion/durations/phases.py` on {time.strftime("%Y-%m-%d %H:%M")}, {seconds:.0f} s.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{" (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""}.

- **Mode.** {selection.describe()}.
- **Population.** The pieces of `{STEP1 / STEP1_NAME}` with at least {aggregate.MIN_GLIDES} glide (the pieces of step 1).
- **Runs.** `{RUNS}`; the j-th label piece of a flight is the j-th piece of the cache; the flight ends are the first and
  last fix of `{COVERAGE}`.
- **Phases.** One row per glide (`transition` run), search, climb and break (maximal stretch of search and climb runs of a
  piece). Searches by their neighbours in the piece: found (glide, climb), refound (climb, climb), failed (glide, glide),
  exit (climb, glide), unknown (at take-off or landing), cut (cut by a gap).
- **Duration.** t_end - t_start + the logger interval, in seconds (as `groups/phase_terms.py`).
- **Censored.** A phase cut by a gap (an end of its piece that is neither the take-off nor the landing): its duration is a lower bound.
- **Columns.** flight_id, piece (its number in the flight, as the cache), kind (glide, search, climb, break), cls (the class of
  a search, else empty), duration (s), censored, t_start (start of the phase, viewer clock), pilot and block (dense codes of the pieces; the block of a flight outside the grouping run
  is its take-off site and day, as `decomposition/aggregate.py`).
- **Counts.** {json.dumps(counts)}.
""")


def cut_filter(t, key):
    """The rows of the phase table `t` (flight_id, piece, t_start, ...) that belong to a piece of `key` (flight_id, piece, pilot, block, t_dep_viewer; the cut pieces) and start at
    or after the departure of their flight; pilot and block replaced by those of the cut pieces."""
    t = t.merge(key, on=["flight_id", "piece"], how="inner")
    return t[t["t_start"] >= t["t_dep_viewer"]].drop(columns="t_dep_viewer").reset_index(drop=True)


def cut_phases():
    """MOTION_DEPARTURE=dep3km: the phases of the uncut table (same population) that start at or after the departure of their flight and belong to a piece of the cut
    decomposition cache (paper/run_dep3km.py: pieces with a glide after the cut, 30 s or more). A phase that starts before the departure is dropped whole, one that
    starts after keeps its full duration and censoring (the cut is not a gap). pilot and block are the codes of the cut pieces (kept_pieces)."""
    uncut = CACHE / NAME.replace(f"relief80_{selection.DEP}", "relief80") / "phases.parquet"
    cols = ["flight_id", "piece", "kind", "cls", "duration", "censored", "t_start"]
    t = pd.read_parquet(uncut, columns=cols)
    pieces = kept_pieces()
    meta = pd.concat([pd.read_parquet(f, columns=["flight_id", "t_dep_viewer"]) for f in sorted((STEP1 / STEP1_NAME / "meta").glob("chunk_*.parquet"))])
    key = pieces[["flight_id", "piece", "pilot", "block"]].merge(meta, on="flight_id", how="left")
    n_all = len(t)
    t = cut_filter(t, key)
    return t, {"pieces_in_cache": len(pieces), "phases_uncut": n_all, "phases": len(t)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=int, help="read the first G row groups of the runs, into sample/")
    args = p.parse_args()
    t0 = time.time()
    if selection.DEP:
        table, counts = cut_phases()
        folder = CACHE / NAME
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / "phases.parquet.tmp"
        table.astype({"kind": "category", "cls": "category", "duration": "int32", "pilot": "int32", "block": "int32"}).to_parquet(tmp)
        tmp.replace(folder / "phases.parquet")
        counts.update(by_kind=table["kind"].value_counts().to_dict(), censored=table.groupby("kind", observed=True)["censored"].sum().to_dict())
        write_parameters(folder, counts, time.time() - t0)
        (folder / "PARAMETERS.md").write_text((folder / "PARAMETERS.md").read_text() + "\n- **Departure cut.** MOTION_DEPARTURE=dep3km: the phases of the uncut table of the same population that "
                                               "start at or after t_dep (viewer clock, `meta/` of the decomposition cache) and belong to a piece of the cut cache (`cut_phases`).\n")
        print(json.dumps(counts))
        return
    pieces = kept_pieces()
    assert pieces["piece"].max() < PIECE_KEY
    pieces.index = pieces["flight_id"] * PIECE_KEY + pieces["piece"]  # the key of a piece
    assert pieces.index.is_unique
    ends = flight_ends(set(pieces["flight_id"]))
    pf = pq.ParquetFile(RUNS)
    n = min(args.sample or pf.metadata.num_row_groups, pf.metadata.num_row_groups)
    tables, total = [], {}
    for i in range(n):
        out, c = phases_of(pf.read_row_group(i, columns=COLUMNS).to_pandas(), pieces, ends)
        tables.append(out)
        for k, v in c.items():
            total[k] = total.get(k, 0) + v
        if i % 10 == 0:
            print(f"row group {i + 1}/{n}, {sum(len(t) for t in tables)} phases, {time.time() - t0:.0f} s", flush=True)
    table = pd.concat(tables, ignore_index=True)
    folder = CACHE / NAME / ("sample" if args.sample else "")
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "phases.parquet.tmp"
    table.astype({"kind": "category", "cls": "category", "duration": "int32", "pilot": "int32", "block": "int32"}).to_parquet(tmp)
    tmp.replace(folder / "phases.parquet")
    counts = {"pieces_in_cache": len(pieces), "phases": len(table), **total,
              "by_kind": table["kind"].value_counts().to_dict(), "censored": table.groupby("kind")["censored"].sum().to_dict(),
              "search_classes": table[table["kind"] == "search"]["cls"].value_counts().to_dict(),
              "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
    write_parameters(folder, counts, time.time() - t0)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
