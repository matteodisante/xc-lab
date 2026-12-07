"""The opening of every piece of the cache: |R(end) - R(start)| / L, the distance between the first and the last
position of the piece over the length L of its route (1 for a straight piece, 0 for a closed one).

Pieces are rebuilt from the tracks as run_objects.py builds them, one job per chunk of the cache; L is read from the
chunk. Writes `openings.parquet` (flight_id, piece, opening) into CACHE / NAME; an existing file is left as it is.
`--sample N` reads the sample/ cache of `run_objects.py --sample N`.

    common/memguard.sh 4 uv run python -m analyses.motion.decomposition.openings --workers 3
"""

import argparse
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from analyses.motion.decomposition import pieces, selection
from analyses.motion.decomposition.run_objects import CACHE, CHUNK, NAME, SEED, read_runs

PATH = CACHE / NAME / "openings.parquet"
NO_RUNS = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])


def chunk_openings(job):
    """(flight_id, piece, opening) of the pieces of the chunk file `path`, rebuilt from the flights `rows`."""
    path, rows = job
    z = np.load(path)
    flight, piece, length = z["flight_id"], z["piece"], z["L"]
    runs = read_runs(rows)
    gap = np.full(len(flight), np.nan)
    for row in rows.itertuples():
        mine = np.flatnonzero(flight == row.flight_id)
        if not len(mine):
            continue
        found, _, _ = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, runs.get(row.flight_id, NO_RUNS))
        for i in mine:
            xy = found[piece[i]]["xy"]
            gap[i] = np.hypot(*(xy[-1] - xy[0]))
    return pd.DataFrame({"flight_id": flight, "piece": piece, "opening": gap / length})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--sample", type=int, help="the trial of run_objects.py --sample, into sample/")
    args = p.parse_args()
    folder = CACHE / NAME / ("sample" if args.sample else "")
    path = folder / "openings.parquet"
    if path.exists():
        print(f"{path} exists, nothing to do")
        return
    table, _ = selection.selected()
    if args.sample:  # why: the same flights as run_objects.py, so the chunks and the rows agree
        table = table.sample(min(args.sample, len(table)), random_state=SEED).sort_values("flight_id").reset_index(drop=True)
    files = sorted(folder.glob("chunk_*.npz"))
    jobs = [(f, table.iloc[a:a + CHUNK]) for f, a in zip(files, range(0, len(table), CHUNK))]
    assert len(jobs) == len(files), "the cache and the candidate flights disagree"
    t0, parts = time.time(), []
    with Pool(args.workers) as pool:
        for k, part in enumerate(pool.imap(chunk_openings, jobs), 1):
            parts.append(part)
            if k % 20 == 0:
                print(f"{k}/{len(jobs)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    out = pd.concat(parts, ignore_index=True)
    assert out["opening"].notna().all(), "a piece of the cache was not rebuilt"
    tmp = path.with_name(path.name + ".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(path)
    print(f"{len(out)} pieces, {(time.time() - t0) / 60:.1f} min -> {path}")


if __name__ == "__main__":
    main()
