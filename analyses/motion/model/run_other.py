"""The per-piece cache of the object route + other clock (other_clock.py), for the pieces of the decomposition that hold a glide (same
flights, chunks and piece indices as decomposition/run_objects.py).

Two stages, each a pass over the flights, one file per CHUNK flights (written whole then renamed; a chunk that exists is skipped):
  pool   the 1 s clock speeds of every kept piece (`speeds_<n>.bin`, raw float16, pieces in order) and its key (`pool_<n>.npz`);
  sums   each piece gets a donor among the pieces of its duration class (one draw, seed DONOR_SEED, saved in `donors.npz`) and the
         sums of sums.py of its route flown with the clock of the donor (`chunk_<n>.npz`, one object).
Cache: CACHE / NAME, trials in CACHE / NAME / sample, with PARAMETERS.md.

    common/memguard.sh 3 uv run python -m analyses.motion.model.run_other --stage pool --sample 600 --workers 1
    common/memguard.sh 3 uv run python -m analyses.motion.model.run_other --stage sums --sample 600 --workers 1
    common/memguard.sh 3 uv run python -m analyses.motion.model.run_other --stage pool --workers 4
    common/memguard.sh 3 uv run python -m analyses.motion.model.run_other --stage sums --workers 4
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # why: one thread per worker, the pool is the parallelism

import argparse
import json
import resource
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition import pieces, selection, sums
from analyses.motion.decomposition.aggregate import MIN_GLIDES
from analyses.motion.decomposition.objects import piece_objects
from analyses.motion.decomposition.run_objects import CHUNK, SEED, git, read_runs
from analyses.motion.model import other_clock as oc

LAB = Path(__file__).resolve().parents[3]
CACHE = selection.cache_root("model")  # mountain: SSD_DISANTE, lowland: SSD_DATA/xc-lab/motion/lowland
NAME = selection.cache_name("refit_declared_dt5_mask90_glide1_otherclock_c4_min100")  # c4: four classes per octave, min100: at least 100 pieces per class
DONOR_SEED = 20261130
OBJECT = "other_clock"
STATS = ("flights", "errors", "pieces", "t_prep", "t_sums", "maxrss_mb")
EMPTY = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
_STATE = {}


def init(state=None):
    _STATE["masks"] = selection.load_masks()
    _STATE.update(state or {})


def kept_pieces(row, runs):
    """(piece index, objects, info) of the pieces of one flight that the decomposition keeps with a glide."""
    found, _, _ = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, runs)
    for j, p in enumerate(found):
        made = piece_objects(p["xy"], p["glide"])
        if made is None or made[1]["n_glides"] < MIN_GLIDES:
            continue
        if selection.piece_label(_STATE["masks"], made[0]["route_clock"], getattr(row, "label", None))[0] is not None:
            yield j, *made


def write_atomic(path, write):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    tmp.replace(path)


def donor_speeds(g):
    """The 1 s speeds of the piece g (global row of the pool), read from its file."""
    s = _STATE
    return np.fromfile(s["folder"] / f"speeds_{s['chunk'][g]:05d}.bin", np.float16, count=s["T"][g], offset=2 * int(s["start"][g]))


def process_chunk(job):
    """One file of the cache, for the flights `rows`: the pool of their clocks or the sums of their other-clock routes."""
    stage, folder, n, rows = job
    start = time.time()
    runs = read_runs(rows)
    keys, speeds, records, total = [], [], [], dict.fromkeys(STATS, 0.0)
    g = _STATE["base"][n] if stage == "sums" else 0
    for row in rows.itertuples():
        t0 = time.time()
        try:
            for j, objects, info in kept_pieces(row, runs.get(row.flight_id, EMPTY)):
                t1 = time.time()
                if stage == "pool":
                    keys.append((row.flight_id, j, info["T"]))
                    speeds.append(np.diff(objects["clock"]).astype(np.float16))
                else:
                    assert (_STATE["flight"][g], _STATE["piece"][g]) == (row.flight_id, j), "the pool and the pass disagree"
                    x = oc.other_clock_route(objects["route_clock"], objects["clock"], donor_speeds(_STATE["donor"][g]))
                    got = sums.piece_sums({OBJECT: x}, info["v"], (OBJECT,))
                    records.append((row.flight_id, j, _STATE["donor"][g], info["T"], *got))
                    g += 1
                total["pieces"] += 1
                total["t_sums"] += time.time() - t1
        except Exception as e:  # a flight that fails is counted and named, the chunk goes on
            if isinstance(e, AssertionError):
                raise
            total["errors"] += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        total["flights"] += 1
        total["t_prep"] += time.time() - t0
    total["t_prep"] -= total["t_sums"]
    total["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    stats = {f"stat_{k}": np.array(v) for k, v in total.items()}
    if stage == "pool":
        flat = np.concatenate(speeds) if speeds else np.zeros(0, np.float16)
        write_atomic(folder / f"speeds_{n:05d}.bin", lambda f: f.write(flat.tobytes()))
        k = np.array(keys, float).reshape(-1, 3)
        write_atomic(folder / f"pool_{n:05d}.npz", lambda f: np.savez_compressed(
            f, flight_id=k[:, 0].astype(np.int64), piece=k[:, 1].astype(np.int64), T=k[:, 2].astype(np.int64), **stats))
    else:
        cols = list(zip(*records)) if records else [[]] * 8
        out = dict(flight_id=np.array(cols[0], np.int64), piece=np.array(cols[1], np.int64), donor=np.array(cols[2], np.int64),
                   T=np.array(cols[3]), n=np.array(cols[4], np.int32).reshape(-1, len(sums.LAGS)),
                   sum2=np.array(cols[5]).reshape(-1, 1, len(sums.LAGS)), sumq=np.array(cols[6]).reshape(-1, 1, len(sums.Q), len(sums.LAGS)),
                   hist=np.array(cols[7] if records else [], np.int32).reshape(-1, 1, len(sums.HIST_TAUS), sums.N_BINS), **stats)
        write_atomic(folder / f"chunk_{n:05d}.npz", lambda f: np.savez_compressed(f, **out))
    return f"{stage} {n:05d}", total, time.time() - start


def pool_state(folder):
    """The global tables of the pool: per piece (in the order of the chunks) its flight, piece index, duration, chunk and its start
    in the speeds file of the chunk; per chunk the first piece."""
    files = sorted(folder.glob("pool_*.npz"))
    z = [np.load(f) for f in files]
    T = np.concatenate([a["T"] for a in z])
    count = np.array([len(a["T"]) for a in z])
    start = np.concatenate([np.cumsum(a["T"]) - a["T"] for a in z])
    return dict(flight=np.concatenate([a["flight_id"] for a in z]), piece=np.concatenate([a["piece"] for a in z]), T=T, start=start,
                chunk=np.repeat([int(f.stem.split("_")[1]) for f in files], count), base=dict(zip([int(f.stem.split("_")[1]) for f in files], np.cumsum(count) - count)))


def totals(folder, stage):
    """The counters of every file of the stage, added; the largest peak of memory."""
    t, files = dict.fromkeys(STATS, 0.0), sorted(folder.glob("pool_*.npz" if stage == "pool" else "chunk_*.npz"))
    for f in files:
        z = np.load(f)
        for k in STATS:
            t[k] = max(t[k], float(z[f"stat_{k}"])) if k == "maxrss_mb" else t[k] + float(z[f"stat_{k}"])
    return dict(chunks=len(files), **t)


def write_parameters(folder):
    z = np.load(folder / "donors.npz") if (folder / "donors.npz").exists() else None
    dirty = " (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""
    classes = "" if z is None else f"{int(z['cls'].max()) + 1} classes of {int(np.bincount(z['cls']).min())} to {int(np.bincount(z['cls']).max())} pieces"
    (folder / "PARAMETERS.md").write_text(f"""# Route + other clock (motion plan, step "Model")

Written by `xc-lab/analyses/motion/model/run_other.py` on {time.strftime("%Y-%m-%d %H:%M")}.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{dirty}, xc-dynamics `{git(pieces.PREPROCESSING.parents[1], "rev-parse", "--short", "HEAD")}` (pre-processing).

- **Mode.** {selection.describe()}.
- **What.** For every piece of the decomposition with at least {MIN_GLIDES} glide (same selection as `decomposition/run_objects.py`), the sums of
  `decomposition/sums.py` of the object R(S''(t)): the route of the piece flown with the clock of another piece (`other_clock.py`).
- **Donors.** One per piece, uniform among the other pieces of its duration class{" and of its population (the part of the label before `/`)" if selection.MODE == "lowland" else ""}: log bins of T of ratio {oc.CLASS_RATIO:.4f} (four per
  octave), a bin with fewer than {oc.MIN_CLASS} pieces joining the next shorter one; seed {DONOR_SEED}; {classes}.
- **Stage pool.** `speeds_<n>.bin`: the 1 s speeds dS/dt (raw float16) of the kept pieces of chunk n, one after the other; `pool_<n>.npz`:
  flight_id, piece, T of each. Run: {json.dumps(totals(folder, "pool"))}.
- **Stage sums.** `chunk_<n>.npz`: flight_id, piece, donor (row of the pool: chunks in order, pieces in order), T, and the sums `n` (P, lags),
  `sum2` (P, 1, lags), `sumq` (P, 1, q, lags), `hist` (P, 1, taus, bins) as in `decomposition/PARAMETERS.md`; `donors.npz`: the class and the
  donor of every piece. Lags, q and histograms are those of `sums.py`. Run: {json.dumps(totals(folder, "sums"))}.
- **Files.** {CHUNK} flights per chunk, in order of flight id, the chunks of `decomposition/run_objects.py`.
""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("pool", "sums"), required=True)
    p.add_argument("--sample", type=int, help="trial on this many candidate flights, into sample/")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    table, counts = selection.selected()
    print(json.dumps(counts), flush=True)
    if args.sample:
        table = table.sample(min(args.sample, len(table)), random_state=SEED).sort_values("flight_id").reset_index(drop=True)
    folder = CACHE / NAME / ("sample" if args.sample else "")
    folder.mkdir(parents=True, exist_ok=True)
    state = {"folder": folder}
    if args.stage == "sums":
        state.update(pool_state(folder))
        n_pool = len(state["T"])
        assert len(list(folder.glob("pool_*.npz"))) == -(-len(table) // CHUNK), "the pool is not complete"
        cls = oc.duration_classes(state["T"]) if selection.MODE == "mountain" else oc.classes_within(
            state["T"], pd.Series(state["flight"]).map(table.set_index("flight_id")["label"]).str.split("/").str[0].to_numpy())  # why: donors from the same population
        state["donor"] = oc.draw_donors(cls, np.random.default_rng(DONOR_SEED))
        np.savez_compressed(folder / "donors.npz", flight_id=state["flight"], piece=state["piece"], T=state["T"], cls=cls, donor=state["donor"])
        print(f"{n_pool} pieces, {cls.max() + 1} classes of {np.bincount(cls).min()} to {np.bincount(cls).max()} pieces", flush=True)
    prefix = "pool" if args.stage == "pool" else "chunk"
    jobs = [(args.stage, folder, i, table.iloc[a:a + CHUNK]) for i, a in enumerate(range(0, len(table), CHUNK))]
    todo = [j for j in jobs if not (folder / f"{prefix}_{j[2]:05d}.npz").exists()]
    print(f"{args.stage}: {len(table)} flights, {len(jobs)} chunks, {len(todo)} to do, {args.workers} workers -> {folder}", flush=True)
    t0 = time.time()
    if args.workers == 1:
        init(state)
        results, pool = map(process_chunk, todo), None
    else:
        pool = Pool(args.workers, initializer=init, initargs=(state,))
        results = pool.imap_unordered(process_chunk, todo)
    for k, (name, c, seconds) in enumerate(results, 1):
        print(f"{name}: {int(c['flights'])} flights, {int(c['pieces'])} pieces, {int(c['errors'])} errors, {seconds:.0f} s, "
              f"peak {c['maxrss_mb']:.0f} MB; {k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    write_parameters(folder)
    print(json.dumps(totals(folder, args.stage)), flush=True)


if __name__ == "__main__":
    main()
