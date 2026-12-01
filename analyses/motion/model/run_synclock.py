"""The synthetic clock (synclock.py) of every piece of the decomposition that holds a glide, and the real clock of the same
pieces, as per-piece sums at the moments ZQ (same flights, chunks and piece indices as decomposition/run_objects.py).

Two stages, each a pass over the chunks (written whole then renamed; a chunk that exists is skipped):
  real  reads the tracks: per piece its legs (is_glide, duration, speed; synclock.phase_legs) and the sums of sums.py of its real
        clock S(t) (`legs_<n>.npz`);
  syn   builds the model from the legs of every piece, the phase table of durations/phases.py and the laws of durations.json (summary
        in `model.json`), then draws for each piece one synthetic clock of its T and v and writes its sums (`chunk_<n>.npz`).
  par1  the parametric model (the laws of fit_synclock.py) on the T and v of each piece (`par1_<n>.npz`);
  par2  the parametric model with T and v drawn from the laws of the pieces, as many pieces per chunk as the real ones (`par2_<n>.npz`);
  par4 to par7, par46 ...: further simplifications of the regressions (fit_synclock.py, `variants`): v independent of T (par4) or constant (par5),
        the break speed independent of the duration (par6) or constant (par7), and the pairs (par46, par47, par56, par57), all with the other
        regression simple as par3;
  par3  as par2 with the simple regressions (a + b log x, Gaussian residual) for v and for the break speed; par3v and par3u with only
        one of them simple.
Cache: CACHE / NAME, trials in CACHE / NAME / sample, with PARAMETERS.md.

    common/memguard.sh 3 uv run python -m analyses.motion.model.run_synclock --stage real --sample 600 --workers 1
    common/memguard.sh 3 uv run python -m analyses.motion.model.run_synclock --stage syn --sample 600 --workers 1
    common/memguard.sh 3 uv run python -m analyses.motion.model.run_synclock --stage real --workers 3
    common/memguard.sh 3 uv run python -m analyses.motion.model.run_synclock --stage syn --workers 3
    common/memguard.sh 3 uv run python -m analyses.motion.model.fit_synclock
    common/memguard.sh 3 uv run python -m analyses.motion.model.run_synclock --stage par1 --workers 3   # then par2, par3, par3v, par3u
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
from analyses.motion.durations import fit, phases
from analyses.motion.model import synclock as sc
from analyses.motion.model.run_other import EMPTY, write_atomic

LAB = Path(__file__).resolve().parents[3]
CACHE = Path("/Volumes/SSD_DISANTE/xc-lab/motion/model")
NAME = f"refit_declared_dt5_mask90_glide1_synclock_x{sc.X0}_bins{sc.BINS}_seed{sc.SEED}"
STATS = ("flights", "errors", "pieces", "t_prep", "t_sums", "maxrss_mb")
OBJECT = "clock"
STAGES = ("par2", "par3", "par3v", "par3u", "par4", "par5", "par6", "par7", "par46", "par47", "par56", "par57",
          "par9", "par10", "par10v", "par10u", "par10g", "par10vu", "par10vg", "par10ug")  # the stages with T and v drawn from the laws of the pieces
PREFIX = {"syn": "chunk", "par1": "par1"} | {n: n for n in STAGES}  # the files of each stage
DRAWN = STAGES
VARIANT_SEED = {"syn": [], "par1": [1]} | {n: [i + 2] for i, n in enumerate(STAGES)}  # appended to the seed [SEED, chunk] of the generator
LAWS_JSON = Path(__file__).parent / "out" / "full" / "synclock_laws.json"  # fit_synclock.py
_STATE = {}


def init(state=None):
    _STATE["masks"] = selection.load_masks()
    _STATE.update(state or {})


def kept_pieces(row, runs):
    """(piece index, objects, info, glide mask) of the pieces of one flight that the decomposition keeps with a glide."""
    found, _, _ = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, runs)
    for j, p in enumerate(found):
        made = piece_objects(p["xy"], p["glide"])
        if made is None or made[1]["n_glides"] < MIN_GLIDES:
            continue
        if max(selection.route_share(_STATE["masks"], made[0]["route_clock"]).values()) >= selection.MIN_MASK:
            yield j, *made, p["glide"]


def pack(got, n_obj=1):
    """The sums of the pieces (a list of piece_sums results) as the arrays of a chunk."""
    L = len(sums.LAGS)
    cols = list(zip(*got)) if got else [[]] * 4
    return dict(n=np.array(cols[0], np.int32).reshape(-1, L), sum2=np.array(cols[1]).reshape(-1, n_obj, L),
                sumq=np.array(cols[2]).reshape(-1, n_obj, len(sc.ZQ), L), hist=np.array(cols[3], np.int32).reshape(-1, n_obj, len(sums.HIST_TAUS), sums.N_BINS))


def real_chunk(job):
    """One legs file: the legs and the sums of the real clock of the kept pieces of the flights `rows`."""
    folder, n, rows = job
    start = time.time()
    runs = read_runs(rows)
    total = dict.fromkeys(STATS, 0.0)
    key, leg, got = [], [], []
    for row in rows.itertuples():
        t0 = time.time()
        try:
            for j, objects, info, glide in kept_pieces(row, runs.get(row.flight_id, EMPTY)):
                t1 = time.time()
                legs = sc.phase_legs(objects["clock"], glide)
                got.append(sums.piece_sums({OBJECT: objects["clock"]}, info["v"], (OBJECT,), q=sc.ZQ))
                key.append((row.flight_id, j, info["T"], info["v"]))
                leg.append(legs)
                total["pieces"] += 1
                total["t_sums"] += time.time() - t1
        except Exception as e:  # a flight that fails is counted and named, the chunk goes on
            total["errors"] += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            continue
        total["flights"] += 1
        total["t_prep"] += time.time() - t0
    total["t_prep"] -= total["t_sums"]
    total["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS
    k = np.array(key, float).reshape(-1, 4)
    out = dict(flight_id=k[:, 0].astype(np.int64), piece=k[:, 1].astype(np.int64), T=k[:, 2], v=k[:, 3],
               leg_n=np.array([len(x[0]) for x in leg], np.int32), leg_glide=np.concatenate([x[0] for x in leg]) if leg else np.zeros(0, bool),
               leg_dur=np.concatenate([x[1] for x in leg]).astype(np.int32) if leg else np.zeros(0, np.int32),
               leg_speed=np.concatenate([x[2] for x in leg]) if leg else np.zeros(0), **pack(got),
               **{f"stat_{k}": np.array(v) for k, v in total.items()})
    write_atomic(folder / f"legs_{n:05d}.npz", lambda f: np.savez_compressed(f, **out))
    return f"real {n:05d}", total, time.time() - start


def read_legs(folder):
    """The legs of every piece of the folder as one table (flight_id, piece, kind, rank in its kind, leg duration, normalised speed),
    and the kind of the first leg of each piece."""
    parts, first = [], []
    for f in sorted(folder.glob("legs_*.npz")):
        with np.load(f) as z:
            n = z["leg_n"]
            piece = np.repeat(np.arange(len(n)), n)
            first.append(z["leg_glide"][np.cumsum(n) - n])
            parts.append(pd.DataFrame({"flight_id": z["flight_id"][piece], "piece": z["piece"][piece], "glide": z["leg_glide"],
                                       "leg_duration": z["leg_dur"], "u": z["leg_speed"] / z["v"][piece]}))
    t = pd.concat(parts, ignore_index=True)
    t["kind"] = np.where(t.pop("glide"), "glide", "break")
    t["rank"] = t.groupby(["flight_id", "piece", "kind"]).cumcount()
    return t, np.concatenate(first)


def read_table():
    """The glides and breaks of durations/phases.py with the rank of each in its kind in the piece (the rows of a kind are in time order)."""
    t = pd.read_parquet(phases.CACHE / phases.NAME / "phases.parquet", columns=["flight_id", "piece", "kind", "duration", "censored"])
    t = t[t["kind"].isin(("glide", "break"))].astype({"kind": str})
    t = t.sort_values(["flight_id", "piece", "kind"], kind="stable", ignore_index=True)
    t["rank"] = t.groupby(["flight_id", "piece", "kind"]).cumcount()
    return t


def joined_phases(legs, table):
    """The legs joined to the phases of the table by piece, kind and rank (a piece whose counts disagree is left out): the joined table and
    its complete phases with a speed (not censored, u > 0)."""
    key = ["flight_id", "piece", "kind"]
    size = lambda t: t.groupby(key).size().rename("n")
    same = pd.concat([size(legs), size(table)], axis=1, keys=["legs", "table"]).dropna()
    same = same[same["legs"] == same["table"]].index
    join = table.merge(legs, on=key + ["rank"]).set_index(key)
    join = join[join.index.isin(same)].reset_index()
    return join, join[~join["censored"] & join["u"].notna() & (join["u"] > 0)]


def build_model(folder, durations):
    """The Model of synclock.py and its summary, from the legs of the folder, the phase table and `durations` (durations.json)."""
    legs, first = read_legs(folder)
    table = read_table()
    join, ok = joined_phases(legs, table)
    kinds, summary = {}, {"pieces": int(len(first)), "legs": int(len(legs)), "table_phases": int(len(table)),
                          "matched_legs_share": float(len(join) / len(legs)), "first_glide": float(first.mean())}
    for kind in sc.LAWS:
        rows, all_rows = ok[ok["kind"] == kind], table[table["kind"] == kind]
        e = np.bincount(all_rows.loc[~all_rows["censored"], "duration"])
        c = np.bincount(all_rows.loc[all_rows["censored"], "duration"], minlength=len(e))
        e = np.pad(e, (0, len(c) - len(e)))
        p_below = float(1 - fit.km(e.astype(float), c.astype(float))[sc.X0])
        below = all_rows.loc[~all_rows["censored"] & (all_rows["duration"] <= sc.X0), "duration"].to_numpy()
        kinds[kind] = sc.make_kind(sc.law_of(kind, durations), p_below, below, rows["duration"].to_numpy(), rows["u"].to_numpy())
        rho, p = sc.speed_correlation(rows["duration"], rows["u"])
        summary[kind] = {"phases": int(len(all_rows)), "censored": int(all_rows["censored"].sum()), "complete_joined": int(len(rows)),
                         "p_below_x0": p_below, "below_events": int(len(below)), "spearman": rho, "spearman_p": p,
                         "edges": kinds[kind].edges.tolist(), "u_mean": float(rows["u"].mean()), "u_std": float(rows["u"].std()),
                         "u_median_by_bin": [float(np.median(kinds[kind].flat[a:b])) for a, b in zip(kinds[kind].offsets[:-1], kinds[kind].offsets[1:])],
                         "law": kinds[kind].law.to_dict(), "best_aic": durations["phases"][kind]["fits"][str(sc.X0)]["best_aic"],
                         "table_minus_leg_duration_median": float((join.loc[join["kind"] == kind, "duration"] - join.loc[join["kind"] == kind, "leg_duration"]).median())}
    return sc.Model(float(first.mean()), kinds), summary


def syn_chunk(job):
    """One chunk of the cache: the sums of one synthetic clock for each piece of the legs file n (its T and v; with variant `par2` the
    T and v of the pieces are drawn from the laws of the pieces, as many as the real ones)."""
    folder, n, variant = job
    start = time.time()
    with np.load(folder / f"legs_{n:05d}.npz") as z:
        flight, piece, T, v = z["flight_id"], z["piece"], z["T"], z["v"]
    rng = np.random.default_rng([sc.SEED, n] + VARIANT_SEED[variant])
    if variant in DRAWN:
        T, v = _STATE["model"].pieces.draw(len(T), rng)
    got, ratio, t_sums = [], np.zeros(len(T)), 0.0
    for i in range(len(T)):
        s = sc.synthetic_clock(T[i], v[i], _STATE["model"], rng)
        ratio[i] = s[-1] / (v[i] * T[i])
        t1 = time.time()
        got.append(sums.piece_sums({OBJECT: s}, v[i], (OBJECT,), q=sc.ZQ))
        t_sums += time.time() - t1
    total = dict.fromkeys(STATS, 0.0)
    total.update(pieces=len(T), t_sums=t_sums, t_prep=time.time() - start - t_sums, maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    out = dict(flight_id=flight, piece=piece, T=T, v=v, end_ratio=ratio, **pack(got), **{f"stat_{k}": np.array(x) for k, x in total.items()})
    write_atomic(folder / f"{PREFIX[variant]}_{n:05d}.npz", lambda f: np.savez_compressed(f, **out))
    return f"{variant} {n:05d}", total, time.time() - start


def totals(folder, prefix):
    """The counters of every file of the stage, added; the largest peak of memory."""
    t, files = dict.fromkeys(STATS, 0.0), sorted(folder.glob(f"{prefix}_*.npz"))
    for f in files:
        with np.load(f) as z:
            for k in STATS:
                t[k] = max(t[k], float(z[f"stat_{k}"])) if k == "maxrss_mb" else t[k] + float(z[f"stat_{k}"])
    return dict(chunks=len(files), **t)


def write_parameters(folder):
    dirty = " (uncommitted changes)" if git(LAB, "status", "--porcelain", "--untracked-files=no") else ""
    (folder / "PARAMETERS.md").write_text(f"""# Synthetic clock and real clock (motion plan, second round, step 2)

Written by `xc-lab/analyses/motion/model/run_synclock.py` on {time.strftime("%Y-%m-%d %H:%M")}.
Code: xc-lab `{git(LAB, "rev-parse", "--short", "HEAD")}`{dirty}, xc-dynamics `{git(pieces.PREPROCESSING.parents[1], "rev-parse", "--short", "HEAD")}` (pre-processing).

- **What.** For every piece of the decomposition with at least {MIN_GLIDES} glide (same selection as `decomposition/run_objects.py`), the sums of
  `decomposition/sums.py` of the real clock S(t) (`legs_<n>.npz`) and of one synthetic clock of the same T and v (`chunk_<n>.npz`), at the
  moments q = {", ".join(f"{q:g}" for q in sc.ZQ)} of |d| / v; lags and histograms as `decomposition/PARAMETERS.md`.
- **Real stage.** `legs_<n>.npz`: flight_id, piece, T, v, the legs of each piece (`leg_n` per piece; `leg_glide`, `leg_dur` s, `leg_speed` arc length
  over duration; `synclock.phase_legs`), and `n`, `sum2`, `sumq`, `hist` (P, 1 object, ...) of the real clock. Run: {json.dumps(totals(folder, "legs"))}.
- **Synthetic stage.** `chunk_<n>.npz`: the same keys, `end_ratio` = S_syn(T) / (v T), and the sums of the synthetic clock; the generator is
  `synclock.py`: laws above x0 = {sc.X0} s from `durations/out/full/durations.json` (glide {sc.LAWS["glide"]}, break {sc.LAWS["break"]}), the empirical
  phases below x0 with the Kaplan-Meier share, {sc.BINS} quantile bins of the duration per kind for the normalised speed, seed {sc.SEED} (a generator
  per chunk, seeded [seed, chunk]), one clock per piece. `model.json`: the summary of the model. Run: {json.dumps(totals(folder, "chunk"))}.
- **Parametric stages.** `par1_<n>.npz` (laws on the real T and v) and `par2_<n>.npz` (T and v drawn from the laws of the pieces; the keys are those of
  the real pieces, T and v the drawn ones): as `chunk_<n>.npz`, with `v`; the laws are `model/out/full/synclock_laws.json`, generators seeded [seed, chunk, 1 or 2].
  Run: {json.dumps(totals(folder, "par1"))}; {json.dumps(totals(folder, "par2"))}.
- **Phases.** `{phases.CACHE / phases.NAME / "phases.parquet"}`: the i-th glide (break) of a piece is its i-th glide (break) leg; a piece whose counts disagree is left out of the speed tables.
- **Files.** {CHUNK} flights per chunk, in order of flight id, the chunks of `decomposition/run_objects.py`.
""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("real",) + tuple(PREFIX), required=True)
    p.add_argument("--sample", type=int, help="trial on this many candidate flights, into sample/")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    table, counts = selection.candidates()
    print(json.dumps(counts), flush=True)
    if args.sample:
        table = table.sample(min(args.sample, len(table)), random_state=SEED).sort_values("flight_id").reset_index(drop=True)
    folder = CACHE / NAME / ("sample" if args.sample else "")
    folder.mkdir(parents=True, exist_ok=True)
    state = {}
    if args.stage == "real":
        jobs = [(folder, i, table.iloc[a:a + CHUNK]) for i, a in enumerate(range(0, len(table), CHUNK))]
        func, prefix = real_chunk, "legs"
    elif args.stage in PREFIX and args.stage != "syn":
        assert len(list(folder.glob("legs_*.npz"))) == -(-len(table) // CHUNK), "the legs are not complete"
        state["model"] = sc.Model.from_laws(json.loads(LAWS_JSON.read_text())["laws"], args.stage)
        jobs = [(folder, i, args.stage) for i in range(-(-len(table) // CHUNK))]
        func, prefix = syn_chunk, PREFIX[args.stage]
    else:
        assert len(list(folder.glob("legs_*.npz"))) == -(-len(table) // CHUNK), "the legs are not complete"
        durations = json.loads((Path(fit.__file__).parent / "out/full/durations.json").read_text())
        model, summary = build_model(folder, durations)
        (folder / "model.json").write_text(json.dumps(summary))
        print(json.dumps({k: v for k, v in summary.items() if k not in ("glide", "break")}), flush=True)
        for k in ("glide", "break"):
            print(k, json.dumps({a: b for a, b in summary[k].items() if a != "law"}), flush=True)
        state["model"] = model
        jobs = [(folder, i, "syn") for i in range(-(-len(table) // CHUNK))]
        func, prefix = syn_chunk, "chunk"
    todo = [j for j in jobs if not (folder / f"{prefix}_{j[1]:05d}.npz").exists()]
    print(f"{args.stage}: {len(table)} flights, {len(jobs)} chunks, {len(todo)} to do, {args.workers} workers -> {folder}", flush=True)
    t0 = time.time()
    if args.workers == 1:
        init(state)
        results, pool = map(func, todo), None
    else:
        pool = Pool(args.workers, initializer=init, initargs=(state,))
        results = pool.imap_unordered(func, todo)
    for k, (name, c, seconds) in enumerate(results, 1):
        print(f"{name}: {int(c['pieces'])} pieces, {int(c['errors'])} errors, {seconds:.0f} s, peak {c['maxrss_mb']:.0f} MB; "
              f"{k}/{len(todo)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    write_parameters(folder)
    print(json.dumps(totals(folder, prefix)), flush=True)


if __name__ == "__main__":
    main()
