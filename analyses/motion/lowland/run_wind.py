"""Do the two wind estimates agree? (lowland plan, step 7) Sample run.

A fixed-seed sample of plain, hill and Alps flights; per flight the climb winds and, per 60 min window, the vector mean of
the climb winds (at least 2 climbs) and the glide-circle estimate (wind.py). Writes out/wind/{wind_climbs.parquet, wind.parquet,
wind.json, agreement.pdf}. wind.parquet has one row per flight window: flight_id, group, date, window, n_climbs, climb_wx/wy,
glide_wx/wy/va/R/n/va_ok (NaN where there is none).

    common/memguard.sh 2 uv run python -m analyses.motion.lowland.run_wind [--sample 1.0] [--workers 2]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # why: one thread per worker, the pool is the parallelism

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analyses.motion import figstyle
from analyses.motion.decomposition import pieces, selection
from analyses.motion.lowland import regions, wind, wind_alignment as wa
from analyses.motion.lowland.label_check import ALPS_DEPTS
from analyses.motion.lowland.run_terrain import CACHE

OUT = Path(__file__).resolve().parent / "out/wind"
SEED = 2026
N_SAMPLE = {"plain": 300, "hill": 200, "Alps": 300}
GROUPS = tuple(N_SAMPLE)
COLOUR = {"plain": "#8fd18f", "hill": "#1b6b3a", "Alps": "#9a9a9a", "Pyrenees": "#4d4d4d"}  # no blue, no orange
GROUPS_FULL = ("plain", "hill", "Alps", "Pyrenees")
N_ALPS_FULL = 3000
CHUNK = 100  # flights per cache file of the full run
CACHE_WIND = Path("/Volumes/SSD_DATA/xc-lab/motion/lowland/wind_climb60_win60")  # SSD_DISANTE is full
FULL = OUT / "full"
CODE = {pieces.GLIDE: 0, "search": 1, "climb": 2}
MIN_CLIMBS = 2
NULL_REPEATS = 20


def draw_sample(df, scale=1.0, seed=SEED):
    """Fixed-seed sample: plain and hill by the label of regions.assign, Alps as in label_check (takeoff in an Alps
    department, at least 90% of the route in the mask)."""
    dept = df["dept"].map(regions.clean_dept)
    g = pd.Series("", index=df.index)
    g[df["label"].str.startswith("plain")] = "plain"
    g[df["label"].str.startswith("hill")] = "hill"
    g[(df["alps"] >= selection.MIN_MASK) & dept.isin(ALPS_DEPTS)] = "Alps"
    parts = []
    for name in GROUPS:
        pool = df[g == name]
        parts.append(pool.sample(min(len(pool), max(1, int(round(N_SAMPLE[name] * scale)))), random_state=seed).assign(group=name))
    return pd.concat(parts)


def flight_pieces(row, runs):
    """[(grid, pos, st)] of one flight: the 1 s grid pieces with the refit state of each second (0 glide, 1 search, 2 climb,
    -1 none), as in label_check.flight_stats. None if the pre-processing drops the flight."""
    read = pieces.read_fixes(selection.TRACKS / row.path)
    if read is None:
        return None
    t, xy, segment, info = read
    shift = info["t_takeoff"] if np.isnan(row.shift) else row.shift
    out = []
    for seg in np.unique(segment):
        s = segment == seg
        r = runs[runs["segment_id"] == seg].sort_values("t_start")
        starts, ends = r["t_start"].to_numpy(), r["t_end"].to_numpy()
        code = r["phase"].map(CODE).to_numpy()
        for idx, grid, pos in pieces.grid_pieces(t[s], xy[s], row.sampling_s):
            ts = t[s][idx]
            real = pieces.fix_states(ts - shift, starts, ends, code) if len(r) else np.full(len(ts), -1)
            out.append((grid, pos, pieces.grid_states(ts, real, grid).astype(int)))
    return out


def flat_flight(row, pcs):
    """Climb rows, window rows (with the net displacement of the window) and the flight row (takeoff to the farthest fix) of one flight."""
    climbs, win = wind.flight_estimates(pcs)
    disp = wa.window_displacements(pcs)
    gwin, gall = wa.glide_vectors(pcs)
    base = dict(flight_id=int(row.flight_id), group=row.group, date=row.date)
    crow = [dict(base, t_mid=c["t_mid"], wx=c["wx"], wy=c["wy"], dur=c["dur"], k=c["k"]) for c in climbs]
    wrow = []
    for w, d in sorted(win.items()):
        cs = d["climbs"]
        g = d["glide"] or {}
        wrow.append(dict(base, window=w, n_climbs=len(cs),
                         climb_wx=np.mean([c["wx"] for c in cs]) if cs else np.nan, climb_wy=np.mean([c["wy"] for c in cs]) if cs else np.nan,
                         glide_wx=g.get("wx", np.nan), glide_wy=g.get("wy", np.nan), glide_va=g.get("va", np.nan),
                         glide_R=g.get("R", np.nan), glide_n=g.get("n", 0), va_ok=g.get("va_ok", False),
                         disp_dx=disp.get(w, (np.nan, np.nan))[0], disp_dy=disp.get(w, (np.nan, np.nan))[1],
                         gl_gx=gwin.get(w, (0.0, 0.0, 0.0))[0], gl_gy=gwin.get(w, (0.0, 0.0, 0.0))[1], gl_T=gwin.get(w, (0.0, 0.0, 0.0))[2]))
    far = wa.farthest(pcs)
    return crow, wrow, dict(base, far_dx=far[0], far_dy=far[1], gl_gx=gall[0], gl_gy=gall[1], gl_T=gall[2])


def process(job):
    """One chunk of flights: (climb rows, window rows, flight rows, flights read per group, flights dropped per group)."""
    rows, = job
    pf = pq.ParquetFile(selection.REFIT / "phase_segments.parquet")
    crow, wrow, frow, nread, nskip = [], [], [], {}, {}
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    for g, part in rows.groupby("row_group"):
        t = pf.read_row_group(int(g), columns=["flight_id", "segment_id", "phase", "t_start", "t_end"]).to_pandas()
        t = t[t["flight_id"].isin(set(part["flight_id"].astype(str)))]
        runs = {int(f): r for f, r in t.groupby(t["flight_id"].astype(np.int64))}
        for row in part.itertuples():
            try:
                pcs = flight_pieces(row, runs.get(row.flight_id, empty))
                if pcs is None:
                    nskip[row.group] = nskip.get(row.group, 0) + 1
                    continue
                c, w, f = flat_flight(row, pcs)
            except Exception as e:
                print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                nskip[row.group] = nskip.get(row.group, 0) + 1
                continue
            crow += c
            wrow += w
            frow.append(f)
            nread[row.group] = nread.get(row.group, 0) + 1
    return crow, wrow, frow, nread, nskip


# ---- aggregation ----

def pairs(w, va_check=True):
    """Windows with both a climb estimate (at least MIN_CLIMBS climbs) and a glide estimate (and, if va_check, a v_a in range)."""
    ok = (w["n_climbs"] >= MIN_CLIMBS) & w["glide_wx"].notna()
    if va_check:
        ok &= w["va_ok"]
    return w[ok]


def null_pairs(p, pool, rng, tries=40):
    """For each pair of p a glide estimate of a random window of `pool` (glide windows of the same population) of another
    flight on a different day: (gx, gy), NaN where none was found."""
    date, fid = pool["date"].to_numpy(), pool["flight_id"].to_numpy()
    fp, dp = p["flight_id"].to_numpy(), p["date"].to_numpy()
    j = rng.integers(0, len(pool), len(p))
    for _ in range(tries):
        bad = (fid[j] == fp) | (date[j] == dp)
        if not bad.any():
            break
        j[bad] = rng.integers(0, len(pool), bad.sum())
    bad = (fid[j] == fp) | (date[j] == dp)
    gx, gy = pool["glide_wx"].to_numpy()[j].copy(), pool["glide_wy"].to_numpy()[j].copy()
    gx[bad] = gy[bad] = np.nan
    return gx, gy


def summarise_agreement(p, pool, rng):
    """Real and null agreement of the pairs p; the null is NULL_REPEATS draws, each statistic its median over the draws."""
    real = wind.agreement(p["climb_wx"], p["climb_wy"], p["glide_wx"], p["glide_wy"])
    reps = []
    for _ in range(NULL_REPEATS):
        gx, gy = null_pairs(p, pool, rng)
        ok = np.isfinite(gx)
        reps.append(wind.agreement(p["climb_wx"].to_numpy()[ok], p["climb_wy"].to_numpy()[ok], gx[ok], gy[ok]))
    null = {k: (None if all(r.get(k) is None for r in reps) else float(np.median([r[k] for r in reps if r.get(k) is not None])))
            for k in reps[0] if k != "n"} if reps and reps[0].get("n") else {}
    null["n"] = reps[0].get("n", 0) if reps else 0
    return real, null


def quart(x):
    x = pd.Series(x).dropna()
    return None if x.empty else dict(median=round(float(x.median()), 3), q1=round(float(x.quantile(0.25)), 3),
                                     q3=round(float(x.quantile(0.75)), 3), n=int(len(x)))


def summarise(c, w, nflights, groups=GROUPS):
    rng = np.random.default_rng(SEED)
    out = {}
    for g in groups:
        cg, wg = c[c["group"] == g], w[w["group"] == g]
        if wg.empty:
            continue
        flights = wg.drop_duplicates("flight_id")
        glide = wg[wg["glide_wx"].notna()]
        d = dict(flights=int(nflights[g]),
                 flights_with_climb_wind=int(cg["flight_id"].nunique()), climb_winds=int(len(cg)),
                 climb_wind_speed=quart(np.hypot(cg["wx"], cg["wy"])), climb_turns=quart(cg["k"]),
                 windows=int(len(wg)), windows_with_glide=int(len(glide)),
                 flights_with_glide=int(glide["flight_id"].nunique()),
                 windows_with_climb_estimate=int((wg["n_climbs"] >= MIN_CLIMBS).sum()),
                 flights_with_both=int(pairs(wg, False)["flight_id"].nunique()),
                 glide_wind_speed=quart(np.hypot(glide["glide_wx"], glide["glide_wy"])), glide_va=quart(glide["glide_va"]),
                 glide_va_in_8_14=round(float(glide["va_ok"].mean()), 3) if len(glide) else None, glide_R=quart(glide["glide_R"]))
        for key, check in (("agreement", True), ("agreement_all_va", False)):
            p = pairs(wg, check)
            pool = w[(w["group"] == g) & w["glide_wx"].notna() & (w["va_ok"] if check else True)]
            d[key], d[key.replace("agreement", "null")] = summarise_agreement(p, pool, rng) if len(p) else ({"n": 0}, {"n": 0})
        out[g] = d
    return out


def draw(c, w, summary, path, groups=GROUPS):
    figstyle.apply(8)
    fig, ax = plt.subplots(2, 3, figsize=(figstyle.TEXT_WIDTH_IN * 1.5, 5.6), gridspec_kw=dict(height_ratios=[1, 1]))
    rng = np.random.default_rng(SEED)
    for r, comp, name in ((0, "wx", "east"), (1, "wy", "north")):
        a = ax[r, 0]
        for g in groups:
            p = pairs(w[w["group"] == g])
            a.scatter(p[f"climb_{comp}"], p[f"glide_{comp}"], s=7, color=COLOUR[g], alpha=0.7, linewidths=0, label=f"{g} ({len(p)})")
        a.plot([-20, 20], [-20, 20], color=figstyle.GUIDE, lw=0.6, zorder=0)
        a.set_xlim(-15, 15)
        a.set_ylim(-15, 15)
        a.set_aspect("equal")
        a.set_xlabel(f"climb drift, {name} (m/s)")
        a.set_ylabel(f"glide circle, {name} (m/s)")
    ax[0, 0].legend(frameon=False, fontsize=7, loc="upper left", handletextpad=0.2)
    # (b) |dW| real vs null
    bins = np.linspace(0, 20, 41)
    for r, ptype in ((0, "real"), (1, "null")):
        a = ax[r, 1]
        for g in groups:
            p = pairs(w[w["group"] == g])
            pool = w[(w["group"] == g) & w["glide_wx"].notna() & w["va_ok"]]
            if not len(p):
                continue
            if ptype == "real":
                dw = np.hypot(p["climb_wx"] - p["glide_wx"], p["climb_wy"] - p["glide_wy"])
            else:
                gx, gy = null_pairs(p, pool, rng)
                dw = np.hypot(p["climb_wx"] - gx, p["climb_wy"] - gy)
            a.hist(np.clip(dw[np.isfinite(dw)], 0, 19.99), bins=bins, histtype="step", color=COLOUR[g], lw=1.2, density=True)
            a.axvline(np.nanmedian(dw), color=COLOUR[g], lw=0.8, ls=(0, (3, 2)))
        a.set_xlabel(r"$|\Delta W|$ climb - glide (m/s)" + (", same window" if r == 0 else ", another flight and day"))
        a.set_ylabel("density")
    # (c) v_a of the glide fit
    a = ax[0, 2]
    bins = np.linspace(0, 30, 61)
    for g in groups:
        va = w.loc[(w["group"] == g) & w["glide_wx"].notna(), "glide_va"]
        a.hist(np.clip(va, 0, 29.99), bins=bins, histtype="step", color=COLOUR[g], lw=1.2, density=True)
    a.axvspan(*wind.VA_RANGE, color=figstyle.GUIDE, alpha=0.3, lw=0)
    a.set_xlabel("airspeed $v_a$ of the glide circle (m/s)")
    a.set_ylabel("density")
    ax[1, 2].axis("off")
    for a, s in zip((ax[0, 0], ax[1, 0], ax[0, 1], ax[1, 1], ax[0, 2]), "adbec"):
        figstyle.letter(a, s)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def draw_full(df, cand, scale=1.0, seed=SEED):
    """The flights of the full run: every plain and hill flight (label of regions.assign), every Pyrenees flight with at least 90%
    of the route in the mask, and N_ALPS_FULL Alps flights (fixed seed, takeoff in an Alps department, same 90% rule), all among
    the pre-processed candidates. Columns: group, label, pilot, path, sampling_s, shift, row_group, date, chunk."""
    df = df.merge(cand[["flight_id", "pilot", "path", "sampling_s", "shift", "row_group", "date"]], on="flight_id")
    dept = df["dept"].map(regions.clean_dept)
    g = pd.Series("", index=df.index)
    g[df["label"].str.startswith("plain")] = "plain"
    g[df["label"].str.startswith("hill")] = "hill"
    g[df["pyrenees"] >= selection.MIN_MASK] = "Pyrenees"
    g[(df["alps"] >= selection.MIN_MASK) & dept.isin(ALPS_DEPTS)] = "Alps"
    df = df.assign(group=g)
    alps = df[df["group"] == "Alps"].sample(min((df["group"] == "Alps").sum(), N_ALPS_FULL), random_state=seed)
    out = pd.concat([df[df["group"].isin(["plain", "hill", "Pyrenees"])], alps])
    if scale != 1.0:  # a trial: the same fraction of every group
        out = pd.concat([t.sample(max(1, int(round(len(t) * scale))), random_state=seed) for _, t in out.groupby("group")])
    out = out.sort_values(["row_group", "flight_id"]).reset_index(drop=True)
    out["chunk"] = np.arange(len(out)) // CHUNK
    return out[["flight_id", "group", "label", "pilot", "path", "sampling_s", "shift", "row_group", "date", "chunk"]]


def process_chunk(job):
    """One cache chunk of the full run, skipped if its done-file exists: writes chunk_<k>_{climbs,windows,flights}.parquet and
    chunk_<k>.done.json (flights read and dropped per group). Returns the chunk number."""
    k, rows, folder = job
    done = folder / f"chunk_{k:05d}.done.json"
    if done.exists():
        return k
    crow, wrow, frow, nread, nskip = process((rows,))
    for name, data in (("climbs", crow), ("windows", wrow), ("flights", frow)):
        df = pd.DataFrame(data)
        if name == "windows" and len(df):
            df["va_ok"] = df["va_ok"].astype(bool)
        df.to_parquet(folder / f"chunk_{k:05d}_{name}.parquet")
    done.write_text(json.dumps(dict(chunk=k, flights=len(rows), read=nread, dropped=nskip)))
    return k


def run_full(args):
    """Full run, resumable by chunk: the cache is CACHE_WIND (a trial has its own folder), the combined tables go to out/wind/full."""
    cache = CACHE_WIND if args.sample == 1.0 else CACHE_WIND / f"trial{args.sample:g}"
    out = FULL if args.sample == 1.0 else FULL / f"trial{args.sample:g}"
    (cache / "chunks").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    listing = cache / "sample.parquet"
    if listing.exists():
        smp = pd.read_parquet(listing)
    else:
        df = pd.read_parquet(CACHE / "flights.parquet", columns=["flight_id", "takeoff", "dept", "alps", "pyrenees", "cls", "near_nodata", "nodata"])
        df["label"] = regions.assign(df)
        cand, _ = selection.candidates()
        smp = draw_full(df, cand, args.sample)
        smp.to_parquet(listing)
    print(smp["group"].value_counts().to_dict(), f"{smp['chunk'].nunique()} chunks", flush=True)
    todo = [(k, part, cache / "chunks") for k, part in smp.groupby("chunk") if not (cache / "chunks" / f"chunk_{k:05d}.done.json").exists()]
    print(f"{len(todo)} chunks to do", flush=True)
    t0 = time.time()
    if todo:
        with Pool(args.workers) as pool:
            for i, k in enumerate(pool.imap_unordered(process_chunk, todo), 1):
                print(f"{i}/{len(todo)} chunks (chunk {k}), {(time.time() - t0) / 60:.1f} min", flush=True)
    folder = cache / "chunks"
    tabs = {n: pd.concat([pd.read_parquet(f) for f in sorted(folder.glob(f"chunk_*_{n}.parquet")) if f.stat().st_size], ignore_index=True)
            for n in ("climbs", "windows", "flights")}
    read, dropped = {g: 0 for g in GROUPS_FULL}, {g: 0 for g in GROUPS_FULL}
    for f in folder.glob("chunk_*.done.json"):
        d = json.loads(f.read_text())
        for g, v in d["read"].items():
            read[g] += v
        for g, v in d["dropped"].items():
            dropped[g] += v
    print("flights read", read, "dropped or failed", dropped, flush=True)
    c, w, f = tabs["climbs"], tabs["windows"], tabs["flights"]
    c.to_parquet(out / "wind_climbs.parquet")
    w.to_parquet(out / "wind.parquet")
    f.to_parquet(out / "flights.parquet")
    smp.drop(columns=["path"]).to_parquet(out / "meta.parquet")
    summary = summarise(c, w, read, GROUPS_FULL)
    for g in summary:
        summary[g]["flights_dropped"] = dropped[g]
    (out / "wind.json").write_text(json.dumps(summary, indent=1))
    draw(c, w, summary, out / "agreement.pdf", GROUPS_FULL)
    print(json.dumps({g: dict(flights=v["flights"], pairs=v["agreement"]["n"]) for g, v in summary.items()}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=float, default=1.0, help="scale of the group sizes (a trial: 0.02)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--redraw", action="store_true", help="aggregate and draw from the saved parquet files")
    p.add_argument("--full", action="store_true", help="the full run: every plain, hill and Pyrenees flight, 3000 Alps flights, resumable "
                   "by chunk (cache on SSD_DATA), out/wind/full; then run wind_alignment")
    args = p.parse_args()
    if args.full:
        return run_full(args)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if args.sample == 1.0 else f"_trial{args.sample:g}"
    if args.redraw:
        c, w = pd.read_parquet(OUT / f"wind_climbs{tag}.parquet"), pd.read_parquet(OUT / f"wind{tag}.parquet")
        nflights = json.loads((OUT / f"wind{tag}.json").read_text())
        nflights = {g: nflights[g]["flights"] for g in nflights}
    else:
        df = pd.read_parquet(CACHE / "flights.parquet", columns=["flight_id", "takeoff", "dept", "alps", "pyrenees", "cls", "near_nodata", "nodata"])
        df["label"] = regions.assign(df)
        smp = draw_sample(df, args.sample)
        cand, _ = selection.candidates()
        smp = smp.merge(cand[["flight_id", "path", "sampling_s", "shift", "row_group", "date"]], on="flight_id")
        print(smp["group"].value_counts().to_dict(), flush=True)
        jobs = [(part.iloc[a:a + 10],) for _, part in smp.groupby("group") for a in range(0, len(part), 10)]
        t0 = time.time()
        crow, wrow, nflights, nskipped = [], [], {g: 0 for g in GROUPS}, {g: 0 for g in GROUPS}
        with Pool(args.workers) as pool:
            for k, (cc, ww, ff, nr, ns) in enumerate(pool.imap_unordered(process, jobs), 1):
                crow += cc
                wrow += ww
                for g, v in nr.items():
                    nflights[g] += v
                for g, v in ns.items():
                    nskipped[g] += v
                print(f"{k}/{len(jobs)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
        print("flights read", nflights, "dropped or failed", nskipped, flush=True)
        c, w = pd.DataFrame(crow), pd.DataFrame(wrow)
        w["va_ok"] = w["va_ok"].astype(bool)
        c.to_parquet(OUT / f"wind_climbs{tag}.parquet")
        w.to_parquet(OUT / f"wind{tag}.parquet")
    summary = summarise(c, w, nflights)
    (OUT / f"wind{tag}.json").write_text(json.dumps(summary, indent=1))
    draw(c, w, summary, OUT / f"agreement{tag}.pdf")
    print(json.dumps({g: dict(flights=v["flights"], pairs=v["agreement"]["n"]) for g, v in summary.items()}))


if __name__ == "__main__":
    main()
