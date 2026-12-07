"""Mean squared displacement within each flight phase, on the flights, pieces and refit labels of the mountain_motion report.

The flights and pieces are those of the decomposition run (decomposition/run_objects.py, NAME below): the kept pieces of
paragliders, declared open, logger up to 5 s, in the mountain mask. Positions are the 1 s grid of the piece
(pieces.flight_pieces), each second labelled glide, search or climb by the refit. A run is a maximal stretch of one label
in a piece; a break is a maximal stretch of non-glide runs (search and climb in any order) between two glides of one piece
(the stretches before the first glide and after the last one are not breaks here).

The MSD of one run is msd.py's: time average over the run of the position smoothed by the 6-fix Gaussian (the grid
seconds at the piece ends stay NaN and a run touching one is skipped), runs longer than msd.MIN_FIXES, median over
runs weighted by T - D at each lag (msd.medians). The same rules for the four kinds. msd.py also drops the searches
followed by a glide; here that is not applied (breaks end in a glide by definition), and the variant with that rule
is stored for the search as "search_his_rule".

The MSD of every passing run is cached per chunk of flights (CACHE / NAME), so a stop loses little.

    uv run python -m analyses.motion.durations.phase_msd [--workers 8] [--sample N] [--no-figure]
"""

import argparse
import json
import resource
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition import pieces, run_objects, selection
from analyses.motion.durations import msd

HERE = Path(__file__).parent
STORY = HERE.parent / "story"
CACHE = Path("/Volumes/SSD_DISANTE/xc-lab/motion/phase_msd")  # the folder NAME holds runs with net speed
NAME = run_objects.NAME
OUT = HERE / "out"
CHUNK = 100  # flights per file
CODE = {"transition": 0, "search": 1, "climb": 2}  # the codes of a grid second
KINDS = ("glide", "search", "climb", "break")
COLORS = {"glide": "#0072B2", "search": "#CC79A7", "climb": "#D55E00", "break": "#000000"}
LABELS = {"glide": "glide", "search": "search", "climb": "climb"}  # panel (a): the phases of the HMM
PAIR = {"glide": "fast phase (glide)", "break": "slow phase (search + climb)"}  # panels (b), (c) and the speed figure
MACRO_LAGS = {"Sixty": 60, "ThreeHundred": 300}
LEVELS = {"Ten": 10, "Hundred": 100}  # the lags (s) of the speed and of alpha*
STATS = ("n_all", "n_long", "n_pass", "t_all", "t_pass")


# ---- runs and breaks of a piece (pure) ----

def runs_of(code):
    """The maximal stretches of one label of `code` (codes 0 glide, 1 search, 2 climb), as (code, a, b), b exclusive."""
    code = np.asarray(code)
    cut = np.r_[0, np.flatnonzero(np.diff(code)) + 1, len(code)]
    return [(int(code[a]), int(a), int(b)) for a, b in zip(cut[:-1], cut[1:])]


def breaks_of(runs):
    """The breaks of a piece, (a, b): maximal stretches of consecutive non-glide runs with a glide run just before and
    just after. They never cross a glide, and never touch the ends of the piece."""
    out, i = [], 0
    while i < len(runs):
        if runs[i][0] == 0:
            j = i + 1
            while j < len(runs) and runs[j][0] != 0:
                j += 1
            if j < len(runs) and j > i + 1:
                out.append((runs[i + 1][1], runs[j - 1][2]))
            i = j
        else:
            i += 1  # a stretch before the first glide
    return out


def piece_msds(xy, code, deltas=msd.DELTAS):
    """The runs and breaks of one piece: [(kind, n, followed_by_glide, MSD at the lags or None, net speed or NaN)]. MSD is
    None (and the net speed NaN) when the run is not longer than msd.MIN_FIXES or touches a NaN of the smoothing. The net
    speed is the chord of the unsmoothed run over its duration, |r(end) - r(start)| / (n - 1) s."""
    pos = pd.DataFrame(xy - xy[0], columns=["E", "N"]).apply(msd.smooth).to_numpy()
    runs = runs_of(code)
    items = [(KINDS[c], a, b, i + 1 < len(runs) and runs[i + 1][0] == 0) for i, (c, a, b) in enumerate(runs)]
    items += [("break", a, b, True) for a, b in breaks_of(runs)]
    out = []
    for kind, a, b, followed in items:
        n = b - a
        values, net = None, np.nan
        if n > msd.MIN_FIXES and not np.isnan(pos[a:b]).any():
            values = np.full(len(deltas), np.nan)
            lags = deltas < n
            values[lags] = msd.msd(pos[a:b], deltas[lags])
            net = float(np.hypot(*(xy[b - 1] - xy[a])) / (n - 1))
        out.append((kind, n, followed, values, net))
    return out


# ---- the pass over the flights ----

def kept_pieces():
    """{flight id: {(segment, t0)}} of the pieces kept by the decomposition run, and their number."""
    keep, n = {}, 0
    for f in sorted((run_objects.CACHE / NAME).glob("chunk_*.npz")):
        z = np.load(f)
        for fid, seg, t0 in zip(z["flight_id"].tolist(), z["segment"].tolist(), z["t0"].tolist()):
            keep.setdefault(int(fid), set()).add((int(seg), float(t0)))
            n += 1
    return keep, n


def flight_runs(row, runs, keep):
    """The pieces of one flight (those in `keep`) as (segment, t0, xy, code) with a code per grid second; the same cut as
    pieces.flight_pieces, but with the three labels instead of glide / not."""
    read = pieces.read_fixes(selection.TRACKS / row.path)
    if read is None:
        return []
    t, xy, segment, info = read
    shift = info["t_takeoff"] if np.isnan(row.shift) else row.shift
    found = []
    for seg in np.unique(segment):
        s = segment == seg
        r = runs[runs["segment_id"] == seg].sort_values("t_start")
        starts, ends = r["t_start"].to_numpy(), r["t_end"].to_numpy()
        codes = r["phase"].map(CODE).to_numpy(int)
        for idx, grid, pos in pieces.grid_pieces(t[s], xy[s], row.sampling_s):
            ts = t[s][idx]
            real = pieces.fix_states(ts - shift, starts, ends, codes) if len(r) else np.full(len(ts), -1)
            if (real < 0).any():
                continue
            if (int(seg), float(grid[0])) in keep:
                found.append((int(seg), float(grid[0]), pos, pieces.grid_states(ts, real, grid)))
    return found


def process_chunk(job):
    """One file of the cache: the runs of the kept pieces of the flights of `rows`."""
    path, rows, keep = job
    start = time.time()
    runs = run_objects.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    stats = {f"{k}_{s}": 0 for k in KINDS for s in STATS}
    stats.update(t_flight=0, pieces=0, errors=0)
    flight, kind, n, followed, values, nets = [], [], [], [], [], []
    for row in rows.itertuples():
        try:
            found = flight_runs(row, runs.get(row.flight_id, empty), keep.get(int(row.flight_id), set()))
        except Exception as e:  # a flight that fails is counted and named, the chunk goes on
            stats["errors"] += 1
            print(f"flight {row.flight_id}: {type(e).__name__}: {e}", flush=True)
            continue
        for seg, t0, xy, code in found:
            stats["pieces"] += 1
            stats["t_flight"] += len(code)
            for k, m, f, v, w in piece_msds(xy, code):
                stats[f"{k}_n_all"] += 1
                stats[f"{k}_t_all"] += m
                if m > msd.MIN_FIXES:
                    stats[f"{k}_n_long"] += 1
                if v is not None:
                    stats[f"{k}_n_pass"] += 1
                    stats[f"{k}_t_pass"] += m
                    flight.append(int(row.flight_id)), kind.append(KINDS.index(k)), n.append(m), followed.append(f), values.append(v), nets.append(w)
    out = dict(flight=np.array(flight, np.int64), kind=np.array(kind, np.int8), n=np.array(n, np.int32),
               followed=np.array(followed, bool), net=np.array(nets, np.float32), values=np.array(values, np.float32).reshape(-1, len(msd.DELTAS)),
               stats=json.dumps(stats))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **out)
    tmp.replace(path)
    return path.name, stats, time.time() - start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def run_pass(workers, sample):
    keep, n_kept = kept_pieces()
    table, _ = selection.candidates()
    table = table[table["flight_id"].isin(keep.keys())].reset_index(drop=True)
    if sample:
        table = table.sample(min(sample, len(table)), random_state=run_objects.SEED).sort_values("flight_id").reset_index(drop=True)
    folder = CACHE / NAME / ("sample" if sample else "")
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(folder / f"chunk_{i:05d}.npz", table.iloc[a:a + CHUNK],
             {f: keep[f] for f in table["flight_id"].iloc[a:a + CHUNK].astype(int)}) for i, a in enumerate(range(0, len(table), CHUNK))]
    todo = [j for j in jobs if not j[0].exists()]
    print(f"{len(table)} flights with kept pieces ({n_kept} pieces in the decomposition), {len(jobs)} chunks, {len(todo)} to do, "
          f"{workers} workers -> {folder}", flush=True)
    t0 = time.time()
    pool = Pool(workers) if workers > 1 else None
    for k, (name, s, sec, rss) in enumerate(pool.imap_unordered(process_chunk, todo) if pool else map(process_chunk, todo), 1):
        print(f"{name}: {s['pieces']} pieces, {s['errors']} errors, {sec:.0f} s, peak {rss:.0f} MB; {k}/{len(todo)}, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    if pool:
        pool.close()
        pool.join()
    (folder / "PARAMETERS.md").write_text(parameters(n_kept))
    return folder, n_kept


def parameters(n_kept):
    return f"""# MSD of the runs of each phase (motion, durations/phase_msd.py)

Written by `xc-lab/analyses/motion/durations/phase_msd.py` on {time.strftime("%Y-%m-%d %H:%M")}.

- **What.** For every run of the kept pieces of the decomposition run `{NAME}` ({n_kept} pieces) the time-averaged MSD at the
  lags `msd.DELTAS` (100 log-spaced, 1 to 599 s). Runs: glide, search, climb (maximal stretches of one refit label on the 1 s grid of the
  piece) and break (non-glide runs between two glides). Positions smoothed by the 6-fix Gaussian within the piece; a run
  touching a NaN of the smoothing, or not longer than {msd.MIN_FIXES} s, has no MSD and is only counted (`stats`).
- **Files.** `chunk_<n>.npz`, {CHUNK} flights each (the flights of the decomposition with kept pieces, by id): flight, kind (index in {KINDS}),
  n (seconds), followed (next run of the piece is a glide), net (net speed, m/s), values (runs, lags) float32, stats (json).
"""


def load(folder):
    """The runs of every chunk of the folder as a DataFrame, the MSD matrix, and the summed stats."""
    parts, stats = [], {}
    values = []
    for f in sorted(folder.glob("chunk_*.npz")):
        z = np.load(f)
        parts.append(pd.DataFrame({k: z[k] for k in ("flight", "kind", "n", "followed", "net")}))
        values.append(z["values"])
        for k, v in json.loads(str(z["stats"])).items():
            stats[k] = stats.get(k, 0) + v
    runs = pd.concat(parts, ignore_index=True)
    runs["phase"] = np.array(KINDS)[runs["kind"].to_numpy()]
    runs = runs.rename(columns={"flight": "flight_id", "n": "n_fixes"})
    return runs, np.concatenate(values), stats


def compute(folder):
    """The weighted medians of each kind (msd.medians), the run counts and the time shares."""
    runs, values, stats = load(folder)
    result = msd.medians(runs, values, msd.DELTAS, KINDS)
    his = (runs["phase"] == "search") & runs["followed"].to_numpy()
    kept = runs[~his]
    result["search_his_rule"] = msd.medians(kept, values[~his.to_numpy()], msd.DELTAS, ("search",))["search"]
    net = {k: dict(zip(("q25", "median", "q75"), np.percentile(runs.loc[runs["phase"] == k, "net"], [25, 50, 75]).tolist()))
           for k in KINDS}
    t_flight = stats["t_flight"]
    counts = {k: {"n_all": stats[f"{k}_n_all"], "n_long": stats[f"{k}_n_long"], "n_pass": stats[f"{k}_n_pass"],
                  "time_all_share": stats[f"{k}_t_all"] / t_flight, "time_pass_share": stats[f"{k}_t_pass"] / t_flight,
                  "time_pass_of_kind": stats[f"{k}_t_pass"] / stats[f"{k}_t_all"]} for k in KINDS}
    return {"kinds": result, "counts": counts, "pieces": stats["pieces"], "flight_time_s": t_flight, "errors": stats["errors"],
            "net_speed": net, "n_flights_kinds": {k: result[k]["flights"] for k in KINDS}}


# ---- numbers read from the curves ----

def speed(r):
    """sqrt(MSD) at 1 s (m/s)."""
    return float(np.sqrt(r["msd"][list(r["delta"]).index(1)]))


def alpha(r, lag):
    """The local exponent alpha* = 1/2 dlogMSD/dlogD at `lag`, from the plotted points of msd.slopes."""
    d, s = msd.slopes(r)
    return float(np.interp(np.log(lag), np.log(d), s) / 2)


def msd_at(r, lag):
    d, m = np.array(r["delta"], float), np.array(r["msd"], float)
    return float(np.exp(np.interp(np.log(lag), np.log(d), np.log(m))))


def ratio(a, b, lag):
    """MSD of kind a over that of kind b at the lag."""
    return msd_at(a, lag) / msd_at(b, lag)


def macros(res):
    """{name: string}, names of letters only; every value is read from the JSON dict `res`."""
    m, k = {}, res["kinds"]
    for kind in KINDS:
        K, r = kind.capitalize(), k[kind]
        m[f"{K}Speed"] = f"{speed(r):.1f}"
        for name, lag in LEVELS.items():
            m[f"{K}Alpha{name}"] = f"{alpha(r, lag):.2f}"
        c = res["counts"][kind]
        m[f"{K}Runs"] = f"{c['n_pass']:,}".replace(",", "\\,")
        m[f"{K}Share"] = f"{100 * c['time_pass_share']:.0f}\\%"
        m[f"{K}Net"] = f"{res['net_speed'][kind]['median']:.1f}"
    for name, lag in MACRO_LAGS.items():
        q = ratio(k["glide"], k["break"], lag)
        m[f"Ratio{name}"] = f"{q:.0f}" if q >= 10 else f"{q:.1f}"
    assert all(s.isalpha() for s in m), [s for s in m if not s.isalpha()]
    return m


def write_macros(res, path):
    m = macros(res)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"\\newcommand{{\\pm{n}}}{{{v}}}\n" for n, v in sorted(m.items())))
    return m


# ---- figure ----

def figure(res, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle as fs

    fs.apply()
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 2.5), gridspec_kw={"width_ratios": [1, 1, 1]})
    k = res["kinds"]
    panels = (("glide", "search", "climb"), ("glide", "break"))
    for ax, kinds, letter in zip(axes[:2], panels, "ab"):
        for kind in kinds:
            d, m = msd.curve(k[kind])
            ax.plot(d, m, color=COLORS[kind], lw=fs.LW, label=(LABELS if letter == "a" else PAIR)[kind])
        # guides: through the glide curve at 1 s (ballistic, above) and through the lowest curve at 1 s (diffusive, below)
        g = msd.curve(k["glide"])
        low = min(msd.curve(k[x])[1][0] for x in kinds)
        t = np.geomspace(1, msd.MAX_PLOT, 20)
        ax.plot(t, g[1][0] * t**2 * 0.25, color=fs.GUIDE, ls=":", lw=1)
        ax.plot(t, low * t * 0.1, color=fs.GUIDE, ls=":", lw=1)
        ax.text(t[-1], g[1][0] * 0.25 * t[-1] ** 2 * 0.35, "ballistic", color="#777777", ha="right", va="top", fontsize=7)
        ax.text(t[-1], low * 0.1 * t[-1] * 0.45, "diffusive", color="#777777", ha="right", va="top", fontsize=7)
        ax.set(xscale="log", yscale="log", xlabel=r"$\Delta$ (s)")
        if letter == "a":  # (b) has the colours of (c), whose legend names them
            ax.legend(frameon=False, loc="upper left")
        fs.letter(ax, letter)
    axes[0].set_ylabel(r"MSD (m$^2$)")
    axes[1].sharey(axes[0])
    axes[1].tick_params(labelleft=False)
    ax = axes[2]
    for kind in ("glide", "break"):
        d, m = msd.curve(k[kind])
        ax.plot(d, np.sqrt(m) / d, color=COLORS[kind], lw=fs.LW, label=PAIR[kind])
    ax.set(xscale="log", xlabel=r"$\Delta$ (s)", ylabel=r"$\sqrt{\mathrm{MSD}}/\Delta$ (m/s)", ylim=(0, 12))
    ax.legend(frameon=False, loc="lower left")
    fs.letter(ax, "c")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def speed_figure(res, path):
    """Panel (c) alone, for the synthetic report: the speed at scale Delta of the fast and slow phase."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle as fs

    fs.apply()
    fig, ax = plt.subplots(figsize=(0.5 * fs.TEXT_WIDTH_IN, 2.3))
    for kind in ("glide", "break"):
        d, m = msd.curve(res["kinds"][kind])
        ax.plot(d, np.sqrt(m) / d, color=COLORS[kind], lw=fs.LW, label=PAIR[kind])
    ax.set(xscale="log", xlabel=r"$\Delta$ (s)", ylabel=r"$\sqrt{\mathrm{MSD}}/\Delta$ (m/s)", ylim=(0, 12))
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--sample", type=int, help="trial on this many flights, into sample/ (no outputs)")
    p.add_argument("--no-figure", action="store_true")
    args = p.parse_args()
    t0 = time.time()
    folder, _ = run_pass(args.workers, args.sample)
    res = compute(folder)
    print(json.dumps(res["counts"], indent=1), flush=True)
    if args.sample:
        return
    OUT.mkdir(exist_ok=True)
    (OUT / "phase_msd.json").write_text(json.dumps(res))
    m = write_macros(json.loads((OUT / "phase_msd.json").read_text()), STORY / "generated" / "phase_msd_macros.tex")
    print(json.dumps(m, indent=1))
    if not args.no_figure:
        figure(res, STORY / "figures" / "phase_msd.pdf")
        speed_figure(res, STORY / "figures" / "phase_speed.pdf")
    print(f"done in {(time.time() - t0) / 60:.1f} min, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
