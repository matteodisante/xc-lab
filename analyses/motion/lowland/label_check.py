"""Does the HMM phase label keep its meaning over lowland ridge soaring? (lowland plan, step 2)

For samples of flights from the coast, the plain ridge sites, the winch sites, the other plain flights and the Alps, count
from the refit labels and the 1 s positions (as decomposition/pieces.py): the share of airborne time in glide / search /
climb within and beyond 3 km of the takeoff; the time spent within 3 km before first going beyond; full 360 degree turns per
minute in climb and in the other states; heading reversals (more than 150 degrees between two instants 60 s apart, no climb
in between) per hour outside climbs. Writes out/label_check/{flights.parquet, label_check.json, states.pdf}.

    common/memguard.sh 3 uv run python -m analyses.motion.lowland.label_check [--sample N] [--workers 3]
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"  # why: one thread per worker, the pool is the parallelism

import argparse
import json
import re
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
from analyses.motion.lowland import regions
from analyses.motion.lowland.run_terrain import CACHE

OUT = Path(__file__).resolve().parent / "out/label_check"
SEED = 2026
NEAR_M = 3000.0  # near the takeoff: within 3 km
HEADING_HALF_S = 5  # heading of a second: displacement from 5 s before to 5 s after
MIN_DISP_M = 30.0  # below this displacement over 10 s (3 m/s) the heading is not defined
REVERSAL_S, REVERSAL_DEG = 60, 150.0
MIN_CLASS_S = 300  # a flight enters a turn rate with at least 5 min in that class
STATES = ("glide", "search", "climb")  # codes 0, 1, 2
CODE = {pieces.GLIDE: 0, "search": 1, "climb": 2}
ALPS_DEPTS = {"05", "38", "73", "74", "04", "06"}
PLAIN_REGEX = {"St Marc d'Ouilly": r"ouilly", "Douelle": r"douelle", "Létanne": r"tanne", "Otan / Octeville": r"otan|octeville"}
WINCH_REGEX = r"jarzay|moir"
GROUPS = ("coast", "Otan / Octeville", "St Marc d'Ouilly", "Douelle", "Létanne", "winch", "plain reference", "Alps")
N_PER_GROUP = {"plain reference": 300, "Alps": 300}  # the others 150
COLOUR = {"coast": "#c2a35a", "Otan / Octeville": "#c2a35a", "Alps": "#9a9a9a"}  # sand for the sea cliffs, grey for the Alps; plain light green
PLAIN_GREEN = "#8fd18f"
STATE_COLOUR = {"glide": "#bdbdbd", "search": "#cc79a7", "climb": "#7a1f4a"}  # no blue, no orange


def site_of(takeoff):
    """Ridge-site name of a takeoff text ('' if none): the plain ridge sites, then 'winch'."""
    s = str(takeoff).lower()
    for name, rx in PLAIN_REGEX.items():
        if re.search(rx, s):
            return name
    return "winch" if re.search(WINCH_REGEX, s) else ""


def groups_of(df):
    """The sampling group of each flight of the terrain table with its `label` (regions.assign): a Series of names, '' for none.
    Otan / Octeville is by the name of the takeoff, whatever the population (most of it is coast); the other ridge sites and
    the winch sites are the plain flights of that name; coast is the coast flights of no Otan name; plain reference is plain
    flights of no ridge or winch name; Alps is a takeoff in an Alps department with at least 90% of the route in the mask."""
    site = df["takeoff"].fillna("").map(site_of)
    dept = df["dept"].map(regions.clean_dept)
    plain, coast = df["label"].str.startswith("plain"), df["label"].str.startswith("coast")
    g = pd.Series("", index=df.index)
    g[(site == "") & plain] = "plain reference"
    g[(site == "") & coast] = "coast"
    for name in list(PLAIN_REGEX) + ["winch"]:
        g[(site == name) & (plain | (name == "Otan / Octeville"))] = name
    g[(df["alps"] >= selection.MIN_MASK) & dept.isin(ALPS_DEPTS)] = "Alps"
    return g


def draw_sample(df, n_scale=1.0, seed=SEED):
    """Fixed-seed sample of each group: N_PER_GROUP flights (150 by default), fewer if the group is smaller."""
    g = groups_of(df)
    parts = []
    for name in GROUPS:
        pool = df[g == name]
        n = min(len(pool), max(1, int(round(N_PER_GROUP.get(name, 150) * n_scale))))
        parts.append(pool.sample(n, random_state=seed).assign(group=name, group_size=len(pool)))
    return pd.concat(parts)


def headings(pos):
    """Heading (rad) of each second from the displacement over 2 x HEADING_HALF_S; NaN where it is shorter than MIN_DISP_M."""
    n, k = len(pos), HEADING_HALF_S
    d = pos[np.minimum(np.arange(n) + k, n - 1)] - pos[np.maximum(np.arange(n) - k, 0)]
    h = np.arctan2(d[:, 1], d[:, 0])
    return np.where(np.hypot(d[:, 0], d[:, 1]) >= MIN_DISP_M, h, np.nan)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def piece_stats(pos, st, origin, exited=False):
    """Counts of one piece (positions (N, 2) m on a 1 s grid, state codes 0 glide / 1 search / 2 climb / -1 none).
    Returns a dict: sec[state, near/far], local_s (seconds before the first one beyond NEAR_M, unless `exited`),
    exited, turns_climb / turns_other (full turns of the heading within runs of one state), reversals near / far,
    and the seconds outside climbs near / far."""
    n = len(pos)
    near = np.hypot(*(pos - origin).T) < NEAR_M
    sec = np.zeros((3, 2))
    for s in range(3):
        sec[s, 0], sec[s, 1] = ((st == s) & near).sum(), ((st == s) & ~near).sum()
    beyond = np.flatnonzero(~near)
    local = 0 if exited else (beyond[0] if len(beyond) else n)
    h = headings(pos)
    turns = dict(climb=0, other=0)
    cut = np.flatnonzero(np.diff(st) != 0) + 1
    for run in np.split(np.arange(n), cut):
        if st[run[0]] < 0 or len(run) < 2:
            continue
        v = np.unwrap(h[run][~np.isnan(h[run])])  # seconds without a heading are skipped
        if len(v):
            turns["climb" if st[run[0]] == 2 else "other"] += int(abs(v[-1] - v[0]) // (2 * np.pi))
    nc = (st == 0) | (st == 1)
    rev = np.zeros(2)
    w = REVERSAL_S
    if n > w:
        clean = np.convolve(nc.astype(int), np.ones(w + 1, int), "valid") == w + 1  # no climb or gap from i to i + w
        d = np.abs(wrap(h[w:] - h[:-w]))
        mark = clean & (d > np.radians(REVERSAL_DEG))
        start = mark & ~np.concatenate([[False], mark[:-1]])
        rev[0], rev[1] = (start & near[:len(start)]).sum(), (start & ~near[:len(start)]).sum()
    return dict(sec=sec, local_s=int(local), exited=bool(exited or len(beyond)), turns_climb=turns["climb"], turns_other=turns["other"],
                rev=rev, nc_s=np.array([(nc & near).sum(), (nc & ~near).sum()], float))


def flight_stats(row, runs):
    """Counts of one flight, summed over its pieces (the labels of `runs`, rows of the refit file for this flight)."""
    read = pieces.read_fixes(selection.TRACKS / row.path)
    if read is None:
        return None
    t, xy, segment, info = read
    shift = info["t_takeoff"] if np.isnan(row.shift) else row.shift
    origin, exited = xy[0], False
    tot = dict(sec=np.zeros((3, 2)), local_s=0, turns_climb=0, turns_other=0, rev=np.zeros(2), nc_s=np.zeros(2), unlabelled_s=0)
    for seg in np.unique(segment):
        s = segment == seg
        r = runs[runs["segment_id"] == seg].sort_values("t_start")
        starts, ends = r["t_start"].to_numpy(), r["t_end"].to_numpy()
        code = r["phase"].map(CODE).to_numpy()
        for idx, grid, pos in pieces.grid_pieces(t[s], xy[s], row.sampling_s):
            ts = t[s][idx]
            real = pieces.fix_states(ts - shift, starts, ends, code) if len(r) else np.full(len(ts), -1)
            st = pieces.grid_states(ts, real, grid).astype(int)
            p = piece_stats(pos, st, origin, exited)
            exited = p.pop("exited")
            tot["unlabelled_s"] += int((st < 0).sum())
            for k, v in p.items():
                tot[k] = tot[k] + v
    return tot


def flat(row, tot):
    """One row of numbers per flight."""
    sec = tot["sec"]
    d = dict(flight_id=int(row.flight_id), group=row.group, takeoff=row.takeoff, label=row.label, unlabelled_s=tot["unlabelled_s"],
             local_s=tot["local_s"], turns_climb=tot["turns_climb"], turns_other=tot["turns_other"])
    for where, j in (("near", 0), ("far", 1)):
        for s, name in enumerate(STATES):
            d[f"{name}_{where}_s"] = sec[s, j]
        d[f"rev_{where}"] = tot["rev"][j]
        d[f"nc_{where}_s"] = tot["nc_s"][j]
    return d


def process(job):
    """Flights of one group-chunk: returns the rows and the peak RSS."""
    rows, = job
    pf = pq.ParquetFile(selection.REFIT / "phase_segments.parquet")
    out = []
    for g, part in rows.groupby("row_group"):
        t = pf.read_row_group(int(g), columns=["flight_id", "segment_id", "phase", "t_start", "t_end"]).to_pandas()
        t = t[t["flight_id"].isin(set(part["flight_id"].astype(str)))]
        runs = {int(f): r for f, r in t.groupby(t["flight_id"].astype(np.int64))}
        for row in part.itertuples():
            try:
                tot = flight_stats(row, runs.get(row.flight_id, pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])))
            except Exception as e:
                print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                continue
            if tot is not None:
                out.append(flat(row, tot))
    return out


# ---- aggregation ----

def derived(f):
    """Per-flight shares and rates from the counts of `flat`."""
    f = f.copy()
    for where in ("near", "far"):
        tot = sum(f[f"{s}_{where}_s"] for s in STATES)
        f[f"time_{where}_s"] = tot
        for s in STATES:
            f[f"{s}_{where}_share"] = (f[f"{s}_{where}_s"] / tot).where(tot > 0)
    f["airborne_s"] = f["time_near_s"] + f["time_far_s"]
    f["local_min"] = f["local_s"] / 60
    f["local_share"] = f["local_s"] / f["airborne_s"]
    f["climb_s"] = f["climb_near_s"] + f["climb_far_s"]
    f["other_s"] = f["airborne_s"] - f["climb_s"]
    f["turns_per_min_climb"] = (f["turns_climb"] / (f["climb_s"] / 60)).where(f["climb_s"] >= MIN_CLASS_S)
    f["turns_per_min_other"] = (f["turns_other"] / (f["other_s"] / 60)).where(f["other_s"] >= MIN_CLASS_S)
    nc = f["nc_near_s"] + f["nc_far_s"]
    f["rev_per_h"] = ((f["rev_near"] + f["rev_far"]) / (nc / 3600)).where(nc >= MIN_CLASS_S)
    f["rev_per_h_near"] = (f["rev_near"] / (f["nc_near_s"] / 3600)).where(f["nc_near_s"] >= MIN_CLASS_S)
    f["rev_per_h_far"] = (f["rev_far"] / (f["nc_far_s"] / 3600)).where(f["nc_far_s"] >= MIN_CLASS_S)
    return f


def quart(x):
    x = x.dropna()
    return None if x.empty else dict(median=round(float(x.median()), 4), q1=round(float(x.quantile(0.25)), 4), q3=round(float(x.quantile(0.75)), 4), n=int(len(x)))


METRICS = [f"{s}_{w}_share" for w in ("near", "far") for s in STATES] + ["local_min", "local_share", "turns_per_min_climb",
                                                                        "turns_per_min_other", "rev_per_h", "rev_per_h_near", "rev_per_h_far"]


def summarise(f):
    """JSON: per group the number of flights, the quartiles of each metric, and the pooled time shares near and far."""
    out = {}
    for name in GROUPS:
        g = f[f["group"] == name]
        if g.empty:
            continue
        pooled = {w: {s: round(float(g[f"{s}_{w}_s"].sum() / max(sum(g[f"{x}_{w}_s"].sum() for x in STATES), 1)), 4) for s in STATES}
                  for w in ("near", "far")}
        out[name] = dict(flights=int(len(g)), pooled_share=pooled, **{m: quart(g[m]) for m in METRICS},
                         never_beyond_3km=round(float((g["time_far_s"] == 0).mean()), 4))
    return out


def draw(f, summary, path):
    figstyle.apply(8)
    names = [g for g in GROUPS if g in summary]
    fig, ax = plt.subplots(1, 3, figsize=(figstyle.TEXT_WIDTH_IN * 1.6, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    x = np.arange(len(names))
    for a, w, title in ((ax[0], "near", "within 3 km of takeoff"), (ax[1], "far", "beyond 3 km")):
        bottom = np.zeros(len(names))
        for s in STATES:
            v = np.array([summary[g]["pooled_share"][w][s] for g in names])
            a.bar(x, v, bottom=bottom, color=STATE_COLOUR[s], label=s, width=0.75, edgecolor="white", linewidth=0.4)
            bottom += v
        a.set_xticks(x, names, rotation=55, ha="right")
        a.set_ylim(0, 1)
        a.set_title(title, loc="left")
    ax[0].set_ylabel("share of airborne time (pooled)")
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.06, 1.0))
    data = [f.loc[f["group"] == g, "local_min"].to_numpy() for g in names]
    bp = ax[2].boxplot(data, widths=0.6, patch_artist=True, showfliers=False, whis=(10, 90),
                       medianprops=dict(color="black", linewidth=1.0))
    for box, g in zip(bp["boxes"], names):
        box.set(facecolor=COLOUR.get(g, PLAIN_GREEN), edgecolor="0.3", linewidth=0.6)
    ax[2].set_xticks(np.arange(1, len(names) + 1), names, rotation=55, ha="right")
    ax[2].set_ylabel("min within 3 km before leaving")
    ax[2].set_title("local soaring (whiskers 10-90%)", loc="left")
    for a, s in zip(ax, "abc"):
        figstyle.letter(a, s)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sample", type=float, default=1.0, help="scale of the group sizes (a trial: 0.05)")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--redraw", action="store_true", help="aggregate and draw from the saved flights.parquet")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if args.sample == 1.0 else f"_trial{args.sample:g}"
    if args.redraw:
        f = pd.read_parquet(OUT / f"flights{tag}.parquet")
    else:
        df = pd.read_parquet(CACHE / "flights.parquet", columns=["flight_id", "takeoff", "dept", "alps", "pyrenees", "cls", "near_nodata",
                                                                "nodata"])
        df["label"] = regions.assign(df)
        smp = draw_sample(df, args.sample)
        cand, _ = selection.candidates()
        smp = smp.merge(cand[["flight_id", "path", "sampling_s", "shift", "row_group"]], on="flight_id")
        smp["takeoff"] = smp["takeoff"].fillna("")
        print(smp["group"].value_counts().to_dict(), flush=True)
        jobs = [(part.iloc[a:a + 25],) for _, part in smp.groupby("group") for a in range(0, len(part), 25)]
        t0 = time.time()
        rows = []
        with Pool(args.workers) as pool:
            for k, got in enumerate(pool.imap_unordered(process, jobs), 1):
                rows += got
                print(f"{k}/{len(jobs)} chunks, {len(rows)} flights, {(time.time() - t0) / 60:.1f} min", flush=True)
        f = pd.DataFrame(rows).merge(smp[["flight_id", "group_size"]], on="flight_id")
        f.to_parquet(OUT / f"flights{tag}.parquet")
    f = derived(f)
    summary = summarise(f)
    (OUT / f"label_check{tag}.json").write_text(json.dumps(summary, indent=1))
    draw(f, summary, OUT / f"states{tag}.pdf")
    print(json.dumps({g: v["flights"] for g, v in summary.items()}))


if __name__ == "__main__":
    main()
