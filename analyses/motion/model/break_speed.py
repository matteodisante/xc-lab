"""Break (swim) airspeed v_s of the model: the chord of every break of the refit glide labels in the air frame, over its duration, per terrain.

A break is everything between two glides (`decomposition/objects.legs`), as in the route of the motion paper (each break along its chord). Its air chord is the ground chord minus
the wind drift of the break: |xy[b] - xy[a] - W (b - a)| / (b - a), W the mean climb-drift vector of the flight (`wind_terrain.flight_wind`; the window wind of the break is not used: a break
lasts minutes and the speed is a scalar input). Estimate per terrain: time-weighted mean speed sum |chord_air| / sum duration of the breaks of at least MIN_BREAK_S (what the simulator uses),
and the median of the per-break speeds. Sample: SAMPLE flights per terrain among the flights with a departure and a wind estimate (a scalar input does not need all 100,000 flights);
bands: bootstrap over flights (pilot x day is not drawn: SAMPLE flights are a random sample). Pieces and labels: `decomposition/pieces.flight_pieces` as in run_objects.

    XC_FREEZE=1 common/memguard.sh 3 python -m analyses.motion.model.break_speed --workers 2
"""

import argparse
import json
import os
import resource
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import objects as ob
from analyses.motion.decomposition import pieces, selection
from analyses.motion.decomposition.run_objects import read_runs
from analyses.motion.paper import wind_terrain as wt

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "")
SHARED = Path("/Volumes/SSD_DATA/xc-lab/motion/model/freeze")
CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/model/break_speed")
SAMPLE = 1500
MIN_BREAK_S = 60
SEED = 20261211
TERR = {"lowland": "LL", "low mountains": "LM", "high mountains": "HM"}
G = {}
# the pre-processing config sits in ../xc-dynamics of the MAIN checkout; in a git worktree the relative path of pieces.py misses it (workaround, same file)
pieces.PREPROCESSING = Path("/Users/matteodisante/local_master_thesis/xc-dynamics/configs/preprocessing.yaml")


def break_chords(xy, glide, wind):
    """[(duration s, ground chord m, air chord m)] of the breaks of a piece (1 s grid) in a constant wind vector `wind` (m/s)."""
    out = []
    for a, b, is_glide in ob.legs(glide):
        if not is_glide and b - a >= MIN_BREAK_S:
            c = xy[b] - xy[a]
            out.append((float(b - a), float(np.hypot(*c)), float(np.hypot(*(c - np.asarray(wind) * (b - a))))))
    return out


def one_flight(row, runs, wind):
    rows = []
    found, _, _ = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, runs)
    for p in found:
        rows += break_chords(p["xy"], p["glide"], wind)
    return rows


def job(rows):
    """Breaks of a list of flights (a DataFrame slice): array (n, 5): flight_id, duration, ground chord, air chord, terrain code."""
    runs = read_runs(rows)
    out = []
    for r in rows.itertuples():
        try:
            for d, g, a in one_flight(r, runs.get(r.flight_id, pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])), (r.wx, r.wy)):
                out.append((r.flight_id, d, g, a, list(TERR).index(r.group)))
        except Exception as e:  # a flight that fails is counted
            print(f"flight {r.flight_id}: {type(e).__name__}: {e}", flush=True)
    return np.array(out, float).reshape(-1, 5)


def listing():
    """The sample: SAMPLE flights per terrain with a departure and a wind estimate, from the wind cache listing (path, sampling_s, shift, row_group)."""
    from analyses.motion.paper import departure as dp
    lst = pd.concat([pd.read_parquet(wt.CACHE_WIND / f) for f in ("sample.parquet", "sample_rest.parquet", "sample_rest2.parquet") if (wt.CACHE_WIND / f).exists()]).drop_duplicates("flight_id")
    wind = wt.flight_wind(wt.read_windows())
    dep = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep"])
    lst = lst[lst["flight_id"].isin(wind.index) & lst["flight_id"].isin(dep.loc[dep["t_dep"].notna(), "flight_id"])]
    lst = lst.join(wind[["wx", "wy"]], on="flight_id")
    rng = np.random.default_rng(SEED)
    parts = []
    for terr in TERR:
        s = lst[lst["group"] == terr]
        parts.append(s.iloc[np.sort(rng.choice(len(s), min(SAMPLE, len(s)), replace=False))])
    return pd.concat(parts).sort_values(["row_group", "flight_id"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="flights per terrain (test)")
    a = ap.parse_args()
    t0 = time.time()
    lst = listing()
    if a.limit:
        lst = lst.groupby("group").head(a.limit).reset_index(drop=True)
    parts = [lst.iloc[i::40] for i in range(40)]
    with get_context("fork").Pool(a.workers) as pool:
        got = [g for g in pool.imap_unordered(job, parts) if len(g)]
    B = np.vstack(got)
    CACHE.mkdir(parents=True, exist_ok=True)
    if not a.limit:
        np.save(CACHE / "breaks.npy", B)
    rng = np.random.default_rng(SEED)
    res = {"definition": fz.label(f"air chord of the breaks (>= {MIN_BREAK_S} s) of the refit labels: |xy[b] - xy[a] - W (b - a)| / (b - a), W the flight's mean climb-drift vector; "
                                  f"{SAMPLE} flights per terrain with a departure and a wind estimate; mean = sum chord / sum duration; bands 90%, bootstrap over flights"), "terrains": {}}
    for k, (terr, code) in enumerate(TERR.items()):
        m = B[:, 4] == k
        fid = np.unique(B[m, 0])
        idx = {f: np.flatnonzero(m & (B[:, 0] == f)) for f in fid}
        n_boot = fz.nboot(200)

        def stat(rows):
            return float(B[rows, 3].sum() / B[rows, 1].sum()), float(np.median(B[rows, 3] / B[rows, 1])), float(B[rows, 2].sum() / B[rows, 1].sum())
        point = stat(np.flatnonzero(m))
        draws = np.array([stat(np.concatenate([idx[f] for f in rng.choice(fid, len(fid))])) for _ in range(n_boot)])
        res["terrains"][terr] = {"flights": int(len(fid)), "breaks": int(m.sum()), "mean_break_s": float(B[m, 1].mean()),
                                 "v_s_mean_air": {"value": point[0], "band": fz.lo_hi(draws[:, 0])}, "v_s_median_air": {"value": point[1], "band": fz.lo_hi(draws[:, 1])},
                                 "v_ground_mean": {"value": point[2], "band": fz.lo_hi(draws[:, 2])}}
        print(code, res["terrains"][terr]["flights"], res["terrains"][terr]["breaks"], [round(v, 2) for v in point], flush=True)
    res["params"] = {"n_boot": fz.nboot(200), "seed": SEED, "sample_per_terrain": SAMPLE, "min_break_s": MIN_BREAK_S, "seconds": time.time() - t0,
                     "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}
    fz.stamp(res, "relief80, sample of flights with a departure and a wind estimate", n_boot=fz.nboot(200))
    if not a.limit:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "break_speed.json").write_text(json.dumps(res, indent=1))
        if fz.FREEZE:
            SHARED.mkdir(parents=True, exist_ok=True)
            (SHARED / "break_speed.json").write_text((OUT / "break_speed.json").read_text())


if __name__ == "__main__":
    main()
