"""alpha*(tau / t_return) of the returned flights, one curve per terrain (relief80, dep3km, number freeze).

Question: do the returned flights (rho < 0.2) all turn home at the same lag in units of their own t_return, whatever the terrain? alpha*(f) on f = tau / t_return, with
t_return = t_dmax - t_dep, the time after departure of the farthest point (deciding_alpha.returned_table), shows where the MSD stops growing (alpha* < 0 once f > 1: the
flight is coming back).

Method (the `definition` of the JSON):
  flights  the returned flights of deciding_alpha.returned_table (opening_class returned, terrain known, departure and t_return known), with pilot and date of
           relief80_common.load_flights; positions E, N of cleaned.stream (the stream of deciding_variants) from the departure on, on a 10 s grid (linear interpolation of the fixes).
  per flight and f   time-averaged squared displacement at lag f * t_return, origins t0 on the 10 s grid with t0 + f t_return inside the track after departure (positions at
           t0 + lag by linear interpolation of the grid); the flight contributes to f only if its track after departure is at least f * t_return long.
  per terrain        MSD(f) = mean over the contributing flights, weight 1; f is kept while at least 100 flights contribute (aggregate.MIN_FLIGHTS).
  alpha*   half the local slope of ln MSD against ln f in a window of +-1/4 decade (aggregate.local_weights, as the decomposition on lags).
  band     the freeze bootstrap: pilots x calendar days x take-off sites drawn with replacement (relief80_common.TwoWay, 1000 draws), 95% percentile band of alpha* and of MSD.

Outputs: out/returned_rescaled.json (definition, params, per terrain: f, flights_at_f, alpha and msd with bands, quotes) and out/returned_rescaled_flights.parquet (per flight MSD(f), cache).

    common/memguard.sh 8 uv run python -m analyses.motion.paper.returned_rescaled [--limit N] [--workers W] [--n-boot 1000] [--rebuild]
"""

import os

for _k, _v in (("XC_FREEZE", "1"), ("MOTION_POPULATION", "relief80"), ("MOTION_DEPARTURE", "dep3km"), ("XC_ALLOW_DIRTY", "1")):
    os.environ.setdefault(_k, _v)

import argparse
import json
import resource
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import aggregate as agg
from analyses.motion.decomposition import twoway
from analyses.motion.paper import deciding_alpha as da
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = HERE / "out" / "returned_rescaled.json"
FLIGHTS = HERE / "out" / "returned_rescaled_flights.parquet"
TERR = da.TERR
LABEL = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
F = np.geomspace(0.02, 2.5, 40)
STEP = 10.0  # s, grid of the positions
MIN_FLIGHTS = agg.MIN_FLIGHTS
AT = (0.5, 1.0, 2.0)

DEFINITION = (
    "f = tau / t_return, t_return = time after departure of the farthest point from the take-off (deciding_alpha.returned_table); returned flights (rho < 0.2) of relief80, dep3km. "
    "Per flight: positions after departure on a 10 s grid (linear interpolation of the fixes); time-averaged squared displacement at lag f * t_return over all origins t0 on the grid with "
    "t0 + lag inside the track after departure; the flight contributes to f only if its track after departure is at least f * t_return long. Per terrain: MSD(f) = mean over the contributing "
    "flights (weight 1), f kept while at least 100 flights contribute; alpha*(f) = half the local slope of ln MSD against ln f in a window of +-1/4 decade (aggregate.local_weights). "
    "Band: 95% percentile band of the pigeonhole bootstrap over pilots x calendar days x take-off sites (relief80_common.TwoWay), 1000 draws.")


# ------------------------------------------------------------------------------------------------------------ per flight
def flight_msd(t, x, y, t_dep, t_ret, f=F):
    """(msd, ok): msd[k] = time-averaged squared displacement (m^2) of the track after t_dep at lag f[k] * t_ret over the origins on the 10 s grid from t_dep; NaN where the track after the
    departure (up to the last grid point) is shorter than the lag. ok: the flight has a usable track."""
    out = np.full(len(f), np.nan)
    t = np.asarray(t, float) - t[0]
    if not (np.isfinite(t_dep) and np.isfinite(t_ret) and t_ret > 0) or t[-1] - t_dep < STEP * 2:
        return out
    tg = t_dep + STEP * np.arange(int((t[-1] - t_dep) // STEP) + 1)
    xg, yg = np.interp(tg, t, x), np.interp(tg, t, y)
    span = tg[-1] - t_dep
    for k, fk in enumerate(f):
        lag = fk * t_ret
        if lag > span:
            break
        t0 = tg[tg + lag <= tg[-1] + 1e-9]
        if not len(t0):
            break
        dx = np.interp(t0 + lag, tg, xg) - np.interp(t0, tg, xg)
        dy = np.interp(t0 + lag, tg, yg) - np.interp(t0, tg, yg)
        out[k] = np.mean(dx * dx + dy * dy)
    return out


def chunk(a):
    """Rows (flight_id, msd at every f) of the selected flights that start in the row groups a .. a + CHUNK of fixes.parquet."""
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt

    rows = []
    for item in cl.stream(rt.DISCIPLINE, G["ids"], a, a + rt.CHUNK):
        fid = int(item["flight"])
        tr = G["t_ret"].get(fid)
        if tr is None:
            continue
        rows.append(np.r_[fid, flight_msd(item["t"], item["E"], item["N"], G["t_dep"][fid], tr)])
    return a, np.array(rows).reshape(-1, 1 + len(F)), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # macOS: bytes


G = {}


def selection():
    """DataFrame of the returned flights (deciding_alpha.returned_table, pilot and date of the cache): flight_id, terr, t_dep, t_ret, pilot, date."""
    d = da.returned_table().reset_index()
    d = d[(d["opening_class"] == "returned") & d["terr"].notna() & d["t_ret"].notna() & d["t_dep"].notna() & (d["t_ret"] > 0)]
    fl = rc.load_flights(with_profile90=False)[["flight_id", "pilot", "date"]].drop_duplicates("flight_id")
    d = d.merge(fl, on="flight_id", how="inner")
    return d[["flight_id", "terr", "t_dep", "t_ret", "pilot", "date", "after"]].reset_index(drop=True)


def build(workers, limit=None):
    from analyses.motion.decomposition import cleaned as cl
    from analyses.motion.unified import run_turnbacks as rt

    sel = selection()
    if limit:
        sel = sel.sample(n=min(limit, len(sel)), random_state=1).sort_values("flight_id").reset_index(drop=True)
    G.update(ids={str(i) for i in sel["flight_id"]}, t_dep=dict(zip(sel["flight_id"].astype(int), sel["t_dep"])), t_ret=dict(zip(sel["flight_id"].astype(int), sel["t_ret"])))
    starts = list(range(0, cl.n_row_groups(rt.DISCIPLINE), rt.CHUNK))
    print(len(sel), "flights;", len(starts), "chunks", flush=True)
    t0, parts, peak = time.time(), [], 0.0
    if workers <= 1:
        results = map(chunk, starts)
    else:
        pool = get_context("fork").Pool(workers)
        results = pool.imap_unordered(chunk, starts)
    for n, (a, rows, rss) in enumerate(results, 1):
        parts.append(rows)
        peak = max(peak, rss)
        if n % 20 == 0 or n == len(starts):
            print(f"[{n}/{len(starts)}] {(time.time() - t0) / 60:.1f} min, worker RSS peak {peak:.2f} GB", flush=True)
    if workers > 1:
        pool.close()
    m = np.vstack(parts)
    df = pd.DataFrame(m[:, 1:], columns=[f"msd_{k}" for k in range(len(F))])
    df.insert(0, "flight_id", m[:, 0].astype(np.int64))
    df = sel.merge(df, on="flight_id", how="inner")
    return df


# ------------------------------------------------------------------------------------------------------------ analysis
def alpha_curves(msd, w):
    """alpha* (draws, f) of the weighted MSD(f) of the flights: msd (flights, f; NaN where a flight does not contribute), w (draws, flights) weights. The mean at each f is over the
    flights that contribute (weights renormalised among them)."""
    ok = np.isfinite(msd)
    m0 = np.where(ok, msd, 0.0)
    num, den = w @ m0, w @ ok.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = num / den
        logs = np.log10(mean)
    return 0.5 * np.einsum("jl,rl->rj", agg.local_weights(F[:logs.shape[1]]), logs), mean


def first_below(f, v, level=0.5):
    i = np.flatnonzero(np.asarray(v, float) < level)
    return float(f[i[0]]) if len(i) else None


def at(f, q, target):
    """alpha* at the grid f nearest to target (None if target lies beyond the last kept f by more than a grid step)."""
    if target > f[-1] * 1.1:
        return None
    i = int(np.argmin(np.abs(np.log(f / target))))
    return {"f": float(f[i]), "value": float(q["value"][i]), "band": [float(q["band"][0][i]), float(q["band"][1][i])]}


def analyse(df, n_boot):
    res = {}
    for t in TERR:
        d = df[df["terr"] == t].reset_index(drop=True)
        msd = d[[f"msd_{k}" for k in range(len(F))]].to_numpy()
        n_f = np.isfinite(msd).sum(axis=0)
        keep = int(np.argmax(n_f < MIN_FLIGHTS)) if (n_f < MIN_FLIGHTS).any() else len(F)
        if keep < 3:
            res[t] = {"flights": int(len(d)), "status": f"not run: fewer than {MIN_FLIGHTS} flights"}
            continue
        msd = msd[:, :keep]
        f = F[:keep]
        tw = rc.TwoWay(d[["flight_id", "pilot", "date"]], n_boot=n_boot)
        point, mean0 = alpha_curves(msd, np.ones((1, len(d))))
        draws, means = [], []
        for a in range(0, n_boot, 100):
            W = np.vstack([tw.w(b) for b in range(a, min(a + 100, n_boot))])
            al, mn = alpha_curves(msd, W)
            draws.append(al)
            means.append(mn)
        draws, means = np.vstack(draws), np.vstack(means)
        lo, hi = fz.lo_hi(draws, axis=0)
        mlo, mhi = fz.lo_hi(means, axis=0)
        q = {"value": point[0].tolist(), "band": [lo, hi]}
        res[t] = {
            "flights": int(len(d)), "median_t_return_s": float(d["t_ret"].median()), "pilots": int(d["pilot"].nunique()), "days": int(d["date"].nunique()),
            "f": f.tolist(), "flights_at_f": n_f[:keep].tolist(),
            "alpha": q, "msd": {"value": mean0[0].tolist(), "band": [mlo, mhi]},
            "quotes": {"alpha_at": {f"{x:g}": at(f, q, x) for x in AT},
                       "first_below_half": {"value": first_below(f, q["value"]), "earliest_band": first_below(f, lo), "latest_band": first_below(f, hi)},
                       "alpha_min": {"value": float(np.min(q["value"])), "f": float(f[int(np.argmin(q["value"]))])}}}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--n-boot", type=int, default=fz.N_FREEZE)
    p.add_argument("--rebuild", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    if a.limit is None and FLIGHTS.exists() and not a.rebuild:
        df = pd.read_parquet(FLIGHTS)
    else:
        df = build(a.workers, a.limit)
        if a.limit is None:
            df.to_parquet(FLIGHTS)
    res = {"definition": DEFINITION}
    fz.stamp(res, "relief80, dep3km, returned flights (rho < 0.2)", n_boot=a.n_boot, rewrite=False, f_grid=[float(F[0]), float(F[-1]), len(F)], min_flights=MIN_FLIGHTS, limit=a.limit)
    res["params"]["n_boot"] = a.n_boot
    res["terrains"] = analyse(df, a.n_boot)
    res["params"]["seconds"] = time.time() - t0
    res["params"]["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    out = OUT if a.limit is None else OUT.with_name("returned_rescaled_limit.json")
    out.write_text(json.dumps(res))
    for t, r in res["terrains"].items():
        if "quotes" not in r:
            print(t, r)
            continue
        print(t, r["flights"], "flights;", {k: (v and (round(v["value"], 2), [round(b, 2) for b in v["band"]])) for k, v in r["quotes"]["alpha_at"].items()}, r["quotes"]["first_below_half"])
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
