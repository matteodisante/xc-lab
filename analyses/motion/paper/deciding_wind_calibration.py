"""Deciding test wind_calibration (2026-12-10): is the climb-drift wind estimate right in scale to about 10%?

Self-calibration with the glides (refit state glide). In a glide the airspeed vector is v_air = v_ground - W. If the wind estimate W_hat is the true wind, the glide airspeed |v_air| does
not depend on the angle between the glide heading and the wind. If the true wind is c * W_hat, then |v_ground - k W_hat| depends on cos(theta) with a slope proportional to (c - k).
Blocks: 20 s of consecutive glide seconds (1 s grid pieces of lowland/run_wind.flight_pieces, as the air-frame glides of wind_terrain), straight (|displacement| >= 0.95 of the path length),
in a 60 min window that has its own climb-wind estimate (no fallback vector), ground velocity v_g = displacement / 20 s. For a scale k on a grid 0.5-1.5 (step 0.025):
v_a(k) = v_g - k W_hat, A(k) = |v_a|, cos(theta_k) = v_a . W_hat / (|v_a| |W_hat|) (positive: flying downwind). Per k, the OLS slope b(k) of A on cos(theta_k) over the blocks; k* = the root of b(k)
(linear interpolation; linear extrapolation from the grid if there is no crossing, flagged). Second estimator: root of A_up(k) - A_down(k), the mean airspeed of the blocks flying upwind
(cos < -0.5) minus downwind (cos > 0.5). Per-flight sums (n, sum c, sum A, sum c2, sum cA, n_up, sum A_up, n_dn, sum A_dn) per k are cached, so the bootstrap (pigeonhole pilot x day,
analyses/motion/freeze.py) re-weights flights, which are the resampled units. Cohort A = the cohort of relief80_wind_air.json (open, 40-80 km after departure, wind estimate); cohort B = every
flight with a wind estimate (sample: see SAMPLE_B).

Speed-to-fly: pilots fly faster into a headwind, which gives a slope b(1) < 0 even for a perfect wind, i.e. k* = c - f with f the extra airspeed per m/s of headwind; `speed_to_fly_f` computes f from a
quadratic paraglider polar by the MacCready rule (see the function).

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 3 uv run python -m analyses.motion.paper.deciding_wind_calibration --stage build --workers 2
    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 3 uv run python -m analyses.motion.paper.deciding_wind_calibration --stage analysis
"""

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import deciding_common as dc
from analyses.motion.paper import wind_terrain as wt
from analyses.motion.unified import relief80_common as rc

CACHE = dc.EXTRA / "deciding_windcal"
BLOCK_S = 20  # seconds of straight glide per block
STRAIGHT = 0.95  # |displacement| / path length of a block
KS = np.round(np.arange(0.5, 1.5 + 1e-9, 0.025), 4)
NSTAT = 9  # n, sum c, sum A, sum c2, sum cA, n_up, sum A_up, n_dn, sum A_dn
UPDOWN = 0.5  # |cos| threshold of upwind / downwind
BINS = np.linspace(-1, 1, 7)  # 6 bins of cos(theta) at k = 1
CHUNK = 100
SAMPLE_B = 25000  # flights of cohort B beyond cohort A (random, fixed seed), see build_listing
SEED = 20261210
N_BOOT = fz.nboot(200)
TERRAINS = ("LL", "LM", "HM", "pooled")
CLASSES = ("all", "0-2", "2-3", "3-4", ">4")
STAT_COLS = [f"s{j}_{i}" for i in range(len(KS)) for j in range(NSTAT)]
BIN_COLS = [f"{p}{i}" for p in ("bn", "bA") for i in range(len(BINS) - 1)]


# ------------------------------------------------------------------------------------------------------------ 1. blocks of one flight
def glide_blocks(pcs, wins):
    """(v_g (n, 2) m/s, W_hat (n, 2) m/s) of the straight BLOCK_S s glide blocks of a flight, in the windows with an own wind estimate. pcs = [(grid, pos, st)] of flight_pieces."""
    vg, wh = [], []
    for grid, pos, st in pcs:
        if len(grid) <= BLOCK_S:
            continue
        grid, pos, st = np.asarray(grid, float), np.asarray(pos, float), np.asarray(st)
        dt = np.diff(grid)
        d = np.diff(pos, axis=0)
        ok = (st[:-1] == 0) & (np.abs(dt - 1.0) < 0.01)
        # runs of consecutive ok steps -> blocks of BLOCK_S steps
        edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(np.int8), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            for s in range(a, b - BLOCK_S + 1, BLOCK_S):
                seg = d[s:s + BLOCK_S]
                path = np.hypot(seg[:, 0], seg[:, 1]).sum()
                disp = seg.sum(axis=0)
                if path <= 0 or np.hypot(*disp) < STRAIGHT * path:
                    continue
                w = wins.get(int(grid[s] // wt.WINDOW_S))
                if w is None:
                    continue
                vg.append(disp / BLOCK_S)
                wh.append(w)
    return np.array(vg).reshape(-1, 2), np.array(wh, float).reshape(-1, 2)


def block_stats(vg, wh):
    """Per-k sums (len(KS), NSTAT) and the bin counts and sums at k = 1 (2, nbins) of the blocks (v_g, W_hat arrays)."""
    S = np.zeros((len(KS), NSTAT))
    nb = np.zeros((2, len(BINS) - 1))
    if not len(vg):
        return S, nb
    wn = np.hypot(wh[:, 0], wh[:, 1])
    u = wh / np.where(wn > 0, wn, 1)[:, None]
    good = wn > 0.5  # the direction of a wind below 0.5 m/s is noise
    vg, wh, u = vg[good], wh[good], u[good]
    if not len(vg):
        return S, nb
    for i, k in enumerate(KS):
        va = vg - k * wh
        A = np.hypot(va[:, 0], va[:, 1])
        c = np.where(A > 0, (va * u).sum(axis=1) / np.where(A > 0, A, 1), 0.0)
        up, dn = c < -UPDOWN, c > UPDOWN
        S[i] = [len(A), c.sum(), A.sum(), (c * c).sum(), (c * A).sum(), up.sum(), A[up].sum(), dn.sum(), A[dn].sum()]
        if abs(k - 1.0) < 1e-9:
            h = np.clip(np.digitize(c, BINS) - 1, 0, len(BINS) - 2)
            nb[0] = np.bincount(h, minlength=len(BINS) - 1)
            nb[1] = np.bincount(h, weights=A, minlength=len(BINS) - 1)
    return S, nb


# ------------------------------------------------------------------------------------------------------------ 2. cache
def setup():
    """(table t of the relief80 flights with the wind, windows dict, fallbacks, cohort-A flight ids)."""
    from analyses.motion.paper import wind_air as wa
    w = wt.read_windows()
    wind = wt.flight_wind(w)
    t = wt.load_table(wind)
    Lg = wa.read_air().set_index("flight_id")["L_after_g"]
    L = Lg.reindex(t["flight_id"].to_numpy()).to_numpy()
    m = (t["cls"] == "open").to_numpy() & (t["wcls"].to_numpy() >= 0) & (L >= 40e3) & (L < 80e3)  # the cohort of relief80_wind_air.json (as deciding_variants.setup)
    return t, w, wind, set(t["flight_id"].to_numpy()[m].astype(int))


def build_listing(t, wind, A):
    """The flights to run: cohort A first (chunks 0..), then a fixed-seed random sample of SAMPLE_B other flights with a wind estimate (chunks from 1000). Rows of CACHE_WIND/sample.parquet."""
    smp = pd.read_parquet(wt.CACHE_WIND / "sample.parquet")
    has = smp["flight_id"].isin(set(wind.index.astype(int)))
    a = smp[smp["flight_id"].isin(A)].sort_values(["row_group", "flight_id"]).reset_index(drop=True)
    rest = smp[has & ~smp["flight_id"].isin(A)]
    rest = rest.sample(n=min(SAMPLE_B, len(rest)), random_state=SEED).copy()
    rest["batch"] = np.arange(len(rest)) % 5  # five random batches, so that a run cut short still holds a random subsample
    rest = rest.sort_values(["batch", "row_group", "flight_id"]).drop(columns="batch").reset_index(drop=True)
    a["chunk"] = np.arange(len(a)) // CHUNK
    rest["chunk"] = 1000 + np.arange(len(rest)) // CHUNK
    return pd.concat([a, rest], ignore_index=True)


G = {}


def chunk(job):
    """One chunk of flights (skipped when done): chunk_<k>.parquet, one row per flight with STAT_COLS and BIN_COLS."""
    import pyarrow.parquet as pq
    from analyses.motion.decomposition import selection
    from analyses.motion.lowland import run_wind as rw
    k, part = job
    out = CACHE / f"chunk_{k:05d}.parquet"
    if out.exists():
        return k
    pf = pq.ParquetFile(selection.REFIT / "phase_segments.parquet")
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    res = []
    for gidx, p in part.groupby("row_group"):
        tab = pf.read_row_group(int(gidx), columns=["flight_id", "segment_id", "phase", "t_start", "t_end"]).to_pandas()
        tab = tab[tab["flight_id"].isin(set(p["flight_id"].astype(str)))]
        runs = {int(f): r for f, r in tab.groupby(tab["flight_id"].astype(np.int64))}
        for row in p.itertuples():
            try:
                pcs = rw.flight_pieces(row, runs.get(row.flight_id, empty))
                if pcs is None:
                    continue
                vg, wh = glide_blocks(pcs, G["wv"].get(int(row.flight_id), {}))
                S, nb = block_stats(vg, wh)
                res.append(dict(flight_id=int(row.flight_id), **dict(zip(STAT_COLS, S.ravel())), **dict(zip(BIN_COLS, nb.ravel()))))
            except Exception as e:
                print(f"flight {row.flight_id}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    tmp = CACHE / f"tmp_{k:05d}.parquet"
    pd.DataFrame(res).to_parquet(tmp)
    tmp.rename(out)
    return k


def init_worker(wv):
    G["wv"] = wv


def run_build(workers, limit=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    t, w, wind, A = setup()
    lst = CACHE / "listing.parquet"
    smp = pd.read_parquet(lst) if lst.exists() else build_listing(t, wind, A)
    if not lst.exists():
        smp.to_parquet(lst)
    (CACHE / "PARAMETERS.md").write_text(
        "# deciding_windcal\n\nWritten by `analyses/motion/paper/deciding_wind_calibration.py` (2026-12-10). One row per flight: per-k sums (s<stat>_<k index>, k = 0.5..1.5 step 0.025; stats n, sum c, sum A, sum c2, sum cA, n_up, "
        "sum A_up, n_dn, sum A_dn) of the 20 s straight glide blocks (|disp| >= 0.95 path, own-window wind estimate) and bn/bA = counts and sums of the airspeed in 6 cos(theta) bins at k = 1. "
        f"Flights: cohort A (open, 40-80 km, wind estimate; chunks 0..) and a random sample of {SAMPLE_B} other flights with a wind estimate (chunks from 1000). Resumable.\n")
    wv = wt.window_vectors(w)
    todo = [(k, p) for k, p in smp.groupby("chunk") if not (CACHE / f"chunk_{k:05d}.parquet").exists()]
    if limit:
        todo = todo[:limit]
    print(len(smp), "flights;", len(todo), "chunks to do", flush=True)
    t0 = time.time()
    with get_context("fork").Pool(workers, initializer=init_worker, initargs=(wv,)) as pool:
        for i, k in enumerate(pool.imap_unordered(chunk, todo), 1):
            print(f"{i}/{len(todo)} (chunk {k}) {(time.time() - t0) / 60:.1f} min", flush=True)


def read_cache():
    files = sorted(CACHE.glob("chunk_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates("flight_id")


# ------------------------------------------------------------------------------------------------------------ 3. estimators
def slopes(S):
    """OLS slope b(k) of A on cos(theta_k) from the summed stats S (len(KS), NSTAT) (NaN where undefined)."""
    n, sc, sA, scc, scA = S[:, 0], S[:, 1], S[:, 2], S[:, 3], S[:, 4]
    den = n * scc - sc ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (n * scA - sc * sA) / den, np.nan)


def updown(S):
    """Mean airspeed of the upwind blocks minus the downwind ones, per k (NaN where a side is empty)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((S[:, 5] > 0) & (S[:, 7] > 0), S[:, 6] / S[:, 5] - S[:, 8] / S[:, 7], np.nan)


def root(y, ks=KS):
    """Zero of y(k): linear interpolation at the first sign change; else (flag True) the zero of a straight-line fit of y over the grid; NaN when y has no finite point or no slope."""
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return np.nan, False
    x, v = ks[ok], y[ok]
    s = np.flatnonzero(np.sign(v[:-1]) * np.sign(v[1:]) <= 0)
    if len(s):
        i = s[0]
        return float(x[i] + (x[i + 1] - x[i]) * (0 - v[i]) / (v[i + 1] - v[i])) if v[i + 1] != v[i] else float(x[i]), False
    p = np.polyfit(x, v, 1)
    return (float(-p[1] / p[0]) if p[0] != 0 else np.nan), True


def at_one(y):
    return float(y[int(np.argmin(np.abs(KS - 1.0)))])


def estimates(S):
    """dict of k* (slope root), k* (up-down root), the slope b(1), up - down at k = 1 and the n blocks of the summed stats S."""
    b, ud = slopes(S), updown(S)
    ks, fl = root(b)
    ku, fu = root(ud)
    return {"k_star": ks, "k_star_extrapolated": fl, "k_star_updown": ku, "slope_at_1": at_one(b), "up_minus_down_at_1": at_one(ud), "n_blocks": float(S[0, 0])}


def speed_to_fly_f(climb=1.0, polar=((8.6, 1.00), (10.6, 1.20), (14.4, 2.00)), winds=(2.0, 3.0, 4.0)):
    """Extra airspeed (m/s) of the MacCready optimum per m/s of headwind, for a quadratic paraglider polar sink(v) through `polar` points (v m/s, sink m/s; an EN-B wing: minimum sink ~31 km/h,
    trim 38 km/h at L/D 8.8, full bar 52 km/h at L/D 7.2; Flybubble speed-to-fly basics and the wing manuals give these values to within 10%) and a mean climb of `climb` m/s in the next thermal.
    MacCready: for a wind component w along the glide (positive = headwind) the final-glide-to-climb speed minimises (sink(v) + climb) / (v - w) (the polar shifted by the wind: Reichmann,
    Streckenflug; MacCready 1958). Returns {"f_by_wind": {w: (v_opt(w) - v_opt(0)) / w}, "f": the mean over `winds`, "v_opt0": v_opt(0)}. Tailwinds (negative w) are also given:
    pilots then fly slower, so the airspeed is a monotone, roughly linear function of the wind component and the slope of A on cos(theta) is -f W."""
    v = np.array([p[0] for p in polar])
    s = np.array([p[1] for p in polar])
    co = np.polyfit(v, s, 2)
    grid = np.linspace(v.min(), v.max(), 4001)  # minimum sink to full bar: the polar is not extrapolated

    def vopt(w):
        sink = np.polyval(co, grid)
        ok = grid - w > 1.0
        val = np.where(ok, (sink + climb) / np.where(ok, grid - w, 1.0), np.inf)
        return float(grid[int(np.argmin(val))])
    v0 = vopt(0.0)
    f = {float(w): (vopt(w) - v0) / w for w in winds}
    tail = {float(-w): (v0 - vopt(-w)) / w for w in winds}
    return {"f_by_headwind": f, "f_by_tailwind": tail, "f": float(np.mean(list(f.values()))), "v_opt0": v0, "polar_quadratic_coefficients": co.tolist()}


# ------------------------------------------------------------------------------------------------------------ 4. analysis
def rate_at(rates, s):
    """Air-frame rate at wind scale s by log-linear interpolation of the rates at the tested scales {0.8: r, 1.0: r, 1.2: r} (np.interp clamps outside; a scale outside 0.8-1.2 is extrapolated linearly in log)."""
    xs = np.array(sorted(rates))
    ys = np.log([rates[x] for x in xs])
    if s < xs[0] or s > xs[-1]:
        i = (0, 1) if s < xs[0] else (-2, -1)
        return float(np.exp(ys[i[0]] + (ys[i[1]] - ys[i[0]]) / (xs[i[1]] - xs[i[0]]) * (s - xs[i[0]])))
    return float(np.exp(np.interp(s, xs, ys)))


def ratio_at_scales(res, scale_json="deciding_wind_scale.json"):
    """HM/LL covered air-frame turn-back ratio if every terrain had its own wind scale: HM at its k* and LL at its k* (cohort A, all wind classes), by interpolating the per-terrain covered rates
    of deciding_wind_scale.json (scales 0.8, 1.0, 1.2; the common-scale ratios are 3.59 / 1.81 / 0.90). Scenarios: scale 1 everywhere; k* of each terrain; k* + f (f = the speed-to-fly extra
    airspeed per m/s of headwind, so the true scale is k* + f) for f = 0.1; LL at the ends of its k* band with HM at its k*. An approximation: the rates are interpolated, not recomputed."""
    j = json.loads((fz.PAPER_OUT / "freeze" / scale_json).read_text())
    rate = {tn: {s: j["scales"][n]["rate"][tn]["covered"]["value"] for s, n in ((0.8, "a0.8"), (1.0, "a1"), (1.2, "a1.2"))} for tn in ("LL", "LM", "HM")}
    kc = res["cells"]["A_open_40-80km"]
    kLL, kHM = kc["LL"]["all"]["k_star"], kc["HM"]["all"]["k_star"]

    def r(a, b):
        return rate_at(rate["HM"], b) / rate_at(rate["LL"], a)
    return {"definition": ratio_at_scales.__doc__.split("\n")[0], "covered_rates_by_common_scale": {tn: {str(s): v for s, v in d.items()} for tn, d in rate.items()},
            "k_star_LL": kLL["value"], "k_star_HM": kHM["value"],
            "HM/LL": {"scale_1_everywhere": r(1.0, 1.0), "k_star_each_terrain": r(kLL["value"], kHM["value"]),
                      "k_star_plus_0.1_each_terrain": r(kLL["value"] + 0.1, kHM["value"] + 0.1),
                      "LL_at_k_star_band_low_HM_at_k_star": r(kLL["band"][0], kHM["value"]), "LL_at_k_star_band_high_HM_at_k_star": r(kLL["band"][1], kHM["value"]),
                      "LL_only_at_k_star": r(kLL["value"], 1.0), "HM_only_at_k_star": r(1.0, kHM["value"])}}


def analysis(n_boot):
    from analyses.motion.paper import wind_air as wa  # noqa: F401  (import check)
    t, w, wind, A = setup()
    cache = read_cache()
    t = t[t["flight_id"].isin(set(cache["flight_id"]))].reset_index(drop=True)
    cache = cache.set_index("flight_id").loc[t["flight_id"].to_numpy()]
    S = cache[STAT_COLS].to_numpy(float).reshape(len(t), len(KS), NSTAT)
    B = cache[BIN_COLS].to_numpy(float).reshape(len(t), 2, len(BINS) - 1)
    inA = t["flight_id"].isin(A).to_numpy()
    terr = {"LL": t["profile_80"].to_numpy() == "lowland", "LM": t["profile_80"].to_numpy() == "low mountains", "HM": t["profile_80"].to_numpy() == "high mountains"}
    terr["pooled"] = terr["LL"] | terr["LM"] | terr["HM"]
    wc = t["wcls"].to_numpy()
    tw = rc.TwoWay(t, n_boot=n_boot)  # the freeze bootstrap: pilots x days (x take-off sites by default)
    sets = {"A_open_40-80km": inA, "B_all_with_wind": np.ones(len(t), bool)}
    res = {"definition": __doc__.split("\n")[0], "ks": KS.tolist(), "block_s": BLOCK_S, "cells": {}}
    for sname, ms in sets.items():
        for tn, mt in terr.items():
            for ci, cn in enumerate(CLASSES):
                m = ms & mt & ((wc >= 0) if ci == 0 else (wc == ci - 1))
                idx = np.flatnonzero(m)
                if len(idx) < wt.MIN_FLIGHTS:
                    continue
                Si = S[idx]
                one = estimates(Si.sum(axis=0))
                draws = {k: [] for k in ("k_star", "k_star_updown", "up_minus_down_at_1", "slope_at_1")}
                for b in range(n_boot):
                    wb = tw.w(b)[idx]
                    e = estimates(np.tensordot(wb, Si, axes=(0, 0)))
                    for k in draws:
                        draws[k].append(e[k])
                cell = {"flights": int(len(idx)), "pilots": int(len(set(t["pilot"].to_numpy()[idx]))), "median_W": float(np.nanmedian(t["W"].to_numpy()[idx])),
                        "blocks": one["n_blocks"], "extrapolated": one["k_star_extrapolated"]}
                for k in draws:
                    d = np.asarray(draws[k], float)
                    cell[k] = {"value": one[k], "band": dc.band(d), "n_finite_draws": int(np.isfinite(d).sum())}
                bsum = B[idx].sum(axis=0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    cell["airspeed_by_cos_bin_at_k1"] = {"bin_edges": BINS.tolist(), "mean_airspeed": (bsum[1] / bsum[0]).tolist(), "blocks": bsum[0].tolist()}
                res["cells"].setdefault(sname, {}).setdefault(tn, {})[cn] = cell
    res["turnback_ratio_at_calibrated_scale"] = ratio_at_scales(res)
    res["speed_to_fly"] = speed_to_fly_f()
    res["speed_to_fly_climb_sensitivity"] = {f"climb_{c:g}": speed_to_fly_f(climb=c)["f"] for c in (0.5, 1.0, 1.5, 2.0)}
    fz.stamp(res, "relief80, dep3km: wind calibration from glide airspeed", n_boot=n_boot)
    fz.out("deciding_wind_calibration.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build", "analysis"], required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.stage == "build":
        run_build(a.workers, a.limit)
    else:
        analysis(fz.nboot(N_BOOT))
