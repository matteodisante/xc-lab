"""Heading memory C(u) of the mountain routes (alps + pyrenees) with and without the turn-backs, and where the turn-backs sit.

Route = coarse polyline (500 m) of the turn-back cache, resampled every H_M in arc length; t_i = unit tangents. C(u) = <cos(theta(s+u) - theta(s))>
with the estimator of autocorr.py: each stretch (a piece of tangent sequence) of length L enters the lag u when L >= u / SUPPORT and gives its own
mean of t_i . t_(i+k) (u = k H_M); C(u) = mean over the stretches that enter, one weight per stretch; a lag is kept while >= MIN_FLIGHTS flights enter.
Three sets: `all` (whole routes), `noturn` (routes cut at each turn-back, the tangents within CUT_M of it dropped, runs under MIN_RUN_M dropped),
`libre` (whole routes of the flights declared "Dist libre", K = 0). Band: 90%, N_BOOT draws over pilots (a pilot brings all its stretches).
Turn-back positions: rate, spacing, distance to the next turn-back ahead of a uniform point, share of lag-u pairs straddling a turn-back.

    common/memguard.sh 5 uv run python -m analyses.motion.model.noturn_memory [--workers N] [--chunks N] [--plot]
"""

import argparse
import glob
import json
import multiprocessing as mp
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import fft

from analyses.motion.model import autocorr

CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/unified/turnbacks_clean_d0-500_W3000_thr120_grid10s")
OUT = Path(__file__).parent / "out" / "full"
H_M = 250.0  # resampling step in arc length; why: half the coarse step, finer than the 1 km first lag
CUT_M = 1500.0  # tangents within this of a turn-back are dropped; why: W / 2 of the detector (W = 3000 m), the reversal itself goes
MIN_RUN_M = 1000.0  # a run shorter than this is not a stretch
SUPPORT, MIN_FLIGHTS, N_BOOT, SEED = 0.8, 100, 200, 20261208
KS = np.unique(np.round(np.logspace(np.log10(4), np.log10(300_000 / H_M), 31)).astype(int))  # 1 km .. 300 km, about 12 per decade
U = KS * H_M
NL = len(KS)
SETS = ("all", "noturn", "libre")
POPS = ("alps", "pyrenees")
N_AHEAD = 200  # sample points per flight for the distance to the next turn-back
_TABLE = None


def tangents(cs, cx, cy, h=H_M):
    """Unit tangents of the polyline (cs arc, cx, cy) resampled every h in arc length (chords between consecutive samples); None if < 2 tangents."""
    s = np.arange(0.0, cs[-1], h)
    if len(s) < 3:
        return None
    d = np.diff(np.c_[np.interp(s, cs, cx), np.interp(s, cs, cy)], axis=0)
    return d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]


def stretch_c(T, ks=KS, h=H_M):
    """Own mean of t_i . t_(i+k) of a stretch of tangents T (n, 2) at each lag k of ks, and whether it enters the lag (L = n h >= k h / SUPPORT)."""
    n = len(T)
    nf = fft.next_fast_len(2 * n)
    F = fft.rfft(T, nf, axis=0)
    acf = fft.irfft((F.real ** 2 + F.imag ** 2).sum(1), nf)
    ok = n >= ks / SUPPORT
    c = np.zeros(len(ks))
    c[ok] = acf[ks[ok]] / (n - ks[ok])
    return c, ok


def runs_noturn(n, tb_s, h=H_M, cut=CUT_M, min_run=MIN_RUN_M):
    """(start, stop) index pairs of the runs of the n tangents (tangent i centred at (i + 1/2) h) left after dropping those within cut of a turn-back,
    for the runs of length >= min_run."""
    keep = np.ones(n, bool)
    mid = (np.arange(n) + 0.5) * h
    for s in tb_s:
        keep &= np.abs(mid - s) > cut
    e = np.diff(np.r_[0, keep.astype(int), 0])
    a, b = np.flatnonzero(e == 1), np.flatnonzero(e == -1)
    m = (b - a) * h >= min_run
    return list(zip(a[m], b[m]))


def straddle_share(n, tb_s, ks=KS, h=H_M):
    """Share of the pairs (i, i + k) of n tangents with a turn-back between them (tangent index i < q <= i + k, q = tb_s / h), per lag; NaN where the flight does not enter."""
    e = np.zeros(n + 1)
    e[np.clip((np.asarray(tb_s) / h).astype(int), 0, n)] = 1
    cum = np.cumsum(e)
    out = np.full(len(ks), np.nan)
    for j, k in enumerate(ks):
        if n >= k / SUPPORT and k < n:
            out[j] = (cum[k:n] - cum[:n - k] > 0).mean()
    return out


def next_ahead(L, tb_s, m=N_AHEAD):
    """Arc distance from m equispaced points of a route of length L to the next turn-back ahead; NaN where none ahead."""
    x = (np.arange(m) + 0.5) / m * L
    p = np.sort(tb_s)
    j = np.searchsorted(p, x, side="right")
    return np.where(j < len(p), p[np.minimum(j, len(p) - 1)] - x, np.nan) if len(p) else np.full(m, np.nan)


def table():
    global _TABLE
    if _TABLE is None:
        d = pd.read_parquet(CACHE / "flights.parquet")
        d["pcode"] = pd.factorize(d["pilot"])[0]
        _TABLE = d
    return _TABLE


def chunk(f):
    """One chunk: per set, the sums over the stretches per pilot (pilot codes, sum of c, stretches entering, flights entering) and the turn-back facts."""
    d = table()
    z = np.load(f)
    rows = z["i"]
    pop, K, pil = d["population"].to_numpy()[rows], d["K"].to_numpy()[rows], d["pcode"].to_numpy()[rows]
    sel = np.flatnonzero(np.isin(pop, POPS))
    if not len(sel):
        return None
    n_c, n_t = z["n_coarse"], z["n_tb"]
    oc, ot = np.r_[0, np.cumsum(n_c)], np.r_[0, np.cumsum(n_t)]
    cs, cx, cy, tbs = z["cs"], z["cx"], z["cy"], z["tb_s"]
    codes = np.unique(pil[sel])
    loc = {p: j for j, p in enumerate(codes)}
    S, N, Fl = ({s: np.zeros((len(codes), NL)) for s in SETS} for _ in range(3))
    st_sum, st_n = np.zeros(NL), np.zeros(NL)
    nflights, nstretch = {s: 0 for s in SETS}, {s: 0 for s in SETS}
    L_all, n_tb, gaps, ahead = [], [], [], []
    for r in sel:
        a, b = oc[r], oc[r + 1]
        tb = np.sort(tbs[ot[r]:ot[r + 1]])
        L = cs[b - 1]
        L_all.append(L)
        n_tb.append(len(tb))
        if len(tb) > 1:
            gaps.append(np.diff(tb))
        ahead.append(next_ahead(L, tb))
        T = tangents(cs[a:b], cx[a:b], cy[a:b])
        if T is None:
            continue
        p = loc[pil[r]]
        sh = straddle_share(len(T), tb)
        okf = ~np.isnan(sh)
        st_sum[okf] += sh[okf]
        st_n[okf] += 1
        c, ok = stretch_c(T)
        sets = {"all": [(c, ok)], "noturn": [stretch_c(T[x:y]) for x, y in runs_noturn(len(T), tb)]}
        if K[r] == 0:
            sets["libre"] = [(c, ok)]
        for s, lst in sets.items():
            if not lst:
                continue
            nflights[s] += 1
            nstretch[s] += len(lst)
            for cc, oo in lst:
                S[s][p] += cc * oo
                N[s][p] += oo
            Fl[s][p] += np.any([oo for _, oo in lst], axis=0)
    return {"codes": codes, "S": S, "N": N, "F": Fl, "nflights": nflights, "nstretch": nstretch, "st": (st_sum, st_n),
            "L": np.array(L_all), "n_tb": np.array(n_tb), "gaps": np.concatenate(gaps) if gaps else np.zeros(0),
            "ahead": np.concatenate(ahead).astype(np.float32)}


def bootstrap(S, N, n_boot=N_BOOT, seed=SEED):
    """C of the data and of n_boot draws over pilots (rows of S, N: pilots x lags), as (1 + n_boot, lags)."""
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(S), np.full(len(S), 1 / len(S)), size=n_boot).astype(float)
    num, den = np.vstack([S.sum(0), w @ S]), np.vstack([N.sum(0), w @ N])
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def first_nonpositive(c):
    k = np.flatnonzero(c <= 0)
    return int(k[0]) if len(k) else None


def summarize(S, N, F, nflights, nstretch):
    """The curve, band, fits, minimum, first non-positive lag of one set, on the lags where >= MIN_FLIGHTS flights enter."""
    nl = autocorr.kept(F.sum(0))
    C = bootstrap(S[:, :nl], N[:, :nl])
    c0, lo, hi = C[0], np.nanpercentile(C[1:], 5, axis=0), np.nanpercentile(C[1:], 95, axis=0)
    u = U[:nl]
    r = {"u_m": u.tolist(), "flights": F.sum(0)[:nl].astype(int).tolist(), "C": {"value": c0.tolist(), "band": [lo.tolist(), hi.tolist()]},
         "n_flights": nflights, "n_stretches": nstretch, "n_pilots": int((N[:, 0] > 0).sum())}
    kmin = int(np.argmin(c0))
    r["min"] = {"C": float(c0[kmin]), "u_m": float(u[kmin])}
    f0 = first_nonpositive(c0)
    r["first_nonpositive_u_m"] = float(u[f0]) if f0 is not None else None
    r["C_at_km"] = {str(km): (float(np.interp(km * 1000, u, c0)) if km * 1000 <= u[-1] else None) for km in (10, 30, 50, 100)}
    i0 = autocorr.first_below(c0, autocorr.TAIL_START)
    if i0 is None:
        r["fits"] = None
        return r
    stop = np.flatnonzero((c0[i0:] <= 0) | (lo[i0:] <= 0))
    i1 = min(i0 + int(stop[0]) - 1 if len(stop) else nl - 1, kmin)
    i1 = max(i1, i0 + 2)
    fit = autocorr.tail_fits(u, C, i0, i1)
    q = lambda v: [float(np.nanpercentile(v[1:], 5)), float(np.nanpercentile(v[1:], 95))]
    r["fits"] = {"u_from_m": float(u[i0]), "u_to_m": float(u[i1]), "n_lags": i1 - i0 + 1,
                 "exp": {"ell_m": float(fit["exp"][0][0]), "ell_band_m": q(fit["exp"][0]), "rms_logC": float(fit["exp"][2][0])},
                 "power": {"beta": float(fit["power"][0][0]), "beta_band": q(fit["power"][0]), "rms_logC": float(fit["power"][2][0])}}
    return r


def pooled(parts, key):
    return np.concatenate([p[key] for p in parts])


def run(chunks, workers):
    parts = []
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            parts = [p for p in pool.imap_unordered(chunk, chunks, chunksize=2) if p is not None]
    else:
        parts = [p for p in map(chunk, chunks) if p is not None]
    ncode = int(table()["pcode"].max()) + 1
    res = {}
    for s in SETS:
        S, N, F = (np.zeros((ncode, NL)) for _ in range(3))
        for p in parts:
            S[p["codes"]] += p["S"][s]
            N[p["codes"]] += p["N"][s]
            F[p["codes"]] += p["F"][s]
        keep = N[:, 0] > 0
        res[s] = summarize(S[keep], N[keep], F[keep], sum(p["nflights"][s] for p in parts), sum(p["nstretch"][s] for p in parts))
    return res, parts


def turnback_stats(parts):
    L, n, gaps, ahead = pooled(parts, "L"), pooled(parts, "n_tb"), pooled(parts, "gaps"), pooled(parts, "ahead")
    st_sum, st_n = sum(p["st"][0] for p in parts), sum(p["st"][1] for p in parts)
    share = st_sum / np.maximum(st_n, 1)
    kk = st_n >= MIN_FLIGHTS
    qs = lambda v: [float(x) for x in np.percentile(v, [25, 50, 75])]
    fin = ahead[~np.isnan(ahead)]
    cross = lambda lev: (float(np.interp(lev, share[kk], U[kk])) if (share[kk] >= lev).any() else None)
    return {"n_flights": int(len(L)), "n_turnbacks": int(n.sum()), "total_length_km": float(L.sum() / 1e3),
            "rate_per_100km": float(1e5 * n.sum() / L.sum()), "share_flights_with_turnback": float((n > 0).mean()),
            "spacing_m": {"n": int(len(gaps)), "quartiles": qs(gaps)},
            "next_ahead_m": {"quartiles": qs(fin), "share_none_ahead": float(np.isnan(ahead).mean())},
            "straddle": {"u_m": U[kk].tolist(), "share": share[kk].tolist(), "flights": st_n[kk].astype(int).tolist(),
                         "u_25pct_m": cross(0.25), "u_50pct_m": cross(0.5)}}


def consistency(res):
    r = json.load(open(autocorr.OUT / "autocorr.json"))["route"]
    ref_u, ref_c = np.array(r["u_m"]), np.array(r["C"]["route"]["value"])
    u, c = np.array(res["all"]["u_m"]), np.array(res["all"]["C"]["value"])
    m = (u >= 3000) & (u <= 40000)
    d = c[m] - np.interp(u[m], ref_u, ref_c)
    return {"max_abs_diff": float(np.abs(d).max()), "at_u_m": float(u[m][np.abs(d).argmax()]), "u_m": u[m].tolist(), "diff": d.tolist()}


def figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for s, col in zip(SETS, ("C0", "C3", "C2")):
        r = res[s]
        u, c = np.array(r["u_m"]) / 1e3, np.array(r["C"]["value"])
        lo, hi = np.array(r["C"]["band"])
        for a in ax:
            a.plot(u, c, color=col, label=f"{s} ({r['n_flights']} flights)")
            a.fill_between(u, lo, hi, color=col, alpha=0.2)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylabel("C(u)")
    ax[1].set_yscale("log")
    ax[1].set_ylim(1e-2, 1.05)
    ax[1].set_ylabel("C(u), positive part")
    for a in ax:
        a.set_xlabel("u (km)")
        a.set_xlim(0, 120)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "noturn_memory.png", dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--chunks", type=int, default=0, help="first N chunks only (measuring)")
    ap.add_argument("--plot", action="store_true", help="redraw from the json")
    a = ap.parse_args()
    if a.plot:
        figure(json.load(open(OUT / "noturn_memory.json"))["sets"], OUT)
        return
    t0 = time.time()
    files = sorted(glob.glob(str(CACHE / "chunk_*.npz")))
    if a.chunks:
        files = files[:a.chunks]
    res, parts = run(files, a.workers)
    out = {"cache": CACHE.name, "params": {"h_m": H_M, "cut_m": CUT_M, "min_run_m": MIN_RUN_M, "support": SUPPORT, "min_flights": MIN_FLIGHTS,
                                          "n_boot": N_BOOT, "seed": SEED, "ks": KS.tolist(), "populations": list(POPS), "chunks": len(files)},
           "sets": res, "turnbacks": turnback_stats(parts)}
    if not a.chunks:
        out["consistency"] = consistency(res)
    out["peak_rss_mb"] = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 2 ** 20
    out["seconds"] = time.time() - t0
    name = "noturn_memory_test.json" if a.chunks else "noturn_memory.json"
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / name, "w"), indent=1)
    if not a.chunks:
        figure(res, OUT)
    print(f"{out['seconds']:.0f} s, peak RSS {out['peak_rss_mb']:.0f} MB")


if __name__ == "__main__":
    main()
