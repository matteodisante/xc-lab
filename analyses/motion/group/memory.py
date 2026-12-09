"""The direction memory C(u) of the route of S, A and G, and the fits of its tail, from the cache of run_group.py.

As model/autocorr.py, on each population apart: C at the lag u = k x 10 m is the mean, over the stretches that enter it (L >= u / 0.8),
of the stretch's own mean of t_i . t_(i+k); a lag is kept while MIN_FLIGHTS flights enter it. The tail runs from where C falls below
TAIL_START to the last lag whose 90% band lies above 0; an exponential (log C against u) and a power law (log C against log u) are fitted
on it; l = integral of C up to the last positive lag. The bands are the pilot x block draws of alpha.py. The two draws of the exponential fit
at the ends of the 90% interval of l (envelope) are kept, with their intercepts, for the sensitivity of the asymptotic motion to l.
Writes out/full/memory.json (`gap`: C_G - C_A and C_A - C_S with their bands).

    common/memguard.sh 2 uv run python -m analyses.motion.group.memory
"""

import numpy as np

from analyses.motion.decomposition import aggregate, twoway
from analyses.motion.group import load
from analyses.motion.group import populations as pop
from analyses.motion.model import autocorr, corr

U_M = corr.KS * corr.H_M
TAIL_START = autocorr.TAIL_START  # as step 8: where the memory is half gone
AT_M = {"1": 1000, "10": 10_000}  # m; the lags of C(u) the note reads


def columns(z):
    """Per stretch: its mean of t_i . t_(i+k) where it enters the lag, and the entry (L >= u / SUPPORT)."""
    ok = (z["dir_cnt"] > 0) & (z["L"][:, None] >= U_M / load.SUPPORT)
    return np.hstack([z["dir_num"] / np.maximum(z["dir_cnt"], 1) * ok, ok]), ok


def stream(files, cell, n_cells):
    """The cells' sums of `columns` over the stretches of `cell` (-1: left out) and the flights entering each lag."""
    M, flights, start = np.zeros((n_cells, 2 * len(U_M))), np.zeros(len(U_M), int), 0
    for f in files:
        z = np.load(f)
        c = cell[start:start + len(z["L"])]
        start += len(c)
        rows = np.flatnonzero(c >= 0)
        if not len(rows):
            continue
        X, ok = columns({k: z[k][rows] for k in ("L", "dir_num", "dir_cnt")})
        aggregate.add(M, c[rows], X)
        fid = z["flight_id"][rows]
        flights += [np.unique(fid[ok[:, j]]).size for j in range(ok.shape[1])]
    return M, flights


def memory(R, flights):
    """The result of one population from the rows R of weighted sums (row 0 the estimate): C with its band, the tail and its fits."""
    n = len(U_M)
    with np.errstate(divide="ignore", invalid="ignore"):
        C = R[:, :n] / R[:, n:]
    K = autocorr.kept(flights)
    if K == 0:  # a population that never keeps MIN_FLIGHTS flights (a rare subset)
        return {"u_m": [], "flights": [], "empty": True}, C[:, :0]
    return {**tail(C, K, twoway.quote), "flights": flights[:K].tolist()}, C[:, :K]


def tail(C, K, quote):
    """C on its first K lags (rows: the estimate, then the draws that `quote` turns into a band), the tail and its fits."""
    with np.errstate(divide="ignore", invalid="ignore"):
        c0 = C[0, :K]
        band = quote(C[:, :K])["band"]
        i0, i1 = autocorr.tail_window(c0, band[0])
        fits = autocorr.tail_fits(U_M, C, i0, i1)
        u = np.r_[0.0, U_M[:K]]
        ell_pos = np.array([np.trapezoid(np.r_[1.0, c[:i1 + 1]], u[:i1 + 2]) for c in C])
    ell, intercept = fits["exp"][0][1:], fits["exp"][1][1:]
    ok = ~np.isnan(ell)
    pick = [int(np.flatnonzero(ok)[np.argsort(ell[ok])[int(q * (ok.sum() - 1))]]) for q in (0.05, 0.95)]
    t = {"first_lag_m": float(U_M[i0]), "last_lag_m": float(U_M[i1]), "lags": int(i1 - i0 + 1), "last_supported_m": float(U_M[K - 1]),
         "exp": {"ell_m": quote(fits["exp"][0]), "intercept": float(fits["exp"][1][0]), "rms": quote(fits["exp"][2]),
                 "envelope": [{"ell_m": float(ell[k]), "intercept": float(intercept[k])} for k in pick]},
         "power": {"beta": quote(fits["power"][0]), "intercept": float(fits["power"][1][0]), "rms": quote(fits["power"][2])},
         "exp_better_share": autocorr.better_share(fits["exp"][2][1:], fits["power"][2][1:])}
    return {"u_m": U_M[:K].tolist(), "C": quote(C[:, :K]), "tail": t, "ell_to_last_positive_m": quote(ell_pos)}


def main():
    fl = load.files()
    meta = load.read_meta(fl)
    cell, pilot, block, counts = load.cells(meta)
    res = {"params": {"h_m": corr.H_M, "tail_start": TAIL_START, "min_flights": load.MIN_FLIGHTS, "n_boot": load.N_BOOT}, "population": {}, "gap": {}}
    curve = {}
    for i, k in enumerate(pop.NAMES):
        M, flights = stream(fl, load.only(meta, cell, i), len(pilot))
        res["population"][k], curve[k] = memory(autocorr.weighted(counts, M), flights)
        r = res["population"][k]
        if r.get("empty"):
            print(k, "no lag keeps", load.MIN_FLIGHTS, "flights")
            continue
        t, c = r["tail"], r["C"]["value"]
        u = np.array(r["u_m"])
        print(k, "last lag km", u[-1] / 1e3, "tail", t["first_lag_m"], t["last_lag_m"], "ell", t["exp"]["ell_m"]["value"],
              "C(1 km), C(10 km)", [round(c[int(np.argmin(abs(u - m)))], 3) for m in AT_M.values()])
    for a, b in (("G", "A"), ("A", "S")):  # the difference of C with its own band (the same draws for the three populations)
        K = min(curve[a].shape[1], curve[b].shape[1])
        if K == 0:
            continue
        res["gap"][f"{a}-{b}"] = {"u_m": U_M[:K].tolist(), "gap": twoway.quote(curve[a][:, :K] - curve[b][:, :K])}
    load.write("memory.json", res)


if __name__ == "__main__":
    main()
