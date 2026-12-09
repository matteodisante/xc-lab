"""Where the heading memory C(u) of the mountain routes goes at a turn-back: exact decomposition by the number n of turn-backs between the two
points of a pair, a parameter-free prediction, the turn-back scale, selection-free leg memory, threshold sensitivity.

C(u) = <t_i . t_(i+k)> (u = k H_M), same estimator as noturn_memory.py (one weight per flight, KS lags, a flight enters u when L >= u / SUPPORT, lags
kept while >= MIN_FLIGHTS flights enter, 90% band from N_BOOT draws over pilots).
1. Per flight and lag the pairs are split by n = number of turn-backs between them (0, 1, 2, ..., last class lumps the rest; reported 0, 1, 2, >=3).
   p_n(u) = mean over flights of (pairs with n / pairs); C_n(u) = (sum of cosines of the pairs with n) / (number of those pairs), pooled over flights.
   C(u) is the mean over flights of the flight's own mean, so sum_n p_n C_n differs from it only by the weighting (pairs vs flights) of C_n.
2. C_pred = sum_n p_n C_0 m^n, m = mean cos of the turn-back angles (resampled with the pilots); version thr 90 recomputes everything with thr 90 deg.
3. p_0 = 0.75, 0.5 lags; across part sum_(n>=1) p_n C_n vs p_0 C_0.
4. Cohorts: turn-back-free stretches (runs_noturn) in length classes; C(u) for u <= lower edge, every stretch of the class with a pair at that lag enters.
5. Threshold: turn-backs recomputed from the coarse polyline, thr = 90, 120, 150 deg; rate, C of the cut stretches, exponential l.

Per-flight functions (pure, arrays cs, cx, cy, tb_s, tb_ang): decomp, cohort_c, flight_turnbacks; Accum.add(pilot, ...) accumulates, finish(acc) summarises.

    common/memguard.sh 4 uv run python -m analyses.motion.model.turn_decomp [--chunks N] [--plot]
"""

import argparse
import glob
import json
import resource
import time

import numpy as np
from scipy import fft

from analyses.motion.model import autocorr, noturn_memory as nm
from analyses.motion.unified import turnbacks as tbm

H_M, KS, U, NL, SUPPORT, MIN_FLIGHTS, N_BOOT, SEED = nm.H_M, nm.KS, nm.U, nm.NL, nm.SUPPORT, nm.MIN_FLIGHTS, nm.N_BOOT, nm.SEED
OUT, CACHE = nm.OUT, nm.CACHE
NCL = 12  # classes n = 0..NCL-2 and >= NCL-1 (the prediction uses m^(NCL-1) for the last one; irrelevant for |m| < 1 at the lags kept)
THRS = (90.0, 120.0, 150.0)
CLASSES_KM = ((10, 20), (20, 40), (40, 80), (80, 160))
KS_COH = np.unique(np.r_[KS, 20, 40, 80, 160])  # the 5, 10, 20, 40 km lags are in the grid
REPORT_KM = (5, 10, 20, 30, 50, 100)
COH_KM = (5, 10, 20, 40)
BAND = (5, 95)


# --- per-flight pure functions ----------------------------------------------------------------------------------------------------------

def decomp(T, tb_s, ks=KS, h=H_M, ncl=NCL):
    """Pairs (i, i + k) of the tangents T (n, 2) split by n = number of turn-backs between them (tb_s in arc m; as straddle_share: index q = tb_s / h,
    i < q <= i + k; n >= ncl - 1 in the last class). Returns S (ncl, lags) sum of cosines, N (ncl, lags) number of pairs, P (ncl, lags) share of the
    flight's pairs, A (lags) own mean cosine of the flight, ok (lags) whether the flight enters the lag (n >= k / SUPPORT, as stretch_c)."""
    n, nk = len(T), len(ks)
    S, N, P, A, ok = np.zeros((ncl, nk)), np.zeros((ncl, nk)), np.zeros((ncl, nk)), np.zeros(nk), np.zeros(nk, bool)
    q = np.clip((np.asarray(tb_s, float) / h).astype(int), 0, n)
    cum = np.cumsum(np.bincount(q, minlength=n + 1))
    for j, k in enumerate(ks):
        if n >= k / SUPPORT and k < n:
            d = (T[:-k] * T[k:]).sum(1)
            nn = np.minimum(cum[k:n] - cum[:n - k], ncl - 1)
            S[:, j] = np.bincount(nn, weights=d, minlength=ncl)
            N[:, j] = np.bincount(nn, minlength=ncl)
            P[:, j] = N[:, j] / len(d)
            A[j] = d.mean()
            ok[j] = True
    return S, N, P, A, ok


def cohort_c(T, ks=KS_COH):
    """Own mean of t_i . t_(i+k) of a stretch T at each lag k, and whether the stretch has a pair at that lag (n > k). No SUPPORT rule: the caller
    keeps the lags every stretch of its class reaches."""
    n = len(T)
    nf = fft.next_fast_len(2 * n)
    F = fft.rfft(T, nf, axis=0)
    acf = fft.irfft((F.real ** 2 + F.imag ** 2).sum(1), nf)
    ok = ks < n
    c = np.zeros(len(ks))
    c[ok] = acf[ks[ok]] / (n - ks[ok])
    return c, ok


def flight_turnbacks(cx, cy, thrs=THRS, W=tbm.W_M):
    """{thr: (tb_s, tb_ang)} of the coarse polyline for each threshold (angles computed once; same as turnbacks(cx, cy, W, thr))."""
    s = tbm.arc(cx, cy)
    ang = tbm.angles(cx, cy, W, s)
    out = {}
    for thr in thrs:
        idx = tbm.pick(ang, s, W, thr)
        out[thr] = (s[idx], ang[idx])
    return out


# --- accumulation per pilot -------------------------------------------------------------------------------------------------------------

class Accum:
    """Sums per pilot of everything the five tasks need. add() takes one flight's coarse polyline and its turn-backs (thr 120 of the cache)."""

    def __init__(self, thrs=THRS, classes_km=CLASSES_KM):
        self.thrs, self.classes = thrs, classes_km
        self.pil = {}
        self.nflights, self.length, self.ntb = 0, 0.0, {t: 0 for t in thrs}
        self.nflights_set = {t: 0 for t in thrs}
        self.nstretch = {t: 0 for t in thrs}
        self.ncoh = [0] * len(classes_km)

    def _add(self, pilot, name, arr):
        d = self.pil.setdefault(pilot, {})
        if name in d:
            d[name] += arr
        else:
            d[name] = np.array(arr, float)

    def _dec(self, pilot, ver, T, tb_s, tb_ang):
        S, N, P, A, ok = decomp(T, tb_s)
        for nm_, v in (("S", S), ("N", N), ("P", P), ("A", A * ok), ("F", ok.astype(float))):
            self._add(pilot, f"{ver}_{nm_}", v)
        self._add(pilot, f"{ver}_M", np.array([np.cos(np.asarray(tb_ang, float)).sum(), len(tb_ang)]))

    def add(self, pilot, cs, cx, cy, tb_s, tb_ang):
        cs, cx, cy = (np.asarray(v, float) for v in (cs, cx, cy))
        tb_s, tb_ang = np.asarray(tb_s, float), np.asarray(tb_ang, float)
        T = nm.tangents(cs, cx, cy)
        if T is None:
            return
        self.nflights += 1
        self.length += cs[-1]
        self._dec(pilot, "cache", T, tb_s, tb_ang)  # the turn-backs of the cache (thr 120)
        for x, y in nm.runs_noturn(len(T), tb_s):  # cohorts: stretches cut at the cache turn-backs
            L = (y - x) * H_M / 1e3
            for ic, (lo, hi) in enumerate(self.classes):
                if lo <= L < hi:
                    c, ok = cohort_c(T[x:y])
                    self._add(pilot, f"coh{ic}_S", c * ok)
                    self._add(pilot, f"coh{ic}_N", ok.astype(float))
                    self.ncoh[ic] += 1
        for thr, (s_t, a_t) in flight_turnbacks(cx, cy, self.thrs).items():
            self.ntb[thr] += len(s_t)
            if thr == 90.0:
                self._dec(pilot, "t90", T, s_t, a_t)
            lst = [nm.stretch_c(T[x:y]) for x, y in nm.runs_noturn(len(T), s_t)]
            if not lst:
                continue
            self.nflights_set[thr] += 1
            self.nstretch[thr] += len(lst)
            S, N = sum(c * ok for c, ok in lst), sum(ok.astype(float) for _, ok in lst)
            self._add(pilot, f"nt{thr:.0f}_S", S)
            self._add(pilot, f"nt{thr:.0f}_N", N)
            self._add(pilot, f"nt{thr:.0f}_F", np.any([ok for _, ok in lst], axis=0).astype(float))

    def matrix(self, names):
        """Pilots x features (names flattened, in order) and the slice of each name; a pilot without a name has zeros."""
        pils = sorted(self.pil)
        shapes = {}
        for p in pils:
            for n_ in names:
                if n_ in self.pil[p]:
                    shapes[n_] = self.pil[p][n_].shape
        sl, o = {}, 0
        for n_ in names:
            sz = int(np.prod(shapes.get(n_, (0,))))
            sl[n_] = (o, o + sz, shapes.get(n_))
            o += sz
        M = np.zeros((len(pils), o))
        for r, p in enumerate(pils):
            for n_ in names:
                if n_ in self.pil[p]:
                    M[r, sl[n_][0]:sl[n_][1]] = self.pil[p][n_].ravel()
        return M, sl


# --- derived curves ---------------------------------------------------------------------------------------------------------------------

def derive(S, N, P, A, F, M):
    """Curves from the sums (leading axis = draws): S, N, P (D, NCL, lags), A, F (D, lags), M (D, 2) = (sum of cos of the turn-back angles, number).
    Everything is a (D, lags) array."""
    with np.errstate(invalid="ignore", divide="ignore"):
        p = P / F[:, None, :]
        Cn = S / N
        m = (M[:, 0] / M[:, 1])[:, None]
        C0 = Cn[:, 0]
        cn0 = np.where(p > 0, Cn, 0.0)
        pw = m[:, :, None] ** np.arange(NCL)[None, :, None]  # (D, NCL, 1)
        pred = np.where(p > 0, p * C0[:, None, :] * pw, 0.0).sum(1)
        pred = np.where(np.isnan(C0), np.nan, pred)
        g3 = lambda X: X[:, 3:].sum(1)
        out = {"C_all": A / F, "C_sum": (p * cn0).sum(1), "C_pred": pred, "C_0": C0, "p_0": p[:, 0],
               "p_0C_0": p[:, 0] * cn0[:, 0], "across": (p[:, 1:] * cn0[:, 1:]).sum(1), "m": np.repeat(m, A.shape[1], 1)}
        for n_ in (1, 2):
            out[f"p_{n_}"], out[f"C_{n_}"] = p[:, n_], Cn[:, n_]
        out["p_3p"], out["C_3p"] = g3(p), g3(S) / g3(N)
    return out


def crossing(u, y, level, below=True):
    """u (linear interpolation between lags) where y first goes <= level (below) or |y| first exceeds level; NaN if never."""
    y = np.asarray(y, float)
    hit = (y <= level) if below else (np.abs(y) > level)
    hit &= ~np.isnan(y)
    if not hit.any():
        return np.nan
    i = int(np.argmax(hit))
    if i == 0 or np.isnan(y[i - 1]):
        return float(u[i])
    a, b = (y[i - 1], y[i]) if below else (abs(y[i - 1]), abs(y[i]))
    return float(u[i - 1] + (level - a) / (b - a) * (u[i] - u[i - 1])) if b != a else float(u[i])


def interp_rows(u, Y, x):
    return np.array([np.interp(x, u, r) if x <= u[-1] else np.nan for r in Y])


def band(v):
    v = np.asarray(v, float)
    return [float(np.nanpercentile(v[1:], BAND[0])), float(np.nanpercentile(v[1:], BAND[1]))]


def val_band(v):
    return {"value": float(v[0]), "band": band(v)}


def draws(npil, n_boot, seed=SEED):
    """Weights of the data (ones) and of n_boot bootstrap draws over pilots, (1 + n_boot, pilots)."""
    rng = np.random.default_rng(seed)
    w = rng.multinomial(npil, np.full(npil, 1 / npil), size=n_boot).astype(float)
    return np.vstack([np.ones(npil), w])


def decomp_results(acc, ver, min_flights=MIN_FLIGHTS, n_boot=N_BOOT):
    names = [f"{ver}_{k}" for k in "SNPAFM"]
    X, sl = acc.matrix(names)
    W = draws(len(X), n_boot)
    sums = W @ X
    get = lambda k, nl=None: sums[:, sl[f"{ver}_{k}"][0]:sl[f"{ver}_{k}"][1]].reshape((len(W),) + sl[f"{ver}_{k}"][2])
    ok = get("F")[0] >= min_flights
    nl = len(ok) if ok.all() else int(np.argmin(ok))
    S, N, P = (get(k)[:, :, :nl] for k in "SNP")
    A, F, M = get("A")[:, :nl], get("F")[:, :nl], get("M")
    u = U[:nl]
    cv = derive(S, N, P, A, F, M)
    res = {"u_m": u.tolist(), "flights": F[0].astype(int).tolist(), "m": val_band(M[:, 0] / M[:, 1]), "n_turnbacks": int(M[0, 1]),
           "curves": {k: {"value": v[0].tolist(), "band": [np.nanpercentile(v[1:], BAND[0], axis=0).tolist(),
                                                           np.nanpercentile(v[1:], BAND[1], axis=0).tolist()]} for k, v in cv.items() if k != "m"}}
    dev = np.abs(cv["C_all"][0] - cv["C_sum"][0])
    res["check"] = {"max_abs_dev_C_vs_sum_pnCn": float(np.nanmax(dev)), "at_u_m": float(u[np.nanargmax(dev)]),
                    "rms_dev": float(np.sqrt(np.nanmean(dev ** 2)))}
    res["at_km"] = {k: {str(km): val_band(interp_rows(u, cv[k], km * 1e3)) for km in REPORT_KM}
                    for k in ("C_all", "C_pred", "C_0", "C_sum", "p_0", "across", "p_0C_0")}
    cr = lambda Y, lev, below=True: np.array([crossing(u, r, lev, below) for r in Y])
    res["first_nonpositive_u_m"] = {"C_all": val_band(cr(cv["C_all"], 0.0)), "C_pred": val_band(cr(cv["C_pred"], 0.0))}
    res["p0_crosses_u_m"] = {"0.75": val_band(cr(cv["p_0"], 0.75)), "0.5": val_band(cr(cv["p_0"], 0.5))}
    res["across_exceeds_0.05_u_m"] = val_band(cr(cv["across"], 0.05, below=False))
    res["pred_minus_data_at_km"] = {str(km): val_band(interp_rows(u, cv["C_pred"], km * 1e3) - interp_rows(u, cv["C_all"], km * 1e3))
                                    for km in REPORT_KM}
    res["rms_pred_minus_data"] = val_band(np.sqrt(np.nanmean((cv["C_pred"] - cv["C_all"]) ** 2, axis=1)))
    return res


def cohort_results(acc, n_boot=N_BOOT, min_stretches=1):
    res = {}
    for ic, (lo, hi) in enumerate(acc.classes):
        X, sl = acc.matrix([f"coh{ic}_S", f"coh{ic}_N"])
        if not len(X) or X.shape[1] == 0:
            continue
        keep = X[:, sl[f"coh{ic}_N"][0]:sl[f"coh{ic}_N"][1]][:, 0] > 0
        S, N = (X[keep][:, sl[f"coh{ic}_{k}"][0]:sl[f"coh{ic}_{k}"][1]] for k in "SN")
        nl = int(np.searchsorted(KS_COH * H_M, lo * 1e3, side="right"))  # lags with u <= lower edge
        C = nm.bootstrap(S[:, :nl], N[:, :nl], n_boot)
        u = KS_COH[:nl] * H_M
        r = {"class_km": [lo, hi], "n_stretches": int(acc.ncoh[ic]), "n_pilots": int(keep.sum()), "u_m": u.tolist(),
             "stretches_at_lag": N.sum(0)[:nl].astype(int).tolist(),
             "C": {"value": C[0].tolist(), "band": [np.nanpercentile(C[1:], BAND[0], axis=0).tolist(), np.nanpercentile(C[1:], BAND[1], axis=0).tolist()]}}
        r["C_at_km"] = {str(km): ({"value": float(np.interp(km * 1e3, u, C[0])), "band": band(np.array([np.interp(km * 1e3, u, c) for c in C]))}
                                  if km * 1e3 <= u[-1] else None) for km in COH_KM}
        res[f"{lo}-{hi}"] = r
    return res


def threshold_results(acc, n_boot=N_BOOT):
    res = {}
    for thr in acc.thrs:
        t = f"{thr:.0f}"
        X, sl = acc.matrix([f"nt{t}_S", f"nt{t}_N", f"nt{t}_F"])
        S, N, F = (X[:, sl[f"nt{t}_{k}"][0]:sl[f"nt{t}_{k}"][1]] for k in "SNF")
        keep = N[:, 0] > 0
        r = nm.summarize(S[keep], N[keep], F[keep], acc.nflights_set[thr], acc.nstretch[thr])
        r["rate_per_100km"] = float(1e5 * acc.ntb[thr] / acc.length)
        r["n_turnbacks"] = int(acc.ntb[thr])
        res[t] = r
    return res


def finish(acc, min_flights=MIN_FLIGHTS, n_boot=N_BOOT):
    return {"decomp_thr120_cache": decomp_results(acc, "cache", min_flights, n_boot), "decomp_thr90": decomp_results(acc, "t90", min_flights, n_boot),
            "cohorts": cohort_results(acc, n_boot), "threshold": threshold_results(acc, n_boot)}


# --- run, figure ------------------------------------------------------------------------------------------------------------------------

def run(files):
    d = nm.table()
    acc = Accum()
    for f in files:
        z = np.load(f)
        rows = z["i"]
        pop, pil = d["population"].to_numpy()[rows], d["pcode"].to_numpy()[rows]
        n_c, n_t = z["n_coarse"], z["n_tb"]
        oc, ot = np.r_[0, np.cumsum(n_c)], np.r_[0, np.cumsum(n_t)]
        cs, cx, cy, tbs, tba = z["cs"], z["cx"], z["cy"], z["tb_s"], z["tb_ang"]
        for r in np.flatnonzero(np.isin(pop, nm.POPS)):
            a, b, c, e = oc[r], oc[r + 1], ot[r], ot[r + 1]
            o = np.argsort(tbs[c:e])
            acc.add(int(pil[r]), cs[a:b], cx[a:b], cy[a:b], tbs[c:e][o], tba[c:e][o])
    return acc


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    d = res["decomp_thr120_cache"]
    u = np.array(d["u_m"]) / 1e3
    cv = d["curves"]
    for k, col, lab in (("C_all", "k", "C(all)"), ("C_0", "C0", "C_0 (no turn-back between)"), ("C_pred", "C3", "C_pred = sum p_n C_0 m^n"),
                        ("across", "C2", "sum_(n>=1) p_n C_n")):
        ax[0].plot(u, cv[k]["value"], color=col, label=lab)
        ax[0].fill_between(u, *cv[k]["band"], color=col, alpha=0.15)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xlim(0, 200)
    ax[0].set_xlabel("u (km)")
    ax[0].legend(fontsize=7)
    for k, lab in (("p_0", "n=0"), ("p_1", "n=1"), ("p_2", "n=2"), ("p_3p", "n>=3")):
        ax[1].plot(u, cv[k]["value"], label=lab)
    ax[1].axhline(0.5, color="gray", lw=0.5)
    ax[1].axhline(0.75, color="gray", lw=0.5)
    ax[1].set_xlim(0, 200)
    ax[1].set_xlabel("u (km)")
    ax[1].set_ylabel("share of pairs")
    ax[1].legend(fontsize=8)
    for i, (k, r) in enumerate(res["cohorts"].items()):
        uc = np.array(r["u_m"]) / 1e3
        ax[2].plot(uc, r["C"]["value"], color=f"C{i}", marker="o", ms=3, label=f"L in [{k}) km, {r['n_stretches']} stretches")
        ax[2].fill_between(uc, *r["C"]["band"], color=f"C{i}", alpha=0.15)
    ax[2].set_xlabel("u (km)")
    ax[2].set_ylabel("C(u) of the cut stretches")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "turn_decomp.png", dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=0, help="first N chunks only (measuring)")
    ap.add_argument("--plot", action="store_true", help="redraw from the json")
    a = ap.parse_args()
    if a.plot:
        figure(json.load(open(OUT / "turn_decomp.json"))["results"], OUT)
        return
    t0 = time.time()
    files = sorted(glob.glob(str(CACHE / "chunk_*.npz")))
    if a.chunks:
        files = files[:a.chunks]
    acc = run(files)
    res = finish(acc)
    out = {"cache": CACHE.name, "params": {"h_m": H_M, "support": SUPPORT, "min_flights": MIN_FLIGHTS, "n_boot": N_BOOT, "seed": SEED, "ks": KS.tolist(),
                                          "ncl": NCL, "chunks": len(files), "classes_km": CLASSES_KM},
           "n_flights": acc.nflights, "total_length_km": acc.length / 1e3, "n_turnbacks_cache": res["decomp_thr120_cache"]["n_turnbacks"],
           "n_turnbacks_recomputed_thr120": acc.ntb[120.0], "results": res}
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    out["seconds"] = time.time() - t0
    name = "turn_decomp_test.json" if a.chunks else "turn_decomp.json"
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(clean(out), open(OUT / name, "w"), indent=1)
    if not a.chunks:
        figure(clean(res), OUT)
    print(f"{out['seconds']:.0f} s, peak RSS {out['peak_rss_mb']:.0f} MB")


if __name__ == "__main__":
    main()
