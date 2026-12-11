"""Model v2, step 0: what sets the moment a flight turns back toward its take-off? Hazard of the switch out -> home versus the solar hour, the time since the departure (tau)
and the distance from the take-off (d), separated from each other by a joint piecewise-constant Poisson model.

Data: the relief80 flights (open and closed) with a departure (3 km). Clock: utc0 of the group-identification run (UTC of the first cleaned fix) + lon0/15 h = solar hour (the equation
of time, +-16 min, is ignored). Event "turn home" at the farthest point t_far for the flights of class between / returned (rho <= 0.8); open flights (rho > 0.8) are censored at landing
(end of the coarse route). Competing risk (secondary): landing of an open-class flight as the event, the others censored at t_far.

Person-period: from the departure to the event or censoring, intervals of 10 min of flight time; hour, tau and d are taken at the interval start. Each flight is stored as sparse sums over
fine cells (hour 1 h x tau 30 min x d 5 km), so a bootstrap draw (pilots x days, 200 draws, 95%) recomputes the cell sums from flight weights without refitting on person-periods.

    common/memguard.sh 3 .venv/bin/python -m analyses.motion.model.v2.home.home --stage build --workers 3 [--sample 0.02]
    common/memguard.sh 3 .venv/bin/python -m analyses.motion.model.v2.home.home --stage summary [--sample 0.02]
"""

import argparse
import glob
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pandas as pd
import scipy.sparse as sp

from analyses.motion.model.outward import far_index
from analyses.motion.paper import departure as dp
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl
from common import palette

HERE = Path(__file__).parent
CACHE = Path("/Volumes/SSD_DISANTE/xc-lab/model_v2/home")
CLOCK = Path("/Volumes/SSD_DISANTE/xc-lab/group-identification/runs/d120_eh500_ez300_th45_g120_q0.1/flights.parquet")
POPULATIONS = Path("/Volumes/SSD_DATA/xc-lab/populations/hammond200_purity/populations.parquet")

STEP = 600.0  # s, length of a person-period interval
TAU_BIN = 1800.0  # s, fine tau bin
NH, NT = 24, 20  # fine hour bins (1 h), fine tau bins (30 min; the last holds >= 9.5 h)
D_EDGES_KM = np.r_[np.arange(5, 61, 5), 100.0]  # fine d bins: 0-5 ... 55-60, 60-100, >100
ND = len(D_EDGES_KM) + 1
NCOL = NH * NT * ND
HOUR_C = np.arange(NH) + 0.5  # bin centres of the fine bins: hour (h), tau (h), d (km)
TAU_C = (np.arange(NT) + 0.5) * TAU_BIN / 3600
D_C = np.r_[np.arange(2.5, 60, 5), 80.0, 120.0]
REF = {"hour": 13, "tau": 2, "d": 2}  # fine bins of the reference: hour 13-14, tau 1-1.5 h, d 10-15 km
FACTORS = ("hour", "tau", "d")
MIN_EV = 30  # events needed in an end bin; sparser end bins are merged inward
RIDGE = 0.01  # tiny penalty so that a bin without events stays finite
N_BOOT = 200
TERR = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
TERR_COLOUR = {"LL": palette.TERRAIN["lowland"], "LM": palette.TERRAIN["low"], "HM": palette.TERRAIN["high"]}
CLASS_OF = {"open": 0, "between": 1, "returned": 2}


# ------------------------------------------------------------------------------------------------------------ 1. one flight
def solar_hour(utc0, t, lon0):
    """Solar hour (0-24) at t seconds after utc0 for a take-off at longitude lon0 (deg east): UTC hour + lon0 / 15 (equation of time ignored)."""
    return ((np.asarray(utc0, float) + np.asarray(t, float)) / 3600.0 + np.asarray(lon0, float) / 15.0) % 24.0


def person_period(t_dep, t_stop, ct, cx, cy, utc0, lon0):
    """Intervals of STEP s from t_dep to t_stop: dict(exposure s, hour, tau s, d m at the interval start); the last interval is the one holding t_stop."""
    T = t_stop - t_dep
    n = int(np.ceil(T / STEP))
    j = np.arange(n)
    start = t_dep + STEP * j
    dist = np.hypot(np.asarray(cx, float) - cx[0], np.asarray(cy, float) - cy[0])
    return {"exposure": np.minimum(STEP, T - STEP * j), "hour": solar_hour(utc0, start, lon0), "tau": STEP * j, "d": np.interp(start, ct, dist)}


def fine_col(hour, tau, d_m):
    """Column of the fine cell (hour 1 h, tau 30 min, d 5 km ...) of person-periods."""
    hb = np.floor(hour).astype(int) % NH
    tb = np.minimum((np.asarray(tau) // TAU_BIN).astype(int), NT - 1)
    db = np.searchsorted(D_EDGES_KM, np.asarray(d_m) / 1e3, side="right")
    return (hb * NT + tb) * ND + db


def flight_cells(t_dep, t_stop, home, land, ct, cx, cy, utc0, lon0):
    """(cols, exposure s, events turn-home, events landing) summed per fine cell for one flight; the event falls in the last interval."""
    pp = person_period(t_dep, t_stop, ct, cx, cy, utc0, lon0)
    col = fine_col(pp["hour"], pp["tau"], pp["d"])
    ev_h, ev_l = np.zeros(len(col)), np.zeros(len(col))
    ev_h[-1], ev_l[-1] = home, land
    u, inv = np.unique(col, return_inverse=True)
    return u, np.bincount(inv, pp["exposure"]), np.bincount(inv, ev_h), np.bincount(inv, ev_l)


# ------------------------------------------------------------------------------------------------------------ 2. the cache
G = {}
STATUS = {0: "kept", 1: "no departure", 2: "no clock", 3: "no outward part"}


def chunk(f):
    """One chunk of the relief80 cache -> CACHE/<sub>/<name>.npz: per flight row, status, class, t_dep, t_far, t_end, dmax, hours of departure and of the far point, event;
    and the sparse triplets (row, col, exposure, events home, events landing)."""
    out = G["dir"] / Path(f).name
    if out.exists():
        return Path(f).name, 0
    z = np.load(f)
    oc = np.r_[0, np.cumsum(z["n_coarse"])]
    cs, cx, cy, ct = (z[k].astype(float) for k in ("cs", "cx", "cy", "ct"))
    n = len(z["i"])
    base = G["base"][f]
    meta = {k: np.full(n, np.nan) for k in ("t_dep", "t_far", "t_end", "dmax", "hour_dep", "hour_far")}
    status, cls, event = np.zeros(n, np.int8), np.full(n, -1, np.int8), np.zeros(n, np.int8)
    tr, tc, te, th, tl = [], [], [], [], []
    for r in range(n):
        i = base + r
        a, b = oc[r], oc[r + 1]
        cls[r] = G["cls"][i]
        if np.isnan(G["s_dep"][i]) or cls[r] < 0:
            status[r] = 1
            continue
        k = far_index(cx[a:b], cy[a:b])
        t_far, t_end, t_dep = ct[a:b][k], ct[b - 1], G["t_dep"][i]
        if not (cs[a:b][k] > G["s_dep"][i] and t_end > t_dep):
            status[r] = 3
            continue
        if np.isnan(G["utc0"][i]) or np.isnan(G["lon0"][i]):
            status[r] = 2
            continue
        home = cls[r] > 0  # between / returned: turns home at the farthest point
        t_stop = t_far if home else t_end
        if t_stop <= t_dep:
            status[r] = 3
            continue
        u, e, evh, evl = flight_cells(t_dep, t_stop, int(home), int(not home), ct[a:b], cx[a:b], cy[a:b], G["utc0"][i], G["lon0"][i])
        tr.append(np.full(len(u), i)), tc.append(u), te.append(e), th.append(evh), tl.append(evl)
        event[r] = int(home)
        meta["t_dep"][r], meta["t_far"][r], meta["t_end"][r] = t_dep, t_far, t_end
        meta["dmax"][r] = np.hypot(cx[a:b] - cx[a], cy[a:b] - cy[a]).max()
        meta["hour_dep"][r] = solar_hour(G["utc0"][i], t_dep, G["lon0"][i])
        meta["hour_far"][r] = solar_hour(G["utc0"][i], t_far, G["lon0"][i])
    cat = lambda x, dt: np.concatenate(x).astype(dt) if x else np.zeros(0, dt)
    tmp = G["dir"] / ("tmp_" + Path(f).name)
    np.savez(tmp, row=base + np.arange(n), status=status, cls=cls, event=event, **meta, trow=cat(tr, np.int64), tcol=cat(tc, np.int32), texp=cat(te, np.float32),
             tev_h=cat(th, np.float32), tev_l=cat(tl, np.float32))
    tmp.rename(out)
    return Path(f).name, int((status == 0).sum())


def setup_globals(sample):
    fl = rc.load_flights(with_profile90=False)
    d = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep", "s_dep", "opening_class"])
    assert (d["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    clock = pd.read_parquet(CLOCK, columns=["discipline", "flight_id", "utc0"])
    clock = clock[clock["discipline"] == "para"].assign(flight_id=lambda x: x["flight_id"].astype(np.int64)).drop_duplicates("flight_id").set_index("flight_id")["utc0"]
    lon = pd.read_parquet(POPULATIONS, columns=["flight_id", "lon0"]).drop_duplicates("flight_id").set_index("flight_id")["lon0"]
    G["s_dep"], G["t_dep"] = d["s_dep"].to_numpy(float), d["t_dep"].to_numpy(float)
    G["cls"] = d["opening_class"].map(CLASS_OF).fillna(-1).to_numpy().astype(int)
    G["utc0"] = clock.reindex(fl["flight_id"]).to_numpy(float)
    G["lon0"] = lon.reindex(fl["flight_id"]).to_numpy(float)
    G["base"], o = {}, 0
    for f in rc.chunk_files():
        G["base"][f] = o
        o += len(np.load(f)["i"])
    assert o == len(fl)
    G["dir"] = CACHE / ("sample%g" % sample if sample else "full")
    return fl


def run_build(workers, sample):
    setup_globals(sample)
    G["dir"].mkdir(parents=True, exist_ok=True)
    files = rc.chunk_files()
    if sample:
        files = files[:: int(round(1 / sample))]
    todo = [f for f in files if not (G["dir"] / Path(f).name).exists()]
    (G["dir"] / "PARAMETERS.md").write_text(
        f"# person-period cache of the turn-home hazard (analyses/motion/model/v2/home/home.py)\n\nOne npz per chunk of {rc.CACHE}: per flight (row = row of its flights.parquet) status "
        f"(0 kept, 1 no departure, 2 no clock, 3 no outward part), opening class, t_dep, t_far, t_end (s since the first fix), dmax (m), solar hours of departure and of the far point, event; "
        f"sparse triplets (row, fine column, exposure s, events turn-home, events landing).\n\nParameters: step {STEP:.0f} s; fine cell = hour 1 h x tau {TAU_BIN / 60:.0f} min ({NT} bins) x d "
        f"{list(D_EDGES_KM)} km; departure 3 km (departure_3km.parquet); clock utc0 of {CLOCK.parent.name} + lon0/15 h; sample = {sample or 'full'}.\n")
    print(len(todo), "chunks to do", flush=True)
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        for n, (name, nf) in enumerate(pool.imap_unordered(chunk, todo), 1):
            if n % 20 == 0 or n == len(todo):
                print(f"[{n}/{len(todo)}] {name}: {nf} flights {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------------------ 3. binning and the Poisson fit
def merge_ends(events, expo, min_ev=MIN_EV):
    """Map of the fine bins of one factor to merged bins: the low end and the high end are merged inward until each end bin holds min_ev events (bins without exposure join their end).
    Returns (map int array over the fine bins, number of merged bins)."""
    live = np.flatnonzero(expo > 0)
    lo, hi = (live[0], live[-1]) if len(live) else (0, len(expo) - 1)
    a = lo
    while a < hi and events[lo:a + 1].sum() < min_ev:
        a += 1
    b = hi
    while b > a and events[b:hi + 1].sum() < min_ev:
        b -= 1
    # merged bin 0 = fine 0..a, then one per fine bin a+1..b-1, last = fine b..end
    m = np.zeros(len(events), int)
    for i in range(len(events)):
        m[i] = 0 if i <= a else (b - a if i >= b else i - a)
    if b <= a:  # everything in one bin
        m[:] = 0
        return m, 1
    return m, int(m.max()) + 1


class Binning:
    """The merged bins of the three factors and the design matrix on the full grid of merged cells."""

    def __init__(self, ev_fine, ex_fine, min_ev=MIN_EV):
        self.map, self.nb = {}, {}
        for f in FACTORS:
            self.map[f], self.nb[f] = merge_ends(ev_fine[f], ex_fine[f], min_ev)
        self.ref = {f: self.map[f][REF[f]] for f in FACTORS}
        h, t, d = self.map["hour"][self._fine("hour")], self.map["tau"][self._fine("tau")], self.map["d"][self._fine("d")]
        self.cell = (h * self.nb["tau"] + t) * self.nb["d"] + d  # merged cell of every fine column
        self.ncell = self.nb["hour"] * self.nb["tau"] * self.nb["d"]
        h_, t_, d_ = np.unravel_index(np.arange(self.ncell), (self.nb["hour"], self.nb["tau"], self.nb["d"]))
        self.idx = {"hour": h_, "tau": t_, "d": d_}
        cols, self.slice = [np.ones(self.ncell)], {}
        n = 1
        for f in FACTORS:
            keep = [k for k in range(self.nb[f]) if k != self.ref[f]]
            cols += [(self.idx[f] == k).astype(float) for k in keep]
            self.slice[f] = np.arange(n, n + len(keep), dtype=int)
            self.slice[f + "_bins"] = np.array(keep, int)
            n += len(keep)
        self.X = np.column_stack(cols)

    @staticmethod
    def _fine(f):
        a = np.arange(NCOL)
        return {"hour": a // (NT * ND), "tau": (a // ND) % NT, "d": a % ND}[f]

    def centres(self, expo):
        """Exposure-weighted mean of the fine-bin centres of each merged bin (x of the curves), per factor."""
        out = {}
        for f, c in zip(FACTORS, (HOUR_C, TAU_C, D_C)):
            fine = np.bincount(self._fine(f), expo, {"hour": NH, "tau": NT, "d": ND}[f])
            num = np.bincount(self.map[f], fine * c, self.nb[f])
            den = np.bincount(self.map[f], fine, self.nb[f])
            out[f] = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
        return out

    def labels(self, f):
        """Text of each merged bin: 'a-b' of the fine bins it holds."""
        edges = {"hour": [str(i) for i in range(NH + 1)], "tau": ["%g" % (i * TAU_BIN / 3600) for i in range(NT + 1)],
                 "d": ["0"] + ["%g" % e for e in D_EDGES_KM] + ["inf"]}[f]
        out = []
        for k in range(self.nb[f]):
            fine = np.flatnonzero(self.map[f] == k)
            out.append(f"{edges[fine[0]]}-{edges[fine[-1] + 1]}")
        return out

    def fold(self, vec):
        """Sum of a vector over the fine columns into merged cells."""
        return np.bincount(self.cell, vec, self.ncell)


def fit_poisson(X, y, expo, ridge=RIDGE, iters=60):
    """Poisson regression y ~ exp(X b) * expo by Newton with step halving on the penalised log-likelihood (ridge on every coefficient but the first, the intercept).
    Rows with no exposure are dropped. Returns (b, loglik); loglik drops the constant."""
    m = expo > 0
    X, y, off = X[m], y[m], np.log(expo[m])
    pen = np.full(X.shape[1], ridge)
    pen[0] = 0.0
    b = np.zeros(X.shape[1])
    b[0] = np.log(max(y.sum(), 0.5) / expo[m].sum())

    def pll(b):
        eta = np.clip(off + X @ b, -50, 30)
        return float((y * eta - np.exp(eta)).sum() - 0.5 * (pen * b * b).sum())

    cur = pll(b)
    for _ in range(iters):
        mu = np.exp(np.clip(off + X @ b, -50, 30))
        g = X.T @ (y - mu) - pen * b
        H = (X * mu[:, None]).T @ X + np.diag(pen + 1e-9)
        step = np.linalg.solve(H, g)
        s = 1.0
        while s > 1e-4:
            new = pll(b + s * step)
            if new >= cur - 1e-12:
                break
            s /= 2
        if s <= 1e-4:
            break
        b = b + s * step
        done = new - cur < 1e-9 * (1 + abs(cur))
        cur = new
        if done:
            break
    mu = np.exp(np.clip(off + X @ b, -50, 30))
    return b, float((y * np.log(mu) - mu).sum())


def joint_fit(bn, ev, ex):
    """Full model, drop-one models and one-factor models on the merged cells of one subset: dict(coef per factor, ll_full, ll_null, drop, only). ev, ex: sums over the fine columns."""
    y, e = bn.fold(ev), bn.fold(ex)
    cols_all = np.arange(bn.X.shape[1])
    b, ll = fit_poisson(bn.X, y, e)
    ll_null = float((y.sum() * np.log(y.sum() / e.sum()) - y.sum())) if y.sum() > 0 else 0.0
    # null loglik in the same form as fit_poisson: sum y log(mu) - mu with mu = rate * e (the log e term is common to every model)
    ll_null += float((y * np.log(np.maximum(e, 1e-300)))[e > 0].sum())
    drop, only = {}, {}
    for f in FACTORS:
        others = np.concatenate([[0]] + [bn.slice[g] for g in FACTORS if g != f]).astype(int)
        mine = np.concatenate([[0], bn.slice[f]]).astype(int)
        drop[f] = fit_poisson(bn.X[:, others], y, e)[1]
        only[f] = fit_poisson(bn.X[:, mine], y, e)[1]
    coef = {}
    for f in FACTORS:
        c = np.zeros(bn.nb[f])
        c[bn.slice[f + "_bins"]] = b[bn.slice[f]]
        coef[f] = c
    return {"coef": coef, "ll_full": ll, "ll_null": ll_null, "drop": drop, "only": only}


def deviance_shares(fit):
    """(drop-one share, one-factor share) of the deviance of the full model against the null: (ll_full - ll_drop) / (ll_full - ll_null), (ll_only - ll_null) / (ll_full - ll_null)."""
    tot = max(fit["ll_full"] - fit["ll_null"], 1e-12)
    return {f: (fit["ll_full"] - fit["drop"][f]) / tot for f in FACTORS}, {f: (fit["only"][f] - fit["ll_null"]) / tot for f in FACTORS}


def weighted_corr(a, b, w):
    """Weighted Pearson correlation of a and b."""
    w = w / w.sum()
    ma, mb = w @ a, w @ b
    return float((w @ ((a - ma) * (b - mb))) / np.sqrt((w @ (a - ma) ** 2) * (w @ (b - mb) ** 2)))


# ------------------------------------------------------------------------------------------------------------ 4. the analysis
class Data:
    """The cache as sparse flight x fine-column matrices (exposure s, events home, events landing) over the rows of the relief80 flights table."""

    def __init__(self, sample):
        self.dir = CACHE / ("sample%g" % sample if sample else "full")
        fl = rc.load_flights(with_profile90=False)
        zs = [np.load(f) for f in sorted(glob.glob(str(self.dir / "chunk_*.npz")))]
        cat = lambda k: np.concatenate([z[k] for z in zs])
        self.fl = fl
        self.meta = pd.DataFrame({k: cat(k) for k in ("row", "status", "cls", "event", "t_dep", "t_far", "t_end", "dmax", "hour_dep", "hour_far")})
        n = len(fl)
        mk = lambda k: sp.csr_matrix((cat(k).astype(float), (cat("trow"), cat("tcol"))), shape=(n, NCOL))
        self.EX, self.EVH, self.EVL = mk("texp"), mk("tev_h"), mk("tev_l")
        self.terr = fl["profile_80"].map({v: k for k, v in TERR.items()}).to_numpy()
        self.closed = fl["closed"].to_numpy(bool)
        self.in_sample = np.zeros(n, bool)
        self.in_sample[self.meta["row"].to_numpy()] = True
        self.kept = np.zeros(n, bool)
        self.kept[self.meta["row"].to_numpy()[self.meta["status"].to_numpy() == 0]] = True
        pc, dc, A, B = rl.draw_weights(fl, N_BOOT)  # row 0 = the data
        self.pc, self.dc, self.A, self.B = pc, dc, A, B

    def w(self, b, mask):
        w = self.A[b][self.pc] * self.B[b][self.dc] * mask
        return w.astype(float)

    def sums(self, w):
        """(exposure, events home, events landing) over the fine columns for flight weights w."""
        return self.EX.T @ w, self.EVH.T @ w, self.EVL.T @ w


def fine_marginals(ev, ex):
    """Per-factor fine-bin sums of the columns: ({factor: events}, {factor: exposure})."""
    e, x = {}, {}
    for f in FACTORS:
        k = Binning._fine(f)
        n = {"hour": NH, "tau": NT, "d": ND}[f]
        e[f], x[f] = np.bincount(k, ev, n), np.bincount(k, ex, n)
    return e, x


def band(a):
    return np.nanpercentile(a, [2.5, 97.5], axis=0)


def oned(bn, ev, ex):
    """Hazard per hour of flight time (events / exposure) per merged bin of each factor."""
    out = {}
    for f in FACTORS:
        e = np.bincount(bn.map[f], np.bincount(Binning._fine(f), ev, {"hour": NH, "tau": NT, "d": ND}[f]), bn.nb[f])
        x = np.bincount(bn.map[f], np.bincount(Binning._fine(f), ex, {"hour": NH, "tau": NT, "d": ND}[f]), bn.nb[f])
        out[f] = (e, x, np.where(x > 0, 3600 * e / np.maximum(x, 1e-9), np.nan))
    return out


def analyse_set(D, mask, min_ev=MIN_EV, with_fit=True, n_boot=N_BOOT):
    """Everything for one subset of flights (boolean mask over the flights table): binning from the data, 1D hazards (home and landing), joint fit, corr, bootstrap bands."""
    x, h, l = D.sums(D.w(0, mask))
    e_f, x_f = fine_marginals(h, x)
    bn = Binning(e_f, x_f, min_ev)
    res = {"n_flights": int((mask & D.kept).sum()), "events_home": float(h.sum()), "events_landing": float(l.sum()), "exposure_h": float(x.sum() / 3600),
           "bins": {f: {"labels": bn.labels(f), "x": bn.centres(x)[f].tolist()} for f in FACTORS}}
    d1 = {"home": oned(bn, h, x), "landing": oned(bn, l, x)}
    fit0 = joint_fit(bn, h, x) if with_fit else None
    fine_c = {"hour": HOUR_C[Binning._fine("hour")], "tau": TAU_C[Binning._fine("tau")], "d": D_C[Binning._fine("d")]}
    corr_pairs = (("hour", "tau"), ("tau", "d"), ("hour", "d"))
    corr0 = {f"{a}-{b}": weighted_corr(fine_c[a], fine_c[b], x) for a, b in corr_pairs}
    # bootstrap
    boot = {"d1": {k: {f: [] for f in FACTORS} for k in d1}, "hr": {f: [] for f in FACTORS}, "drop": {f: [] for f in FACTORS}, "only": {f: [] for f in FACTORS}, "corr": {k: [] for k in corr0}}
    for b in range(1, n_boot + 1):
        xb, hb, lb = D.sums(D.w(b, mask))
        for k, v in (("home", hb), ("landing", lb)):
            o = oned(bn, v, xb)
            for f in FACTORS:
                boot["d1"][k][f].append(o[f][2])
        if with_fit:
            fb = joint_fit(bn, hb, xb)
            dr, on = deviance_shares(fb)
            for f in FACTORS:
                boot["hr"][f].append(np.exp(fb["coef"][f]))
                boot["drop"][f].append(dr[f])
                boot["only"][f].append(on[f])
        for a, c in corr_pairs:
            boot["corr"][f"{a}-{c}"].append(weighted_corr(fine_c[a], fine_c[c], xb))
    for k in d1:
        res[f"oned_{k}"] = {f: {"events": d1[k][f][0].tolist(), "exposure_h": (d1[k][f][1] / 3600).tolist(), "rate_per_h": d1[k][f][2].tolist(),
                                "band": band(np.array(boot["d1"][k][f])).tolist()} for f in FACTORS}
    res["corr"] = {k: {"value": corr0[k], "band": band(np.array(boot["corr"][k])).tolist()} for k in corr0}
    if with_fit:
        dr, on = deviance_shares(fit0)
        res["joint"] = {"hr": {f: {"value": np.exp(fit0["coef"][f]).tolist(), "band": band(np.array(boot["hr"][f])).tolist(), "ref_bin": int(bn.ref[f])} for f in FACTORS},
                        "drop_one_share": {f: {"value": dr[f], "band": band(np.array(boot["drop"][f])).tolist()} for f in FACTORS},
                        "one_factor_share": {f: {"value": on[f], "band": band(np.array(boot["only"][f])).tolist()} for f in FACTORS},
                        "ll_full_minus_null": fit0["ll_full"] - fit0["ll_null"]}
    return res


def classes_counts(D):
    m = D.meta
    t = pd.Series(D.terr).iloc[m["row"].to_numpy()].to_numpy()
    out = {}
    for code in TERR:
        s = m[t == code]
        out[code] = {"flights": int(len(s)), "kept": int((s["status"] == 0).sum()), "no_departure": int((s["status"] == 1).sum()), "no_clock": int((s["status"] == 2).sum()),
                     "no_outward_part": int((s["status"] == 3).sum()), "events_home": int(s["event"].sum()),
                     "open_class_censored": int(((s["status"] == 0) & (s["cls"] == 0)).sum())}
    return out


def summary(sample):
    t0 = time.time()
    D = Data(sample)
    res = {"definition": ("Hazard of turning home (farthest point reached) of the relief80 flights with a 3 km departure; event for opening class between/returned (rho <= 0.8) at the farthest point, "
                          "open (rho > 0.8) censored at landing. Person-period intervals of 10 min from the departure, hour (solar = UTC + lon0/15, equation of time ignored), tau (time since departure) "
                          "and d (distance from take-off) at the interval start. Joint Poisson model, log rate = f_hour + f_tau + f_d + offset log exposure, piecewise constant, one fit per terrain, "
                          f"reference bin hour 13-14, tau 1-1.5 h, d 10-15 km. Bands 95%, pilot x day bootstrap, {N_BOOT} draws. Hazards per hour of flight time."),
           "params": {"step_s": STEP, "tau_bin_s": TAU_BIN, "d_edges_km": D_EDGES_KM.tolist(), "min_events_end_bin": MIN_EV, "ridge": RIDGE, "n_boot": N_BOOT, "seed": int(rl.nm.SEED), "sample": sample or 1.0},
           "counts": classes_counts(D)}
    res["counts"]["all"] = {k: int(sum(v[k] for v in res["counts"].values())) for k in res["counts"]["HM"]}
    m = D.meta[D.meta["status"] == 0]
    tcode = pd.Series(D.terr).iloc[m["row"].to_numpy()].to_numpy()
    res["hist_turn_hour"] = {}
    for code in TERR:
        s = m[(tcode == code) & (m["event"] == 1)]
        res["hist_turn_hour"][code] = {"hour_far": s["hour_far"].round(3).tolist(), "hour_dep": m[tcode == code]["hour_dep"].round(3).tolist()}
    res["terrain"] = {}
    for code in TERR:
        print(code, f"{time.time() - t0:.0f}s", flush=True)
        res["terrain"][code] = analyse_set(D, (D.terr == code) & D.kept)
    res["split_declared"] = {}
    for code in ("HM", "LL"):
        for name, flag in (("closed", True), ("open", False)):
            print("split", code, name, f"{time.time() - t0:.0f}s", flush=True)
            res["split_declared"][f"{code}/{name}"] = analyse_set(D, (D.terr == code) & D.kept & (D.closed == flag), with_fit=True)
    res["params"]["runtime_s"] = time.time() - t0
    return D, res


# ------------------------------------------------------------------------------------------------------------ 5. figures
def _plot(ax, x, v, lo, hi, colour, label, ls="-"):
    x, v = np.asarray(x, float), np.asarray(v, float)
    ax.plot(x, v, ls, color=colour, marker="o", ms=3, lw=1.4, label=label)
    if lo is not None:
        ax.fill_between(x, np.asarray(lo, float), np.asarray(hi, float), color=colour, alpha=0.18, lw=0)


def figures(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xl = {"hour": "solar hour (h)", "tau": "time since departure (h)", "d": "distance from take-off (km)"}
    # (i) 1D hazards and (ii) joint hazard ratios
    for name, key, ylab in (("fig1_hazard_1d", "oned_home", "turn-home hazard (per h)"), ("fig2_hazard_ratio_joint", "joint", "hazard ratio to the reference bin")):
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
        for ax, f in zip(axs, FACTORS):
            for code in TERR:
                r = res["terrain"][code]
                x = np.array(r["bins"][f]["x"])
                if key == "joint":
                    v, (lo, hi) = r["joint"]["hr"][f]["value"], r["joint"]["hr"][f]["band"]
                else:
                    v, (lo, hi) = r[key][f]["rate_per_h"], r[key][f]["band"]
                _plot(ax, x, v, lo, hi, TERR_COLOUR[code], TERR[code])
            ax.set_yscale("log")
            ax.set_xlabel(xl[f])
            if key == "joint":
                ax.axhline(1, color="0.5", lw=0.6, ls=":")
        axs[0].set_ylabel(ylab)
        axs[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
    # (iii) histograms of the solar hour of the turn and of the departure
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.1), sharey=True)
    edges = np.arange(6, 22.01, 0.5)
    for ax, key, t in zip(axs, ("hour_far", "hour_dep"), ("solar hour of the turn (farthest point)", "solar hour of the departure")):
        for code in TERR:
            h = np.array(res["hist_turn_hour"][code][key])
            ax.stairs(np.histogram(h, edges, density=True)[0], edges, color=TERR_COLOUR[code], lw=1.5, label=f"{TERR[code]} (n={len(h)})")
        ax.set_xlabel(t + " (h)")
    axs[0].set_ylabel("density")
    axs[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig3_hist_turn_hour.png", dpi=160)
    plt.close(fig)
    # (iv) declared closed vs open, joint hazard ratios, HM and LL
    fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharey="row")
    for row, code in enumerate(("HM", "LL")):
        for ax, f in zip(axs[row], FACTORS):
            for name, ls in (("closed", "-"), ("open", "--")):
                r = res["split_declared"][f"{code}/{name}"]
                if "joint" not in r:
                    continue
                _plot(ax, r["bins"][f]["x"], r["joint"]["hr"][f]["value"], *r["joint"]["hr"][f]["band"], TERR_COLOUR[code], f"declared {name}", ls)
            ax.set_yscale("log")
            ax.axhline(1, color="0.5", lw=0.6, ls=":")
            ax.set_xlabel(xl[f])
        axs[row][0].set_ylabel(f"{TERR[code]}: hazard ratio")
        axs[row][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig4_declared_closed_vs_open.png", dpi=160)
    plt.close(fig)
    # (v) competing risk: landing before turning home, hour and tau
    fig, axs = plt.subplots(3, 2, figsize=(7.5, 8), sharey=False)
    for row, code in enumerate(TERR):
        r = res["terrain"][code]
        for ax, f in zip(axs[row], ("hour", "tau")):
            x = np.array(r["bins"][f]["x"])
            for k, ls in (("oned_home", "-"), ("oned_landing", "--")):
                _plot(ax, x, r[k][f]["rate_per_h"], *r[k][f]["band"], TERR_COLOUR[code], "turn home" if k == "oned_home" else "landing (open class)", ls)
            ax.set_yscale("log")
            ax.set_xlabel(xl[f])
        axs[row][0].set_ylabel(f"{TERR[code]}: hazard (per h)")
        axs[row][0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig5_competing_landing.png", dpi=160)
    plt.close(fig)


def write_json(res, path):
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, (float, np.floating)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, np.integer):
            return int(o)
        return o

    path.write_text(json.dumps(clean(res), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("build", "summary", "figures"), required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--sample", type=float, default=0.0)
    a = ap.parse_args()
    if a.stage == "build":
        run_build(a.workers, a.sample)
        return
    out = HERE / "out" / ("step0_sample%g" % a.sample if a.sample else "step0")
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "summary":
        _, res = summary(a.sample)
        write_json(res, out / "step0_home.json")
    res = json.loads((out / "step0_home.json").read_text())
    figures(res, out)


if __name__ == "__main__":
    main()
