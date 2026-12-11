"""Model v2, step 0: what holds the heading of a soaring flight correlated over long distances?

Heading equation to fill (per km of arc):  d theta = - a_w sin(theta - theta_wind) ds - a_n c(x) sin 2(theta - phi_n(x)) ds + sqrt(2 D_theta) dW  (+ turn-backs, measured elsewhere).
Three candidates: A1 a flight-wide preferred direction set by the wind, A2 a terrain axis phi_n(x) (valley / ridge direction, axial) that headings lock onto, A3 weak turning noise only.

Populations (per terrain LL / LM / HM = profile_80, as the model v1 inputs)
  open     open-class flights (rho > 0.8), the route after the departure (3 km) to the landing
  outward  every flight with a departure, from the departure to the farthest point from the take-off
Frame: Lambert-93 (the frame of the DEM, of the wind estimates and of `lx`, `ly` of the turn-back cache). A heading is the direction of a coarse (500 m) step.

Measurements (one coefficient of the equation each)
  M1  C(u) = mean cos(theta(s) - theta(s + u)) inside flights (route resampled every 250 m, pairs pooled, a lag enters a flight when its length >= u / 0.8), and R^2 = |mean unit heading|^2 per flight
  M2  wind: beta = angle between the flight's mean heading (or its take-off -> landing chord) and the mean downwind direction (climb drift of the 60 min windows)
  M3  terrain alignment: S = length-weighted mean cos 2 psi, psi = theta - phi_n(x); Delta S = S - S_null, null = whole route rotated about the take-off by a uniform random angle (4 draws)
  M4  drift coefficients: Delta theta between consecutive glide steps far (1.5 km) from any turn-back regressed on - sin(theta - theta_wind) and - c sin 2 psi (least squares)
Uncertainty: pigeonhole bootstrap, pilots x days (relief80_common.TwoWay), 200 draws, 95% bands. A glide step has >= 80% of its time inside glide phases of phases.parquet.

    common/memguard.sh 4 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.heading.heading --stage build --workers 4 [--sample 0.02]
    common/memguard.sh 3 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.heading.heading --stage summary [--sample 0.02]
    common/memguard.sh 2 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.heading.heading --stage figures [--sample 0.02]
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
from scipy import fft

from analyses.motion.model import noturn_memory as nm
from analyses.motion.model import outward as ou
from analyses.motion.model.v2.heading import axis_field as af
from analyses.motion.paper import departure as dp
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = HERE / "out" / "step0"
CACHE_ROOT = Path("/Volumes/SSD_DISANTE/xc-lab/model_v2")
PHASES = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80/durations/refit_declared_dt5_relief80_glide1/phases.parquet")
WIND = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/wind_climb60_win60/chunks")

TERRAINS = ou.TERRAINS  # LL, LM, HM
LONG = ou.LONG
SIGMAS = af.SIGMAS_I_KM  # 1.5, 3, 6; index 1 is the main one
MAIN = 1
H_M = nm.H_M  # 250 m resampling of the route for C(u)
SUPPORT = nm.SUPPORT  # a lag enters a flight when L >= u / 0.8
KS = np.unique(np.r_[np.round(np.logspace(np.log10(2), np.log10(320), 26)).astype(int), 40, 160])  # 0.5 .. 80 km in 250 m steps; 40 -> 10 km, 160 -> 40 km
U_KM = KS * H_M / 1e3
K10, K40, K80 = (int(np.flatnonzero(KS == k)[0]) for k in (40, 160, 320))
MIN_STEP_M = 100.0
GLIDE_SHARE = 0.8
TB_CLEAR_M = 1500.0
WIND_MIN = 2.0  # m/s: the direction of a weaker wind is not defined (wind.py MIN_WIND_FOR_ANGLE)
WINDOW_S = 3600
COH_EDGES = (0.0, 0.2, 0.4, 0.6, 1.0)
NB_BIN = 12
N_NULL = 4
N_BOOT = 200
PCT = (2.5, 97.5)
WIND_CLASSES = ((0.0, 2.0), (2.0, 4.0), (4.0, 99.0))
LEN_CLASSES_KM = ((40, 80), (80, 160), (160, 320))
MIN_FLIGHTS_LAG = 50
SEED = 20261211
LAGS = (0, 2)  # steps between the predictor step and the response d theta: 0 = adjacent (spec); 2 = the predictor is 2 steps (1 km) before the response, so that independent errors of the coarse headings cannot fake a restoring drift
GRAM_SETS = {"T": ("1", "n", "y"), "W": ("1", "w", "y"), "B": ("1", "w", "n", "y")}  # terrain only, wind only, both (steps with a wind)


def _layout():
    gsize = {k: len(v) * (len(v) + 1) // 2 for k, v in GRAM_SETS.items()}
    shapes = {"meta": (4,),  # L (m), R^2, mean heading, chord direction
              "wind": (3,),  # mean climb wind wx, wy (m/s), number of climbs (0: no wind)
              "C_S": (len(KS),), "C_N": (len(KS),),
              "dS": (len(SIGMAS), 2, 2, 4, 2),  # sigma, data / null, all / glide steps, coherence bin, (sum len cos 2 psi, sum len)
              "nst": (len(SIGMAS), 2, 2),  # sigma, data / null, (steps on the DEM, steps)
              "nsteps": (2,),  # steps, glide steps
              "gram": (len(LAGS), 2, sum(gsize.values())),  # lag, data / null: upper triangle of z z^T summed over the pairs of each set T, W, B
              "ds": (len(LAGS), 2),  # lag: sum of the step spacing (m) and pairs of set T (data)
              "bpsi": (2, NB_BIN, 2), "bw": (2, NB_BIN, 2)}  # E[d theta | psi] (set T, c > 0.4), E[d theta | theta - theta_wind] (set W): (sum, count)
    lay, o = {}, 0
    for k, sh in shapes.items():
        n = int(np.prod(sh))
        lay[k] = (o, o + n, sh)
        o += n
    return lay, o, gsize


LAY, NFEAT, GSIZE = _layout()


def get(V, name):
    a, b, sh = LAY[name]
    return V[..., a:b].reshape(V.shape[:-1] + sh)


def put(v, name, arr):
    a, b, _ = LAY[name]
    v[a:b] = np.asarray(arr, float).ravel()


# ------------------------------------------------------------------------------------------------------------ geometry and labels
def wrap(a):
    """Angle in (-pi, pi]."""
    return np.pi - np.mod(np.pi - np.asarray(a, float), 2 * np.pi)


def glide_fraction(t0, t1, starts, ends):
    """Share of each time interval [t0, t1] inside the (sorted, disjoint) glide intervals [starts, ends]."""
    dur = ends - starts
    cum = np.r_[0.0, np.cumsum(dur)]

    def G(t):
        j = np.searchsorted(starts, t, side="right") - 1
        jj = np.maximum(j, 0)
        return np.where(j >= 0, cum[jj] + np.clip(t - starts[jj], 0, dur[jj]), 0.0)

    return np.clip((G(t1) - G(t0)) / np.maximum(t1 - t0, 1e-9), 0, 1)


def lag_sums(T):
    """(S, N) at the lags KS of unit tangents T (n, 2): S = sum of t_i . t_(i+k) over the pairs, N = n - k pairs; a lag enters when n >= k / SUPPORT (else 0, 0)."""
    n = len(T)
    ok = (n >= KS / SUPPORT) & (KS < n)
    S, N = np.zeros(len(KS)), np.zeros(len(KS))
    if ok.any():
        nf = fft.next_fast_len(2 * n)
        F = fft.rfft(T, nf, axis=0)
        acf = fft.irfft((F.real ** 2 + F.imag ** 2).sum(1), nf)
        S[ok], N[ok] = acf[KS[ok]], n - KS[ok]
    return S, N


def cut_part(cs, x, y, t, s_dep, k_end=None):
    """Route from the departure (arc s_dep, point interpolated) to the coarse point k_end (inclusive; None = the landing): (s, x, y, t) or None when fewer than 2 points."""
    i = int(np.searchsorted(cs, s_dep, side="right"))
    end = len(cs) if k_end is None else k_end + 1
    if i >= len(cs) or end - i < 1:
        return None
    f = (s_dep - cs[i - 1]) / (cs[i] - cs[i - 1]) if i > 0 and cs[i] > cs[i - 1] else 0.0
    j = i - 1 if i > 0 else 0
    pt = [a[j] + f * (a[i] - a[j]) for a in (x, y, t)]
    return (np.r_[s_dep, cs[i:end]], np.r_[pt[0], x[i:end]], np.r_[pt[1], y[i:end]], np.r_[pt[2], t[i:end]])


def steps_of(s, x, y, t):
    """Coarse steps of a route: dict of heading theta, length, midpoint (xm, ym, arc sm), time interval (t0, t1), ok (long enough and forward in time)."""
    dx, dy = np.diff(x), np.diff(y)
    ln = np.hypot(dx, dy)
    return dict(theta=np.arctan2(dy, dx), ln=ln, xm=(x[:-1] + x[1:]) / 2, ym=(y[:-1] + y[1:]) / 2, sm=(s[:-1] + s[1:]) / 2, t0=t[:-1], t1=t[1:], ok=(ln >= MIN_STEP_M) & (t[1:] > t[:-1]))


def dist_to_sorted(a, pts):
    """Distance of each a to the nearest of the sorted pts (inf if none)."""
    if len(pts) == 0:
        return np.full(len(a), np.inf)
    j = np.searchsorted(pts, a)
    lo = np.abs(a - pts[np.maximum(j - 1, 0)])
    hi = np.abs(pts[np.minimum(j, len(pts) - 1)] - a)
    return np.minimum(lo, hi)


def rotate(x, y, x0, y0, alpha):
    c, s = np.cos(alpha), np.sin(alpha)
    return x0 + c * (x - x0) - s * (y - y0), y0 + s * (x - x0) + c * (y - y0)


def flight_wind(win):
    """(wx, wy, n climbs) mean climb wind of a flight from its window table (window, n_climbs, wx, wy), weighted by the climbs; (0, 0, 0) without."""
    if win is None or len(win[0]) == 0:
        return 0.0, 0.0, 0.0
    n = win[1]
    return float((n * win[2]).sum() / n.sum()), float((n * win[3]).sum() / n.sum()), float(n.sum())


def step_wind(tm, win):
    """Wind (wx, wy) at the time of each step: the wind of its 60 min window when it has one, else the flight mean; NaN without any."""
    wx = np.full(len(tm), np.nan)
    wy = np.full(len(tm), np.nan)
    if win is None or len(win[0]) == 0:
        return wx, wy
    m = flight_wind(win)
    wx[:], wy[:] = m[0], m[1]
    j = np.searchsorted(win[0], (tm // WINDOW_S).astype(int))
    hit = (j < len(win[0])) & (win[0][np.minimum(j, len(win[0]) - 1)] == (tm // WINDOW_S).astype(int))
    jj = np.minimum(j, len(win[0]) - 1)
    wx[hit], wy[hit] = win[2][jj[hit]], win[3][jj[hit]]
    return wx, wy


# ------------------------------------------------------------------------------------------------------------ one part of a flight
def gram_upper(Z):
    """Upper triangle (row-major) of Z^T Z."""
    G = Z.T @ Z
    return G[np.triu_indices(Z.shape[1])]


def order_sums(theta, ln, phi, coh, glide):
    """(2, 4, 2): [all, glide steps][coherence bin][sum len cos 2 psi, sum len] of the steps with a defined terrain axis; and (on the DEM, total) counts."""
    out = np.zeros((2, 4, 2))
    v = np.isfinite(phi)
    b = np.clip(np.searchsorted(COH_EDGES, np.where(v, coh, 0), side="right") - 1, 0, 3)
    c2 = ln * np.cos(2 * (theta - np.where(v, phi, 0)))
    for g, m in enumerate((v, v & glide)):
        out[g, :, 0] = np.bincount(b[m], c2[m], 4)
        out[g, :, 1] = np.bincount(b[m], ln[m], 4)
    return out, np.array([v.sum(), len(v)], float)


def part_vector(s, x, y, t, tbs, xy0, chord, glide_iv, win, fields, rng):
    """Flat feature vector (NFEAT) of one route part (arrays of the cut route; tbs arcs of the detected turn-backs; xy0 take-off for the rotation null; chord direction of the flight; glide intervals
    (starts, ends) or None; window wind table or None; fields {sigma index: object with .at(x, y)}). None when the part has no steps."""
    if len(x) < 2:
        return None
    v = np.zeros(NFEAT)
    a = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    T = nm.tangents(a, x, y, H_M) if a[-1] > 3 * H_M else None
    m = T.mean(0) if T is not None else np.zeros(2)
    put(v, "meta", [a[-1], m @ m, np.arctan2(m[1], m[0]), chord])
    put(v, "wind", flight_wind(win))
    if T is not None:
        S, N = lag_sums(T)
        put(v, "C_S", S), put(v, "C_N", N)
    st = steps_of(s, x, y, t)
    ok = st["ok"]
    glide = ok & ((glide_fraction(st["t0"], st["t1"], *glide_iv) >= GLIDE_SHARE) if glide_iv is not None else False)
    put(v, "nsteps", [ok.sum(), glide.sum()])
    if not ok.any():
        return v
    th, ln, xm, ym = st["theta"], st["ln"], st["xm"], st["ym"]
    alphas = rng.uniform(0, 2 * np.pi, N_NULL)
    dS, nst = np.zeros((len(SIGMAS), 2, 2, 4, 2)), np.zeros((len(SIGMAS), 2, 2))
    keep = ok
    for i, F in fields.items():
        phi, coh = F.at(xm, ym)
        dS[i, 0], nst[i, 0] = order_sums(th[keep], ln[keep], phi[keep], coh[keep], glide[keep])
        for al in alphas:
            xr, yr = rotate(xm, ym, xy0[0], xy0[1], al)
            phi, coh = F.at(xr, yr)
            d, n = order_sums(th[keep] + al, ln[keep], phi[keep], coh[keep], glide[keep])
            dS[i, 1] += d
            nst[i, 1] += n
    put(v, "dS", dS), put(v, "nst", nst)
    # M4: heading change between glide steps far from every turn-back
    if MAIN not in fields:
        return v
    far = dist_to_sorted(st["sm"], np.sort(tbs)) > TB_CLEAR_M
    valid = ok & glide & far
    tm = (st["t0"] + st["t1"]) / 2
    wx, wy = step_wind(tm, win)
    gram, ds = np.zeros((len(LAGS), 2, sum(GSIZE.values()))), np.zeros((len(LAGS), 2))
    bpsi, bw = np.zeros((2, NB_BIN, 2)), np.zeros((2, NB_BIN, 2))
    for li, lag in enumerate(LAGS):
        drift_sums(th, ln, xm, ym, valid, wx, wy, fields[MAIN], xy0, alphas, lag, gram[li], ds[li], bpsi, bw)
    put(v, "gram", gram), put(v, "ds", ds), put(v, "bpsi", bpsi), put(v, "bw", bw)
    return v


def drift_sums(th, ln, xm, ym, valid, wx, wy, F, xy0, alphas, lag, gram, ds, bpsi, bw):
    """Add to gram (2, size), ds (2,), bpsi, bw (2, NB_BIN, 2) the sums of the pairs (predictor step k, response d theta = theta_(k+lag+1) - theta_(k+lag)): all steps k .. k+lag+1 glide and far from a turn-back.
    Index 0 of the first axis is the data, 1 the sum over the rotated nulls (heading + alpha, position rotated about the take-off, the wind fixed). The binned sums are filled for lag 0 only."""
    n = len(th) - lag - 1
    if n <= 0:
        return
    k = np.arange(n)
    pair = np.ones(n, bool)
    for j in range(lag + 2):
        pair &= valid[k + j]
    if not pair.any():
        return
    k = k[pair]
    y_ = wrap(th[k + lag + 1] - th[k + lag])
    th_w = np.arctan2(wy[k], wx[k])
    W_ = np.hypot(wx[k], wy[k]) >= WIND_MIN
    one = np.ones_like(y_)
    for d, al in enumerate([0.0] + list(alphas)):
        xr, yr = (xm[k], ym[k]) if d == 0 else rotate(xm[k], ym[k], xy0[0], xy0[1], al)
        phi, coh = F.at(xr, yr)
        thk = th[k] + al
        n_ = coh * np.sin(2 * (thk - phi))
        w_ = np.sin(thk - th_w)
        T_ = np.isfinite(n_)
        sets = {"T": (T_, (one, n_, y_)), "W": (W_, (one, w_, y_)), "B": (T_ & W_, (one, w_, n_, y_))}
        o, row = 0, min(d, 1)
        for name in GRAM_SETS:
            mk, cols = sets[name]
            if mk.any():
                gram[row, o:o + GSIZE[name]] += gram_upper(np.column_stack([c[mk] for c in cols]))
            o += GSIZE[name]
        if d == 0:
            ds[0] += (0.5 * (ln[k + lag] + ln[k + lag + 1]))[T_].sum()
            ds[1] += T_.sum()
        if lag == 0:
            mk = T_ & (coh > 0.4)
            psi = wrap(2 * (thk - phi)) / 2  # axial: (-pi/2, pi/2]
            b = np.clip(((np.where(mk, psi, 0) + np.pi / 2) / np.pi * NB_BIN).astype(int), 0, NB_BIN - 1)
            bpsi[row, :, 0] += np.bincount(b[mk], y_[mk], NB_BIN)
            bpsi[row, :, 1] += np.bincount(b[mk], minlength=NB_BIN)
            b = np.clip(((wrap(np.where(W_, thk - th_w, 0)) + np.pi) / (2 * np.pi) * NB_BIN).astype(int), 0, NB_BIN - 1)
            bw[row, :, 0] += np.bincount(b[W_], y_[W_], NB_BIN)
            bw[row, :, 1] += np.bincount(b[W_], minlength=NB_BIN)


# ------------------------------------------------------------------------------------------------------------ the cache
G = {}


class Csr:
    """Rows of a table sorted by an integer key, looked up by key."""

    def __init__(self, key, **cols):
        o = np.argsort(key, kind="stable")
        self.key, self.cols = key[o], {k: v[o] for k, v in cols.items()}

    def get(self, k):
        a, b = np.searchsorted(self.key, k, "left"), np.searchsorted(self.key, k, "right")
        return None if a == b else {n: c[a:b] for n, c in self.cols.items()}


def load_glide(fl):
    """Csr of the glide intervals per flight, in the clock of phases.parquet. Time origin: the phases of a flight end within seconds of the end of its coarse route (`t1 - duration`, median ~3 s, 90% within
    ~1 min) whether or not they start before ct = 0 (15% of the flights have a phase before the first coarse point: the route cache is trimmed, the clock is the same), so the clocks are taken as equal.
    Returns (Csr, diagnostics)."""
    p = pd.read_parquet(PHASES, columns=["flight_id", "kind", "t_start", "duration"])
    p["t_end"] = p["t_start"] + p["duration"]
    e = p.groupby("flight_id")["t_end"].max()
    dur = fl.set_index("flight_id")["duration"].reindex(e.index)
    off = (e - dur).dropna()
    g = p[p["kind"] == "glide"].sort_values(["flight_id", "t_start"])
    csr = Csr(g["flight_id"].to_numpy(np.int64), a=g["t_start"].to_numpy(float), b=g["t_end"].to_numpy(float))
    return csr, {"flights_with_phases": int(len(e)), "glide_phases": int(len(g)), "end_offset_s_quantiles_10_50_90": [float(q) for q in off.quantile([0.1, 0.5, 0.9])],
                 "share_end_within_120s": float((off.abs() <= 120).mean())}


def load_wind():
    """Csr of the 60 min windows with a climb wind (>= 2 climbs) per flight, finished chunks only, a window counted once."""
    parts = []
    for d in sorted(WIND.glob("chunk_*.done.json")):
        w = pd.read_parquet(str(d).replace(".done.json", "_windows.parquet"), columns=["flight_id", "window", "n_climbs", "climb_wx", "climb_wy"])
        parts.append(w[(w["n_climbs"] >= 2) & w["climb_wx"].notna()])
    w = pd.concat(parts).drop_duplicates(["flight_id", "window"]).sort_values(["flight_id", "window"])
    return Csr(w["flight_id"].to_numpy(np.int64), w=w["window"].to_numpy(np.int64), n=w["n_climbs"].to_numpy(float), wx=w["climb_wx"].to_numpy(float), wy=w["climb_wy"].to_numpy(float))


def chunk(f):
    """One chunk of the relief80 cache -> CACHE/<name>.npz: rows (row of the flights table), kind (0 open: route after the departure; 1 outward), vec (n, NFEAT) float32."""
    name = Path(f).name
    out = G["cache"] / name
    if out.exists():
        return name, 0, 0.0
    t0 = time.time()
    z = np.load(f)
    oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
    cs, cx, cy, ct = (z[k].astype(float) for k in ("cs", "cx", "cy", "ct"))
    lx, ly, tbs = z["lx"], z["ly"], z["tb_s"].astype(float)
    rows, kinds, vecs = [], [], []
    for r in range(len(z["i"])):
        i = G["base"][f] + r
        s_dep = G["s_dep"][i]
        if np.isnan(s_dep) or G["terr"][i] < 0:
            continue
        a, b, c, e = oc[r], oc[r + 1], ot[r], ot[r + 1]
        fid = int(G["fid"][i])
        gl = G["glide"].get(fid)
        gl = None if gl is None else (gl["a"], gl["b"])
        wn = G["wind"].get(fid)
        wn = None if wn is None else (wn["w"], wn["n"], wn["wx"], wn["wy"])
        xy0 = (lx[a], ly[a])
        chord = float(np.arctan2(ly[b - 1] - ly[a], lx[b - 1] - lx[a]))
        k = ou.far_index(cx[a:b], cy[a:b])
        todo = [(1, k)] + ([(0, None)] if G["cls"][i] == 0 else [])
        for kind, k_end in todo:
            if kind == 1 and not cs[a + k] > s_dep:
                continue
            part = cut_part(cs[a:b], lx[a:b], ly[a:b], ct[a:b], s_dep, k_end)
            if part is None:
                continue
            rng = np.random.default_rng([SEED, i, kind])
            v = part_vector(*part, tbs[c:e], xy0, chord, gl, wn, G["fields"], rng)
            if v is not None:
                rows.append(i), kinds.append(kind), vecs.append(v.astype(np.float32))
    tmp = G["cache"] / ("tmp_" + name)
    np.savez(tmp, rows=np.array(rows, np.int64), kind=np.array(kinds, np.int8), vec=np.array(vecs, np.float32).reshape(-1, NFEAT))
    tmp.rename(out)
    return name, len(rows), time.time() - t0


def cache_dir(sample):
    return CACHE_ROOT / ("heading_flights_dep3km_h250_sig1.5-3-6_null4" + (f"_sample{sample:g}" if sample < 1 else ""))


def pick_chunks(sample):
    fs = rc.chunk_files()
    if sample >= 1:
        return fs
    step = max(1, int(round(1 / sample)))
    return fs[::step]


def run_build(workers, sample):
    fl = rc.load_flights(with_profile90=False)
    d = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep", "opening_class"])
    assert (d["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    G["fid"] = fl["flight_id"].to_numpy(np.int64)
    G["s_dep"] = d["s_dep"].to_numpy(float)
    G["cls"] = d["opening_class"].map(ou.CLASS_OF).fillna(-1).to_numpy().astype(int)
    G["terr"] = fl["profile_80"].map({v: i for i, v in enumerate(LONG.values())}).fillna(-1).to_numpy().astype(int)
    G["base"], o = {}, 0
    for f in rc.chunk_files():
        G["base"][f] = o
        o += len(np.load(f)["i"])
    assert o == len(fl)
    t0 = time.time()
    G["glide"], gi = load_glide(fl)
    G["wind"] = load_wind()
    print(f"phases and wind read in {time.time() - t0:.0f} s; {gi}; wind flights {len(np.unique(G['wind'].key))}", flush=True)
    G["fields"] = {i: af.AxisField(s) for i, s in enumerate(SIGMAS)}
    cache = cache_dir(sample)
    cache.mkdir(parents=True, exist_ok=True)
    G["cache"] = cache
    todo = [f for f in pick_chunks(sample) if not (cache / Path(f).name).exists()]
    print(len(todo), "chunks to do", flush=True)
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        for n, (name, nr, sec) in enumerate(pool.imap_unordered(chunk, todo), 1):
            if n % 10 == 0 or n == len(todo):
                print(f"[{n}/{len(todo)}] {name}: {nr} records {sec:.0f} s; {(time.time() - t0) / 60:.1f} min", flush=True)
    (cache / "PARAMETERS.md").write_text(
        "# heading_flights (model v2, step 0)\n\nWritten by `analyses/motion/model/v2/heading/heading.py --stage build`. One `chunk_<k>.npz` per chunk of the relief80 turn-back cache "
        "(`/Volumes/SSD_DATA/xc-lab/motion/relief80/turnbacks_d0-500_W3000_thr120`), resumable.\n\n"
        "- `rows` (row of flights.parquet), `kind` (0 open: route after the departure of an open-class flight; 1 outward: departure to the farthest point), `vec` (n, NFEAT) float32 sums per flight "
        "(layout: `heading.LAY`).\n- Departure: dep3km (`departure_3km.parquet`); open class: rho > 0.8 (`opening_rho02_08.parquet`). Frame Lambert-93.\n"
        "- Terrain axis maps: `/Volumes/SSD_DATA/xc-lab/model_v2/terrain_axis_dem200_sd400_si{1.5,3,6}`; null: 4 rotations of the whole route about the take-off (seed "
        f"{SEED} + flight row + kind).\n- Glide: >= {GLIDE_SHARE:g} of the step's time inside glide phases; clocks of phases.parquet and of the route cache taken as equal (end offsets: {gi}).\n"
        f"- Wind: windows with >= 2 climbs of `wind_climb60_win60` (finished chunks, a window once); a step takes its window wind, else the flight mean; direction used when |W| >= {WIND_MIN:g} m/s.\n"
        f"- Sample fraction of the chunks: {sample:g}.\n")


# ------------------------------------------------------------------------------------------------------------ statistics
def read_records(sample):
    zs = [np.load(f) for f in sorted(glob.glob(str(cache_dir(sample) / "chunk_*.npz")))]
    return (np.concatenate([z["rows"] for z in zs]), np.concatenate([z["kind"] for z in zs]), np.concatenate([z["vec"] for z in zs]))


def solve_gram(Gs, names, use):
    """Least squares from the summed Gram upper triangle of the set `names` (z = (1, regressors..., y)): coefficients of the columns in `use` (intercept first), residual variance and n.
    Gs (..., size). Returns (beta (..., len(use)), var (...), n (...))."""
    p = len(names)
    iu = np.triu_indices(p)
    M = np.zeros(Gs.shape[:-1] + (p, p))
    M[..., iu[0], iu[1]] = Gs
    M = M + np.swapaxes(M, -1, -2) - M * np.eye(p)
    ix = [names.index(u) for u in use]
    A, bvec, yy, n = M[..., ix, :][..., :, ix], M[..., ix, p - 1], M[..., p - 1, p - 1], M[..., 0, 0]
    beta = np.linalg.solve(A + 1e-12 * np.eye(len(ix)), bvec[..., None])[..., 0]
    var = (yy - (beta * bvec).sum(-1)) / np.maximum(n - len(ix), 1)
    return beta, var, n


def split_gram(gram, which):
    """Slice of the (…, 2, 22) gram vector: set `which` (T, W, B)."""
    o = 0
    for k in GRAM_SETS:
        if k == which:
            return gram[..., o:o + GSIZE[k]]
        o += GSIZE[k]


def coefficients(V, ds_km, lag=0):
    """M4 coefficients from weighted sums V (..., NFEAT) for data (0) and null (1). Each model: a per km, with the intercept per km, D_theta per km and the number of pairs."""
    g = get(V, "gram")[..., LAGS.index(lag), :, :]
    out = {}
    for model, (which, use) in {"terrain": ("T", ("1", "n")), "wind": ("W", ("1", "w")), "both": ("B", ("1", "w", "n")), "terrain_on_wind_steps": ("B", ("1", "n")), "wind_on_wind_steps": ("B", ("1", "w"))}.items():
        for d, lab in ((0, "data"), (1, "null")):
            beta, var, n = solve_gram(split_gram(g[..., d, :], which), GRAM_SETS[which], use)
            res = {"b0": beta[..., 0] / ds_km, "D": var / (2 * ds_km)}
            for j, u in enumerate(use[1:], 1):
                res["a_" + u] = -beta[..., j] / ds_km
            res = {k: np.where(n >= 30, v, np.nan) for k, v in res.items()}
            res["n"] = n
            out[f"{model}/{lab}"] = res
    return out


def boot_sums(V, W):
    """(1 + n_boot, NFEAT): row 0 the plain sum, then the weighted sums for the weights W (n_boot, n)."""
    V = V.astype(np.float64)
    return np.vstack([V.sum(0), W @ V])


def band(x):
    """(value, lo, hi) of draws x (1 + n_boot, ...): row 0 is the value."""
    lo, hi = np.nanpercentile(x[1:], PCT, axis=0)
    return {"value": x[0], "band": [lo, hi]}


def tolist(o):
    if isinstance(o, dict):
        return {k: tolist(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [tolist(v) for v in o]
    if isinstance(o, np.ndarray):
        return [None if not np.isfinite(a) else float(a) for a in o] if o.ndim == 1 else tolist(list(o))
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def safe_div(a, b):
    return np.where(b > 0, a / np.maximum(b, 1e-12), np.nan)


def summary(sample):
    fl = rc.load_flights(with_profile90=False)
    rows, kind, V = read_records(sample)
    tw = rc.TwoWay(fl, n_boot=N_BOOT, seed=rc.SEED)
    Wall = np.stack([tw.w(b)[rows] for b in range(N_BOOT)]).astype(np.float32)
    terr = fl["profile_80"].map({v: k for k, v in LONG.items()}).to_numpy()[rows]
    meta, wd = get(V, "meta").astype(float), get(V, "wind").astype(float)
    L = meta[:, 0]
    speed = np.hypot(wd[:, 0], wd[:, 1])
    th_w = np.arctan2(wd[:, 1], wd[:, 0])
    has_wind = wd[:, 2] > 0
    res = {"definition": "model v2 step 0: heading persistence; see heading.py docstring", "params": {
        "n_boot": N_BOOT, "band": "95% pigeonhole bootstrap pilots x days", "sigmas_km": list(SIGMAS), "main_sigma_km": SIGMAS[MAIN], "lags_km": U_KM, "n_null": N_NULL, "glide_share": GLIDE_SHARE, "tb_clear_m": TB_CLEAR_M,
        "wind_min": WIND_MIN, "min_step_m": MIN_STEP_M, "length_classes_km": LEN_CLASSES_KM, "wind_classes": WIND_CLASSES, "sample": sample, "records": int(len(rows))}}

    def cell(mask):
        """(weighted sums (1 + n_boot, NFEAT), flights) of the records in mask."""
        return boot_sums(V[mask], Wall[:, mask]), int(mask.sum())

    # populations: open (kind 0) and outward (kind 1)
    pops = {"open": kind == 0, "outward": kind == 1}
    res["M1"], res["M3"], res["M4"], res["coverage"] = {}, {}, {}, {}
    for pop, pm in pops.items():
        res["M1"][pop], res["M3"][pop], res["M4"][pop], res["coverage"][pop] = {}, {}, {}, {}
        for code in TERRAINS:
            tm = pm & (terr == code)
            groups = {"all": tm}
            if pop == "open":
                groups["L>=20km"] = tm & (L >= 20e3)
                for lo, hi in LEN_CLASSES_KM:
                    groups[f"{lo}-{hi}km"] = tm & (L >= lo * 1e3) & (L < hi * 1e3)
            res["M1"][pop][code] = {}
            for gname, mk in groups.items():
                if mk.sum() < 10:
                    continue
                S, n = cell(mk)
                C = safe_div(get(S, "C_S"), get(S, "C_N"))
                nfl = (get(V[mk], "C_N") > 0).sum(0)
                C = np.where(nfl >= MIN_FLIGHTS_LAG, C, np.nan)
                wsum = boot_sums(np.ones((n, 1)), Wall[:, mk])[:, 0]
                r2 = get(S, "meta")[:, 1] / wsum
                bC = band(C)
                res["M1"][pop][code][gname] = {"flights": n, "flights_at_lag": nfl, "C": bC["value"], "C_band": bC["band"],
                                               "C_at_km": {k: {"value": float(bC["value"][j]), "band": [float(bC["band"][0][j]), float(bC["band"][1][j])]} for k, j in (("10", K10), ("40", K40), ("80", K80))},
                                               "R2": band(r2), "mean_length_km": float(L[mk].mean() / 1e3)}
            # M3 terrain alignment, M4 drift
            S, n = cell(tm)
            dS, nst = get(S, "dS"), get(S, "nst")
            m3 = {"flights": n, "steps": float(get(V[tm], "nsteps")[:, 0].sum()), "glide_steps": float(get(V[tm], "nsteps")[:, 1].sum()), "sigma": {}}
            for i, sg in enumerate(SIGMAS):
                ent = {}
                for g, gname in enumerate(("all", "glide")):
                    num, ln = dS[:, i, :, g, :, 0], dS[:, i, :, g, :, 1]  # (draws, d/n, bin)
                    S_ = safe_div(num, ln)
                    over = safe_div(num.sum(-1), ln.sum(-1))
                    dbin = S_[:, 0, :] - S_[:, 1, :]
                    dall = over[:, 0] - over[:, 1]
                    ent[gname] = {"S": band(over[:, 0]), "S_null": band(over[:, 1]), "dS": band(dall), "dS_by_coherence": {f"{COH_EDGES[b]:g}-{COH_EDGES[b + 1]:g}": band(dbin[:, b]) for b in range(4)},
                                  "length_km_by_coherence": ln[0, 0, :] / 1e3}
                ent["share_on_dem"] = {"data": float(nst[0, i, 0, 0] / max(nst[0, i, 0, 1], 1)), "null": float(nst[0, i, 1, 0] / max(nst[0, i, 1, 1], 1))}
                m3["sigma"][f"{sg:g}"] = ent
            res["M3"][pop][code] = m3
            dsum = get(S, "ds")  # (draws, lag, 2)
            ds_km = float(dsum[0, 0, 0] / max(dsum[0, 0, 1], 1) / 1e3)
            m4 = {"pairs_terrain": float(dsum[0, 0, 1]), "mean_step_km": ds_km, "models": {}, "models_lag2": {}}
            for lag, key_ in ((0, "models"), (2, "models_lag2")):
                dk = float(dsum[0, LAGS.index(lag), 0] / max(dsum[0, LAGS.index(lag), 1], 1) / 1e3)
                for key, c in coefficients(S, dk, lag).items():
                    m4[key_][key] = {k: band(v) if k != "n" else float(v[0]) for k, v in c.items()}
            # binned drifts
            for nm_, name in (("bpsi", "drift_vs_psi"), ("bw", "drift_vs_wind")):
                b = get(S, nm_)  # (draws, d/n, bins, 2)
                m4[name] = {lab: band(safe_div(b[:, d, :, 0], b[:, d, :, 1])) | {"count": b[0, d, :, 1]} for d, lab in ((0, "data"), (1, "null"))}
            res["M4"][pop][code] = m4
            res["coverage"][pop][code] = {"flights": n, "flights_with_wind": int((tm & has_wind).sum()), "glide_pairs_set_T": m4["pairs_terrain"]}
    # M2 wind: open flights of the length >= 20 km with a climb wind
    res["M2"] = {}
    th_m, ch = meta[:, 2], meta[:, 3]
    cb, cc = np.cos(th_m - th_w), np.cos(ch - th_w)
    cols = np.column_stack([cb, cc, (np.abs(wrap(th_m - th_w)) < np.pi / 4), (np.abs(wrap(ch - th_w)) < np.pi / 4), meta[:, 1], np.ones(len(rows))])
    for code in TERRAINS:
        res["M2"][code] = {}
        for lo, hi in WIND_CLASSES:
            mk = (kind == 0) & (terr == code) & has_wind & (L >= 20e3) & (speed >= lo) & (speed < hi)
            if mk.sum() < 10:
                continue
            Wm = Wall[:, mk].astype(np.float64)
            Sc = np.vstack([cols[mk].sum(0), Wm @ cols[mk]])
            SV, _ = cell(mk)
            Cc = safe_div(get(SV, "C_S"), get(SV, "C_N"))
            ent = {"flights": int(mk.sum()), "mean_speed": float(speed[mk].mean())}
            for j, name in enumerate(("cos_beta_heading", "cos_beta_chord", "share_within_45_heading", "share_within_45_chord", "R2")):
                ent[name] = band(Sc[:, j] / Sc[:, 5])
            ent["C_at_10km"] = band(Cc[:, K10])
            ent["C_at_40km"] = band(Cc[:, K40])
            res["M2"][code][f"{lo:g}-{hi:g}"] = ent
    res["coverage"]["wind_by_terrain_open"] = {c: {"open_flights": int(((kind == 0) & (terr == c)).sum()), "with_wind": int(((kind == 0) & (terr == c) & has_wind).sum())} for c in TERRAINS}
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ("step0_heading.json" if sample >= 1 else f"step0_heading_sample{sample:g}.json")
    out.write_text(json.dumps(tolist(res), indent=1))
    print("wrote", out)
    return res


# ------------------------------------------------------------------------------------------------------------ figures
def figures(sample):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    col = {"LL": palette.TERRAIN["lowland"], "LM": palette.TERRAIN["low"], "HM": palette.TERRAIN["high"]}
    out = OUT / ("step0_heading.json" if sample >= 1 else f"step0_heading_sample{sample:g}.json")
    R = json.loads(out.read_text())
    W = figstyle.TEXT_WIDTH_IN
    sfx = "" if sample >= 1 else f"_sample{sample:g}"
    f_ = lambda a: np.array([np.nan if x is None else x for x in a], float)

    # M1
    fig, ax = plt.subplots(2, 3, figsize=(W, 4.2), sharex="row", sharey=True)
    cl = {"40-80km": "#9a9a9a", "80-160km": "#555555", "160-320km": "#000000"}
    for j, code in enumerate(TERRAINS):
        for r in range(2):
            a = ax[r, j]
            for g, c in list(cl.items()) + [("outward", None)]:
                d = R["M1"]["outward"][code]["all"] if g == "outward" else R["M1"]["open"][code].get(g)
                if d is None:
                    continue
                y, lo, hi = f_(d["C"]), f_(d["C_band"][0]), f_(d["C_band"][1])
                cc = col[code] if g == "outward" else c
                a.plot(U_KM, y, color=cc, lw=1.2, ls="--" if g == "outward" else "-", label=("outward" if g == "outward" else g.replace("km", " km")) if j == 0 and r == 0 else None)
                a.fill_between(U_KM, lo, hi, color=cc, alpha=0.15, lw=0)
            a.set_yscale("log")
            a.set_ylim(0.05, 1.05)
            if r == 0:
                a.set_title(code)
                a.set_xlim(0, 82)
            else:
                a.set_xscale("log")
                a.set_xlabel("u (km)")
        ax[0, 0].set_ylabel("C(u)  (semilog-y)")
        ax[1, 0].set_ylabel("C(u)  (log-log)")
    ax[0, 0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / f"m1_heading_memory{sfx}.pdf"), fig.savefig(OUT / f"m1_heading_memory{sfx}.png", dpi=150)
    plt.close(fig)

    # M2
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.4))
    labels = [f"{lo:g}-{hi:g}" if hi < 90 else f">{lo:g}" for lo, hi in WIND_CLASSES]
    for p, (key, ttl) in enumerate((("cos_beta_heading", "mean cos beta (heading)"), ("cos_beta_chord", "mean cos beta (chord)"), ("share_within_45_heading", "share |beta| < 45 deg (heading)"))):
        for j, code in enumerate(TERRAINS):
            for i, (lo, hi) in enumerate(WIND_CLASSES):
                d = R["M2"][code].get(f"{lo:g}-{hi:g}")
                if d is None:
                    continue
                v = d[key]
                ax[p].errorbar(i + (j - 1) * 0.2, v["value"], yerr=[[v["value"] - v["band"][0]], [v["band"][1] - v["value"]]], fmt="o", color=col[code], ms=3, lw=1, label=code if i == 0 and p == 0 else None)
        ax[p].set_xticks(range(3), labels)
        ax[p].set_xlabel("wind speed (m/s)")
        ax[p].set_title(ttl, fontsize=7)
        ax[p].axhline(0 if p < 2 else 0.25, color=figstyle.GUIDE, lw=0.6)
    ax[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / f"m2_wind{sfx}.pdf"), fig.savefig(OUT / f"m2_wind{sfx}.png", dpi=150)
    plt.close(fig)

    # M3
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True)
    bins = list(R["M3"]["open"]["LL"]["sigma"]["3"]["all"]["dS_by_coherence"])
    for p, g in enumerate(("all", "glide")):
        for j, code in enumerate(TERRAINS):
            for pop, ls, mk in (("open", "-", "o"), ("outward", "--", "s")):
                d = R["M3"][pop][code]["sigma"]["3"][g]["dS_by_coherence"]
                v = np.array([d[b]["value"] if d[b]["value"] is not None else np.nan for b in bins])
                lo = f_([d[b]["band"][0] for b in bins])
                hi = f_([d[b]["band"][1] for b in bins])
                x = np.arange(4) + (j - 1) * 0.12 + (0.04 if pop == "outward" else 0)
                ax[p].errorbar(x, v, yerr=[v - lo, hi - v], fmt=mk, ls="none", color=col[code], ms=3, lw=1, mfc=col[code] if pop == "open" else "white", label=f"{code} {pop}" if p == 0 else None)
        ax[p].set_xticks(range(4), bins)
        ax[p].set_xlabel("coherence c")
        ax[p].axhline(0, color=figstyle.GUIDE, lw=0.6)
        ax[p].set_title(f"{g} steps (sigma_i = 3 km)", fontsize=7)
    ax[0].set_ylabel("Delta S = S - S_null")
    ax[0].legend(frameon=False, fontsize=5, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / f"m3_terrain_alignment{sfx}.pdf"), fig.savefig(OUT / f"m3_terrain_alignment{sfx}.png", dpi=150)
    plt.close(fig)

    # M4
    fig, ax = plt.subplots(2, 3, figsize=(W, 3.8), sharey="row")
    for j, code in enumerate(TERRAINS):
        for r, (key, xs, xl) in enumerate((("drift_vs_psi", (np.arange(NB_BIN) + 0.5) / NB_BIN * 180 - 90, "psi = theta - phi_n (deg)"), ("drift_vs_wind", (np.arange(NB_BIN) + 0.5) / NB_BIN * 360 - 180, "theta - theta_wind (deg)"))):
            d = R["M4"]["open"][code][key]
            for lab, c, ls in (("data", col[code], "-"), ("null", "#7a7a7a", "--")):
                v, lo, hi = f_(d[lab]["value"]), f_(d[lab]["band"][0]), f_(d[lab]["band"][1])
                thin = f_(d[lab]["count"]) < 50  # bins with few pairs are not drawn
                v, lo, hi = (np.where(thin, np.nan, a) for a in (v, lo, hi))
                ax[r, j].plot(xs, v, color=c, ls=ls, lw=1.2, marker="o", ms=2.5, label=lab if j == 0 and r == 0 else None)
                ax[r, j].fill_between(xs, lo, hi, color=c, alpha=0.15, lw=0)
            ax[r, j].axhline(0, color=figstyle.GUIDE, lw=0.6)
            ax[r, j].set_xlabel(xl)
        ax[0, j].set_title(code)
    ax[0, 0].set_ylabel("mean d theta (rad / step)", fontsize=7)
    ax[1, 0].set_ylabel("mean d theta (rad / step)", fontsize=7)
    ax[0, 0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / f"m4_drifts{sfx}.pdf"), fig.savefig(OUT / f"m4_drifts{sfx}.png", dpi=150)
    plt.close(fig)
    print("figures in", OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("build", "summary", "figures"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sample", type=float, default=1.0, help="fraction of the chunks (debugging)")
    a = ap.parse_args()
    if a.stage == "build":
        run_build(min(a.workers, 4), a.sample)
    elif a.stage == "summary":
        summary(a.sample)
    else:
        figures(a.sample)


if __name__ == "__main__":
    main()
