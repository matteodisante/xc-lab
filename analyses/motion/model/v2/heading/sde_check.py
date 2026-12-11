"""Model v2, step 1 check of the heading SDE: simulate it, coarse-grain to 500 m the way the data are, run the step-0 estimator, compare with the truth.

    d theta = - a_w sin(theta - theta_w) dl - a_n c sin 2(theta - phi(x)) dl + sqrt(2 D) dW  (+ turn-back jumps at rate lam per km, angle pi +- 30 deg uniform)

per unit arc length l (km), Euler step 25 m. The estimator is the step-0 one: `heading.part_vector` on each coarse route (adjacent and lag-2 least squares of d theta on -sin(theta - theta_w) and -c sin 2 psi,
order S = mean cos 2 psi per coherence bin with the rotated null), then `heading.coefficients` on the summed vectors. Nothing of the estimator is reimplemented; the step-level wind order
<cos(theta - theta_w)> is not part of heading.py and is computed here from the same coarse steps (`heading.steps_of`).

Coarse graining: `analyses.motion.unified.turnbacks.coarse` (first fix, then each next fix at >= 500 m from the last kept one), the coarse route of the relief80 population.
Noise conditions (what is added before the coarse graining):
  clean       none
  gps5/gps20  iid Gaussian position error per 25 m fix, sigma = 5 or 20 m (the 25 m fixes stand for the cleaned fixes)
  gps20+wob   gps20 plus a heading wobble: the path follows theta + delta, delta an OU process in arc length, correlation length 100 m, sigma_delta = 0.1 rad (D_small = sigma^2 / l_s = 0.1 per km);
              it stands for the detours and the drift of the circles that survive the 500 m coarse graining; slow theta is not changed (no feedback)
Terrain: `Const` (homogeneous phi, c) or `Smooth` (phi = 1/2 arg of a complex Gaussian random field with correlation length l_n, exp(-r^2 / 2 l_n^2); c constant).

    common/memguard.sh 3 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.heading.sde_check --stage grid --workers 4
    common/memguard.sh 3 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.heading.sde_check --stage order
    common/memguard.sh 3 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.heading.sde_check --stage match
"""

import argparse
import itertools
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.special import i0e, i1e

from analyses.motion.model.v2.heading import heading as hd
from analyses.motion.unified import turnbacks as tb

HERE = Path(__file__).parent
OUT = HERE / "out" / "step1"
DL_KM = 0.025  # Euler step, 25 m
THETA_W = np.radians(70.0)  # downwind direction of the simulation (wind vector along it)
PHI0 = np.radians(20.0)  # terrain axis of the homogeneous field; 50 deg from the wind
LENGTH_KM = 60.0  # route length (the mean open flight is 45-65 km)
WOB_SIGMA, WOB_LS_KM = 0.1, 0.1
NOISES = {"clean": (0.0, False), "gps5": (5.0, False), "gps20": (20.0, False), "gps20+wob": (20.0, True)}
HM = dict(a_w_adj=0.046, a_w_lag2=0.039, a_n_adj=0.161, a_n_lag2=0.093, D_adj=0.087, D_lag2=0.079, dS=0.486)  # step0_heading.json, open HM, model both (a_w a_n D), dS = c 0.6-1 all steps
LL = dict(a_w_adj=0.169, a_w_lag2=0.086, D_adj=0.058, D_lag2=0.055, cos_proxy=0.835)  # open LL, model wind (a_w D); cos_proxy = sqrt(R2) cos beta, flights with 2-4 m/s


def vm(kappa):
    """I1/I0 (stable)."""
    return i1e(kappa) / i0e(kappa)


# ------------------------------------------------------------------------------------------------------------ terrain
class Const:
    """Homogeneous axis phi and coherence c (positions in m)."""

    def __init__(self, c, phi=PHI0):
        self.c, self.phi = c, phi

    def at(self, x, y):
        x = np.asarray(x, float)
        return np.full(x.shape, self.phi), np.full(x.shape, self.c)


class Smooth:
    """phi = 1/2 arg(u + i v), u and v independent Gaussian random fields with correlation length l_km (random Fourier features); constant coherence c. Positions in m."""

    def __init__(self, l_km, c, seed=0, nf=32):
        r = np.random.default_rng(seed)
        self.c, self.nf = c, nf
        self.k = r.normal(size=(2, nf, 2)) / (l_km * 1e3)
        self.b = r.uniform(0, 2 * np.pi, (2, nf))

    def at(self, x, y):
        x = np.asarray(x, float)
        sh = x.shape
        xf, yf = x.ravel(), np.asarray(y, float).ravel()
        u = [np.cos(np.outer(xf, self.k[i, :, 0]) + np.outer(yf, self.k[i, :, 1]) + self.b[i]).sum(1) for i in range(2)]
        phi = np.mod(0.5 * np.arctan2(u[1], u[0]), np.pi)
        return phi.reshape(sh), np.full(sh, self.c)


# ------------------------------------------------------------------------------------------------------------ simulator
def stationary_draw(rng, kw, kn, dphi):
    """Headings (relative to the x axis, theta_w added) from p ~ exp(kw cos t + kn cos 2 (t - dphi)) by inverse CDF on a grid, t = theta - theta_w; kw scalar, kn and dphi arrays (n,)."""
    g = np.linspace(-np.pi, np.pi, 2048, endpoint=False)
    lp = kw * np.cos(g)[None] + kn[:, None] * np.cos(2 * (g[None] - dphi[:, None]))
    p = np.exp(lp - lp.max(1, keepdims=True))
    cdf = np.cumsum(p, 1)
    cdf /= cdf[:, -1:]
    j = np.minimum((cdf < rng.uniform(size=(len(kn), 1))).sum(1), len(g) - 1)
    return THETA_W + g[j] + rng.uniform(0, 2 * np.pi / 2048, len(kn))


def simulate_theta(a_w, a_n, D, field, n_w, length_km=LENGTH_KM, lam=0.0, seed=1, burn_km=5.0):
    """Euler walk of n_w walkers, per unit arc length. Returns (x0, y0 = positions after the burn-in, theta (n_w, n_steps), x, y (n_w, n_steps + 1)) in m and J (n_w, n_steps) the steps where a jump happened; x, y integrate e(theta) without wobble.
    The kappas of the starting law use the field at the start point (c from field, phi from field)."""
    rng = np.random.default_rng(seed)
    n = int(round(length_km / DL_KM))
    nb = int(round(burn_km / DL_KM))
    x = rng.uniform(-3e4, 3e4, n_w)
    y = rng.uniform(-3e4, 3e4, n_w)
    phi0, c0 = field.at(x, y)
    kw, kn = a_w / max(D, 1e-9), a_n * c0 / (2 * max(D, 1e-9))
    th = stationary_draw(rng, kw, kn, phi0 - THETA_W)
    sd = np.sqrt(2 * D * DL_KM)
    TH = np.empty((n_w, n))
    J = np.zeros((n_w, n), bool)
    X, Y = np.empty((n_w, n + 1)), np.empty((n_w, n + 1))
    for i in range(-nb, n):
        phi, c = field.at(x, y) if (a_n > 0 or i == -nb) else (phi0, c0)
        th = th - a_w * np.sin(th - THETA_W) * DL_KM - a_n * c * np.sin(2 * (th - phi)) * DL_KM + sd * rng.normal(size=n_w)
        if lam > 0:
            jump = rng.uniform(size=n_w) < lam * DL_KM
            if i >= 0:
                J[:, i] = jump
            th = np.where(jump, th + np.pi + rng.uniform(-np.radians(30), np.radians(30), n_w), th)
        if i == 0:
            X[:, 0], Y[:, 0] = x, y
        if i >= 0:
            TH[:, i] = th
        x = x + DL_KM * 1e3 * np.cos(th)
        y = y + DL_KM * 1e3 * np.sin(th)
        if i >= 0:
            X[:, i + 1], Y[:, i + 1] = x, y
    return X[:, 0].copy(), Y[:, 0].copy(), TH, X, Y, J


def positions(TH, X0, Y0, wobble, rng):
    """Fix positions (n_w, n + 1) in m of the path that follows theta (+ wobble delta, OU in arc length)."""
    n_w, n = TH.shape
    ang = TH
    if wobble:
        a = np.exp(-DL_KM / WOB_LS_KM)
        d = np.empty((n_w, n))
        d[:, 0] = WOB_SIGMA * rng.normal(size=n_w)
        e = WOB_SIGMA * np.sqrt(1 - a * a) * rng.normal(size=(n_w, n))
        for i in range(1, n):
            d[:, i] = a * d[:, i - 1] + e[:, i]
        ang = TH + d
    X = np.concatenate([X0[:, None], X0[:, None] + DL_KM * 1e3 * np.cumsum(np.cos(ang), 1)], 1)
    Y = np.concatenate([Y0[:, None], Y0[:, None] + DL_KM * 1e3 * np.cumsum(np.sin(ang), 1)], 1)
    return X, Y


def coarse_routes(X, Y, sigma, rng, J=None, speed=10.0):
    """List of (s, x, y, t, tbs) coarse routes (tbs: coarse arcs of the jumps, as the detected turn-backs that the data estimator keeps 1.5 km away from; empty without J): position error sigma (m) per fix, then the 500 m coarse graining of the data. Arc s is the coarse polyline length; t at `speed` m/s."""
    out = []
    for i in range(X.shape[0]):
        x, y = X[i], Y[i]
        if sigma > 0:
            x = x + sigma * rng.normal(size=len(x))
            y = y + sigma * rng.normal(size=len(y))
        k = tb.coarse(np.arange(len(x), dtype=float), x, y)
        xc, yc = x[k], y[k]
        s = tb.arc(xc, yc)
        out.append((s, xc, yc, s / speed, np.sort(np.interp(np.flatnonzero(J[i]), k, s)) if J is not None else np.zeros(0)))
    return out


# ------------------------------------------------------------------------------------------------------------ estimator (step 0 on the coarse routes)
def estimate(routes, field, seed=0):
    """Step-0 outputs of the coarse routes. Returns dict: adj and lag-2 of models both/wind/terrain (a_w, a_n, D), order dS by coherence bin (all steps), step-level <cos 2 psi>, <cos(theta - theta_w)>, mean step."""
    rng = np.random.default_rng(seed)
    wx, wy = 5 * np.cos(THETA_W), 5 * np.sin(THETA_W)
    win = (np.arange(40), np.full(40, 3.0), np.full(40, wx), np.full(40, wy))
    V = np.zeros(hd.NFEAT)
    cw = sw = c2 = s2 = 0.0
    for s, x, y, t, *rest in routes:
        v = hd.part_vector(s, x, y, t, rest[0] if rest else np.zeros(0), (x[0], y[0]), 0.0, (np.array([-1.0]), np.array([1e12])), win, {hd.MAIN: field}, rng)
        if v is None:
            continue
        V += v
        st = hd.steps_of(s, x, y, t)
        ok = st["ok"]
        phi, coh = field.at(st["xm"][ok], st["ym"][ok])
        ln = st["ln"][ok]
        cw += (ln * np.cos(st["theta"][ok] - THETA_W)).sum()
        c2 += (ln * np.cos(2 * (st["theta"][ok] - phi))).sum()
        sw += ln.sum()
    out = {"cos_w": cw / sw, "cos2psi": c2 / sw}
    dS = hd.get(V, "dS")[hd.MAIN]  # (data/null, all/glide, bin, (num, len))
    num, ln = dS[:, 0, :, 0], dS[:, 0, :, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        Sb = num / ln
    out["dS_by_bin"] = (Sb[0] - Sb[1]).tolist()
    ds = hd.get(V, "ds")
    for lag, lab in ((0, "adj"), (2, "lag2")):
        d_km = float(ds[hd.LAGS.index(lag), 0] / ds[hd.LAGS.index(lag), 1] / 1e3)
        co = hd.coefficients(V[None], d_km, lag)
        out[lab] = {m: {k: float(v[0]) for k, v in co[f"{m}/data"].items() if k in ("a_w", "a_n", "D")} for m in ("both", "wind", "terrain")}
        out["mean_step_km"] = d_km
    return out


def dS_bin(c):
    return int(np.clip(np.searchsorted(hd.COH_EDGES, c, side="right") - 1, 0, 3))


# ------------------------------------------------------------------------------------------------------------ the grid
def one_cell(args):
    """All noise conditions for one (a_w, a_n, D, c, terrain, lam). Returns a dict."""
    a_w, a_n, D, c, terr, lam, n_w, seed = args
    field = Const(c) if terr == "const" else Smooth(float(terr), c, seed=seed)
    X0, Y0, TH, XF, YF, J = simulate_theta(a_w, a_n, D, field, n_w, lam=lam, seed=seed)
    res = {"a_w": a_w, "a_n": a_n, "D": D, "c": c, "terrain": terr, "lam": lam, "n_w": n_w, "noise": {}}
    # truth on the fine steps (25 m, no noise, every 8th step)
    th8, ph8 = TH[:, ::8], field.at(XF[:, :-1:8], YF[:, :-1:8])[0]
    res["fine_cos_w"] = float(np.cos(th8 - THETA_W).mean())
    res["fine_cos2psi"] = float(np.cos(2 * (th8 - ph8)).mean())
    for name, (sig, wob) in NOISES.items():
        rng = np.random.default_rng(seed + 7)
        X, Y = positions(TH, X0, Y0, wob, rng)
        routes = coarse_routes(X, Y, sig, rng, J)
        res["noise"][name] = estimate(routes, field, seed)
    return res


def run_cells(cells, workers):
    t0 = time.time()
    with get_context("spawn").Pool(workers) as p:
        res = p.map(one_cell, cells, chunksize=1)
    print(f"{len(cells)} cells {time.time() - t0:.0f} s", flush=True)
    return res


def grid_cells(n_w, terrains):
    """Step 3: a_w x a_n x D x c x terrain around the measured values, no jumps."""
    return [(a_w, a_n, D, c, t, 0.0, n_w, 1000 + i) for i, (a_w, a_n, D, c, t) in enumerate(itertools.product((0.05, 0.17), (0.1, 0.2, 0.4), (0.03, 0.06, 0.1), (0.7, 0.3), terrains))]


def hm_cells(n_w):
    """Step 5, HM: a_w = 0.05, c = 0.7, finer (a_n, D), terrains const / 3 km / 10 km, jumps 0 and 0.02 per km."""
    return [(0.05, a_n, D, 0.7, t, lam, n_w, 5000 + i) for i, (a_n, D, t, lam) in enumerate(itertools.product((0.1, 0.2, 0.3, 0.4, 0.6, 0.8), (0.02, 0.03, 0.045, 0.06, 0.08, 0.1), ("const", "3", "10"), (0.0, 0.02)))]


def hm2_cells(n_w):
    """Step 5, HM, second round: the first round (hm_cells) put its best points on the lower edge (a_n 0.1, D 0.02); extend down."""
    return [(0.05, a_n, D, 0.7, t, lam, n_w, 7000 + i) for i, (a_n, D, t, lam) in enumerate(itertools.product((0.05, 0.07, 0.1, 0.14), (0.01, 0.015, 0.02, 0.03, 0.045), ("const", "3", "10"), (0.02, 0.05)))]


def ll_cells(n_w):
    """Step 5, LL: a_n = 0, homogeneous, a_w x D, jumps 0 and 0.02 per km."""
    return [(a_w, 0.0, D, 0.7, "const", lam, n_w, 9000 + i) for i, (a_w, D, lam) in enumerate(itertools.product((0.05, 0.1, 0.17, 0.25, 0.35, 0.5), (0.02, 0.03, 0.045, 0.06, 0.08, 0.1), (0.0, 0.02)))]


def mismatch(vals, targets):
    """RMS relative error of the entries of targets (dict name -> value) against vals (same keys)."""
    return float(np.sqrt(np.mean([((vals[k] - v) / v) ** 2 for k, v in targets.items()])))


def recovery(grid):
    """Recovered / true of the estimators over the grid cells, per (terrain, noise): median and range of the ratio over the cells (a_n and a_w of the model both, D, order)."""
    out = {}
    for terr in sorted({r["terrain"] for r in grid}):
        for noise in NOISES:
            rows = [r for r in grid if r["terrain"] == terr]
            q = {}
            for name, f in {
                "a_n_adj": lambda r, e: e["adj"]["both"]["a_n"] / r["a_n"], "a_n_lag2": lambda r, e: e["lag2"]["both"]["a_n"] / r["a_n"],
                "a_w_adj": lambda r, e: e["adj"]["both"]["a_w"] / r["a_w"], "a_w_lag2": lambda r, e: e["lag2"]["both"]["a_w"] / r["a_w"],
                "D_adj": lambda r, e: e["adj"]["both"]["D"] / r["D"], "D_lag2": lambda r, e: e["lag2"]["both"]["D"] / r["D"],
                "cos2psi_coarse_over_fine": lambda r, e: e["cos2psi"] / r["fine_cos2psi"] if abs(r["fine_cos2psi"]) > 0.1 else np.nan,
                "cosw_coarse_over_fine": lambda r, e: e["cos_w"] / r["fine_cos_w"] if abs(r["fine_cos_w"]) > 0.1 else np.nan,
                "dS_over_fine_cos2psi": lambda r, e: e["dS_by_bin"][dS_bin(r["c"])] / r["fine_cos2psi"] if abs(r["fine_cos2psi"]) > 0.1 else np.nan,
            }.items():
                v = np.array([f(r, r["noise"][noise]) for r in rows], float)
                q[name] = [float(np.nanmedian(v)), float(np.nanmin(v)), float(np.nanmax(v))]
            out[f"{terr}/{noise}"] = q
    return out


def hm_match(hm):
    """HM targets (open, c > 0.6): a_n adjacent and lag-2 (model both), D adjacent (both), dS in the coherence bin 0.6-1. Best grid point per (terrain, noise, lam) and overall."""
    best = {}
    for r in hm:
        for noise, e in r["noise"].items():
            vals = {"a_n_adj": e["adj"]["both"]["a_n"], "a_n_lag2": e["lag2"]["both"]["a_n"], "D_adj": e["adj"]["both"]["D"], "dS": e["dS_by_bin"][3]}
            tg = {"a_n_adj": HM["a_n_adj"], "a_n_lag2": HM["a_n_lag2"], "D_adj": HM["D_adj"], "dS": HM["dS"]}
            m = mismatch(vals, tg)
            key = f"{r['terrain']}/{noise}/lam{r['lam']:g}"
            if key not in best or m < best[key]["rms"]:
                best[key] = {"rms": m, "a_n": r["a_n"], "D": r["D"], "vals": vals, "a_w_adj": e["adj"]["both"]["a_w"]}
    return best


def ll_match(ll):
    """LL targets (open, 2-4 m/s): a_w adjacent / lag-2 (model wind), D adjacent (wind), step-level <cos(theta - theta_w)> proxy."""
    best = {}
    for r in ll:
        for noise, e in r["noise"].items():
            vals = {"a_w_adj": e["adj"]["wind"]["a_w"], "a_w_lag2": e["lag2"]["wind"]["a_w"], "D_adj": e["adj"]["wind"]["D"], "cos_w": e["cos_w"]}
            tg = {"a_w_adj": LL["a_w_adj"], "a_w_lag2": LL["a_w_lag2"], "D_adj": LL["D_adj"], "cos_w": LL["cos_proxy"]}
            m = mismatch(vals, tg)
            key = f"{r['terrain']}/{noise}/lam{r['lam']:g}"
            if key not in best or m < best[key]["rms"]:
                best[key] = {"rms": m, "a_w": r["a_w"], "D": r["D"], "vals": vals}
    return best


# ------------------------------------------------------------------------------------------------------------ order law
def run_order(n_w):
    """Stationary order of the simulation (fine steps, no coarse graining) against I1/I0, homogeneous field, with and without jumps."""
    rows = []
    for a_w, a_n, D, c in ((0.0, 0.2, 0.06, 0.7), (0.0, 0.4, 0.03, 0.7), (0.0, 0.1, 0.1, 0.7), (0.17, 0.0, 0.06, 0.7), (0.05, 0.0, 0.06, 0.7), (0.17, 0.0, 0.03, 0.7)):
        for lam in (0.0, 0.02, 0.1):
            f = Const(c)
            _, _, TH, _, _, _ = simulate_theta(a_w, a_n, D, f, n_w, length_km=40.0, lam=lam, seed=5, burn_km=20.0)
            th = TH[:, ::40]
            kw, kn = a_w / D, a_n * c / (2 * D)
            rows.append({"a_w": a_w, "a_n": a_n, "D": D, "c": c, "lam": lam, "cos_w": float(np.cos(th - THETA_W).mean()), "cos2psi": float(np.cos(2 * (th - PHI0)).mean()),
                         "pred_cos_w": float(vm(kw)) if a_w > 0 else 0.0, "pred_cos2psi": float(vm(kn)) if a_n > 0 else 0.0})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("grid", "hm", "hm2", "ll", "order", "match"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n_w", type=int, default=300)
    ap.add_argument("--terrains", default="const,3,10")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage in ("grid", "hm", "hm2", "ll"):
        cells = {"grid": lambda: grid_cells(a.n_w, a.terrains.split(",")), "hm": lambda: hm_cells(a.n_w), "hm2": lambda: hm2_cells(a.n_w), "ll": lambda: ll_cells(a.n_w)}[a.stage]()
        (OUT / f"{a.stage}.json").write_text(json.dumps(run_cells(cells, a.workers), indent=1))
    elif a.stage == "match":
        summ = {"recovery": recovery(json.loads((OUT / "grid.json").read_text())), "hm": hm_match(json.loads((OUT / "hm.json").read_text()) + json.loads((OUT / "hm2.json").read_text())), "ll": ll_match(json.loads((OUT / "ll.json").read_text()))}
        (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    elif a.stage == "order":
        res = run_order(a.n_w * 4)
        (OUT / "order.json").write_text(json.dumps(res, indent=1))
        for r in res:
            print(r)


if __name__ == "__main__":
    main()
