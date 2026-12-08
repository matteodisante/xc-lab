"""Fit of the route model (route_model.py) per population on the direction memory C(u) of fixed-length cohorts.

Data: the model caches of run_model.py (per piece: route length L, route direction sums and pair counts at the lags U_M), the classes
of lowland/cohort_memory.py (CLASSES_KM, kept with MIN_FLIGHTS flights), at the lags u <= the lower edge of the class (every piece of
the class reaches them), the declared type of each piece from the catalogue (K turn points). Populations: plain, hill (lowland cache,
coast dropped), alps, pyrenees (mountain cache).

Fit: parameters (kappa, ell_d, c, p, a) of all the classes of a population jointly, bounds kappa in [0.3, 200], ell_d in [10 m, 5 km],
c in [0.05, 1000], p in [0, 1], a in [0.1, 100] (the leg fractions between the turn points are Dirichlet(a, ..., a)); least squares on C with ONE weight per (class, lag): the cache lags are log-spaced (15 per decade), so
short and long lags count alike, and every lag of every class counts once. The model cohort C is the mean of C_delta * C_phi over the
pieces of the class weighted by their pair counts at the lag (route_model.cohort_model), so the real mix of L and type is used.
Errors: 90% band (5th, 95th percentile) of N_BOOT bootstraps of the flights (with replacement, all their pieces, in every class), refit
from the point estimate. Nested fits (reported, not decided): p = 0; c = infinity (no wander); a = 1e4 (equal legs); kappa per class with (ell_d, c, p)
fixed at the joint fit. Prediction, not fitted: the pooled C of model/autocorr.py at 1, 10, 29, 63 km (a piece enters the lag u when
L >= u / SUPPORT, one weight per piece), against model/out/<mode>/<pop>/autocorr.json.
The angle law: E[cos psi] = m_psi from the pooled |psi| histogram of out/turnbacks.json (angle/pooled) when the file is there, else |psi| uniform on [120, 180] deg.

    common/memguard.sh 3 uv run python -m analyses.motion.unified.fit_route [--pops plain hill alps pyrenees] [--boot 200] [--workers 4]
    common/memguard.sh 2 uv run python -m analyses.motion.unified.fit_route --plot        # redraw out/fit_C.pdf from out/fits.json
"""

import os

for _v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # why: workers are processes; BLAS threads would fight them

import argparse
import gc
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from analyses.motion.lowland import cohort_memory as cm
from analyses.motion.decomposition import selection
from analyses.motion.model import autocorr as ac
from analyses.motion.model.turnback_facts import flight_types
from analyses.motion.unified import route_model as rm

HERE = Path(__file__).parent
OUT = HERE / "out"
MODEL_OUT = HERE.parent / "model" / "out"
AUTOCORR = {"plain": "lowland/plain", "hill": "lowland/hill", "alps": "mountain/alps", "pyrenees": "mountain/pyrenees"}
POPS = ("plain", "hill", "alps", "pyrenees")
U_M = cm.U_M
N_BOOT = 200
BOUNDS = {"kappa": (0.3, 200.0), "ell_d": (10.0, 5000.0), "c": (0.05, 1000.0), "p": (0.0, 1.0), "a": (0.1, 100.0)}
NAMES = ("kappa", "ell_d", "c", "p", "a")
EQUAL_LEGS_A = 1e4
STARTS = ({"kappa": 5, "ell_d": 150, "c": 0.5, "p": 0.3, "a": 1.0}, {"kappa": 30, "ell_d": 800, "c": 5, "p": 0.7, "a": 5.0},
          {"kappa": 10, "ell_d": 300, "c": 50, "p": 0.1, "a": 0.3}, {"kappa": 100, "ell_d": 100, "c": 1, "p": 0.5, "a": 30.0})
POOLED_KM = (1, 10, 29, 63)  # the lags of the plan (autocorr.json lags nearest to them)
SEED = 20261208
TURNBACKS = OUT / "turnbacks.json"


# ---- the angle law --------------------------------------------------------------------------------------------------------------

def find_histogram(obj, path=""):
    """The pooled |psi| histogram of turnbacks.json (angle/pooled: bin edges in deg, counts): (edges, counts, path) or None."""
    if isinstance(obj, dict):
        e, c = obj.get("edges_deg"), obj.get("hist")
        if e is not None and c is not None and "pooled" in path.lower() and "angle" in path.lower() and len(e) == len(c) + 1:
            return e, c, path
        for k, v in obj.items():
            r = find_histogram(v, f"{path}/{k}")
            if r:
                return r
    return None


def load_m_psi(path=TURNBACKS, override=None):
    """(m_psi, source): from the measured pooled |psi| histogram when turnbacks.json is there, else the uniform [120, 180] deg law."""
    if override is not None:
        return float(override), f"given on the command line: {override}"
    if Path(path).exists():
        r = find_histogram(json.loads(Path(path).read_text()))
        if r:
            return rm.m_psi_histogram(r[0], r[1]), f"measured pooled |psi| histogram, {path}:{r[2]}"
    lo, hi = rm.PSI_FALLBACK_DEG
    return rm.m_psi_uniform(), f"fallback: |psi| uniform on [{lo:.0f}, {hi:.0f}] deg (no usable {Path(path).name})"


# ---- data of a population --------------------------------------------------------------------------------------------------------

class Population:
    """The classes of one population: per class the lags, data sums, weights and geometry of C_phi; flight index of every piece."""

    def __init__(self, name, fid, rng, L, numer, cnt, typ, m_psi, min_flights=cm.MIN_FLIGHTS):
        sub = selection.in_subset(rng, name)
        K = np.array([rm.TYPE_K[t] for t in typ[sub]]) if sub.any() else np.zeros(0, int)
        self.name, self.m_psi = name, m_psi
        self.classes = []
        keep = np.zeros(len(L), bool)
        spec = []
        for a, b in cm.CLASSES_KM:
            sel = sub & (L >= a * 1e3) & (L < b * 1e3)
            if np.unique(fid[sel]).size >= min_flights:
                spec.append((a, b, sel))
                keep |= sel
        self.flights, inv_all = np.unique(fid[keep], return_inverse=True)
        pos = np.full(len(L), -1)
        pos[keep] = inv_all
        for a, b, sel in spec:
            lags = np.flatnonzero(U_M <= a * 1e3)
            u = U_M[lags]
            cn = cnt[sel][:, lags]
            reach = (cn > 0) & (u[None, :] <= L[sel][:, None])
            Ks = np.array([rm.TYPE_K[t] for t in typ[sel]])
            self.classes.append(dict(key=f"{a}-{b}", a_m=a * 1e3, lags=lags, u=u, numer=numer[sel][:, lags] * reach, cnt=(cn * reach).astype(float),
                                     L=L[sel], K=Ks, geo=rm.geometry(u, L[sel], Ks), flight=pos[sel], n_flights=int(np.unique(fid[sel]).size)))
        # pooled: all the pieces of the population at the lags of POOLED_KM
        ref = json.loads((MODEL_OUT / AUTOCORR[name] / "autocorr.json").read_text())["route"]
        u_ref = np.array(ref["u_m"])
        self.pooled_u = np.array([u_ref[np.argmin(np.abs(np.log(u_ref / (q * 1e3))))] for q in POOLED_KM])
        j = np.array([int(np.argmin(np.abs(U_M - x))) for x in self.pooled_u])
        assert np.allclose(U_M[j], self.pooled_u)
        Ls, Kall = L[sub], K
        ok = (cnt[sub][:, j] > 0) & (Ls[:, None] >= self.pooled_u[None, :] / ac.SUPPORT)
        self.pooled_ok, self.pooled_L, self.pooled_K = ok, Ls, Kall
        self.pooled_geo = rm.geometry(self.pooled_u, Ls, Kall)
        k = np.array([int(np.argmin(np.abs(np.array(ref["u_m"]) - x))) for x in self.pooled_u])
        self.pooled_data = {"u_m": self.pooled_u.tolist(), "value": np.array(ref["C"]["route"]["value"])[k].tolist(),
                            "band": np.array(ref["C"]["route"]["band"])[:, k].tolist() if "band" in ref["C"]["route"] else None}

    def multiplicity(self, rng=None):
        """Flight multiplicities (all ones, or one flight bootstrap draw)."""
        n = len(self.flights)
        return np.ones(n) if rng is None else np.bincount(rng.integers(0, n, n), minlength=n).astype(float)

    def data(self, mult):
        """C(u) of each class for the flight multiplicities `mult`."""
        out = []
        for c in self.classes:
            m = mult[c["flight"]]
            out.append((m @ c["numer"]) / np.maximum(m @ c["cnt"], 1e-300))
        return out

    def weights(self, mult):
        return [mult[c["flight"]][:, None] * c["cnt"] for c in self.classes]

    def model(self, par, w):
        return [rm.cohort_model(c["u"], par["kappa"], par["ell_d"], par["c"], par["p"], self.m_psi, par["a"], c["geo"], c["L"], wc)
                for c, wc in zip(self.classes, w)]

    def pooled(self, par):
        """Model pooled C at POOLED_KM: the mean over the pieces entering each lag of C_delta * C_phi."""
        cphi = rm.c_phi(self.pooled_u, self.pooled_L, None, par["c"], par["p"], self.m_psi, par["a"], geo=self.pooled_geo)
        cd = rm.c_delta(self.pooled_u, par["kappa"], par["ell_d"])
        return (cd * (cphi * self.pooled_ok).sum(0) / self.pooled_ok.sum(0)).tolist()


# ---- fits -------------------------------------------------------------------------------------------------------------------------

def unpack(x, free, fixed):
    par = dict(fixed)
    for name, v in zip(free, x):
        par[name] = float(np.exp(v)) if name != "p" else float(v)
    return par


def sse(pop, par, data, w):
    r = np.concatenate([m - d for m, d in zip(pop.model(par, w), data)])
    return float(r @ r)


def fit(pop, mult, free=NAMES, fixed=None, starts=STARTS):
    """Least squares of the cohort C of all the classes; returns the best (par, sse, number of points) over the starts."""
    fixed = dict(fixed or {})
    data, w = pop.data(mult), pop.weights(mult)
    dflat = np.concatenate(data)

    def resid(x):
        par = unpack(x, free, fixed)
        return np.concatenate(pop.model(par, w)) - dflat

    lo = np.array([np.log(BOUNDS[n][0]) if n != "p" else BOUNDS[n][0] for n in free])
    hi = np.array([np.log(BOUNDS[n][1]) if n != "p" else BOUNDS[n][1] for n in free])
    best = None
    for s in starts:
        x0 = np.clip(np.array([np.log(s[n]) if n != "p" else s[n] for n in free]), lo + 1e-9, hi - 1e-9)
        r = least_squares(resid, x0, bounds=(lo, hi), x_scale=1.0, diff_step=1e-4, ftol=1e-7, xtol=1e-7, max_nfev=80)
        if best is None or r.cost < best.cost:
            best = r
    return unpack(best.x, free, fixed), 2 * best.cost, len(dflat)


def fit_kappa_class(pop, i, par, mult):
    """kappa of the class i alone with (ell_d, c, p, a) fixed at `par` (C_phi does not depend on kappa: computed once)."""
    c = pop.classes[i]
    m = mult[c["flight"]]
    d = (m @ c["numer"]) / np.maximum(m @ c["cnt"], 1e-300)
    w = m[:, None] * c["cnt"]
    phi = (w * rm.c_phi(c["u"], c["L"], None, par["c"], par["p"], pop.m_psi, par["a"], geo=c["geo"])).sum(0) / np.maximum(w.sum(0), 1e-300)

    def f(lk):
        r = rm.c_delta(c["u"], np.exp(lk), par["ell_d"]) * phi - d
        return float(r @ r)

    r = minimize_scalar(f, bounds=tuple(np.log(BOUNDS["kappa"])), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))


_POP = {}


def boot_one(seed):
    pop = _POP["pop"]
    mult = pop.multiplicity(np.random.default_rng(seed))
    par, cost, _ = fit(pop, mult, starts=(_POP["start"],))
    return {"par": par, "pooled": pop.pooled(par), "kappa_class": [fit_kappa_class(pop, i, par, mult) for i in range(len(pop.classes))]}


def band(x):
    x = np.asarray(x, float)
    return [float(np.percentile(x, 5)), float(np.percentile(x, 95))]


def analyse(pop, n_boot, workers):
    t0 = time.time()
    one = pop.multiplicity()
    w1, d1 = pop.weights(one), pop.data(one)
    par, cost, npts = fit(pop, one)
    nested = {}
    for tag, free, fixed in (("p0", ("kappa", "ell_d", "c", "a"), {"p": 0.0}), ("no_wander", ("kappa", "ell_d", "p", "a"), {"c": np.inf}),
                             ("equal_legs", ("kappa", "ell_d", "c", "p"), {"a": EQUAL_LEGS_A})):
        pr, cs, _ = fit(pop, one, free, fixed, starts=(par, STARTS[0], STARTS[1]))
        nested[tag] = {"par": {k: (None if np.isinf(v) else v) for k, v in pr.items()}, "sse": cs, "rms": float(np.sqrt(cs / npts)),
                       "sse_ratio": cs / cost, "delta_sse": cs - cost}
    kc = [fit_kappa_class(pop, i, par, one) for i in range(len(pop.classes))]
    sse_k = float(sum(np.sum((rm.cohort_model(c["u"], k, par["ell_d"], par["c"], par["p"], pop.m_psi, par["a"], c["geo"], c["L"], wc) - d) ** 2)
                      for c, k, wc, d in zip(pop.classes, kc, w1, d1)))
    mod = pop.model(par, w1)
    classes = {}
    for c, m, d in zip(pop.classes, mod, d1):
        classes[c["key"]] = {"flights": c["n_flights"], "pieces": int(len(c["L"])), "l_mean_m": float(c["L"].mean()), "u_m": c["u"].tolist(),
                             "C_data": d.tolist(), "C_model": m.tolist(), "max_abs_misfit": float(np.abs(m - d).max()),
                             "rms_misfit": float(np.sqrt(np.mean((m - d) ** 2)))}
    print(f"{pop.name}: fit {({k: round(v, 4) for k, v in par.items()})} sse {cost:.4g} ({npts} points) in {time.time() - t0:.0f} s; bootstrap {n_boot} ...", flush=True)
    _POP["pop"], _POP["start"] = pop, par
    seeds = [SEED + i for i in range(n_boot)]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            draws = pool.map(boot_one, seeds, chunksize=2)
    else:
        draws = [boot_one(s) for s in seeds]
    res = {n: {"value": par[n], "band": band([d["par"][n] for d in draws])} for n in NAMES}
    res["A2"] = {"value": rm.a_squared(par["kappa"]), "band": band([rm.a_squared(d["par"]["kappa"]) for d in draws])}
    pooled = pop.pooled(par)
    pooled_boot = np.array([d["pooled"] for d in draws])
    return {"params": res, "sse": cost, "n_points": npts, "rms": float(np.sqrt(cost / npts)), "classes": classes, "nested": nested,
            "kappa_per_class": {"values": dict(zip(classes, kc)), "bands": {k: band([d["kappa_class"][i] for d in draws]) for i, k in enumerate(classes)},
                                "l_mean_m": {k: v["l_mean_m"] for k, v in classes.items()}, "sse": sse_k, "sse_ratio": sse_k / cost,
                                "delta_sse": sse_k - cost},
            "pooled": {"u_m": pop.pooled_u.tolist(), "pieces_entering": pop.pooled_ok.sum(0).tolist(), "model": pooled,
                       "model_band": [band(pooled_boot[:, j]) for j in range(pooled_boot.shape[1])], "data": pop.pooled_data["value"],
                       "data_band": pop.pooled_data["band"]},
            "n_boot": n_boot, "seconds": time.time() - t0}


# ---- driver -----------------------------------------------------------------------------------------------------------------------

def update_fits(key, value, path=OUT / "fits.json"):
    """Set one section of out/fits.json (route, clock, ...), keeping the others."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur[key] = value
    path.write_text(json.dumps(cur, indent=1))


def run(pops, n_boot, workers, m_psi_override=None):
    m_psi, source = load_m_psi(override=m_psi_override)
    git = os.popen(f"git -C {HERE.parents[3] / 'xc-dynamics'} rev-parse --short HEAD").read().strip()
    out = {"m_psi": m_psi, "m_psi_source": source, "xc_dynamics_commit": git, "n_boot": n_boot,
           "bounds": BOUNDS, "classes_km": cm.CLASSES_KM, "min_flights": cm.MIN_FLIGHTS, "nmax": rm.NMAX,
           "weights": "one weight per (class, lag), all cache lags u <= class lower edge (log-spaced, 15 per decade); C_model weighted by pair counts",
           "populations": {}}
    prev = json.loads((OUT / "fits.json").read_text()).get("route", {}).get("populations", {}) if (OUT / "fits.json").exists() else {}
    for mode in ("lowland", "mountain"):
        todo = [p for p in pops if cm.POPULATIONS[p] == mode]
        if not todo:
            continue
        fid, rng, L, numer, cnt = cm.load(cm.CACHES[mode])
        typ = flight_types(fid)
        built = [Population(name, fid, rng, L, numer, cnt, typ, m_psi) for name in todo]
        del fid, rng, L, numer, cnt, typ  # why: the workers are forked; the big cache arrays must be gone first (RAM budget)
        gc.collect()
        for pop in built:
            name = pop.name
            out["populations"][name] = analyse(pop, n_boot, workers)
            p = out["populations"][name]["params"]
            print(name, {k: round(v["value"], 3) for k, v in p.items()}, flush=True)
            update_fits("route", dict(out, populations={**prev, **out["populations"]}))
    return out


COLORS = {"plain": "#2ca02c", "hill": "#7fbf3f", "alps": "#1f77b4", "pyrenees": "#d62728"}


def figure(route, path=OUT / "fit_C.pdf"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyses.motion import figstyle as fs
    fs.apply()
    pops = [p for p in POPS if p in route["populations"]]
    fig, axes = plt.subplots(1, len(pops), figsize=(fs.TEXT_WIDTH_IN, 2.3), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), pops):
        r = route["populations"][name]
        for (key, c), g in zip(r["classes"].items(), cm.CLASS_COLOR):
            u = np.array(c["u_m"]) / 1e3
            ax.plot(u, c["C_data"], color=g, lw=fs.LW, label=f"L {key} km")
            ax.plot(u, c["C_model"], color=COLORS[name], lw=fs.LW, ls="--")
        p = r["params"]
        ax.set_title(f"{cm.POP_TITLE[name]}: $\\kappa$={p['kappa']['value']:.3g}, $\\ell_d$={p['ell_d']['value']:.0f} m,\nc={p['c']['value']:.3g}, p={p['p']['value']:.2f}, a={p['a']['value']:.2g}", fontsize=6)
        ax.set_xscale("log")
        ax.set_xlim(0.01, 320)
        ax.set_ylim(-0.4, 1.02)
        ax.axhline(0, color="k", lw=0.3)
        ax.set_xlabel("u (km)")
        ax.legend(fontsize=5, frameon=False, loc="lower left")
    np.atleast_1d(axes)[0].set_ylabel("C(u): grey data, colour dashed model")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pops", nargs="+", default=list(POPS), choices=POPS)
    p.add_argument("--boot", type=int, default=N_BOOT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--m-psi", type=float, default=None)
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    if not a.plot:
        run(a.pops, a.boot, a.workers, a.m_psi)
    figure(json.loads((OUT / "fits.json").read_text())["route"])
    print(OUT / "fits.json")


if __name__ == "__main__":
    main()
