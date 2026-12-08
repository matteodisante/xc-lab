"""Round 2 of the route fit: short classes and L-dependences. Writes out/variants_v2.json and out/fits_v2.json (never out/fits.json).

Classes: 5-10, 10-20 km added to fit_route.py's 20-40, 40-80, 80-160, 160-320 km (kept with >= 100 flights, lags u <= lower edge).
Variants of the course wander length ell_phi (C factor exp(-u / ell_phi)): A: ell_phi = c L; B: ell_phi = ell_0 + c L (ell_0 in [0.1, 500] km);
C: ell_phi = ell_0. And of kappa: i: constant; ii: kappa = kappa_0 (L / 40 km)^b, b in [-1, 2] (kappa_0 = `kappa` in the output; per piece, pieces
binned by (type, 0.5% of L) for the model side: the data side stays per piece). Six combinations, point fits only (`--variants`); then ONE form for
all populations is chosen by the simplicity rule (fewest free parameters among those within 10% of the best cost in every population; ties by the order
in ORDER) and bootstrapped (`--final`, 200 flight draws). The other ingredients, data, weights, m_psi, the pooled test: as fit_route.py.

    common/memguard.sh 3 uv run python -m analyses.motion.unified.fit_route_v2 --variants
    common/memguard.sh 3 uv run python -m analyses.motion.unified.fit_route_v2 --final [--boot 200] [--workers 3]
    common/memguard.sh 1 uv run python -m analyses.motion.unified.fit_route_v2 --plot
"""

import os

for _v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gc
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

from analyses.motion.decomposition import selection
from analyses.motion.lowland import cohort_memory as cm
from analyses.motion.model import autocorr as ac
from analyses.motion.model.turnback_facts import flight_types
from analyses.motion.unified import fit_route as fr
from analyses.motion.unified import route_model as rm

OUT = fr.OUT
CLASSES_KM = ((5, 10), (10, 20)) + cm.CLASSES_KM
POPS = fr.POPS
U_M = cm.U_M
NAMES = ("kappa", "ell_d", "c", "ell0", "p", "a", "b")
BOUNDS = {**fr.BOUNDS, "ell0": (100.0, 5e5), "b": (-1.0, 2.0)}  # ell0 in m
LOG = ("kappa", "ell_d", "c", "ell0", "a")
VARIANTS = tuple((w, k) for w in "ABC" for k in ("i", "ii"))
ORDER = (("C", "i"), ("A", "i"), ("B", "i"), ("C", "ii"), ("A", "ii"), ("B", "ii"))  # simplest first: free parameters, then fewer L-dependences
LREF = 4e4  # m; kappa_0 is kappa at L = 40 km
BIN = 1.005  # model-side bins of L
TOL = 1.10


def free_names(variant):
    w, k = variant
    return ["kappa", "ell_d", "p", "a"] + (["c"] if w in "AB" else []) + (["ell0"] if w in "BC" else []) + (["b"] if k == "ii" else [])


def fixed_of(variant):
    w, k = variant
    return {**({"ell0": 0.0} if w == "A" else {}), **({"c": 0.0} if w == "C" else {}), **({"b": 0.0} if k == "i" else {})}


def vname(variant):
    return f"{variant[0]}-{variant[1]}"


# ---- data of a population ---------------------------------------------------------------------------------------------------------

def bins_of(L, K):
    """Bin index of each piece by (type, 0.5% of L), the bins' mean L and K."""
    key = K * 100000 + np.floor(np.log(L / 1000.0) / np.log(BIN)).astype(int)
    u, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv)
    Lb = np.bincount(inv, weights=L) / n
    Kb = np.zeros(len(u), int)
    Kb[inv] = K
    return inv, Lb, Kb


class Population:
    def __init__(self, name, fid, rng, L, numer, cnt, typ, m_psi, min_flights=cm.MIN_FLIGHTS, classes_km=CLASSES_KM):
        sub = selection.in_subset(rng, name)
        self.name, self.m_psi = name, m_psi
        Kall = np.array([rm.TYPE_K[t] for t in typ])
        spec, keep = [], np.zeros(len(L), bool)
        for a, b in classes_km:
            sel = sub & (L >= a * 1e3) & (L < b * 1e3)
            if np.unique(fid[sel]).size >= min_flights:
                spec.append((a, b, sel))
                keep |= sel
        self.flights, inv_all = np.unique(fid[keep], return_inverse=True)
        pos = np.full(len(L), -1)
        pos[keep] = inv_all
        self.classes = []
        for a, b, sel in spec:
            lags = np.flatnonzero(U_M <= a * 1e3)
            u = U_M[lags]
            cn = cnt[sel][:, lags]
            reach = (cn > 0) & (u[None, :] <= L[sel][:, None])
            Ls, Ks = L[sel], Kall[sel]
            inv, Lb, Kb = bins_of(Ls, Ks)
            S = csr_matrix((np.ones(len(Ls)), (inv, np.arange(len(Ls)))), shape=(len(Lb), len(Ls)))
            self.classes.append(dict(key=f"{a}-{b}", a_m=a * 1e3, lags=lags, u=u, numer=numer[sel][:, lags] * reach, cnt=(cn * reach).astype(float),
                                     L=Ls, flight=pos[sel], S=S, Lb=Lb, Kb=Kb, geo=rm.geometry(u, Lb, Kb), l_mean=float(Ls.mean()),
                                     n_flights=int(np.unique(fid[sel]).size), pieces=int(len(Ls))))
        ref = json.loads((fr.MODEL_OUT / fr.AUTOCORR[name] / "autocorr.json").read_text())["route"]
        u_ref = np.array(ref["u_m"])
        self.pooled_u = np.array([u_ref[np.argmin(np.abs(np.log(u_ref / (q * 1e3))))] for q in fr.POOLED_KM])
        j = np.array([int(np.argmin(np.abs(U_M - x))) for x in self.pooled_u])
        assert np.allclose(U_M[j], self.pooled_u)
        Ls, Ks = L[sub], Kall[sub]
        ok = (cnt[sub][:, j] > 0) & (Ls[:, None] >= self.pooled_u[None, :] / ac.SUPPORT)
        inv, Lb, Kb = bins_of(Ls, Ks)
        W = np.stack([np.bincount(inv, weights=ok[:, i], minlength=len(Lb)) for i in range(ok.shape[1])], 1)
        self.pool = dict(Lb=Lb, Kb=Kb, W=W, geo=rm.geometry(self.pooled_u, Lb, Kb), pieces_entering=ok.sum(0).tolist())
        k = np.array([int(np.argmin(np.abs(u_ref - x))) for x in self.pooled_u])
        c0 = ref["C"]["route"]
        self.pooled_data = {"u_m": self.pooled_u.tolist(), "value": np.array(c0["value"])[k].tolist(),
                            "band": np.array(c0["band"])[:, k].tolist() if "band" in c0 else None}

    def multiplicity(self, rng=None):
        n = len(self.flights)
        return np.ones(n) if rng is None else np.bincount(rng.integers(0, n, n), minlength=n).astype(float)

    def data(self, mult):
        return [(mult[c["flight"]] @ c["numer"]) / np.maximum(mult[c["flight"]] @ c["cnt"], 1e-300) for c in self.classes]

    def weights(self, mult):
        """Pair-count weights per model bin: (B, nu) per class, S @ (multiplicity x counts)."""
        return [c["S"] @ (mult[c["flight"]][:, None] * c["cnt"]) for c in self.classes]

    def _cd(self, par, Lb, lags):
        kap = par["kappa"] * (Lb / LREF) ** par["b"]
        if par["b"] == 0.0:
            return rm.c_delta_fast(U_M, par["kappa"], par["ell_d"])[lags][None, :]
        return rm.c_delta_pieces(U_M, kap, par["ell_d"])[:, lags]

    def _curve(self, par, Lb, Kb, u, geo, W, lags):
        cphi = rm.c_phi(u, Lb, Kb, par["c"], par["p"], self.m_psi, par["a"], geo=geo, ell0=par["ell0"])
        return (W * self._cd(par, Lb, lags) * cphi).sum(0) / np.maximum(W.sum(0), 1e-300)

    def model(self, par, w):
        return [self._curve(par, c["Lb"], c["Kb"], c["u"], c["geo"], wc, c["lags"]) for c, wc in zip(self.classes, w)]

    def pooled(self, par):
        p = self.pool
        j = np.array([int(np.argmin(np.abs(U_M - x))) for x in self.pooled_u])
        return self._curve(par, p["Lb"], p["Kb"], self.pooled_u, p["geo"], p["W"], j).tolist()


# ---- fits -------------------------------------------------------------------------------------------------------------------------

def unpack(x, free, fixed):
    par = dict(fixed)
    for n, v in zip(free, x):
        par[n] = float(np.exp(v)) if n in LOG else float(v)
    return par


def fit(pop, mult, free, fixed, starts):
    data, w = pop.data(mult), pop.weights(mult)
    dflat = np.concatenate(data)

    def resid(x):
        return np.concatenate(pop.model(unpack(x, free, fixed), w)) - dflat

    lo = np.array([np.log(BOUNDS[n][0]) if n in LOG else BOUNDS[n][0] for n in free])
    hi = np.array([np.log(BOUNDS[n][1]) if n in LOG else BOUNDS[n][1] for n in free])
    best = None
    for s in starts:
        x0 = np.clip(np.array([np.log(s[n]) if n in LOG else s[n] for n in free]), lo + 1e-9, hi - 1e-9)
        r = least_squares(resid, x0, bounds=(lo, hi), diff_step=1e-4, ftol=1e-7, xtol=1e-7, max_nfev=80)
        if best is None or r.cost < best.cost:
            best = r
    return unpack(best.x, free, fixed), 2 * best.cost, len(dflat)


def default_starts(v1=None):
    base = [{"kappa": 5, "ell_d": 150, "c": 0.5, "p": 0.3, "a": 1.0}, {"kappa": 30, "ell_d": 800, "c": 5, "p": 0.7, "a": 5.0}]
    if v1:
        base = [dict(v1)] + base
    return [{**s, "ell0": 3e4, "b": 0.3 if i else 0.0} for i, s in enumerate(base)]


def summarise(pop, par, cost, npts, w, d):
    mod = pop.model(par, w)
    return {"par": {k: (None if np.isinf(v) else v) for k, v in par.items()}, "sse": cost, "rms": float(np.sqrt(cost / npts)),
            "max_abs_misfit": {c["key"]: float(np.abs(m - x).max()) for c, m, x in zip(pop.classes, mod, d)},
            "pooled_model": pop.pooled(par)}


def v1_start(name):
    path = OUT / "fits.json"
    if not path.exists():
        return None
    p = json.loads(path.read_text())["route"]["populations"].get(name)
    return {k: p["params"][k]["value"] for k in ("kappa", "ell_d", "c", "p", "a")} if p else None


def run_variants(pops, m_psi):
    res = {}
    for mode in ("lowland", "mountain"):
        todo = [p for p in pops if cm.POPULATIONS[p] == mode]
        if not todo:
            continue
        fid, rng, L, numer, cnt = cm.load(cm.CACHES[mode])
        typ = flight_types(fid)
        built = [Population(n, fid, rng, L, numer, cnt, typ, m_psi) for n in todo]
        del fid, rng, L, numer, cnt, typ
        gc.collect()
        for pop in built:
            one = pop.multiplicity()
            w, d = pop.weights(one), pop.data(one)
            r = {"classes": {c["key"]: {"flights": c["n_flights"], "pieces": c["pieces"], "l_mean_m": c["l_mean"]} for c in pop.classes},
                 "pooled_data": pop.pooled_data, "variants": {}}
            for v in VARIANTS:
                t0 = time.time()
                par, cost, npts = fit(pop, one, free_names(v), fixed_of(v), default_starts(v1_start(pop.name)))
                r["variants"][vname(v)] = {**summarise(pop, par, cost, npts, w, d), "n_free": len(free_names(v)), "n_points": npts}
                print(pop.name, vname(v), f"sse {cost:.4f} rms {np.sqrt(cost / npts):.4f}", {k: round(x, 3) for k, x in par.items() if k in free_names(v)},
                      f"{time.time() - t0:.0f} s", flush=True)
            res[pop.name] = r
            (OUT / "variants_v2.json").write_text(json.dumps({"m_psi": m_psi, "populations": {**json.loads((OUT / "variants_v2.json").read_text())["populations"], **res}
                                                              if (OUT / "variants_v2.json").exists() else res}, indent=1))
    return res


def choose(table):
    """table: {pop: {variant: sse}}. The first variant in ORDER (fewest parameters) within TOL of the best cost in every population."""
    ratio = {v: max(table[p][v] / min(table[p].values()) for p in table) for v in table[next(iter(table))]}
    for v in sorted(ORDER, key=lambda v: len(free_names(v))):
        if ratio[vname(v)] <= TOL:
            return v, ratio
    return None, ratio


# ---- bootstrap of the chosen form -------------------------------------------------------------------------------------------------

_POP = {}


def band(x):
    return [float(np.percentile(x, 5)), float(np.percentile(x, 95))]


def boot_one(seed):
    pop, v, start = _POP["pop"], _POP["v"], _POP["start"]
    mult = pop.multiplicity(np.random.default_rng(seed))
    par, cost, _ = fit(pop, mult, free_names(v), fixed_of(v), [start])
    return {"par": par, "pooled": pop.pooled(par)}


def analyse(pop, v, start, n_boot, workers):
    t0 = time.time()
    one = pop.multiplicity()
    w, d = pop.weights(one), pop.data(one)
    free, fixed = free_names(v), fixed_of(v)
    starts = default_starts(v1_start(pop.name))
    if start:
        starts = [{**default_starts()[0], **start}] + starts
    par, cost, npts = fit(pop, one, free, fixed, starts)
    nested = {}
    for tag, fr_, fx in (("p0", [n for n in free if n != "p"], {**fixed, "p": 0.0}), ("equal_legs", [n for n in free if n != "a"], {**fixed, "a": 1e4}),
                         ("no_wander", [n for n in free if n not in ("c", "ell0")], {**fixed, "c": np.inf, "ell0": 0.0})):
        pr, cs, _ = fit(pop, one, fr_, fx, [par] + starts[:1])
        nested[tag] = {"par": {k: (None if np.isinf(x) else x) for k, x in pr.items()}, "sse": cs, "rms": float(np.sqrt(cs / npts)),
                       "sse_ratio": cs / cost, "delta_sse": cs - cost}
    mod = pop.model(par, w)
    classes = {c["key"]: {"flights": c["n_flights"], "pieces": c["pieces"], "l_mean_m": c["l_mean"], "u_m": c["u"].tolist(), "C_data": x.tolist(), "C_model": m.tolist(),
                          "max_abs_misfit": float(np.abs(m - x).max()), "rms_misfit": float(np.sqrt(np.mean((m - x) ** 2)))}
               for c, m, x in zip(pop.classes, mod, d)}
    print(f"{pop.name}: {vname(v)} {({k: round(x, 4) for k, x in par.items()})} sse {cost:.4f} in {time.time() - t0:.0f} s; bootstrap {n_boot} ...", flush=True)
    _POP.update(pop=pop, v=v, start=par)
    seeds = [fr.SEED + i for i in range(n_boot)]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            draws = pool.map(boot_one, seeds, chunksize=2)
    else:
        draws = [boot_one(s) for s in seeds]
    names = [n for n in NAMES if n in free]
    res = {n: {"value": par[n], "band": band([x["par"][n] for x in draws])} for n in names}
    res["A2"] = {"value": rm.a_squared(par["kappa"]), "band": band([rm.a_squared(x["par"]["kappa"]) for x in draws])}
    pooled = pop.pooled(par)
    pb = np.array([x["pooled"] for x in draws])
    return {"params": res, "fixed": {k: x for k, x in fixed.items()}, "sse": cost, "n_points": npts, "rms": float(np.sqrt(cost / npts)), "classes": classes, "nested": nested,
            "pooled": {"u_m": pop.pooled_u.tolist(), "pieces_entering": pop.pool["pieces_entering"], "model": pooled, "model_band": [band(pb[:, j]) for j in range(pb.shape[1])],
                       "data": pop.pooled_data["value"], "data_band": pop.pooled_data["band"]}, "n_boot": n_boot, "seconds": time.time() - t0}


def run_final(pops, n_boot, workers, m_psi, source):
    var = json.loads((OUT / "variants_v2.json").read_text())["populations"]
    table = {p: {k: x["sse"] for k, x in var[p]["variants"].items()} for p in pops}
    v, ratio = choose(table)
    assert v is not None, ratio
    print("chosen", vname(v), {k: round(x, 3) for k, x in ratio.items()}, flush=True)
    git = os.popen(f"git -C {fr.HERE.parents[3] / 'xc-dynamics'} rev-parse --short HEAD").read().strip()
    fits1 = json.loads((OUT / "fits.json").read_text())  # read only
    out = {"m_psi": m_psi, "m_psi_source": source, "xc_dynamics_commit": git, "n_boot": n_boot, "bounds": BOUNDS, "classes_km": CLASSES_KM, "min_flights": cm.MIN_FLIGHTS,
           "nmax": rm.NMAX, "chosen_variant": vname(v), "chosen_wander": v[0], "chosen_kappa": v[1],
           "choice_rule": f"fewest free parameters among the variants within {TOL - 1:.0%} of the best cost in every population; ties by {[vname(x) for x in ORDER]}",
           "cost_ratio_to_best": {p: {k: x / min(table[p].values()) for k, x in table[p].items()} for p in table},
           "worst_ratio_over_populations": ratio, "variants": var, "populations": {}}
    for mode in ("lowland", "mountain"):
        todo = [p for p in pops if cm.POPULATIONS[p] == mode]
        if not todo:
            continue
        fid, rng, L, numer, cnt = cm.load(cm.CACHES[mode])
        typ = flight_types(fid)
        built = [Population(n, fid, rng, L, numer, cnt, typ, m_psi) for n in todo]
        del fid, rng, L, numer, cnt, typ
        gc.collect()
        for pop in built:
            out["populations"][pop.name] = analyse(pop, v, var[pop.name]["variants"][vname(v)]["par"], n_boot, workers)
            fits2 = dict(fits1.get("clock", {}))
            (OUT / "fits_v2.json").write_text(json.dumps({"route": out, "clock": fits2}, indent=1))
    return out


def figure(route, path=OUT / "fit_C_v2.pdf"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyses.motion import figstyle as fs
    fs.apply()
    pops = [p for p in POPS if p in route["populations"]]
    fig, axes = plt.subplots(1, len(pops), figsize=(fs.TEXT_WIDTH_IN, 2.4), sharey=True)
    greys = ["#D9D9D9", "#BDBDBD", "#969696", "#737373", "#525252", "#000000"]
    for ax, name in zip(np.atleast_1d(axes), pops):
        r = route["populations"][name]
        keys = list(r["classes"])
        for key, c in r["classes"].items():
            g = greys[[f"{a}-{b}" for a, b in CLASSES_KM].index(key)]
            u = np.array(c["u_m"]) / 1e3
            ax.plot(u, c["C_data"], color=g, lw=fs.LW, label=f"L {key} km")
            ax.plot(u, c["C_model"], color=fr.COLORS[name], lw=fs.LW, ls="--")
        p = r["params"]
        ax.set_title(f"{cm.POP_TITLE[name]} ({route['chosen_variant']}), kappa_0={p['kappa']['value']:.2f}, b={p['b']['value']:.2f}", fontsize=5.5)
        ax.set_xscale("log")
        ax.set_xlim(0.01, 320)
        ax.set_ylim(-0.4, 1.02)
        ax.axhline(0, color="k", lw=0.3)
        ax.set_xlabel("u (km)")
        ax.legend(fontsize=4.5, frameon=False, loc="lower left")
    np.atleast_1d(axes)[0].set_ylabel("C(u): grey data, colour dashed model")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", action="store_true")
    p.add_argument("--final", action="store_true")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--pops", nargs="+", default=list(POPS), choices=POPS)
    p.add_argument("--boot", type=int, default=fr.N_BOOT)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    m_psi, source = fr.load_m_psi()
    if a.variants:
        run_variants(a.pops, m_psi)
    if a.final:
        run_final(a.pops, a.boot, a.workers, m_psi, source)
    if a.plot or a.final:
        figure(json.loads((OUT / "fits_v2.json").read_text())["route"])


if __name__ == "__main__":
    main()
