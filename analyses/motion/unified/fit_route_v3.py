"""Round 3 of the route fit: the course belongs to the whole FLIGHT; the ablation ladder. Writes out/fits_v3.json (never fits.json / fits_v2.json).

Model (route_model.py, v3): K turn points of the declared type split the route of the flight (length L_F) in K + 1 legs with Dirichlet(a) fractions;
each is a turn-back with probability p (factor m_psi = E[cos psi] of the measured angle law, per crossed turn-back). A piece (route length L)
covers the flight fractions f0..f1 (out/piece_fractions.parquet) and sees only the turn points inside, at their arc positions within the piece:
C_phi = mean over the window start s in [f0, f1 - delta] (delta = (u / L)(f1 - f0)) of E[f^N], f = 1 - p + p m_psi. Wander exp(-u / (ell_0 + c L_F)),
detours kappa = kappa_0 (L_F / 40 km)^b (form B-ii of round 2 with the flight length), C = C_delta C_wander C_phi. Cohort data, classes (5-10 ... 160-320 km of
the PIECE length), lags, weights, pooled test: as fit_route_v2.py. Pieces are evaluated one by one (tables of the window statistics over the flight fraction, no
binning: the geometry of a piece is 4-dimensional).

Ladder (point fits, same data): M2 detours only (kappa_0, ell_d, b; C = C_delta), M3 + wander (ell_0, c; p = 0), M4 = full v3 (+ p, a), M4_b0 (M4 with b = 0).
M4 is the model bootstrapped (200 flight draws).

    common/memguard.sh 3 uv run python -m analyses.motion.unified.fit_route_v3 --ladder
    common/memguard.sh 3 uv run python -m analyses.motion.unified.fit_route_v3 --boot 200 --workers 3
    common/memguard.sh 1 uv run python -m analyses.motion.unified.fit_route_v3 --plot
"""

import os

for _v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gc
import glob
import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from analyses.motion.decomposition import selection
from analyses.motion.lowland import cohort_memory as cm
from analyses.motion.model import autocorr as ac
from analyses.motion.unified import fit_route as fr
from analyses.motion.unified import fit_route_v2 as f2
from analyses.motion.unified import route_model as rm

OUT = fr.OUT
FRACTIONS = OUT / "piece_fractions.parquet"
POPS = fr.POPS
U_M = cm.U_M
NAMES = f2.NAMES
LREF = f2.LREF
LADDER = {"M2": (["kappa", "ell_d", "b"], {"c": np.inf, "ell0": 0.0, "p": 0.0, "a": 1.0}),
          "M3": (["kappa", "ell_d", "b", "ell0", "c"], {"p": 0.0, "a": 1.0}),
          "M4": (["kappa", "ell_d", "b", "ell0", "c", "p", "a"], {}),
          "M4_b0": (["kappa", "ell_d", "ell0", "c", "p", "a"], {"b": 0.0})}


def load3(mode):
    """As cohort_memory.load plus the piece index: flight_id, piece, range label, L, direction sums and counts."""
    cols = ("flight_id", "piece", "range", "L", "dir_num", "dir_cnt")
    parts = [[np.load(f)[c] for c in cols] for f in sorted(glob.glob(str(cm.CACHES[mode] / "chunk_*.npz")))]
    fid, piece, rng, L, dn, dc = (np.concatenate(p) for p in zip(*parts))
    return fid, piece.astype(int), rng.astype(str), L, dn[:, 0, :], dc[:, 0, :]


class Population3:
    def __init__(self, name, fid, piece, rng, L, numer, cnt, frac, m_psi, min_flights=cm.MIN_FLIGHTS, classes_km=f2.CLASSES_KM):
        """frac: DataFrame indexed by (flight_id, piece) with K, L_F, f0, f1 (out/piece_fractions.parquet)."""
        self.name, self.m_psi = name, m_psi
        idx = frac.index.get_indexer(pd.MultiIndex.from_arrays([fid, piece]))
        has = idx >= 0
        take = lambda c: np.where(has, frac[c].to_numpy()[np.maximum(idx, 0)], np.nan)
        K, LF, f0, f1 = take("K").astype(float), take("L_F"), take("f0"), take("f1")
        sub = selection.in_subset(rng, name) & has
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
            Ls = L[sel]
            self.classes.append(dict(key=f"{a}-{b}", a_m=a * 1e3, lags=lags, u=u, numer=numer[sel][:, lags] * reach, cnt=(cn * reach).astype(float), L=Ls, LF=LF[sel],
                                     flight=pos[sel], geo=rm.geometry3(u, Ls, K[sel].astype(int), f0[sel], f1[sel]), l_mean=float(Ls.mean()),
                                     n_flights=int(np.unique(fid[sel]).size), pieces=int(len(Ls))))
        self.n_all = sum(len(c["L"]) for c in self.classes)
        self.LF_all = np.concatenate([c["LF"] for c in self.classes])
        self.slices = np.cumsum([0] + [len(c["L"]) for c in self.classes])
        ref = json.loads((fr.MODEL_OUT / fr.AUTOCORR[name] / "autocorr.json").read_text())["route"]
        u_ref = np.array(ref["u_m"])
        self.pooled_u = np.array([u_ref[np.argmin(np.abs(np.log(u_ref / (q * 1e3))))] for q in fr.POOLED_KM])
        j = np.array([int(np.argmin(np.abs(U_M - x))) for x in self.pooled_u])
        assert np.allclose(U_M[j], self.pooled_u)
        Ls = L[sub]
        ok = (cnt[sub][:, j] > 0) & (Ls[:, None] >= self.pooled_u[None, :] / ac.SUPPORT)
        self.pool = dict(LF=LF[sub], W=ok.astype(float), geo=rm.geometry3(self.pooled_u, Ls, K[sub].astype(int), f0[sub], f1[sub]), j=j, pieces_entering=ok.sum(0).tolist())
        k = np.array([int(np.argmin(np.abs(u_ref - x))) for x in self.pooled_u])
        c0 = ref["C"]["route"]
        self.pooled_data = {"u_m": self.pooled_u.tolist(), "value": np.array(c0["value"])[k].tolist(), "band": np.array(c0["band"])[:, k].tolist() if "band" in c0 else None}

    multiplicity = f2.Population.multiplicity
    data = f2.Population.data

    def weights(self, mult):
        return [mult[c["flight"]][:, None] * c["cnt"] for c in self.classes]

    @staticmethod
    def _curve_factors(par, u, LF, geo, m_psi, cd):
        wander = 1.0 if np.isinf(par["c"]) else np.exp(-u[None, :] / (par["ell0"] + par["c"] * LF[:, None]))
        return cd * wander * rm.c_phi3(geo, par["p"], m_psi, par["a"])

    def _cd_all(self, par, LF):
        if par["b"] == 0.0:
            return None
        return rm.c_delta_pieces(U_M, par["kappa"] * (LF / LREF) ** par["b"], par["ell_d"])

    def model(self, par, w):
        cd_all = self._cd_all(par, self.LF_all)
        base = rm.c_delta_fast(U_M, par["kappa"], par["ell_d"]) if cd_all is None else None
        out = []
        for i, (c, wc) in enumerate(zip(self.classes, w)):
            cd = base[c["lags"]][None, :] if cd_all is None else cd_all[self.slices[i]:self.slices[i + 1]][:, c["lags"]]
            out.append((wc * self._curve_factors(par, c["u"], c["LF"], c["geo"], self.m_psi, cd)).sum(0) / np.maximum(wc.sum(0), 1e-300))
        return out

    def pooled(self, par):
        p = self.pool
        if par["b"] == 0.0:
            cd = rm.c_delta_fast(U_M, par["kappa"], par["ell_d"])[p["j"]][None, :]
        else:
            cd = rm.c_delta_pieces(self.pooled_u, par["kappa"] * (p["LF"] / LREF) ** par["b"], par["ell_d"])
        f = self._curve_factors(par, self.pooled_u, p["LF"], p["geo"], self.m_psi, cd)
        return ((p["W"] * f).sum(0) / p["W"].sum(0)).tolist()


def cohort_minima(classes):
    out = {}
    for k, c in classes.items():
        d, m, u = np.array(c["C_data"]), np.array(c["C_model"]), np.array(c["u_m"])
        out[k] = {"data_min": float(d.min()), "data_min_u_m": float(u[d.argmin()]), "model_min": float(m.min()), "model_min_u_m": float(u[m.argmin()])}
    return out


def summarise(pop, par, cost, npts, w, d):
    mod = pop.model(par, w)
    classes = {c["key"]: {"flights": c["n_flights"], "pieces": c["pieces"], "l_mean_m": c["l_mean"], "u_m": c["u"].tolist(), "C_data": x.tolist(), "C_model": m.tolist(),
                          "max_abs_misfit": float(np.abs(m - x).max()), "rms_misfit": float(np.sqrt(np.mean((m - x) ** 2)))} for c, m, x in zip(pop.classes, mod, d)}
    return {"par": {k: (None if np.isinf(v) else v) for k, v in par.items()}, "sse": cost, "rms": float(np.sqrt(cost / npts)), "n_points": npts,
            "pooled_model": pop.pooled(par), "max_abs_misfit": {k: v["max_abs_misfit"] for k, v in classes.items()},
            "cohort_minima": {k: v for k, v in cohort_minima(classes).items() if k in ("80-160", "160-320")}}, classes


def v2_start(name):
    path = OUT / "fits_v2.json"
    p = json.loads(path.read_text())["route"]["populations"][name]["params"]
    return {k: p[k]["value"] for k in NAMES if k in p}


def starts_for(name):
    v2 = v2_start(name)
    return [{**f2.default_starts()[0], **v2, "p": 0.3, "a": 1.0}, {**f2.default_starts()[1], **v2, "p": 0.8, "a": 0.3}, {**f2.default_starts()[0], "kappa": 4.0, "ell_d": 300.0, "p": 0.0}]


def ladder(pop):
    one = pop.multiplicity()
    w, d = pop.weights(one), pop.data(one)
    res, par_of = {}, {}
    for name in ("M3", "M4", "M2", "M4_b0"):
        free, fixed = LADDER[name]
        t0 = time.time()
        st = starts_for(pop.name)
        if name == "M4":  # M3 is nested in M4: start from it with a turn-back on
            m3 = par_of["M3"]
            st = [{**m3, "p": 1e-3, "a": 1.0}, {**m3, "p": 0.3, "a": 1.0}, {**m3, "p": 0.8, "a": 0.3}, {**m3, "p": 0.5, "a": 5.0}] + st
        elif name == "M4_b0":
            st = [{**par_of["M4"], "b": 0.0}, {**par_of["M3"], "b": 0.0, "p": 0.3, "a": 1.0}] + st[:1]
        elif name == "M2":
            st = [{**par_of["M3"]}] + st[:1]
        par, cost, npts = f2.fit(pop, one, free, fixed, st)
        r, classes = summarise(pop, par, cost, npts, w, d)
        res[name], par_of[name] = r, par
        if name == "M4":
            res["_classes"] = classes
        print(pop.name, name, f"sse {cost:.4f}", {k: round(float(v), 3) for k, v in par.items() if k in free}, f"{time.time() - t0:.0f} s", flush=True)
    return res


_POP = {}


def boot_one(seed):
    pop, start = _POP["pop"], _POP["start"]
    mult = pop.multiplicity(np.random.default_rng(seed))
    par, cost, _ = f2.fit(pop, mult, LADDER["M4"][0], {}, [start])
    return {"par": par, "pooled": pop.pooled(par)}


def bootstrap(pop, par, n_boot, workers):
    _POP.update(pop=pop, start=par)
    seeds = [fr.SEED + i for i in range(n_boot)]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            return pool.map(boot_one, seeds, chunksize=2)
    return [boot_one(s) for s in seeds]


def load_fractions():
    df = pd.read_parquet(FRACTIONS)
    return df.drop_duplicates(["flight_id", "piece"]).set_index(["flight_id", "piece"]).sort_index()


def run(pops, n_boot, workers, m_psi, source, do_ladder=True):
    git = os.popen(f"git -C {fr.HERE.parents[3] / 'xc-dynamics'} rev-parse --short HEAD").read().strip()
    frac = load_fractions()
    v2 = json.loads((OUT / "fits_v2.json").read_text())
    path = OUT / "fits_v3.json"
    cur = json.loads(path.read_text()) if path.exists() else {"ladder": {}, "route": {"populations": {}}}
    out = {"m_psi": m_psi, "m_psi_source": source, "xc_dynamics_commit": git, "n_boot": n_boot, "bounds": f2.BOUNDS, "classes_km": f2.CLASSES_KM, "min_flights": cm.MIN_FLIGHTS,
           "model": "course of the flight (Dirichlet(a) legs of L_F), kappa = kappa_0 (L_F / 40 km)^b, ell_phi = ell_0 + c L_F; pieces see the turn points inside [f0, f1]",
           "fractions": str(FRACTIONS), "populations": cur["route"].get("populations", {})}
    lad = cur["ladder"]
    for mode in ("lowland", "mountain"):
        todo = [p for p in pops if cm.POPULATIONS[p] == mode]
        if not todo:
            continue
        fid, piece, rng, L, numer, cnt = load3(mode)
        built = [Population3(n, fid, piece, rng, L, numer, cnt, frac, m_psi) for n in todo]
        del fid, piece, rng, L, numer, cnt
        gc.collect()
        for pop in built:
            t0 = time.time()
            r = ladder(pop)
            classes = r.pop("_classes")
            for name, x in r.items():
                lad.setdefault(name, {})[pop.name] = x
            v2p = v2["route"]["populations"][pop.name]
            par = {**{k: None for k in NAMES}, **{k: v for k, v in r["M4"]["par"].items()}}
            par = {k: (np.inf if v is None else v) for k, v in par.items()}
            if n_boot:
                print(pop.name, "bootstrap", n_boot, flush=True)
                draws = bootstrap(pop, par, n_boot, workers)
                res = {n: {"value": par[n], "band": f2.band([x["par"][n] for x in draws])} for n in NAMES}
                res["A2"] = {"value": rm.a_squared(par["kappa"]), "band": f2.band([rm.a_squared(x["par"]["kappa"]) for x in draws])}
                pb = np.array([x["pooled"] for x in draws])
                pooled = pop.pooled(par)
                out["populations"][pop.name] = {
                    "params": res, "sse": r["M4"]["sse"], "rms": r["M4"]["rms"], "n_points": r["M4"]["n_points"], "classes": classes,
                    "sse_v2_B-ii": v2p["sse"], "sse_ratio_to_v2": r["M4"]["sse"] / v2p["sse"],
                    "nested": {"p0": {"sse": r["M3"]["sse"], "sse_ratio": r["M3"]["sse"] / r["M4"]["sse"]}, "b0": {"sse": r["M4_b0"]["sse"], "sse_ratio": r["M4_b0"]["sse"] / r["M4"]["sse"]}},
                    "pooled": {"u_m": pop.pooled_u.tolist(), "pieces_entering": pop.pool["pieces_entering"], "model": pooled, "model_band": [f2.band(pb[:, j]) for j in range(pb.shape[1])],
                               "data": pop.pooled_data["value"], "data_band": pop.pooled_data["band"]},
                    "cohort_minima": cohort_minima({k: v for k, v in classes.items() if k in ("80-160", "160-320")}), "n_boot": n_boot, "seconds": time.time() - t0}
            lad_pop_data = {n: {p: {k: x for k, x in lad[n][p].items()} for p in lad[n]} for n in lad}
            path.write_text(json.dumps({"route": out, "ladder": lad_pop_data, "pooled_data": {pop.name: pop.pooled_data}, "clock": v2.get("clock", {})}, indent=1))
    return out


def figure(route, path=OUT / "fit_C_v3.pdf"):
    f2.figure({**route, "chosen_variant": "v3"}, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ladder", action="store_true", help="the ladder only (no bootstrap)")
    p.add_argument("--boot", type=int, default=0)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--pops", nargs="+", default=list(POPS), choices=POPS)
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    m_psi, source = fr.load_m_psi()
    if a.ladder or a.boot:
        run(a.pops, a.boot, a.workers, m_psi, source)
    if a.plot or a.boot:
        figure(json.loads((OUT / "fits_v3.json").read_text())["route"])


if __name__ == "__main__":
    main()
