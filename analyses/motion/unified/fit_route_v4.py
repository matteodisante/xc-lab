"""Round 4 of the route fit: the turn-back probability grows with the length of the flight, p = p(L_F) (ingredient M5 = M4 + p(L_F)). Writes out/fits_v4.json
and out/fit_C_v4.pdf (never fits_v3.json or older). Point fits only, alps and pyrenees (plain and hill have p = 0 in v3: p(L_F) changes nothing there).

Same data, classes, weights and m_psi as fit_route_v3.py (Population3); only the turn-back factor differs: each piece has its own f_i = 1 - p_i + p_i m_psi,
p_i = p(L_F of its flight), C_phi = sum_n f_i^n P_n with P_n the window statistics of route_model.c_phi3_stack (computed once per a, reused when only p changes).
Two forms of p:
  power:     p_i = min(1, p0 (L_F / 80 km)^g), free [kappa, ell_d, b, ell0, c, p0, g, a], p0 in [0, 1], g in [-2, 6]; starts: the v3 M4 point with g = 0, 1, 3
             (p0 = its p) and one with p0 = 0.3, g = 4;
  threshold: p_i = p_hi if L_F >= L* else 0, L* on {40, 60, 80, 100, 120, 160} km; at each L* the [kappa, ell_d, b, ell0, c, p_hi, a] are refitted from the v3 M4 point.
The parameter dicts are numeric; the form is told by the keys (p0, g) or (p_hi, L_star).

    common/memguard.sh 10 uv run python -m analyses.motion.unified.fit_route_v4 [--workers 7]
"""

import os

for _v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import contextlib
import json
import multiprocessing as mp
import time
from collections import OrderedDict

import numpy as np

from analyses.motion.lowland import cohort_memory as cm
from analyses.motion.unified import fit_route as fr
from analyses.motion.unified import fit_route_v2 as f2
from analyses.motion.unified import fit_route_v3 as f3
from analyses.motion.unified import route_model as rm

OUT = fr.OUT
PATH = OUT / "fits_v4.json"
POPS4 = ("alps", "pyrenees")
L_STAR_KM = (40, 60, 80, 100, 120, 160)
BOUNDS4 = {"p0": (0.0, 1.0), "g": (-2.0, 6.0), "p_hi": (0.0, 1.0)}
SHARED = ["kappa", "ell_d", "b", "ell0", "c"]
FREE = {"power": SHARED + ["p0", "g", "a"], "threshold": SHARED + ["p_hi", "a"]}
NOTE = ("p(L_F) only for alps and pyrenees: in plain and hill the v3 fit has p = 0 (no turn-backs), so p(L_F) changes nothing there and M5 is M4 "
        "(compare_ladder.py marks it as an alias).")


def form_of(par):
    return "power" if "p0" in par else "threshold"


def p_pieces(par, LF):
    f = form_of(par)
    return rm.p_of_LF(LF, {"form": f, **{k: par[k] for k in (("p0", "g") if f == "power" else ("p_hi", "L_star"))}})


class Population4(f3.Population3):
    """Population3 with one turn-back probability per piece (from its flight length)."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._stacks = OrderedDict()

    def stacks(self, a):
        """[stack of each class] + [stack of the pooled pieces] for the Dirichlet parameter a (the last 3 values of a are kept)."""
        key = float(a)
        if key not in self._stacks:
            self._stacks[key] = [rm.c_phi3_stack(c["geo"], key) for c in self.classes] + [rm.c_phi3_stack(self.pool["geo"], key)]
            while len(self._stacks) > 3:
                self._stacks.popitem(last=False)
        return self._stacks[key]

    def _factors(self, par, u, LF, geo, cd, stack):
        wander = np.exp(-u[None, :] / (par["ell0"] + par["c"] * LF[:, None]))
        return cd * wander * rm.c_phi3_pieces(geo, p_pieces(par, LF), self.m_psi, par["a"], stack=stack)

    def model(self, par, w):
        cd_all = self._cd_all(par, self.LF_all)
        base = rm.c_delta_fast(f3.U_M, par["kappa"], par["ell_d"]) if cd_all is None else None
        st = self.stacks(par["a"])
        out = []
        for i, (c, wc) in enumerate(zip(self.classes, w)):
            cd = base[c["lags"]][None, :] if cd_all is None else cd_all[self.slices[i]:self.slices[i + 1]][:, c["lags"]]
            out.append((wc * self._factors(par, c["u"], c["LF"], c["geo"], cd, st[i])).sum(0) / np.maximum(wc.sum(0), 1e-300))
        return out

    def pooled(self, par):
        p = self.pool
        if par["b"] == 0.0:
            cd = rm.c_delta_fast(f3.U_M, par["kappa"], par["ell_d"])[p["j"]][None, :]
        else:
            cd = rm.c_delta_pieces(self.pooled_u, par["kappa"] * (p["LF"] / f3.LREF) ** par["b"], par["ell_d"])
        f = self._factors(par, self.pooled_u, p["LF"], p["geo"], cd, self.stacks(par["a"])[-1])
        return ((p["W"] * f).sum(0) / p["W"].sum(0)).tolist()


@contextlib.contextmanager
def bounds_added():
    """f2.fit reads f2.BOUNDS: add the bounds of p0, g, p_hi for the duration of a fit."""
    f2.BOUNDS.update(BOUNDS4)
    try:
        yield
    finally:
        for k in BOUNDS4:
            f2.BOUNDS.pop(k, None)


def at_bound(par, free):
    """Names of the free parameters within 1% (of the range, 0.5% in log for the log-parameters) of a bound."""
    out = []
    for n in free:
        lo, hi = f2.BOUNDS.get(n, BOUNDS4.get(n))
        v = par[n]
        s = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if n in f2.LOG else (v - lo) / (hi - lo)
        if s < 0.01 or s > 0.99:
            out.append(n)
    return out


def fit_form(pop, form, start, fixed=None, extra_starts=()):
    """Point fit of one form from the v3 M4 point `start` (+ extra starts); returns (par, sse, n_points)."""
    one = pop.multiplicity()
    free = FREE[form]
    base = {k: start[k] for k in SHARED + ["a"]}
    if form == "power":
        starts = [{**base, "p0": start["p"], "g": g} for g in (0.0, 1.0, 3.0)] + [{**base, "p0": 0.3, "g": 4.0}]
    else:
        starts = [{**base, "p_hi": start["p"]}] + [{**base, "p_hi": 0.9}]
    with bounds_added():
        return f2.fit(pop, one, free, fixed or {}, [*extra_starts, *starts])


def block(pop, par, cost, npts, v3, w, d):
    """The result of one fit: summarise (as v3) plus ΔSSE vs v3 M4, the bound check, the mean p."""
    r, classes = f3.summarise(pop, par, cost, npts, w, d)
    r["dsse_vs_v3_M4"] = cost - v3["sse"]
    r["form"] = form_of(par)
    r["at_bound"] = at_bound(par, [k for k in par if k in f2.BOUNDS or k in BOUNDS4])
    r["mean_p_pieces"] = float(p_pieces(par, pop.LF_all).mean())
    r["pooled_data"] = pop.pooled_data["value"]
    return r, classes


_JOB = {}


def one_task(task):
    """One fit (a power fit, or a threshold fit at one L*) of the population in _JOB; returns (task, par, sse, n_points, seconds)."""
    form, ls = task
    t0 = time.time()
    par, cost, npts = fit_form(_JOB["pop"], form, _JOB["start"], fixed={"L_star": ls * 1e3} if ls is not None else None)
    return task, par, cost, npts, time.time() - t0


def run_pop(pop, v3, workers):
    """All fits of a population (power; threshold at each L*), `workers` at a time (forked: the data are shared)."""
    one = pop.multiplicity()
    w, d = pop.weights(one), pop.data(one)
    start = {k: (np.inf if v is None else v) for k, v in v3["par"].items()}
    _JOB.update(pop=pop, start=start)
    tasks = [("power", None)] + [("threshold", ls) for ls in L_STAR_KM]
    if workers > 1:
        with mp.get_context("fork").Pool(min(workers, len(tasks))) as pool:
            done = pool.map(one_task, tasks, chunksize=1)
    else:
        done = [one_task(t) for t in tasks]
    out = {"v3_M4": {"par": v3["par"], "sse": v3["sse"]}}
    prof, best = [], None
    for (form, ls), par, cost, npts, sec in done:
        r, cl = block(pop, par, cost, npts, v3, w, d)
        r["seconds"] = sec
        print(pop.name, form, ls or "", f"sse {cost:.4f} (v3 {v3['sse']:.4f})", {k: round(float(v), 3) for k, v in par.items()}, r["at_bound"], f"{sec:.0f} s", flush=True)
        if form == "power":
            out["power"] = {**r, "classes": cl}
            continue
        r["L_star_km"] = ls
        prof.append({k: r[k] for k in ("L_star_km", "par", "sse", "dsse_vs_v3_M4", "cohort_minima", "at_bound", "mean_p_pieces")})
        if best is None or cost < best[0]:
            best = (cost, r, cl)
    out["threshold"] = {**best[1], "classes": best[2], "profile": prof}
    out["best"] = "power" if out["power"]["sse"] <= out["threshold"]["sse"] else "threshold"
    return out


def control(pop, r):
    """Is the gain of p(L_F) a gain of p(L_F)? The v3 model (one p for all flights = threshold at L* = 0) refitted from the power optimum and from the v3 point:
    if its SSE is as low as the power fit's, the power fit only found a better local optimum of the other parameters."""
    start = {k: (np.inf if v is None else v) for k, v in r["v3_M4"]["par"].items()}
    pw = r["power"]["par"]
    from_power = {**{k: pw[k] for k in SHARED + ["a"]}, "p": pw["p0"]}
    t0 = time.time()
    par, cost, npts = fit_form(pop, "threshold", start, fixed={"L_star": 0.0}, extra_starts=[{**from_power, "p_hi": pw["p0"]}])
    one = pop.multiplicity()
    out = {"par": par, "sse": cost, "dsse_vs_v3_M4": cost - r["v3_M4"]["sse"], "dsse_vs_power": cost - r["power"]["sse"], "at_bound": at_bound(par, [k for k in par if k in f2.BOUNDS or k in BOUNDS4]),
           "seconds": time.time() - t0}
    print(pop.name, "control (one p for all flights)", {k: round(float(v), 3) for k, v in out.items() if k in ("sse", "dsse_vs_v3_M4", "dsse_vs_power")}, out["at_bound"], flush=True)
    return out


def figure(res, v3_route, path=OUT / "fit_C_v4.pdf"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyses.motion import figstyle as fs
    fs.apply()
    keys = ("40-80", "80-160", "160-320")
    pops = [p for p in POPS4 if p in res]
    fig, axes = plt.subplots(len(pops), 3, figsize=(fs.TEXT_WIDTH_IN, 1.9 * len(pops)), sharey=True, squeeze=False)
    for i, pop in enumerate(pops):
        b = res[pop][res[pop]["best"]]
        for j, k in enumerate(keys):
            ax = axes[i, j]
            if k not in b["classes"]:  # no flights of this class in the population
                ax.set_axis_off()
                continue
            c3, c4 = v3_route[pop]["classes"][k], b["classes"][k]
            u = np.array(c4["u_m"]) / 1e3
            ax.plot(u, c4["C_data"], color="k", lw=fs.LW, label="data")
            ax.plot(u, c3["C_model"], color="#56B4E9", lw=fs.LW, ls="--", label="v3 M4")
            ax.plot(u, c4["C_model"], color=fr.COLORS[pop], lw=fs.LW, ls="-", label=f"v4 {res[pop]['best']}")
            ax.axhline(0, color="k", lw=0.3)
            ax.set_xscale("log")
            ax.set_title(f"{cm.POP_TITLE[pop]}, L {k} km", fontsize=5.5)
            if i == len(pops) - 1:
                ax.set_xlabel("u (km)")
        axes[i, 0].set_ylabel("C(u)")
    axes[0, 0].legend(fontsize=4.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pops", nargs="+", default=list(POPS4), choices=POPS4)
    p.add_argument("--workers", type=int, default=7, help="fits run side by side (7 = all of them)")
    p.add_argument("--control", action="store_true", help="add the one-p-for-all-flights control fit to fits_v4.json")
    p.add_argument("--plot", action="store_true", help="only redraw the figure from fits_v4.json")
    a = p.parse_args()
    v3 = json.loads((OUT / "fits_v3.json").read_text())
    if a.control:
        m_psi, _ = fr.load_m_psi()
        fid, piece, rng, L, numer, cnt = f3.load3("mountain")
        res = json.loads(PATH.read_text())
        for n in a.pops:
            pop = Population4(n, fid, piece, rng, L, numer, cnt, f3.load_fractions(), m_psi)
            res["populations"][n]["control_constant_p"] = control(pop, res["populations"][n])
        PATH.write_text(json.dumps(res, indent=1))
    elif not a.plot:
        m_psi, source = fr.load_m_psi()
        frac = f3.load_fractions()
        git = os.popen(f"git -C {fr.HERE.parents[3] / 'xc-dynamics'} rev-parse --short HEAD").read().strip()
        fid, piece, rng, L, numer, cnt = f3.load3("mountain")
        pops = [Population4(n, fid, piece, rng, L, numer, cnt, frac, m_psi) for n in a.pops]
        res = json.loads(PATH.read_text())["populations"] if PATH.exists() else {}
        for pop in pops:
            res[pop.name] = run_pop(pop, v3["ladder"]["M4"][pop.name], a.workers)
            ladder = {pn: {"par": {**r[r["best"]]["par"], "form": r["best"]}, "form": r["best"],
                           **{k: r[r["best"]][k] for k in ("sse", "n_points", "rms", "pooled_model", "max_abs_misfit", "cohort_minima", "dsse_vs_v3_M4")}} for pn, r in res.items()}
            PATH.write_text(json.dumps({"xc_dynamics_commit": git, "m_psi": m_psi, "m_psi_source": source, "note": NOTE, "bounds": {**f2.BOUNDS, **BOUNDS4},
                                        "l_star_km": L_STAR_KM, "populations": res, "ladder": {"M5": ladder}}, indent=1))
    d = json.loads(PATH.read_text())
    figure(d["populations"], v3["route"]["populations"])


if __name__ == "__main__":
    main()
