"""Profile of the Dirichlet concentration a (alps, pyrenees), point fits only: at each fixed a the other M4 parameters are refitted from the v3 optimum.
Writes out/profile_a.json (best.<pop> only when a minimum lies at a != 1 beyond the grid point of fits_v3); never touches fits_v3.json.

    common/memguard.sh 3 uv run python -m analyses.motion.unified.profile_a
"""

import json
import multiprocessing as mp

import numpy as np

from analyses.motion.unified import fit_route as fr
from analyses.motion.unified import fit_route_v2 as f2
from analyses.motion.unified import fit_route_v3 as f3

GRID = [0.3, 0.5, 1, 2, 4, 8, 16, 50]
FREE = ["kappa", "ell_d", "b", "c", "ell0", "p"]
OUT = f3.OUT / "profile_a.json"
_POP = {}


def one(a):
    pop, base = _POP["pop"], _POP["base"]
    mult = pop.multiplicity()
    w, d = pop.weights(mult), pop.data(mult)
    starts = [{**base, "a": a}, {**base, "a": a, "p": 0.5, "c": base["c"] * 2}, {**base, "a": a, "p": 0.95, "ell0": base["ell0"] / 3, "kappa": base["kappa"] * 1.2}]
    par, cost, npts = f2.fit(pop, mult, FREE, {"a": float(a)}, starts)
    r, classes = f3.summarise(pop, par, cost, npts, w, d)
    return {"a": a, "sse": cost, "par": r["par"], "pooled_model": r["pooled_model"], "cohort_minima": r["cohort_minima"], "max_abs_misfit": r["max_abs_misfit"]}


def main():
    m_psi, _ = fr.load_m_psi()
    frac = f3.load_fractions()
    v3 = json.loads((f3.OUT / "fits_v3.json").read_text())
    fid, piece, rng, L, numer, cnt = f3.load3("mountain")
    out = {"grid": GRID, "free": FREE, "profile": {}, "best": {}}
    for name in ("alps", "pyrenees"):
        pop = f3.Population3(name, fid, piece, rng, L, numer, cnt, frac, m_psi)
        base = {k: (np.inf if v is None else v) for k, v in v3["ladder"]["M4"][name]["par"].items()}
        _POP.update(pop=pop, base=base)
        with mp.get_context("fork").Pool(3) as pool:
            rows = pool.map(one, GRID, chunksize=1)
        out["profile"][name] = rows
        out["v3_sse"] = out.get("v3_sse", {}) | {name: v3["ladder"]["M4"][name]["sse"]}
        for r in rows:
            print(name, "a", r["a"], f"sse {r['sse']:.4f}", "p", round(r["par"]["p"], 3), {k: (round(v["data_min"], 3), round(v["model_min"], 3)) for k, v in r["cohort_minima"].items()}, flush=True)
        best = min(rows, key=lambda r: r["sse"])
        if best["a"] != 1 and best["sse"] < v3["ladder"]["M4"][name]["sse"] * 0.99:
            out["best"][name] = {k: {"value": best["par"][k]} for k in ("kappa", "ell_d", "c", "ell0", "p", "a", "b")} | {"sse": best["sse"], "a_grid": best["a"], "note": "point fit, no bootstrap band"}
        OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
