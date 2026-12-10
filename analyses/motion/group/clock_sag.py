"""The clock of S, A and G: phases per hour, share of the time in each phase, mean duration of a phase, from phase_states.parquet.

On the phases of each population apart (a phase has the population of the state at its start, phases before the departure are out): per pilot x block
cell the count n_k and the summed duration d_k of the glides, searches and climbs (k). Pooled over the cells, with the weights of the draws of twoway.py
(the same for the three populations, so a difference has its own band):
    rate_k  = n_k / (hours of the population),   hours = (d_glide + d_search + d_climb) / 3600
    share_k = d_k / (d_glide + d_search + d_climb)
    mean_k  = d_k / n_k            (observed: a phase cut by a gap counts with its cut length; the Kaplan-Meier means are in durations.json)
Differences G - A and A - S and ratios G / A and A / S of each quantity are quoted with the same draws. `--subset`, `--opening` as load.py.
Writes out/<mode>/<subset>/clock.json.

    common/memguard.sh 2 uv run python -m analyses.motion.group.clock_sag --subset high [--opening open]
"""

import time

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.decomposition import twoway
from analyses.motion.durations import fit
from analyses.motion.group import load
from analyses.motion.group import populations as pop
from analyses.motion.group.phase_states import PATH

KINDS = ("glide", "search", "climb")
QUANTITIES = [f"{q}_{k}" for q in ("rate", "share", "mean") for k in KINDS] + ["hours"]
PAIRS = (("G", "A"), ("A", "S"))


def cell_sums(t, n_cells):
    """(cells, 6) counts and summed durations of the phases of `t` (columns n_<kind>, d_<kind>, `cell`, kind, duration)."""
    out = np.zeros((n_cells, 2 * len(KINDS)))
    for j, k in enumerate(KINDS):
        rows = t[t["kind"] == k]
        out[:, j] = np.bincount(rows["cell"], minlength=n_cells)
        out[:, len(KINDS) + j] = np.bincount(rows["cell"], rows["duration"].to_numpy(float), minlength=n_cells)
    return out


def quantities(W):
    """{quantity: array over the rows} from the weighted sums W (rows, 6)."""
    n, d = W[:, :3], W[:, 3:]
    total = d.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {f"rate_{k}": n[:, j] / (total / 3600) for j, k in enumerate(KINDS)}
        out.update({f"share_{k}": d[:, j] / total for j, k in enumerate(KINDS)})
        out.update({f"mean_{k}": d[:, j] / n[:, j] for j, k in enumerate(KINDS)})
    out["hours"] = total / 3600
    return out


def main():
    t0 = time.time()
    assert not load.TEAM, "--team is for alpha.py and memory.py"
    t = pd.read_parquet(PATH, columns=["flight_id", "piece", "kind", "duration", "pilot", "block", "population"])
    if load.OPENING:
        t = t[t["flight_id"].isin(load.opening_flights())]
    if load.SUBSET or load.OPENING:
        t = fit.restrict(t, load.SUBSET or "")
    t = t[t["population"] >= 0]
    nb = int(t["block"].max()) + 1
    cells, cell = np.unique(t["pilot"].to_numpy(np.int64) * nb + t["block"].to_numpy(), return_inverse=True)
    t = t.assign(cell=cell.ravel())
    pilot, day = cells // nb, None
    if fz.FREEZE:  # pigeonhole pilot x calendar day, over the pilots and days present (dense codes)
        pilot = np.unique(pilot, return_inverse=True)[1].ravel()
        d = twoway.day_codes(load.flight_dates().reindex(t["flight_id"]).to_numpy(), t["flight_id"].to_numpy())
        day = twoway.cell_first(t["cell"].to_numpy(), d)
    counts = twoway.counts(pilot, cells % nb, np.random.default_rng(twoway.SEED), load.N_BOOT, day=day)
    w = np.vstack([np.ones((1, len(cells))), counts.astype(float)])
    q, res = {}, {"counts": {}, "population": {}, "diff": {}, "ratio": {}}
    for i, name in enumerate(pop.NAMES):
        x = t[t["population"] == i]
        q[name] = quantities(w @ cell_sums(x, len(cells)))
        res["counts"][name] = {"phases": int(x["kind"].isin(KINDS).sum()), "flights": int(x["flight_id"].nunique())}
        res["population"][name] = {k: twoway.quote(v) for k, v in q[name].items()}
    for a, b in PAIRS:
        res["diff"][f"{a}-{b}"] = {k: twoway.quote(q[a][k] - q[b][k]) for k in QUANTITIES}
        res["ratio"][f"{a}/{b}"] = {k: twoway.quote(q[a][k] / q[b][k]) for k in QUANTITIES}
    res["params"] = {"n_boot": load.N_BOOT, "seed": twoway.SEED, "subset": load.SUBSET, "opening": load.OPENING}
    res["seconds"] = time.time() - t0
    load.write("clock.json", res)
    for n in pop.NAMES:
        r = res["population"][n]
        print(n, res["counts"][n], {k: round(r[k]["value"], 3) for k in ("rate_glide", "share_climb", "share_glide", "share_search", "mean_glide")})


if __name__ == "__main__":
    main()
