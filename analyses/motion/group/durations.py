"""The duration laws of glides, found searches, climbs and breaks of S, A and G, from phase_states.parquet.

As durations/fit.py, on the phases of each population apart (a phase has the population of the state at its start): the events and the
censored counted per second in every pilot x block cell; the Kaplan-Meier median and mean restricted to HORIZON, and the five laws of
common/laws.FIVE by censored maximum likelihood above X0 with the law of lowest AIC. The horizon of a phase is ONE for the three
populations: the pooled one of the durations step (out/full/durations.json). The bands are the pilot x block draws of twoway.py, the same
for the three populations, so a difference has its own band. Writes out/full/durations.json. `--subset <prefix>` keeps the phases of the pieces
whose `range` label is the prefix or under it (as fit.py); `--opening <class>` as load.py. It takes the horizons from the durations.json of the same terrain subset; the differences G - A, A - S come with the ratios G / A, A / S.

    common/memguard.sh 2 uv run python -m analyses.motion.group.durations
"""

import json
import time

import numpy as np
import pandas as pd

from analyses.motion.decomposition import selection, twoway
from analyses.motion.durations import fit
from analyses.motion.group import load
from analyses.motion.group import populations as pop
from analyses.motion.group.phase_states import PATH

POOLED = selection.out_dir(fit.OUT, load.SUBSET) / "durations.json"  # the pooled durations of the same subset
X0 = fit.X0[0]  # s; as the durations step: three intervals of the coarsest logger
DIFFERENCES = (("G", "A"), ("A", "S"))  # G - A and A - S


def phase_sets(t):
    """{phase: ((events), (censored))}, each the pair (duration, cell) of arrays of the phase table `t` (with its `cell` column)."""
    out = {}
    for name in fit.PHASES:
        rows = t[t["kind"] == name]
        if name == "search":
            event, censored = rows["cls"].isin(fit.EVENT_CLS), rows["cls"].isin(fit.CENSORED_CLS)
        else:
            event, censored = ~rows["censored"], rows["censored"]
        out[name] = tuple((rows.loc[m, "duration"].to_numpy(), rows.loc[m, "cell"].to_numpy()) for m in (event, censored))
    return out


def km_numbers(vals, E, C, weights, horizon):
    """Median and restricted mean of the Kaplan-Meier survival for each row of `weights` (draws, cells): (draws, 2)."""
    out = []
    for a in range(0, len(weights), fit.CHUNK):
        w = weights[a:a + fit.CHUNK].astype(float)
        s = fit.km((E.T @ w.T).T, (C.T @ w.T).T)
        out.append(np.column_stack([fit.quantile(vals, s, 0.5), fit.restricted_mean(vals, s, horizon)]))
    return np.vstack(out)


def main():
    t0 = time.time()
    assert not load.TEAM, "--team is for alpha.py and memory.py"
    t = pd.read_parquet(PATH)
    if load.OPENING:
        t = t[t["flight_id"].isin(load.opening_flights())]
    if load.SUBSET or load.OPENING:
        t = fit.restrict(t, load.SUBSET or "")
    t = t[t["population"] >= 0]
    nb = int(t["block"].max()) + 1
    cells, cell = np.unique(t["pilot"].to_numpy(np.int64) * nb + t["block"].to_numpy(), return_inverse=True)
    t = t.assign(cell=cell.ravel())
    counts = twoway.counts(cells // nb, cells % nb, np.random.default_rng(twoway.SEED), load.N_BOOT)
    weights = np.vstack([np.ones((1, len(cells)), np.uint8), counts])
    pooled = json.loads(POOLED.read_text())["phases"]
    res = {"params": {"x0": X0, "n_boot": load.N_BOOT, "seed": twoway.SEED, "horizon": {k: pooled[k]["horizon"] for k in fit.PHASES}},
           "counts": {k: {"phases": int((t["population"] == i).sum()), "flights": int(t.loc[t["population"] == i, "flight_id"].nunique())}
                      for i, k in enumerate(pop.NAMES)}, "phases": {k: {} for k in fit.PHASES}}
    stats = {k: {} for k in fit.PHASES}
    for i, name in enumerate(pop.NAMES):
        sets = phase_sets(t[t["population"] == i])
        for phase, m in fit.matrices(sets, len(cells)).items():
            vals, E, C = m
            horizon = pooled[phase]["horizon"]
            e0, c0 = np.asarray(E.sum(0)).ravel(), np.asarray(C.sum(0)).ravel()
            s0 = fit.km(e0, c0)
            fits = fit.point_fits(vals, e0, c0, X0, float(fit.quantile(vals, s0, fit.TAIL_P)))
            draws = km_numbers(vals, E, C, weights, horizon)
            stats[phase][name] = draws
            best = fits["best_aic"]
            res["phases"][phase][name] = {"events": float(e0.sum()), "censored": float(c0.sum()), "best_law": best, "law_names": fits["laws"][best]["names"],
                                          "law_params": fits["laws"][best]["params"], "daic": {n: v["daic"] for n, v in fits["laws"].items()},
                                          "median": twoway.quote(draws[:, 0]), "mean": twoway.quote(draws[:, 1])}
        print(name, f"{time.time() - t0:.0f} s", flush=True)
    for phase in fit.PHASES:
        for a, b in DIFFERENCES:
            res["phases"][phase][f"{a}-{b}"] = {k: twoway.quote(stats[phase][a][:, c] - stats[phase][b][:, c]) for k, c in (("median", 0), ("mean", 1))}
            res["phases"][phase][f"{a}/{b}"] = {k: twoway.quote(stats[phase][a][:, c] / stats[phase][b][:, c]) for k, c in (("median", 0), ("mean", 1))}
    res["seconds"] = time.time() - t0
    load.write("durations.json", res)
    for phase, v in res["phases"].items():
        print(phase, {k: (v[k]["best_law"], round(v[k]["median"]["value"], 1), round(v[k]["mean"]["value"], 1)) for k in pop.NAMES},
              "G-A median", round(v["G-A"]["median"]["value"], 1))


if __name__ == "__main__":
    main()
