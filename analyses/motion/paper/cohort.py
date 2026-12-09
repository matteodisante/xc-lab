"""C(u) of the route in cohorts of fixed route length, per terrain of the relief80 population (the lowland/cohort_memory.py estimators).

Classes of route length L: [20, 40), [40, 80), [80, 160), [160, 320) km, C(u) at the lags u up to the lower edge of the class only (every piece
reaches them), flight bootstrap, C at 3, 10, 20 km, fits of log C (exponential, power) from 1 km to the minimum of C. The pieces are those of the
model cache (model/run_model.py in relief80 mode) whose `range` label is under the terrain.

    MOTION_POPULATION=relief80 common/memguard.sh 3 uv run python -m analyses.motion.paper.cohort      # out/cohort.json
"""

import json
from pathlib import Path

import numpy as np

from analyses.motion.decomposition import selection
from analyses.motion.lowland import cohort_memory as cm
from analyses.motion.model.run_model import CACHE, NAME

OUT = Path(__file__).parent / "out" / ("cohort_" + selection.DEP + ".json" if selection.DEP else "cohort.json")
TERRAINS = ("lowland", "low", "high")


def run(cache=None, terrains=TERRAINS, subsets=None):
    cache = cache or CACHE / NAME
    fid, rng, L, numer, cnt = cm.load(cache)
    out = {"params": {"classes_km": cm.CLASSES_KM, "min_flights": cm.MIN_FLIGHTS, "fit_from_m": cm.FIT_FROM_M, "n_boot": cm.N_BOOT, "cache": str(cache)}, "terrains": {}}
    for name in (subsets or terrains):
        s = selection.in_subset(rng, name)
        res = {}
        for a, b in cm.CLASSES_KM:
            c = s & (L >= a * 1e3) & (L < b * 1e3)
            nf = np.unique(fid[c]).size
            if nf < cm.MIN_FLIGHTS:
                continue
            res[f"{a}-{b}"] = cm.cohort(numer[c], cnt[c], L[c], fid[c], a * 1e3, seed=a)
            r = res[f"{a}-{b}"]
            print(f"{name} {a}-{b} km: {nf} flights, C@{list(r['at'])}={[round(v['value'], 2) for v in r['at'].values()]}, better {r['better']}", flush=True)
        out["terrains"][name] = res
    return out


def main():
    assert selection.MODE == "relief80", "run with MOTION_POPULATION=relief80"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(run(), indent=1))
    print(OUT)


if __name__ == "__main__":
    main()
