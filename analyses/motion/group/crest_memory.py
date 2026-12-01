"""The direction memory C(u) of the crest paths, the reference of the memory of S, A and G, and the fits of its tail.

The crest paths of both ranges together (paths_<region>.npz of crests/run_paths.py), one weight per path. C, the tail and its fits as
memory.py, on the same lags: C at u is the mean over the paths that enter it (length >= u / SUPPORT) of their own mean of t_i . t_(i+k),
and a lag is kept while MIN_PATHS paths enter it. Bands: 90%, the draws of the paths of crest_geometry.py (there are no pilots).
Writes out/full/crest_memory.json.

    common/memguard.sh 2 uv run python -m analyses.motion.group.crest_memory
"""

import numpy as np

from analyses.motion.crests import crest_geometry as cg
from analyses.motion.group import load, memory
from analyses.motion.model import corr


def main():
    paths, lengths = [], []
    for region in ("alps", "pyrenees"):
        p, z = cg.load(region)
        paths += p
        lengths.append(z["length"])
    L = np.concatenate(lengths)
    off = np.r_[0, np.cumsum([len(p) for p in paths])].astype(np.int64)
    _, cos = cg.per_path(np.ascontiguousarray(np.concatenate(paths)), off, corr.KS)
    ok = cg.enters(L, memory.U_M)
    K = int((ok.sum(0) >= cg.MIN_PATHS).sum())
    C = cg.cos_mean(cg.draws(len(L)), cos, ok, K)
    res = {"params": {"paths": len(L), "min_paths": cg.MIN_PATHS, "n_boot": cg.N_BOOT, "tail_start": memory.TAIL_START},
           "crests": {**memory.tail(C, K, cg.band), "paths": ok.sum(0)[:K].tolist()}}
    t = res["crests"]["tail"]
    print("paths", len(L), "last lag km", memory.U_M[K - 1] / 1e3, "tail", t["first_lag_m"], t["last_lag_m"],
          "ell", t["exp"]["ell_m"]["value"], t["exp"]["ell_m"]["band"])
    load.write("crest_memory.json", res)


if __name__ == "__main__":
    main()
