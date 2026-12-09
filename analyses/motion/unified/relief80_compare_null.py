"""Detector null of the relief80 study: is C_1 < 0 near a turn-back an artefact of the >= 120 deg rule?

Null routes (relief80_legs.py --null): every real route is cut at its turn-backs, the legs keep their shape and length and are re-joined with random-sign headings (each leg turned
rigidly to the heading of the previous leg or its opposite, probability 1/2 each); the same detector is run on the new route, and the same decomposition by the number n of turn-backs
between the two points of a pair. Real and null cells come from the same weights (two-way draws), so real minus null is a paired difference with a band.
Output: unified/out/relief80/null_compare.json: C_1, C_0, p_1 and the lobe gap of the real flights, of the null, and their difference, per group.

    common/memguard.sh 2 uv run python -m analyses.motion.unified.relief80_compare_null
"""

import numpy as np

from analyses.motion.model import noturn_memory as nm
from analyses.motion.model import turn_decomp as td
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl

GROUPS = ["lowland", "low mountains", "high mountains", "high mountains/alps", "high mountains/pyrenees", "high mountains/open", "high mountains/closed",
          "lowland/free", "low mountains/free", "high mountains/free"]
KEYS = ("C_all", "C_0", "C_1", "C_2", "p_0", "p_1", "p_2", "p_3p", "C_pred")


def load(tag):
    z = np.load(rc.CACHE.parent / f"legs_cells_{tag}.npz")
    return {k: z[k] for k in z.files}


def curves(sums):
    P, A, F, M = rl.feat(sums, "cache_P"), rl.feat(sums, "cache_A"), rl.feat(sums, "cache_F"), rl.feat(sums, "cache_M")
    S, N = rl.feat(sums, "cache_SC"), rl.feat(sums, "cache_FN")
    nl = rl.valid_lags(F)
    cv = td.derive(S[:, :, :nl], N[:, :, :nl], P[:, :, :nl], A[:, :nl], F[:, :nl], M)
    return nm.U[:nl], cv, {"n_turnbacks": int(M[0, 1]), "n_flights": int(rl.feat(sums, "flights")[0, 0])}


def main():
    real, null = load("legs"), load("null")
    preds = rl.cell_groups()
    out = {"groups": {}, "params": {"null": "legs re-joined with random-sign headings, same detector", "bootstrap": "two-way pilots x days, paired draws"}}
    for g in GROUPS:
        sr, sn = rl.group_sums(real, preds[g]), rl.group_sums(null, preds[g])
        if sr is None or sn is None or rl.feat(sr, "flights")[0, 0] < 60:
            continue
        rl._STATE["minf"] = int(min(nm.MIN_FLIGHTS, rl.feat(sr, "flights")[0, 0] // 4))
        try:
            ur, cr, ir = curves(sr)
            un, cn, inn = curves(sn)
        except (ValueError, IndexError):
            continue
        nl = min(len(ur), len(un))
        u = ur[:nl]
        r = {"u_m": u.tolist(), "real": ir, "null": inn, "curves": {}, "at_km": {}}
        for k in KEYS:
            a, b = cr[k][:, :nl], cn[k][:, :nl]
            r["curves"][k] = {"real": rl.curve(a), "null": rl.curve(b), "diff": rl.curve(a - b)}
            r["at_km"][k] = {str(km): {"real": rl.at_km(u, a, km), "null": rl.at_km(u, b, km), "diff": rl.at_km(u, a - b, km)} for km in (3, 10, 30, 65, 100)}
        out["groups"][g] = r
        c1 = r["at_km"]["C_1"]
        print(g, {km: (None if v["real"] is None else (round(v["real"]["value"], 2), round(v["null"]["value"], 2))) for km, v in c1.items()})
    rc.write_json("null_compare", out)


if __name__ == "__main__":
    main()
