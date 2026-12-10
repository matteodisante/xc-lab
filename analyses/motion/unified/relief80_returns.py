"""Step 4 of the relief80 turn-back study (the part that needs only the flight table): how far a flight ends from where it started.

r = end-to-start distance / path length of the coarse route (chord / L_c). r near 0: the route came back to its start (a closed flight by construction),
r near 1: a straight route. Per subset of relief80_common.subsets, for routes of at least MIN_L_KM: histogram (20 bins), median, share of flights that come
back (r < RET), 90% band of 1000 flight draws; and the same per length class (LENGTH_CLASSES_KM). The lobe of C(u) is in relief80_legs.py (route cohorts).

    common/memguard.sh 2 uv run python -m analyses.motion.unified.relief80_returns
"""

import numpy as np

from analyses.motion import freeze as fz
from analyses.motion.unified import relief80_common as rc

MIN_L_KM = 20.0
RET = 0.25  # r below this: the flight comes back to within a quarter of its path from the start
N_DRAW = 1000


def ratio_stats(r, seed):
    """Median, share < RET, share < 0.1 of the ratios r with a 90% band over flight draws, and the histogram."""
    rng = np.random.default_rng(seed)
    stats = {"median": np.median, "share_return": lambda x: (x < RET).mean(), "share_below_0.1": lambda x: (x < 0.1).mean()}
    n = len(r)
    draws = {k: np.empty(N_DRAW) for k in stats}
    for b in range(N_DRAW):
        x = r[rng.integers(0, n, n)]
        for k, f in stats.items():
            draws[k][b] = f(x)
    out = {k: {"value": float(f(r)), "band": [float(np.percentile(draws[k], fz.PCT[0])), float(np.percentile(draws[k], fz.PCT[1]))]} for k, f in stats.items()}
    h, _ = np.histogram(r, bins=20, range=(0, 1.0))
    out.update(n=int(n), hist=h.tolist(), share_above_1=float((r > 1).mean()))
    return out


def main():
    fl = rc.load_flights()
    ok = (fl["L_c"] >= MIN_L_KM * 1e3).to_numpy()
    r = np.minimum(fl["chord"].to_numpy() / np.maximum(fl["L_c"].to_numpy(), 1.0), 1.0)
    k = rc.length_class(fl["L_c"].to_numpy())
    out = {"all_lengths": {}, "by_length": {}, "params": {"min_L_km": MIN_L_KM, "return_threshold": RET, "n_draw": N_DRAW}}
    for gi, (name, m) in enumerate(rc.subsets(fl).items()):
        if (m & ok).sum() >= 50:
            out["all_lengths"][name] = ratio_stats(r[m & ok], rc.SEED + gi)
        for ci, (lo, hi) in enumerate(rc.LENGTH_CLASSES_KM):
            mm = m & (k == ci)
            if mm.sum() >= 50:
                out["by_length"][f"{name}|{lo}-{hi}"] = ratio_stats(r[mm], rc.SEED + 100 * gi + ci)
    rc.write_json("returns", out)
    for n_, v in out["all_lengths"].items():
        print(f"{n_:42s} n={v['n']:6d} median r {v['median']['value']:.2f} share<{RET} {v['share_return']['value']:.2f}")


if __name__ == "__main__":
    main()
