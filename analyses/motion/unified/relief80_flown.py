"""Selection check of the relief80 study: turn-back rate per 100 km FLOWN OVER each Hammond class, and the rate against the purity threshold.

The whole-flight purity rule could create the rate (a flight is called `high mountains` because it is pure). Here the rate is computed from the class of the cell under each
point: km of route (coarse steps, class at the midpoint of the step) in each class, turn-backs by the class under them, for ALL flights with a track (the three terrains and
the mixed / unknown flights of the extra cache `--extra` of run_relief80.py): rate_c = 100 km x turn-backs in c / km in c. Two-way bootstrap (pilots x days). Also the rate by
purity threshold (0.6, 0.7, 0.8, 0.9, 0.95) of the dominant class (flights with coverage >= 0.5 and purity >= threshold).

    common/memguard.sh 3 uv run python -m analyses.motion.unified.relief80_flown --build   # per-flight km and turn-backs per class -> cache/flown.parquet
    common/memguard.sh 2 uv run python -m analyses.motion.unified.relief80_flown --analyse
"""

import argparse
import glob

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import run_relief80 as rb
from common import populations as pop

CLASSES = {1: "plains", 2: "hills", 3: "low mountains", 4: "high mountains"}
PURITIES = (0.6, 0.7, 0.8, 0.9, 0.95)
N_BOOT = fz.nboot(300)


def one_cache(folder, terrain, cls):
    fl = pd.read_parquet(folder / "flights.parquet")
    rows, base = [], 0
    for f in sorted(glob.glob(str(folder / "chunk_*.npz"))):
        z = np.load(f)
        nf = len(z["i"])
        n_c, n_t = z["n_coarse"], z["n_tb"]
        oc, ot = np.r_[0, np.cumsum(n_c)], np.r_[0, np.cumsum(n_t)]
        cs, lx, ly, tbs = z["cs"].astype(float), z["lx"], z["ly"], z["tb_s"].astype(float)
        for r in range(nf):
            a, b = oc[r], oc[r + 1]
            x, y, s = lx[a:b], ly[a:b], cs[a:b]
            step = np.diff(s)
            code = pop.cell_class(terrain, (x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2)
            km = np.bincount(code, weights=step, minlength=6) / 1e3
            ts = tbs[ot[r]:ot[r + 1]]
            tb = np.bincount(pop.cell_class(terrain, np.interp(ts, s, x), np.interp(ts, s, y)), minlength=6) if len(ts) else np.zeros(6, int)
            rows.append(np.r_[km, tb])
        base += nf
    v = np.array(rows)
    for c in range(6):
        fl[f"km{c}"], fl[f"tb{c}"] = v[:, c], v[:, 6 + c]
    return fl


def build():
    terrain = pop.load_map()
    parts = [one_cache(rc.CACHE, terrain, None)]
    if (rb.CACHE_EXTRA / "flights.parquet").exists():
        parts.append(one_cache(rb.CACHE_EXTRA, terrain, None))
    fl = pd.concat(parts, ignore_index=True)
    p = pd.read_parquet(rb.POPULATIONS, columns=["flight_id", "purity", "dominant", "coverage"])
    fl = fl.merge(p, on="flight_id", how="left")
    fl.to_parquet(rc.CACHE.parent / "flown.parquet")
    print(len(fl), "flights", fl["profile_80"].value_counts().to_dict())


def band(v):
    return [float(np.nanpercentile(v, fz.PCT[0])), float(np.nanpercentile(v, fz.PCT[1]))]


def rate_with_band(tb, km, mask, tw):
    c, L = tb[mask], km[mask]
    d = np.empty(len(tw.A))
    for b in range(len(d)):
        w = tw.w(b)[mask]
        d[b] = 100 * (w @ c) / (w @ L) if (w @ L) > 0 else np.nan
    return {"per_100km": float(100 * c.sum() / L.sum()), "band90": band(d), "n_turnbacks": int(c.sum()), "length_km": float(L.sum()), "n_flights": int(mask.sum())}


def analyse():
    fl = pd.read_parquet(rc.CACHE.parent / "flown.parquet")
    tw = rc.TwoWay(fl, n_boot=N_BOOT)
    closed = fl["closed"].to_numpy(bool)
    out = {"by_class_flown": {}, "purity": {}, "n_flights": int(len(fl)), "profile_counts": fl["profile_80"].value_counts().to_dict(),
           "params": {"n_boot": N_BOOT, "purities": PURITIES}}
    for name, m in (("all", np.ones(len(fl), bool)), ("open", ~closed), ("closed", closed)):
        out["by_class_flown"][name] = {CLASSES[c]: rate_with_band(fl[f"tb{c}"].to_numpy(float), fl[f"km{c}"].to_numpy(float), m & (fl[f"km{c}"].to_numpy() > 0), tw)
                                       for c in CLASSES}
    # the whole-flight profile as in the paper, for comparison: all flights of the profile, rate = turn-backs / total km
    L = fl[[f"km{c}" for c in range(6)]].sum(1).to_numpy()
    ntb = fl[[f"tb{c}" for c in range(6)]].sum(1).to_numpy(float)
    out["by_profile_80"] = {k: rate_with_band(ntb, L, (fl["profile_80"] == k).to_numpy() & (L > 0), tw) for k in ("lowland", "low mountains", "high mountains", "mixed")}
    cov = (fl["coverage"] >= 0.5).to_numpy()
    for dom in ("lowland", "low mountains", "high mountains"):
        out["purity"][dom] = {}
        for thr in PURITIES:
            m = cov & (fl["dominant"] == dom).to_numpy() & (fl["purity"] >= thr).to_numpy() & (L > 0)
            if m.sum() >= 100:
                out["purity"][dom][f"{thr:g}"] = rate_with_band(ntb, L, m, tw)
    rc.write_json("flown", out)
    for k, v in out["by_class_flown"]["all"].items():
        print(f"{k:16s} rate {v['per_100km']:.2f} {v['band90']} over {v['length_km']:.0f} km")
    for k, v in out["purity"]["high mountains"].items():
        print(f"high purity>={k}: {v['per_100km']:.2f} n={v['n_flights']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    if a.analyse:
        analyse()
