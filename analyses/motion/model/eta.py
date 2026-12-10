"""Homing time of the model: eta = time of the farthest point from the take-off / flight duration, flights that do not stay open (rho <= 0.8: returned and between), per terrain.

Read from the relief80 chunk cache (coarse route with fix times `ct`, positions relative to the take-off `cx`, `cy`; `rc.chunk_files()`), flights with a departure, opening
classes of `departure_3km.parquet`. Output out/freeze/eta.json (XC_FREEZE=1: pigeonhole pilot x day, 1000 draws, 95% bands): per terrain the flights, mean and median of eta with bands,
and 101 quantiles of the law (the empirical law the simulator resamples). Also the open flights, for contrast.

    XC_FREEZE=1 common/memguard.sh 2 python -m analyses.motion.model.eta
"""

import json
import os
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dp
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "")
SHARED = Path("/Volumes/SSD_DATA/xc-lab/motion/model/freeze")
TERRAINS = ("lowland", "low mountains", "high mountains")
QS = np.linspace(0, 1, 101)


def farthest_time(ct, cx, cy):
    """Time (s since the first fix) of the coarse-route point farthest from the take-off (the first point), and that distance (m)."""
    d = np.hypot(cx - cx[0], cy - cy[0])
    k = int(np.argmax(d))
    return float(ct[k]), float(d[k])


def eta_table():
    """DataFrame, one row per flight of the cache in order: eta (NaN without a departure), t_far, dmax of the coarse route."""
    fl = rc.load_flights(with_profile90=False)
    dep = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep", "duration"])
    assert (dep["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    t_far, dmax = np.full(len(fl), np.nan), np.full(len(fl), np.nan)
    row = 0
    for f in rc.chunk_files():
        z = np.load(f)
        o = np.r_[0, np.cumsum(z["n_coarse"])]
        ct, cx, cy = z["ct"].astype(float), z["cx"].astype(float), z["cy"].astype(float)
        for r in range(len(o) - 1):
            if o[r + 1] - o[r] >= 2:
                t_far[row + r], dmax[row + r] = farthest_time(ct[o[r]:o[r + 1]], cx[o[r]:o[r + 1]], cy[o[r]:o[r + 1]])
        row += len(o) - 1
    assert row == len(fl)
    eta = np.clip(t_far / dep["duration"].to_numpy(float), 0, 1)
    return pd.DataFrame({"eta": eta, "t_far": t_far, "dmax": dmax})


def wquantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return x[o][np.minimum(np.searchsorted(cw, np.asarray(q) * cw[-1]), len(x) - 1)]


def main():
    n_boot = fz.nboot(200)
    fl = rc.load_flights(with_profile90=False)
    dep = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep", "opening_class", "terrain"])
    et = eta_table()
    ok = dep["t_dep"].notna().to_numpy() & np.isfinite(et["eta"].to_numpy())
    tw = rc.TwoWay(fl, n_boot=n_boot, seed=rc.SEED)
    res = {"definition": fz.label("eta = time of the coarse-route point farthest from the take-off / flight duration (departure_3km duration); flights with a departure; "
                                  "'not_open' = opening class returned or between (rho <= 0.8), 'open' = rho > 0.8; bands 90%, pigeonhole pilot x day"), "terrains": {}}
    for terr in TERRAINS:
        res["terrains"][terr] = {}
        for name, classes in (("not_open", ("returned", "between")), ("returned", ("returned",)), ("open", ("open",))):
            m = ok & (dep["terrain"] == terr).to_numpy() & dep["opening_class"].isin(classes).to_numpy()
            x = et["eta"].to_numpy()[m]
            stats = {"mean": lambda w: float(w @ x / w.sum()), "median": lambda w: float(wquantile(x, w, 0.5))}
            cell = {"flights": int(m.sum()), "quantiles": [float(v) for v in wquantile(x, np.ones(len(x)), QS)]}
            for k, f in stats.items():
                v = f(np.ones(len(x)))
                d = np.array([f(tw.w(b)[m]) for b in range(n_boot)])
                cell[k] = {"value": v, "band": fz.lo_hi(d)}
            res["terrains"][terr][name] = cell
            print(terr, name, cell["flights"], round(cell["mean"]["value"], 3), round(cell["median"]["value"], 3), flush=True)
    res["params"] = {"n_boot": n_boot, "seed": rc.SEED, "quantiles": QS.tolist()}
    fz.stamp(res, "relief80, flights with a departure (dep3km)", n_boot=n_boot)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eta.json").write_text(json.dumps(res, indent=1))
    if fz.FREEZE:
        SHARED.mkdir(parents=True, exist_ok=True)
        (SHARED / "eta.json").write_text((OUT / "eta.json").read_text())


if __name__ == "__main__":
    main()
