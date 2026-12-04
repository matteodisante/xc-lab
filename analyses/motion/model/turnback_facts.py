"""The numbers behind "the routes turn back at the turn points of their declared course": the direction memory C(u) of the route
of flights of one declared type and one length class, and alpha*(s) in arc length of one such cohort.

Fixed cohort. The pieces of the cache of run_model.py (kept pieces of the flights of the model) of one FFVL type (Dist 2 pts, Dist 3 pts)
whose route length L lies in a class [a, b). C(u) = sum of the numerators / sum of the pair counts of those pieces, at the lags u <= a only:
there every piece of the class reaches the lag, so the cohort does not change with u (the pooled C of autocorr.py changes its pieces
with u, and its negative lobe mixes classes). C_min is the minimum of this C over the lags u <= a, and u / L the lag of the minimum over the
mean length of the class. Its 90% band is the 5th and 95th percentile of N_BOOT flight bootstraps (flights drawn with replacement,
all their pieces together) of C at the lag of the point minimum. alpha*(s) of the cohort Dist 3 pts [150, 200) km is half the local
log-log slope of its MSD in arc length, sum of msd_num / sum of (pairs + 1), at the lags u <= 150 km.
The first significant lobe: the smallest lower edge, among the classes of SCAN_KM wide from SCAN_KM to 200 km, whose C_min is below 0 with
the band below 0 too. The range of u / L: over the classes with C_min < 0 of the table.

    common/memguard.sh 2 uv run python -m analyses.motion.model.turnback_facts            # out/full/turnback_facts.json
    uv run python -m analyses.motion.model.turnback_facts --macros                          # story/generated/turnback_macros.tex
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.decomposition.macros import count, est, num
from analyses.motion.model import corr
from analyses.motion.model.run_model import CACHE, NAME

HERE = Path(__file__).parent
OUT = HERE / "out" / "full"
GENERATED = HERE.parent / "story" / "generated"
CATALOGUE = Path("/Volumes/SSD_DATA/paragliders/ffvl_cfd_igc/catalog/catalog.csv")
U_M = corr.KS * corr.H_M
TYPES = ("Dist libre", "Dist 1 pt", "Dist 2 pts", "Dist 3 pts")
TABLE_TYPES = ("Dist 2 pts", "Dist 3 pts")
CLASSES_KM = ((50, 100), (100, 150), (150, 200))  # the length classes of the table
SCAN_KM = 25  # km; why: width of the classes of the scan for the first significant lobe, fine enough to place the edge, wide enough to hold pieces
N_BOOT = 1000  # why: the 5th and 95th percentiles of a flight bootstrap are stable to the third decimal
ALPHA_CLASS_KM = (150, 200)  # the cohort whose alpha*(s) is quoted; Dist 3 pts
ALPHA_TYPE = "Dist 3 pts"


def load_pieces(cache=CACHE / NAME):
    """flight_id, L (m), direction sums num and pair counts cnt of the route, msd_num of the route: arrays over the kept pieces, in order."""
    cols = ("flight_id", "L", "dir_num", "dir_cnt", "msd_num")
    parts = [[np.load(f)[c] for c in cols] for f in sorted(glob.glob(str(cache / "chunk_*.npz")))]
    fid, L, dn, dc, msd = (np.concatenate(p) for p in zip(*parts))
    return fid, L, dn[:, 0, :], dc[:, 0, :], msd  # path 0 of dir_* is the route


def flight_types(fid):
    """FFVL flight type of each piece."""
    cat = pd.read_csv(CATALOGUE, usecols=["flight_id", "flight_type"]).set_index("flight_id")["flight_type"]
    return cat.reindex(fid).to_numpy()


def cohort_C(numer, cnt, L, u, a):
    """C(u) = sum numer / sum cnt of the pieces of a cohort at the lags u <= a (the pieces that reach the lag, all of them when L >= a):
    the lags (indices) and C there."""
    lags = np.flatnonzero(u <= a)
    reach = (cnt[:, lags] > 0) & (u[lags][None, :] <= L[:, None])
    return lags, (numer[:, lags] * reach).sum(0) / np.maximum((cnt[:, lags] * reach).sum(0), 1)


def minimum(numer, cnt, L, flight, u, a, n_boot=N_BOOT, seed=0):
    """The minimum of the fixed-cohort C over the lags u <= a: dict with C_min, its lag, u / mean L, the 90% flight-bootstrap band."""
    lags, C = cohort_C(numer, cnt, L, u, a)
    j = lags[int(np.argmin(C))]
    reach = (cnt[:, j] > 0) & (u[j] <= L)
    _, inv = np.unique(flight, return_inverse=True)
    sn = np.bincount(inv, numer[:, j] * reach, minlength=inv.max() + 1)  # the sums of each flight at the lag j
    sc = np.bincount(inv, cnt[:, j] * reach, minlength=inv.max() + 1)
    draws = np.random.default_rng(seed).integers(0, len(sn), (n_boot, len(sn)))
    boot = sn[draws].sum(1) / sc[draws].sum(1)
    return dict(c_min=float(C.min()), lag_m=float(u[j]), u_over_l=float(u[j] / L.mean()), l_mean_m=float(L.mean()),
                band=[float(np.percentile(boot, 5)), float(np.percentile(boot, 95))], pieces=len(L), flights=len(sn))


def alpha_arc(msd, cnt, L, u, a):
    """alpha*(s) = (1/2) d log MSD / d log s of the cohort in arc length, at the lags u <= a: the lags (m) and alpha*."""
    lags = np.flatnonzero(u <= a)
    reach = (cnt[:, lags] > 0) & (u[lags][None, :] <= L[:, None])
    M = (msd[:, lags] * reach).sum(0) / ((cnt[:, lags] + 1) * reach).sum(0)
    return u[lags], 0.5 * np.gradient(np.log(M), np.log(u[lags]))


def significant(m):
    """C_min below 0 with the whole band below 0."""
    return m["c_min"] < 0 and m["band"][1] < 0


def facts(fid, L, numer, cnt, msd, typ):
    flights = {t: int(len(np.unique(fid[typ == t]))) for t in TYPES}
    total = int(len(np.unique(fid)))
    assert sum(flights.values()) == total, (flights, total)  # every flight of the cache is of a declared open type
    out = dict(params=dict(n_boot=N_BOOT, scan_km=SCAN_KM, h_m=corr.H_M, cache=NAME), flights=dict(total=total, **flights),
               classes={}, scan={}, first_significant_km={})
    for t in TABLE_TYPES:
        out["classes"][t] = {}
        for a, b in CLASSES_KM:
            s = (typ == t) & (L >= a * 1e3) & (L < b * 1e3)
            out["classes"][t][f"{a}-{b}"] = minimum(numer[s], cnt[s], L[s], fid[s], U_M, a * 1e3, seed=a)
        out["scan"][t] = {}
        for a in range(SCAN_KM, 200, SCAN_KM):
            s = (typ == t) & (L >= a * 1e3) & (L < (a + SCAN_KM) * 1e3)
            out["scan"][t][str(a)] = minimum(numer[s], cnt[s], L[s], fid[s], U_M, a * 1e3, seed=a)
        sig = [a for a, m in out["scan"][t].items() if significant(m)]
        out["first_significant_km"][t] = int(sig[0]) if sig else None
    ul = [m["u_over_l"] for c in out["classes"].values() for m in c.values() if m["c_min"] < 0]
    out["u_over_l_range"] = [float(min(ul)), float(max(ul))]
    a, b = ALPHA_CLASS_KM
    s = (typ == ALPHA_TYPE) & (L >= a * 1e3) & (L < b * 1e3)
    s_m, alpha = alpha_arc(msd[s], cnt[s], L[s], U_M, a * 1e3)
    below = np.flatnonzero(alpha < 0.5)
    out["alpha_cohort"] = dict(type=ALPHA_TYPE, class_km=[a, b], pieces=int(s.sum()), last_lag_m=float(s_m[-1]), alpha_last=float(alpha[-1]),
                               first_below_half_m=float(s_m[below[0]]) if len(below) else None, s_m=s_m.tolist(), alpha=alpha.tolist())
    return out


TAG = {"Dist 2 pts": "Two", "Dist 3 pts": "Three", "Dist libre": "Libre", "Dist 1 pt": "One"}
EDGE = {50: "Fifty", 100: "Hundred", 150: "HundredFifty"}  # class named by its lower edge in km


def km(x):
    return num(x / 1e3, 1)


def macros(r):
    f, m = r["flights"], {}
    m["Flights"] = count(f["total"])
    for t in TYPES:
        m[f"Flights{TAG[t]}"] = count(f[t])
    for t, classes in r["classes"].items():
        for key, c in classes.items():
            n = TAG[t] + EDGE[int(key.split("-")[0])]
            est(m, f"CMin{n}", c["c_min"], c["band"])
            m[f"Lag{n}"] = km(c["lag_m"])
            m[f"UL{n}"] = num(c["u_over_l"])
            m[f"Flights{n}"] = count(c["flights"])
    a = r["alpha_cohort"]
    m.update(AlphaLast=num(a["alpha_last"]), AlphaLastKm=km(a["last_lag_m"]), AlphaHalfKm=km(a["first_below_half_m"]))
    for t, edge in r["first_significant_km"].items():
        m[f"FirstEdge{TAG[t]}"] = count(edge)
    m.update(ULMin=num(r["u_over_l_range"][0]), ULMax=num(r["u_over_l_range"][1]))
    return m


def write_macros(r, out=GENERATED):
    m = macros(r)
    assert all(k.isalpha() for k in m), [k for k in m if not k.isalpha()]
    out.mkdir(parents=True, exist_ok=True)
    (out / "turnback_macros.tex").write_text("".join(f"\\newcommand{{\\tb{k}}}{{{v}}}\n" for k, v in sorted(m.items())))
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--macros", action="store_true", help="write the macros from the JSON instead of computing it")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    path = args.out / "turnback_facts.json"
    if args.macros:
        print(f"{len(write_macros(json.loads(path.read_text())))} macros in {GENERATED}")
        return
    fid, L, numer, cnt, msd = load_pieces()
    r = facts(fid, L, numer, cnt, msd, flight_types(fid))
    args.out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r, indent=1))
    print(f"{path}: {r['flights']}, first significant {r['first_significant_km']}, u/L {r['u_over_l_range']}")


if __name__ == "__main__":
    main()
