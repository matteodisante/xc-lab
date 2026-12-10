"""The numbers of the groups paper on the relief80 populations, in one JSON: out/relief80_groups_summary.json.

From the runs of alpha.py, memory.py, clock_sag.py and durations.py on the subsets (folders out/relief80/<subset>/): the three terrains (lowland, low, high),
high in the Alps and in the Pyrenees, each terrain x measured-opening class (returned rho < 0.2, open rho > 0.8; paper/opening.py) and each terrain without the
proxy team flights (team_proxy.py). S = solo flights, A = alone time of flights with group time, G = group time.

Per subset: the stretches of S, A, G; alpha* of the flight, of route + clock and of the route (uniform speed) with the gaps G - A and A - S against the lag
(value and 90% band, pilot x block bootstrap, 200 draws per grouping), the peak of G - A in 500-3000 s and its value at long lags, the range of A - S;
C(u) of S, A, G and of G - A at 1, 10 and 30 km; the clock (per hour, shares, mean durations of glides, searches, climbs; differences and ratios) of the
terrains and classes. Over the whole cache: the share of the G time and of the A time in each opening class per terrain (composition) with the difference G - A,
and the share of the time of each population that lies before the departure (group time at launch).

    common/memguard.sh 2 uv run python -m analyses.motion.group.summary_sag
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "") / "relief80"  # the number freeze (XC_FREEZE=1) has its own folder: out/freeze/
SUMMARY = HERE / "out" / ("freeze" if fz.FREEZE else "") / "relief80_groups_summary.json"
TERRAINS = ("lowland", "low", "high")
CLASSES = ("returned", "open")
REGIONS = ("high_alps", "high_pyrenees")
OBJECTS = {"flight": "_flight", "route_clock": "", "route": "_route"}
PAIRS = ("G-A", "A-S")
AT_LAGS = (300, 1000, 2000, 3000, 5000, 9350)  # s
AT_KM = (1, 10, 30)
TOL = 0.2  # a quoted lag is the grid lag within this ln distance of the asked one (the grid is about 0.2 apart in ln at long lags)


def at_lag(lags, q, tau, tol=TOL):
    """{"lag", "value", "band"} of the quote q ({"value", "band": [lo, hi]}) at the grid lag nearest to tau, or None if the grid stops short of tau (by more than tol in ln)."""
    lags = np.asarray(lags, float)
    j = int(np.argmin(np.abs(np.log(lags) - np.log(tau))))
    if abs(np.log(lags[j]) - np.log(tau)) > tol:
        return None
    return {"lag": int(lags[j]), "value": q["value"][j], "band": [q["band"][0][j], q["band"][1][j]]}


def gap_summary(lags, q):
    """The series and the numbers of a gap quote over the lags: series (lags, value, lo, hi), the value at AT_LAGS and at the last lag, the maximum over
    500-3000 s (peak), the lags where the band excludes 0 (share and list of the first lag), and the largest |value| (max_abs, at lag max_abs_lag)."""
    lags, v = np.asarray(lags, float), np.asarray(q["value"], float)
    lo, hi = np.asarray(q["band"][0], float), np.asarray(q["band"][1], float)
    ok = ~np.isnan(v)
    win = ok & (lags >= 500) & (lags <= 3000)
    peak = None
    if win.any():
        j = int(np.flatnonzero(win)[np.argmax(v[win])])
        peak = {"lag": int(lags[j]), "value": float(v[j]), "band": [float(lo[j]), float(hi[j])]}
    excl = ok & ((lo > 0) | (hi < 0))
    last = int(np.flatnonzero(ok)[-1]) if ok.any() else None
    jm = int(np.nanargmax(np.abs(v))) if ok.any() else None
    return {"series": {"lags": lags.tolist(), "value": v.tolist(), "lo": lo.tolist(), "hi": hi.tolist()},
            "at": {str(t): at_lag(lags[ok], {"value": v[ok], "band": [lo[ok], hi[ok]]}, t) if ok.any() else None for t in AT_LAGS},
            "last": None if last is None else {"lag": int(lags[last]), "value": float(v[last]), "band": [float(lo[last]), float(hi[last])]},
            "peak": peak, "share_lags_band_excludes_zero": float(excl[ok].mean()) if ok.any() else None,
            "min": float(np.nanmin(v)) if ok.any() else None, "max": float(np.nanmax(v)) if ok.any() else None,
            "max_abs": None if jm is None else float(abs(v[jm])), "max_abs_lag": None if jm is None else int(lags[jm])}


def memory_summary(m):
    """C(u) of S, A, G and the gaps G - A, A - S at AT_KM (value and band), and the exponential length l of the tail (m)."""
    out = {"C": {}, "gap": {}, "ell_m": {}}
    for k in "SAG":
        p = m["population"][k]
        if p.get("empty"):
            continue
        u = np.array(p["u_m"])
        out["C"][k] = {str(x): at_lag(u, p["C"], x * 1000.0) for x in AT_KM}
        out["ell_m"][k] = p["tail"]["exp"]["ell_m"]["value"]
    for g, v in m["gap"].items():
        u = np.array(v["u_m"])
        out["gap"][g] = {str(x): at_lag(u, v["gap"], x * 1000.0) for x in AT_KM}
    return out


def subset_summary(folder):
    """The numbers of the run files of one folder of out/relief80 (those that exist)."""
    res = {}
    f = folder / "alpha.json"
    if f.exists():
        a = json.loads(f.read_text())
        res["counts"] = a["counts"]
        res["last_lag"] = {k: a["population"][k]["last_lag"] for k in "SAG"}
        res["flights_at_last_lag"] = {k: a["population"][k]["flights"][-1] for k in "SAG"}
        res["alpha"] = {}
        for obj, suffix in OBJECTS.items():
            if "gap" + suffix not in a:
                continue
            res["alpha"][obj] = {g: gap_summary(a["gap" + suffix][g]["lags"], a["gap" + suffix][g]["gap"]) for g in PAIRS if g in a["gap" + suffix]}
    f = folder / "memory.json"
    if f.exists():
        res["memory"] = memory_summary(json.loads(f.read_text()))
    f = folder / "clock.json"
    if f.exists():
        c = json.loads(f.read_text())
        res["clock"] = {"counts": c["counts"], "population": {k: {q: v["value"] for q, v in c["population"][k].items()} for k in "SAG"},
                        "population_band": {k: {q: v["band"] for q, v in c["population"][k].items()} for k in "SAG"},
                        "diff": c["diff"], "ratio": c["ratio"]}
    f = folder / "durations.json"
    if f.exists():
        d = json.loads(f.read_text())
        res["durations"] = {ph: {"mean_s": {k: v[k]["mean"]["value"] for k in "SAG"}, "median_s": {k: v[k]["median"]["value"] for k in "SAG"},
                                 "G-A_mean": v["G-A"]["mean"], "G/A_mean": v.get("G/A", {}).get("mean"), "best_law": {k: v[k]["best_law"] for k in "SAG"}}
                            for ph, v in d["phases"].items() if ph in ("glide", "search", "climb")}
    return res


def composition_and_departure():
    """From the cache of run_group.py: the share of G (and A, S) time in each opening class per terrain, with the bootstrap of the pilot x block cells; the
    share of the time of each population before the departure, per terrain."""
    from analyses.motion.decomposition import aggregate, selection, twoway
    from analyses.motion.group import load, run_group
    from analyses.motion.group import populations as pop
    fl = load.files()
    meta = load.read_meta(fl)
    ranges = selection.piece_ranges(load.STEP1 / load.STEP1_NAME)
    label = pd.Series(ranges["range"].to_numpy(), index=ranges["flight_id"].to_numpy(np.int64) * load.PIECE_KEY + ranges["piece"].to_numpy(np.int64))
    key = meta["flight_id"].astype(np.int64) * load.PIECE_KEY + meta["piece"].astype(np.int64)
    terrain = pd.Series(label.reindex(key).to_numpy()).str.split("/").str[0].to_numpy()
    rho = pd.read_parquet(load.OPENING_TABLE, columns=["flight_id", "opening_class"]).set_index("flight_id")["opening_class"]
    cls = rho.reindex(meta["flight_id"]).fillna("unknown").to_numpy()
    cell, pilot, block, counts = load.cells(meta)
    n_cells = len(pilot)
    classes = ("returned", "between", "open", "unknown")
    columns = [(t, c) for t in TERRAINS for c in classes]
    M = np.zeros((3, n_cells, len(columns)))
    for p in range(3):
        for j, (t, c) in enumerate(columns):
            m = (meta["population"] == p) & (terrain == t) & (cls == c) & meta["inside"]
            M[p, :, j] = np.bincount(cell[m], meta["T"][m], minlength=n_cells)
    w = np.vstack([np.ones((1, n_cells)), counts.astype(float)])
    W = np.stack([w @ M[p] for p in range(3)])  # (population, draws, columns)
    comp = {}
    for ti, t in enumerate(TERRAINS):
        sl = slice(ti * len(classes), (ti + 1) * len(classes))
        share = W[:, :, sl] / W[:, :, sl].sum(2, keepdims=True)  # (population, draws, classes)
        comp[t] = {"hours": {pop.NAMES[p]: float(W[p, 0, sl].sum() / 3600) for p in range(3)}}
        for ci, c in enumerate(classes):
            comp[t][c] = {**{pop.NAMES[p]: twoway.quote(share[p, :, ci]) for p in range(3)},
                          "G-A": twoway.quote(share[2, :, ci] - share[1, :, ci])}
    # the time before the departure, per terrain and population (seconds of the kept pieces of the whole flight)
    dep = {t: np.zeros((3, 2)) for t in TERRAINS}
    n_flights = dict.fromkeys(TERRAINS, 0)
    n_no_dep = dict.fromkeys(TERRAINS, 0)
    for f in fl:
        z = np.load(f)
        t = pd.Series(z["fl_label"]).str.split("/").str[0].to_numpy() if len(z["fl_label"]) else np.array([])
        ok = load.in_population(z["fl_flight_id"])  # motion's flights only
        for name in TERRAINS:
            m = (t == name) & ok
            dep[name] += z["fl_seconds"][m].sum(0)
            n_flights[name] += int(m.sum())
            n_no_dep[name] += int(np.isnan(z["fl_t_dep"][m]).sum())
    departure = {t: {"flights": n_flights[t], "flights_without_departure": n_no_dep[t],
                     "share_before_departure": {pop.NAMES[p]: float(dep[t][p, 0] / max(dep[t][p].sum(), 1)) for p in range(3)},
                     "hours_before_departure": {pop.NAMES[p]: float(dep[t][p, 0] / 3600) for p in range(3)},
                     "hours_after_departure": {pop.NAMES[p]: float(dep[t][p, 1] / 3600) for p in range(3)}} for t in TERRAINS}
    counts = {t: {pop.NAMES[p]: {"stretches": int(m.sum()), "flights": int(np.unique(meta["flight_id"][m]).size), "pilots": int(np.unique(meta["pilot"][m]).size),
                                 "hours": float(meta["T"][m].sum() / 3600), "median_s": float(np.median(meta["T"][m])), "over_one_hour": int((meta["T"][m] >= 3600).sum())}
                  for p in range(3) for m in [(meta["population"] == p) & (terrain == t) & meta["inside"]]} for t in TERRAINS}
    return {"composition": comp, "departure": departure, "counts": counts, "run": run_group.totals(fl[0].parent)}


def main():
    res = {"subsets": {}}
    names = [*TERRAINS, *REGIONS] + [f"{t}_{c}" for t in TERRAINS for c in CLASSES] + [f"{t}_noteam" for t in TERRAINS]
    for n in names:
        if (OUT / n).exists():
            res["subsets"][n] = subset_summary(OUT / n)
    f = OUT / "team_proxy.json"
    if f.exists():
        res["team_proxy"] = json.loads(f.read_text())
    res.update(composition_and_departure())
    fz.stamp(res, "relief80, groups summary (S, A, G description)", departure=None)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(res))
    print({n: sorted(v) for n, v in res["subsets"].items()})


if __name__ == "__main__":
    main()
