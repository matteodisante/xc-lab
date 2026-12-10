"""Referee checks on the rho filter, on the departure-cut flights (items 1 and 2 of the referee round, 2026-12-10).

1. alpha* of correlated random walks with each terrain's measured route memory and clock, run through the same chained-MSD alpha* as the flights
   (selection_tests.alpha_chain = decomposition/aggregate.chain on the 250 m route): all walks and the walks with rho > 0.8, at the lags of the paper
   (1000, 2760, 9350 s), next to the real flights. This says how much of the open alpha* the filter builds in.
   Walk: heading = Brownian motion in arc length, C(u) = exp(-u / ell), step 250 m, ell = the pooled exponential memory length of the terrain
   (relief80dep_summary.json memory/regime/ell_m); clock = constant speed, the mean route speed of the terrain (summary clock/quantities/speed), so that a lag
   of tau seconds is the arc length v tau; lengths drawn from the real route lengths after departure (departure_3km.parquet: L - s_dep, flights with a departure,
   capped at 400 km = 1600 steps). rho of a walk = |end - start| / max distance from the start, as the flights. Band: percentiles PCT of a bootstrap over walks.
2. The selection checks of selection_tests.py on the same population:
   2a. cohorts of fixed length (routes of 40-80 km after departure), C at 5, 10, 20, 40 km, all flights against open flights: read from
       relief80dep_opening_legs.json (route_cohorts), no new run;
   2b. the filtered walk: walks with lengths of the cohort, C(u) of the cohort estimator for all walks and for rho > 0.8, at 10 and 20 km, ell as above.
   (The cut null, test 1 "before the farthest point", is in relief80dep_selection.json.)

Output: out/freeze/relief80dep_referee_null.json (XC_FREEZE=1; else out/).

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 2 uv run python -m analyses.motion.paper.referee_null
"""

import json
import os
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.model import noturn_memory as nm
from analyses.motion.model import turn_decomp as td
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.paper import selection_tests as st

HERE = Path(__file__).parent
SRC = HERE / "out" / "freeze" if fz.FREEZE else HERE / "out"
OUT = fz.out("relief80dep_referee_null.json")
TERR = st.TERR
LONG = st.LONG
LAGS_S = (1000, 2760, 9350)
N_WALKS = 20000
N_BOOT = fz.nboot(200)
MAX_STEPS = 1600
SEED = 20261210
COHORT = "40-80"
C_KM = (5, 10, 20, 40)


def summary():
    return json.loads((SRC / "relief80dep_summary.json").read_text())


def terrain_inputs(s=None):
    """{terrain short: (ell_m, speed m/s)} of the pooled summary."""
    s = s or summary()
    return {t: (float(s["terrains"][t]["memory"]["regime"]["ell_m"]), float(s["terrains"][t]["clock"]["quantities"]["speed"]["value"])) for t in TERR}


def lengths_after_departure():
    """{terrain short: route lengths (m) after departure of the flights with a departure} and the real share of rho > HIGH, per terrain."""
    t = pd.read_parquet(dp.TABLE)
    t = t[t["t_dep"].notna()]
    out = {}
    for short, long in st.LONG.items():
        d = t[t["terrain"] == long]
        out[short] = (d["L"].to_numpy(float) - d["s_dep"].to_numpy(float), float((d["opening_class"] == "open").mean()))
    return out


def alpha_at(u_km, a, u_target_km):
    """alpha* interpolated at u_target (log u), NaN outside the kept lags."""
    u_km, a = np.asarray(u_km, float), np.asarray(a, float)
    if len(u_km) < 2 or not (u_km[0] <= u_target_km <= u_km[-1]):
        return np.nan
    return float(np.interp(np.log(u_target_km), np.log(u_km), a))


def walks_alpha(ell_m, speed, lengths_m, n_walks, rng, n_boot=N_BOOT, lags_s=LAGS_S):
    """alpha* of n_walks correlated random walks (lengths drawn from lengths_m) at the arc lengths v tau, tau in lags_s: all walks and walks with rho > opening.HIGH.
    Returns {"share_open", "n_walks", "n_open", "u_km": {tau: v tau}, "all": {tau: {value, band}}, "open": {...}}."""
    L = rng.choice(lengths_m, n_walks)
    n_steps = np.maximum(np.minimum((L / st.STEP_M).astype(int), MAX_STEPS), 8)
    ks = nm.KS
    S2, CN, rho = [], [], []
    for ns in np.unique(n_steps):
        m = int((n_steps == ns).sum())
        T = st.crw_tangents(int(ns), ell_m, rng, m)
        P = np.concatenate([np.zeros((m, 1, 2)), np.cumsum(T, axis=1)], axis=1)
        d = np.hypot(P[..., 0], P[..., 1])
        rho.append(d[:, -1] / np.maximum(d.max(axis=1), 1e-12))
        for i in range(m):
            a, c = st.walk_msd(P[i], ks)
            S2.append(a)
            CN.append(c)
    # the walks were generated in the order of np.unique(n_steps): the order of rho, S2, CN and of the sorted n_steps agree
    n_sorted = np.sort(n_steps)
    S2, CN, rho = np.array(S2), np.array(CN), np.concatenate(rho)
    out = {"n_walks": int(n_walks), "ell_m": float(ell_m), "speed_ms": float(speed), "share_open": float((rho > opening.HIGH).mean()),
           "n_open": int((rho > opening.HIGH).sum()), "u_km": {str(t): speed * t / 1e3 for t in lags_s}}
    for name, sel in (("all", np.ones(len(rho), bool)), ("open", rho > opening.HIGH)):
        u, a = st.alpha_chain(S2[sel], CN[sel], n_sorted[sel], ks)
        r = {str(t): {"value": alpha_at(u, a, speed * t / 1e3)} for t in lags_s}
        draws = {str(t): [] for t in lags_s}
        idx_all = np.flatnonzero(sel)
        for _ in range(n_boot):
            i = idx_all[rng.integers(0, len(idx_all), len(idx_all))]
            ub, ab = st.alpha_chain(S2[i], CN[i], n_sorted[i], ks)
            for t in lags_s:
                draws[str(t)].append(alpha_at(ub, ab, speed * t / 1e3))
        for t in lags_s:
            r[str(t)]["band"] = fz.lo_hi(np.array(draws[str(t)]))
        out[name] = r
    return out


def boot_c(S, N, rng, n_boot=N_BOOT):
    """C = sum S / sum N per lag; (value, lo, hi) of the bootstrap over walks (band PCT)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        val = S.sum(0) / N.sum(0)
        draws = np.empty((n_boot, S.shape[1]))
        for b in range(n_boot):
            i = rng.integers(0, len(S), len(S))
            draws[b] = S[i].sum(0) / N[i].sum(0)
    lo, hi = fz.band(draws)
    return val, lo, hi


def walks_cohort(ell_m, lengths_m, lo_km, hi_km, n_walks, rng, n_boot=N_BOOT):
    """The filtered walk (test 2b): walks with lengths drawn from the real routes of the cohort [lo_km, hi_km); C(u) of the cohort estimator (lags up to the lower edge) for all
    walks and for rho > HIGH, with the exponential memory exp(-u / ell) for reference. {u_km, share_open, all: {value, band}, open: {...}, C_at_km: {km: {all, open, gain}}}."""
    L = lengths_m[(lengths_m >= lo_km * 1e3) & (lengths_m < hi_km * 1e3)]
    L = rng.choice(L, n_walks)
    n_steps = np.maximum((L / st.STEP_M).astype(int), 2)
    ks = td.KS_COH
    nl = int(np.searchsorted(ks * st.STEP_M, lo_km * 1e3, side="right"))
    S_, N_, rho = [], [], []
    for ns in np.unique(n_steps):
        m = int((n_steps == ns).sum())
        T = st.crw_tangents(int(ns), ell_m, rng, m)
        rho.append(st.rho_of(T))
        S, N = st.walk_sums(T)
        S_.append(S[:, :nl])
        N_.append(N[:, :nl])
    S, N, rho = np.concatenate(S_), np.concatenate(N_), np.concatenate(rho)
    sel = rho > opening.HIGH
    u = ks[:nl] * st.STEP_M / 1e3
    res = {"u_km": u.tolist(), "share_open": float(sel.mean()), "n_walks": int(n_walks), "n_open": int(sel.sum()), "exp_memory": np.exp(-u * 1e3 / ell_m).tolist()}
    for name, m in (("all", np.ones(len(rho), bool)), ("open", sel)):
        v, lo, hi = boot_c(S[m], N[m], rng, n_boot)
        res[name] = {"value": v.tolist(), "band": [lo.tolist(), hi.tolist()]}
    res["C_at_km"] = {}
    for km in C_KM:
        if km > lo_km:
            continue
        i = int(np.argmin(np.abs(u - km)))
        res["C_at_km"][str(km)] = {"u_km": float(u[i]), "all": res["all"]["value"][i], "open": res["open"]["value"][i], "gain": res["open"]["value"][i] - res["all"]["value"][i]}
    return res


def real_alpha(s=None):
    """Real alpha* of the flights at LAGS_S: pooled (all flights of the terrain), open and returned class, flight and route object; {terrain: {group: {object: {tau: {value, band}}}}}.
    2760 s is the lag of the 3000 s target on the grid (series of the JSON); a lag a class does not reach is left out."""
    s = s or summary()
    O = json.loads((SRC / "relief80dep_opening.json").read_text())["alpha"]
    out = {}
    for t, long in st.LONG.items():
        out[t] = {}
        T = s["terrains"][t]
        lags = T["alpha"]["lags"]
        for obj in ("flight", "route"):
            ser = T["alpha"]["series"][obj]
            q = {}
            for tau in LAGS_S:
                i = lags.index(tau)
                q[str(tau)] = {"value": ser["value"][i], "band": [ser["band"][0][i], ser["band"][1][i]]}
            out[t].setdefault("all", {})[obj] = q
        for cl in ("open", "returned"):
            c = O[f"{long}/{cl}"]
            ll = c["lags"]
            for obj in ("flight", "route"):
                ser = c["alpha_series"][obj]
                q = {}
                for tau in LAGS_S:
                    if tau in ll:  # the lags of a class end where fewer than 100 flights are left
                        i = ll.index(tau)
                        q[str(tau)] = {"value": ser["value"][i], "band": [ser["band"][0][i], ser["band"][1][i]]}
                out[t].setdefault(cl, {})[obj] = q
    return out


def cohorts_real(legs):
    """Test 2a on the departure-cut routes: C at C_KM of the cohort of routes of 40-80 km (after departure), all flights against open, from route_cohorts of the legs JSON."""
    out = {}
    for t, long in st.LONG.items():
        out[t] = {}
        for cl in ("all", "open"):
            r = legs["groups"][f"{long}/{cl}"]["route_cohorts"][COHORT]
            out[t][cl] = {"n_units": r["n_units"], "mean_L_km": r["mean_L_km"], "C_at_km": {str(k): r["C_at_km"].get(str(k)) for k in C_KM}}
    return out


def main():
    s = summary()
    inp = terrain_inputs(s)
    lengths = lengths_after_departure()
    legs = json.loads((SRC / "relief80dep_opening_legs.json").read_text())
    rng = np.random.default_rng(SEED)
    res = {"params": {"n_walks": N_WALKS, "n_boot": N_BOOT, "level": fz.LEVEL / 100, "seed": SEED, "step_m": st.STEP_M, "max_steps": MAX_STEPS, "lags_s": LAGS_S, "rho_open": opening.HIGH,
                      "cohort": COHORT, "ell_m": {t: inp[t][0] for t in TERR}, "speed_ms": {t: inp[t][1] for t in TERR},
                      "model": "heading = Brownian motion in arc length, C(u) = exp(-u / ell); constant speed; lengths = real routes after departure; band = percentiles of a bootstrap over walks"},
           "real": real_alpha(s), "alpha_null": {}, "test2a_cohorts": cohorts_real(legs), "test2b_filtered_walk": {}}
    for t in TERR:
        ell, v = inp[t]
        L, real_share = lengths[t]
        res["alpha_null"][t] = walks_alpha(ell, v, L, N_WALKS, rng)
        res["alpha_null"][t]["real_share_open"] = real_share
        a = res["alpha_null"][t]
        print(t, "share open walks", round(a["share_open"], 3), "real", round(real_share, 3), {k: (round(a["all"][k]["value"], 3), round(a["open"][k]["value"], 3)) for k in a["all"]}, flush=True)
        lo, hi = (float(x) for x in COHORT.split("-"))
        r = walks_cohort(ell, L, lo, hi, N_WALKS, rng)
        d = L[(L >= lo * 1e3) & (L < hi * 1e3)]
        long = LONG[t]
        r["real_share_open"] = float((pd.read_parquet(dp.TABLE).query("terrain == @long and t_dep == t_dep and (L - s_dep) >= @lo * 1000 and (L - s_dep) < @hi * 1000")["opening_class"] == "open").mean())
        r["n_real"] = int(len(d))
        res["test2b_filtered_walk"][t] = r
        print(t, "cohort walks gain", {k: round(v_["gain"], 3) for k, v_ in r["C_at_km"].items()}, "share open", round(r["share_open"], 3), "real", round(r["real_share_open"], 3), flush=True)
    fz.stamp(res, "relief80, cohort walks and filtered walks after the departure cut (dep3km)")
    OUT.write_text(json.dumps(res, indent=1))
    print("->", OUT)


if __name__ == "__main__":
    main()
