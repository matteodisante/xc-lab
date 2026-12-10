"""Ground-frame inputs of the model paper (phase C): the OUTWARD part of every flight, from the departure to the farthest point from the take-off.

Why the outward part of all flights: an open flight is selected on its outcome (no late reversal), so inputs measured on open flights alone understate the reversals of a walk that is not yet
told to come back. The outward part of any flight (open, between, returned) is the walk before the pilot decides to go home. Both are reported side by side (`group` open / all).

Per flight (`outward_features`, shared by the data and by the simulated routes so that the model is read by the same code as the data):
  route      coarse route (500 m) cut at the departure (arc s_dep) and at the farthest point from the take-off (arc s_far); L_out = s_far - s_dep
  legs       the detected turn-backs (3 km chords, >= 120 deg) of the outward part, those within one detector window (W_M) of the farthest point left out (the turn at the farthest point is
             the decision to go home, not a reversal of the walk); events = departure + turn-backs, the last leg censored at L_out (Kaplan-Meier of paper/referee_tails.py)
  heading    `relief80_legs.flight_vector` of the outward route (C(u), C_0(u): pairs with no turn-back between them; mean cosine of the detected turn-backs)
  way home   after the farthest point: length-weighted mean cosine between the direction of each coarse step and the bearing from the step to the take-off, steps farther than HOME_MIN_M from the take-off

Stage `build`: one chunk_<n>.npz per chunk of the relief80 cache (resumable) on SSD_DATA. Stage `summary`: out/freeze/outward_legs.json (XC_FREEZE=1: pigeonhole bootstrap pilot x day, 1000 draws, 95%)
and out/freeze/outward_draws.npz (S(l) draws, the input draws of the ladder).

    common/memguard.sh 1.5 python -m analyses.motion.model.outward --stage build --workers 3
    XC_FREEZE=1 common/memguard.sh 2 python -m analyses.motion.model.outward --stage summary
"""

import argparse
import glob
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dp
from analyses.motion.paper import referee_tails as rtl
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import relief80_legs as rl
from analyses.motion.unified import turnbacks as tb

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "")
SHARED = Path("/Volumes/SSD_DATA/xc-lab/motion/model/freeze")
CACHE = Path("/Volumes/SSD_DATA/xc-lab/motion/model/outward_dep3km")
MARGIN_M = tb.W_M  # turn-backs within one detector window of the farthest point belong to the decision to go home
HOME_MIN_M = 3000.0  # steps closer than this to the take-off are left out of the way-home heading (the bearing is ill defined near it)
MIN_STEP_M = 100.0
TERRAINS = ("LL", "LM", "HM")
LONG = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
GROUPS = ("open", "all", "nonopen")
CLASS_OF = {"open": 0, "between": 1, "returned": 2}
NB = len(rtl.EDGES_KM) - 1
KM_AT = (1, 2, 3, 10)


# ------------------------------------------------------------------------------------------------------------ 1. one flight
def far_index(cx, cy):
    """Index of the coarse point farthest from the first point (the take-off)."""
    return int(np.argmax(np.hypot(np.asarray(cx) - cx[0], np.asarray(cy) - cy[0])))


def way_home_cos(cx, cy, k_far):
    """(sum of cos * step length, sum of step length) over the coarse steps after the farthest point: cos between the step and the bearing from the step's midpoint to the take-off (cx[0], cy[0]);
    steps shorter than MIN_STEP_M or with the midpoint closer than HOME_MIN_M to the take-off are left out."""
    x, y = np.asarray(cx, float)[k_far:], np.asarray(cy, float)[k_far:]
    if len(x) < 2:
        return 0.0, 0.0
    dx, dy = np.diff(x), np.diff(y)
    mx, my = (x[:-1] + x[1:]) / 2 - cx[0], (y[:-1] + y[1:]) / 2 - cy[0]
    step, dist = np.hypot(dx, dy), np.hypot(mx, my)
    ok = (step >= MIN_STEP_M) & (dist >= HOME_MIN_M)
    if not ok.any():
        return 0.0, 0.0
    cos = -(dx * mx + dy * my)[ok] / (step[ok] * dist[ok])
    return float((cos * step[ok]).sum()), float(step[ok].sum())


def outward_features(cs, cx, cy, tb_s, tb_ang, s_dep):
    """dict of the outward part of one flight: coarse route (cs, cx, cy), turn-backs (tb_s arc, tb_ang rad) and the arc of the departure; None when there is no outward part after the departure
    (the farthest point is not beyond the departure, or the part is shorter than two coarse points). Keys: L_out (m), tb_rel (arcs from the departure, m, before s_far - MARGIN_M), V (flight_vector
    of the outward route or None), home (sum cos * length, length), k_far."""
    cs, cx, cy = np.asarray(cs, float), np.asarray(cx, float), np.asarray(cy, float)
    tb_s, tb_ang = np.asarray(tb_s, float), np.asarray(tb_ang, float)
    k = far_index(cx, cy)
    s_far = float(cs[k])
    if not s_far > s_dep:
        return None
    cut = rl.cut_route(cs, cx, cy, tb_s, tb_ang, s_dep)
    if cut is None:
        return None
    ccs, ccx, ccy, ts, ta = cut
    L = s_far - s_dep
    m = np.searchsorted(ccs, L, side="right")  # points with arc <= L; the far point is the last
    if m < 2:
        return None
    ocs, ocx, ocy = ccs[:m], ccx[:m], ccy[:m]
    if ocs[-1] < L:  # the far point lies on the last coarse point; arc differences from the interpolated departure make it equal up to rounding
        ocs, ocx, ocy = np.r_[ocs, L], np.r_[ocx, cx[k]], np.r_[ocy, cy[k]]
    keep = ts < L - MARGIN_M
    ts_o, ta_o = ts[keep], ta[keep]
    return {"L_out": L, "tb_rel": np.sort(ts_o), "V": rl.flight_vector(ocs, ocx, ocy, ts_o, ta_o) if ocs[-1] > 0 else None, "home": way_home_cos(cx, cy, k), "k_far": k}


def sim_route(x, y, n, t_dep):
    """(cs, cx, cy, tb_s, tb_ang, s_dep) of a simulated 1 s track x, y (m, t = 0 .. n s): the coarse route, the detector and the arc of the departure time t_dep, as `estimate.route_vector`; s_dep None
    when the departure is not inside the route."""
    t = np.arange(n + 1, dtype=float)
    k = tb.coarse(t, x[:n + 1], y[:n + 1])
    px, py, pt = x[:n + 1][k], y[:n + 1][k], t[k]
    s = tb.arc(px, py)
    s_tb, ang, _ = tb.turnbacks(px, py)
    i = int(np.searchsorted(pt, t_dep, side="right"))
    if not 0 < i < len(pt):
        return s, px, py, s_tb, ang, None
    f = (t_dep - pt[i - 1]) / (pt[i] - pt[i - 1]) if pt[i] > pt[i - 1] else 0.0
    return s, px, py, s_tb, ang, float(s[i - 1] + f * (s[i] - s[i - 1]))


def leg_hist(L_out, tb_rel):
    """(events, censored) per bin of EDGES_KM of the legs of one outward part (`referee_tails.leg_histograms`)."""
    return rtl.leg_histograms(L_out, tb_rel)


# ------------------------------------------------------------------------------------------------------------ 2. the cache
G = {}


def chunk(f):
    """One chunk file of the relief80 cache -> CACHE/<name>.npz: per flight with an outward part: row of the flights table, cls, L_out, E (NB), C (NB), n_tb, home sum, home length; and the summed feature
    vectors per terrain|group (V_<terrain>_<group>)."""
    out = CACHE / Path(f).name
    if out.exists():
        return Path(f).name, 0
    z = np.load(f)
    oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
    cs, cx, cy = (z[k].astype(float) for k in ("cs", "cx", "cy"))
    tbs, tba = z["tb_s"].astype(float), z["tb_ang"].astype(float)
    rec = {k: [] for k in ("row", "cls", "L", "E", "C", "n_tb", "hs", "hw")}
    V = {}
    for r in range(len(z["i"])):
        i = G["base"][f] + r  # row of the flights table (`z["i"]` indexes the populations table)
        s_dep = G["s_dep"][i]
        if np.isnan(s_dep) or G["terr"][i] < 0:
            continue
        a, b, c, e = oc[r], oc[r + 1], ot[r], ot[r + 1]
        o = np.argsort(tbs[c:e])
        f_ = outward_features(cs[a:b], cx[a:b], cy[a:b], tbs[c:e][o], tba[c:e][o], s_dep)
        if f_ is None:
            continue
        E, C = leg_hist(f_["L_out"], f_["tb_rel"])
        rec["row"].append(i), rec["cls"].append(G["cls"][i]), rec["L"].append(f_["L_out"]), rec["E"].append(E), rec["C"].append(C)
        rec["n_tb"].append(len(f_["tb_rel"])), rec["hs"].append(f_["home"][0]), rec["hw"].append(f_["home"][1])
        if f_["V"] is not None:
            for g in ("all",) + (("open",) if G["cls"][i] == 0 else ("nonopen",)):
                key = f"V_{TERRAINS[G['terr'][i]]}_{g}"
                V[key] = V[key] + f_["V"] if key in V else f_["V"].copy()
    tmp = CACHE / ("tmp_" + Path(f).name)
    np.savez(tmp, row=np.array(rec["row"], np.int64), cls=np.array(rec["cls"], np.int8), L=np.array(rec["L"]), E=np.array(rec["E"], np.float32).reshape(-1, NB),
             C=np.array(rec["C"], np.float32).reshape(-1, NB), n_tb=np.array(rec["n_tb"], np.int32), hs=np.array(rec["hs"]), hw=np.array(rec["hw"]), **V)
    tmp.rename(out)
    return Path(f).name, len(rec["row"])


def run_build(workers, limit=None):
    fl = rc.load_flights(with_profile90=False)
    d = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep", "opening_class"])
    assert (d["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    G["s_dep"] = d["s_dep"].to_numpy(float)
    G["cls"] = d["opening_class"].map(CLASS_OF).fillna(-1).to_numpy().astype(int)
    G["terr"] = fl["profile_80"].map({v: i for i, v in enumerate(LONG.values())}).fillna(-1).to_numpy().astype(int)
    G["base"], o = {}, 0
    for f in rc.chunk_files():
        G["base"][f] = o
        o += len(np.load(f)["i"])
    assert o == len(fl)
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [f for f in rc.chunk_files() if not (CACHE / Path(f).name).exists()]
    todo = todo[:limit] if limit else todo
    print(len(todo), "chunks to do", flush=True)
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        for n, (name, nf) in enumerate(pool.imap_unordered(chunk, todo), 1):
            if n % 10 == 0 or n == len(todo):
                print(f"[{n}/{len(todo)}] {name}: {nf} flights {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------------------ 3. statistics
def read_cache():
    """(dict of per-flight arrays concatenated, {terrain|group: summed feature vector})."""
    zs = [np.load(f) for f in sorted(glob.glob(str(CACHE / "chunk_*.npz")))]
    d = {k: np.concatenate([z[k] for z in zs]) for k in ("row", "cls", "L", "E", "C", "n_tb", "hs", "hw")}
    V = {}
    for z in zs:
        for k in z.files:
            if k.startswith("V_"):
                V[k[2:]] = V[k[2:]] + z[k] if k[2:] in V else z[k].copy()
    return d, V


def km_cell(E, C, x_km=None):
    """Kaplan-Meier of the legs from the summed histograms: dict(S, at_risk, x_end, S_end, hazard (per bin))."""
    S, at = rtl.km(E, C)
    ends = np.flatnonzero(at >= rtl.MIN_AT_RISK)
    k = int(ends[-1]) if len(ends) else 0
    return {"S": S, "at_risk": at, "k_end": k, "x_end_km": float(rtl.EDGES_KM[1:][k]), "S_end": float(S[k])}


def summary():
    fl = rc.load_flights(with_profile90=False)
    d, V = read_cache()
    n_boot = fz.nboot(200)
    tw = rc.TwoWay(fl, n_boot=n_boot, seed=rc.SEED)
    t_of = fl["profile_80"].map({v: k for k, v in LONG.items()}).to_numpy()
    terr, cls = t_of[d["row"]], d["cls"]
    res = {"cells": {}, "definition": fz.label(
        "ground-frame OUTWARD part of every flight with a departure (3 km): from the departure to the farthest point from the take-off; groups: open (rho > 0.8), nonopen (rho <= 0.8), all; legs: Kaplan-Meier, "
        "events = departure + turn-backs (3 km chords, >= 120 deg) before the farthest point minus one detector window, last leg censored; rate = turn-backs per 100 km of the outward part; C_0: "
        "relief80_legs.flight_vector of the outward route; way home: length-weighted mean cos between the coarse step and the bearing to the take-off after the farthest point (steps beyond 3 km of the "
        f"take-off); bands 95%, pigeonhole pilot x day, {n_boot} draws")}
    arrays = {}
    for code in TERRAINS:
        for g in GROUPS:
            m = (terr == code) & ((cls == 0) if g == "open" else (cls > 0) if g == "nonopen" else (cls >= 0))
            if m.sum() < 30:
                continue
            idx = np.flatnonzero(m)
            w0 = np.ones(len(idx))
            ww = [tw.w(b)[d["row"][idx]] for b in range(n_boot)]
            km0 = km_cell(d["E"][idx].sum(0), d["C"][idx].sum(0))
            draws = np.array([rtl.km(w @ d["E"][idx], w @ d["C"][idx])[0] for w in ww])
            rate = lambda w: 1e5 * (w @ d["n_tb"][idx]) / (w @ d["L"][idx])
            home = lambda w: (w @ d["hs"][idx]) / max(w @ d["hw"][idx], 1e-9)
            x = rtl.EDGES_KM[1:]
            fit = rtl.window_fit(x, km0["S"], rtl.X_MIN_KM, km0["x_end_km"])
            lo, hi = fz.band(draws)
            cell = {"flights": int(m.sum()), "pilots": int(len(set(fl["pilot"].to_numpy()[d["row"][idx]]))), "turnbacks": int(d["n_tb"][idx].sum()), "km": float(d["L"][idx].sum() / 1e3),
                    "rate_per_100km": {"value": rate(w0), "band": fz.lo_hi(np.array([rate(w) for w in ww]))},
                    "legs": {"x_km": x.tolist(), "S": {"value": km0["S"].tolist(), "band": [lo.tolist(), hi.tolist()]}, "at_risk": km0["at_risk"].tolist(), "E": d["E"][idx].sum(0).tolist(), "C": d["C"][idx].sum(0).tolist(),
                             "x_end_km": km0["x_end_km"], "S_end": km0["S_end"], "kept": fit and fit["kept"], "exp_ell_km": fit and fit["exp"]["ell"], "power_beta": fit and fit["power"]["beta"],
                             "S_at_km": {str(q): float(np.interp(np.log(q), np.log(x), km0["S"])) for q in (10, 30, 100)}},
                    "home_cos": {"value": home(w0), "band": fz.lo_hi(np.array([home(w) for w in ww])), "length_km": float(d["hw"][idx].sum() / 1e3)}}
            key = f"{code}_{g}"
            if key in V:
                rl._STATE["minf"] = 100
                s = rl.safe(rl.decomp_summary, np.vstack([V[key]] * 3), True)
                if s is not None:
                    cur = s["curves"]
                    cell["C_0"] = {"u_m": s["u_m"], "value": cur["C_0"]["value"], "C_all": cur["C_all"]["value"], "p_0": cur["p_0"]["value"],
                                   "at_km": {str(k): (float(np.interp(k * 1e3, s["u_m"], cur["C_0"]["value"])) if k * 1e3 <= s["u_m"][-1] else None) for k in KM_AT},
                                   "mean_cos_turnback": s["m"]["value"]}
            res["cells"][f"{LONG[code]}/{g}"] = cell
            arrays[f"S_draws/{code}/{g}"] = draws
    res["params"] = {"n_boot": n_boot, "seed": rc.SEED, "margin_m": MARGIN_M, "home_min_m": HOME_MIN_M, "edges_km": rtl.EDGES_KM.tolist(), "min_at_risk": rtl.MIN_AT_RISK, "flights": int(len(d["row"]))}
    fz.stamp(res, "relief80, outward part (departure to farthest point) of the flights with a departure, ground frame", n_boot=n_boot)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "outward_draws.npz", **arrays)
    (OUT / "outward_legs.json").write_text(json.dumps(res, indent=1))
    if fz.FREEZE:
        SHARED.mkdir(parents=True, exist_ok=True)
        for name in ("outward_legs.json", "outward_draws.npz"):
            (SHARED / name).write_bytes((OUT / name).read_bytes())
    for k, c in res["cells"].items():
        print(k, c["flights"], round(c["rate_per_100km"]["value"], 3), c["legs"]["x_end_km"], round(c["legs"]["S_end"], 3), round(c["home_cos"]["value"], 3),
              c.get("C_0", {}).get("at_km"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("build", "summary"), required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit-chunks", type=int)
    a = ap.parse_args()
    run_build(a.workers, a.limit_chunks) if a.stage == "build" else summary()


if __name__ == "__main__":
    main()
