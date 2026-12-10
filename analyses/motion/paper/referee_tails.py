"""Tails of the clock and of the legs (item 4 of the referee round, 2026-12-10): is any duration law or leg-length law heavy (Levy-like)?

Durations of glides, searches, climbs and breaks per terrain: the Kaplan-Meier curves of durations/out/relief80dep3km/<terrain>/durations.json (flights cut at departure; the
curves are the point estimates, no bands; the five maximum-likelihood laws of that file are quoted as they are). Legs: the distances between successive turn-backs of the route
after departure, per terrain x rho class (opening classes of opening.py): events = [departure, turn-backs after departure], a leg is the distance between two successive events, the
last leg of a flight (turn-back, or departure if the flight has none, to the landing) is right-censored. Kaplan-Meier survival S(x) = P(leg > x) on 10 log bins per decade from 0.25 to 500 km,
weighted by the pigeonhole bootstrap pilot x day (relief80_common.TwoWay, 1000 draws, 95% under XC_FREEZE); route and turn-backs from the relief80 cache (rc.chunk_files()), s_dep
and class from departure_3km.parquet.

One window rule for the two laws: on the window [X_MIN, X_END] of x, ln S is fitted by a line in x (exponential, S = a exp(-x / ell)) and by a line in ln x (power law, S = a x^-beta), both by
least squares with a free intercept, and the law with the smaller root-mean-square deviation in ln S is kept (as the pooled C(u) of the paper). Legs: X_MIN = 3 km (the detector window W),
X_END = the last bin edge with at least 100 legs at risk (data). Durations: X_MIN = 15 s (the first x0 of durations/fit.py), X_END = the last x with S >= 1e-3. A tail counts as heavy (Levy-like)
if the power law is kept on the data and on at least 95% of the draws, it describes the tail (rms <= RMS_OK in ln S), the curve falls to S <= S_TAIL at the end of the window
(a tail is observed, not only the censoring of the flights), the window spans at least one decade, and 0 < beta < 2 (a density x^-(1 + beta) with 1 < mu < 3).

Output: out/freeze/relief80dep_referee_tails.json (XC_FREEZE=1).

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 2.5 uv run python -m analyses.motion.paper.referee_tails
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
from analyses.motion.paper import opening
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = fz.out("relief80dep_referee_tails.json")
DUR = HERE.parent / "durations" / "out" / "relief80dep3km"
TERR = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
PHASES = ("glide", "search", "climb", "break")
EDGES_KM = np.logspace(np.log10(0.25), np.log10(500), 34)  # 10 per decade
X_MIN_KM = 3.0
MIN_AT_RISK = 100
X_MIN_S, S_MIN = 15.0, 1e-3
MIN_DECADE = 1.0
RMS_OK = 0.15  # rms in ln S (15%) under which a fit describes the tail
S_TAIL = 0.1


def leg_histograms(cs_end, tb_rel):
    """(events, censored) counts per bin of EDGES_KM of the legs of one flight: `cs_end` the route length after departure (m), `tb_rel` the turn-back arcs after departure (m, from 0)."""
    ev = np.r_[0.0, np.sort(tb_rel)]
    seg = np.diff(np.r_[ev, cs_end]) / 1e3
    e = np.zeros(len(EDGES_KM) - 1)
    c = np.zeros(len(EDGES_KM) - 1)
    k = np.clip(np.searchsorted(EDGES_KM, seg, side="right") - 1, 0, len(e) - 1)
    for j, x in enumerate(k):
        (c if j == len(seg) - 1 else e)[x] += 1
    return e, c


def km(E, C):
    """Kaplan-Meier survival at the upper bin edges from event and censored counts per bin (arrays (..., bins)) and the number at risk entering each bin."""
    at_risk = np.cumsum((E + C)[..., ::-1], axis=-1)[..., ::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(at_risk > 0, E / at_risk, 0.0)
    return np.cumprod(1 - h, axis=-1), at_risk


def window_fit(x, S, x_min, x_end):
    """The two fits of the window rule on the points (x, S) with x_min <= x <= x_end and S > 0: {exp: {ell, rms}, power: {beta, rms}, kept, points, decades} or None (fewer than 4 points)."""
    x, S = np.asarray(x, float), np.asarray(S, float)
    m = (x >= x_min) & (x <= x_end) & (S > 0) & np.isfinite(S)
    if m.sum() < 4:
        return None
    x, y = x[m], np.log(S[m])
    pe = np.polyfit(x, y, 1)
    pp = np.polyfit(np.log(x), y, 1)
    re = float(np.sqrt(np.mean((y - np.polyval(pe, x)) ** 2)))
    rp = float(np.sqrt(np.mean((y - np.polyval(pp, np.log(x))) ** 2)))
    return {"exp": {"ell": float(-1 / pe[0]) if pe[0] < 0 else None, "rms": re, "ln_a": float(pe[1]), "slope": float(pe[0])},
            "power": {"beta": float(-pp[0]), "rms": rp, "ln_a": float(pp[1])}, "kept": "power" if rp < re else "exp",
            "points": int(m.sum()), "decades": float(np.log10(x[-1] / x[0])), "x_window": [float(x[0]), float(x[-1])]}


def heavy(fit, power_share, s_end):
    """Heavy (Levy-like) tail: the power law kept on the data and on >= 95% of the draws, with rms <= RMS_OK, the curve at S <= S_TAIL at the end of the window `s_end`,
    a window of >= MIN_DECADE decades, 0 < beta < 2."""
    return bool(fit and fit["kept"] == "power" and power_share is not None and power_share >= 0.95 and fit["power"]["rms"] <= RMS_OK and s_end <= S_TAIL
                and fit["decades"] >= MIN_DECADE and 0 < fit["power"]["beta"] < 2)


def leg_tables():
    """Per flight with a departure: its terrain, class, flight row, and the (events, censored) histograms (n, bins) of its legs."""
    t = pd.read_parquet(dp.TABLE)
    fl = rc.load_flights(with_profile90=False)
    assert (fl["flight_id"].to_numpy() == t["flight_id"].to_numpy()).all()
    s_dep = t["s_dep"].to_numpy(float)
    E = np.zeros((len(t), len(EDGES_KM) - 1), np.float32)
    C = np.zeros_like(E)
    row = 0
    for f in rc.chunk_files():
        z = np.load(f)
        n_c, n_t = z["n_coarse"], z["n_tb"]
        oc_, ot = np.r_[0, np.cumsum(n_c)], np.r_[0, np.cumsum(n_t)]
        cs, tbs = z["cs"].astype(float), z["tb_s"].astype(float)
        for r in range(len(n_c)):
            sd = s_dep[row + r]
            if not np.isnan(sd):
                end = cs[oc_[r + 1] - 1]
                tb = tbs[ot[r]:ot[r + 1]]
                if end > sd:
                    E[row + r], C[row + r] = leg_histograms(end - sd, tb[tb >= sd] - sd)
        row += len(n_c)
    assert row == len(t)
    return t, fl, E, C


def cell_masks(t):
    """{name: boolean mask of the flights with a departure}: terrain x class, and the terrain (all classes)."""
    dep = t["t_dep"].notna().to_numpy()
    out = {}
    for short, long in TERR.items():
        out[f"{long}/all"] = dep & (t["terrain"] == long).to_numpy()
        for cl in opening.CLASSES:
            out[f"{long}/{cl}"] = dep & (t["terrain"] == long).to_numpy() & (t["opening_class"] == cl).to_numpy()
    return out


def legs_analysis():
    t, fl, E, C = leg_tables()
    masks = cell_masks(t)
    tw = rc.TwoWay(fl, n_boot=fz.nboot(200), seed=rc.SEED)
    nb = tw.n_boot
    draws = {k: np.empty((nb, len(EDGES_KM) - 1)) for k in masks}
    for b in range(nb):
        w = tw.w(b)
        for k, m in masks.items():
            e, c = w[m] @ E[m], w[m] @ C[m]
            draws[k][b] = km(e, c)[0]
    res = {}
    for k, m in masks.items():
        e, c = E[m].sum(0), C[m].sum(0)
        S, at = km(e, c)
        x = EDGES_KM[1:]
        ends = np.flatnonzero(at >= MIN_AT_RISK)
        x_end = float(x[ends[-1]]) if len(ends) else float(x[0])
        fit = window_fit(x, S, X_MIN_KM, x_end)
        fits = [window_fit(x, d, X_MIN_KM, x_end) for d in draws[k]]
        power_share = float(np.mean([f["kept"] == "power" for f in fits if f])) if any(fits) else None
        lo, hi = fz.band(draws[k])
        med = float(x[np.argmax(S <= 0.5)]) if (S <= 0.5).any() else None
        res[k] = {"n_flights": int(m.sum()), "n_legs": int(e.sum()), "n_censored": int(c.sum()), "x_km": x.tolist(), "S": {"value": S.tolist(), "band": [lo.tolist(), hi.tolist()]},
                  "at_risk": at.tolist(), "x_end_km": x_end, "fit": fit, "power_share_draws": power_share, "S_end": float(S[ends[-1]]) if len(ends) else None,
                  "heavy": heavy(fit, power_share, float(S[ends[-1]]) if len(ends) else 1.0), "median_km": med,
                  "S_at_km": {str(q): float(np.interp(np.log(q), np.log(x), S)) for q in (10, 30, 100)}}
        print("legs", k, res[k]["n_flights"], res[k]["n_legs"], fit and (fit["kept"], round(fit["exp"]["rms"], 3), round(fit["power"]["rms"], 3), round(fit["power"]["beta"], 2)), power_share, flush=True)
    return res


def durations_analysis():
    res = {}
    for short, long in TERR.items():
        d = json.loads((DUR / short / "durations.json").read_text())
        res[long] = {}
        for ph in PHASES:
            p = d["phases"][ph]
            x, S = np.array(p["curve"]["x"], float), np.array(p["curve"]["survival"], float)
            ok = S >= S_MIN
            x_end = float(x[ok][-1])
            fit = window_fit(x, S, X_MIN_S, x_end)
            f15 = p["fits"]["15"]
            res[long][ph] = {"x_s": x.tolist(), "S": S.tolist(), "x_end_s": x_end, "fit": fit, "events": p["events"], "share_censored": p["share_censored"],
                             "median_s": p["km"]["median"]["value"], "best_aic": f15["best_aic"], "best_tail": f15["best_tail"], "lomax_at_limit": "lomax" in f15.get("limit", []),
                             "S_end": float(S[ok][-1]), "heavy": heavy(fit, 1.0 if fit and fit["kept"] == "power" else 0.0, float(S[ok][-1]))}
            print("dur", long, ph, fit and (fit["kept"], round(fit["exp"]["rms"], 3), round(fit["power"]["rms"], 3), round(fit["power"]["beta"], 2)), f15["best_aic"], flush=True)
    return res


def main():
    res = {"params": {"edges_km": EDGES_KM.tolist(), "x_min_km": X_MIN_KM, "min_at_risk": MIN_AT_RISK, "x_min_s": X_MIN_S, "s_min": S_MIN, "level": fz.LEVEL / 100, "n_boot": fz.nboot(200),
                      "heavy_rule": "power kept on the data and on >= 95% of the draws, >= 1 decade, 0 < beta < 2",
                      "durations_source": "durations/out/relief80dep3km/<terrain>/durations.json (Kaplan-Meier point estimate, no band)"},
           "durations": durations_analysis(), "legs": legs_analysis()}
    fz.stamp(res, "relief80, durations and legs after the departure cut (dep3km)")
    OUT.write_text(json.dumps(res))
    print("->", OUT)


if __name__ == "__main__":
    main()
