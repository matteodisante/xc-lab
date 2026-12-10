"""Leg statistics of the relief80 study: length and duration of the legs between turn-backs, angle of the turn-backs, out-leg vs back-leg lengths.

Legs: interior legs run from a turn-back to the next one (arc length km, time s); the first leg runs from the take-off to the first turn-back (out leg), the last from the
last turn-back to the landing. Per subset (relief80_common.subsets): quartiles of the interior legs and the 90% band of their median over two-way draws (pilots x days,
a leg weighs its flight's weight); Spearman correlation of the log lengths of successive interior legs; out leg vs the leg after the first turn-back (back leg): Spearman
of the log lengths and the median ratio back / out for the turn-backs that are returns.

    common/memguard.sh 2 uv run python -m analyses.motion.unified.relief80_legstats
"""

import numpy as np
import pandas as pd
from scipy import stats

from analyses.motion import freeze as fz
from analyses.motion.unified import relief80_common as rc

N_DRAW = fz.nboot(300)


def wmedian(x, w):
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(cw, 0.5 * cw[-1]), len(x) - 1)])


def median_band(x, flight, tw):
    """Median of x (one value per leg) and the 90% band of the two-way bootstrap (weights of the legs' flights)."""
    o = np.argsort(x, kind="stable")
    x, f = x[o], flight[o]
    d = np.empty(N_DRAW)
    for b in range(N_DRAW):
        w = tw.w(b)[f]
        d[b] = x[min(np.searchsorted(np.cumsum(w), 0.5 * w.sum()), len(x) - 1)] if w.sum() > 0 else np.nan
    return float(np.median(x)), [float(np.nanpercentile(d, fz.PCT[0])), float(np.nanpercentile(d, fz.PCT[1]))]


def main():
    fl = rc.load_flights(with_profile90=False)
    tw = rc.TwoWay(fl, n_boot=N_DRAW)
    t = pd.read_parquet(rc.CACHE / "outcomes.parquet").sort_values(["flight", "k"]).reset_index(drop=True)
    last = t["flight"].shift(-1) != t["flight"]  # the last turn-back of its flight: its leg after runs to the landing
    nxt_len = t["leg_after_m"].shift(-1).where(~last)
    sets = rc.subsets(fl)
    out = {"groups": {}, "params": {"n_draw": N_DRAW, "note": "interior legs: between two turn-backs; first leg = take-off to the first turn-back"}}
    for name, m in sets.items():
        sel = m[t["flight"].to_numpy()]
        if sel.sum() < 100:
            continue
        r = {}
        interior = sel & ~last.to_numpy()
        for lab, col, scale in (("interior_length_km", "leg_after_m", 1e3), ("interior_duration_min", "leg_after_s", 60.0)):
            x = t.loc[interior, col].to_numpy() / scale
            if len(x) < 30:
                continue
            med, band = median_band(x, t.loc[interior, "flight"].to_numpy(), tw)
            r[lab] = {"median": med, "band90": band, "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75)), "n": int(len(x))}
        first = sel & (t["k"].to_numpy() == 0)
        x = t.loc[first, "leg_before_m"].to_numpy() / 1e3
        med, band = median_band(x, t.loc[first, "flight"].to_numpy(), tw)
        r["first_leg_length_km"] = {"median": med, "band90": band, "q25": float(np.percentile(x, 25)), "q75": float(np.percentile(x, 75)), "n": int(len(x))}
        # successive interior legs
        a, b = t["leg_after_m"].to_numpy(), nxt_len.to_numpy()
        ok = interior & ~np.isnan(b) & (a > 0) & (b > 0)
        if ok.sum() > 50:
            rho = stats.spearmanr(np.log(a[ok]), np.log(b[ok]))[0]
            r["successive_legs"] = {"spearman_log_length": float(rho), "n_pairs": int(ok.sum())}
        # out leg vs back leg at the first turn-back
        fk = first & (t["leg_before_m"].to_numpy() > 0) & (t["leg_after_m"].to_numpy() > 0)
        if fk.sum() > 50:
            out_l, back_l = t.loc[fk, "leg_before_m"].to_numpy(), t.loc[fk, "leg_after_m"].to_numpy()
            ret = t.loc[fk, "return"].to_numpy()
            r["out_vs_back"] = {"spearman_log_length": float(stats.spearmanr(np.log(out_l), np.log(back_l))[0]), "n": int(fk.sum()),
                                "median_ratio_back_over_out_returns": float(np.median(back_l[ret] / out_l[ret])) if ret.sum() > 20 else None,
                                "n_returns": int(ret.sum())}
        ang = np.rad2deg(np.abs(t.loc[sel, "ang"].to_numpy()))
        r["angle_deg"] = {"median": float(np.median(ang)), "q25": float(np.percentile(ang, 25)), "q75": float(np.percentile(ang, 75)),
                          "share_above_150": float((ang > 150).mean()), "mean_cos": float(np.cos(t.loc[sel, "ang"].to_numpy()).mean()), "n": int(sel.sum())}
        out["groups"][name] = r
        print(name, {k: v.get("median") for k, v in r.items() if isinstance(v, dict) and "median" in v})
    rc.write_json("legstats", out)


if __name__ == "__main__":
    main()
