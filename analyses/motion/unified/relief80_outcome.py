"""Turn-back OUTCOME of the relief80 study: what follows a turn-back, and does the rate of RETURNS (not of turn-backs) order the lobe of C(u)?

Per turn-back k of a route (coarse polyline, arc s_k, W = 3 km), with h_in the chord heading P(s_k) - P(s_k - W) and the leg = the route from s_k to the next turn-back
(or the end of the flight):
  resume (strict) : some forward chord P(s' + W) - P(s') with s' in [s_k + W/2, e - W] (e = end of the leg) has a heading within RESUME_DEG of h_in: the route takes
                    its heading back inside the leg (a detour);
  resume (pair)   : strict, or the NEXT turn-back restores the heading, i.e. the chord after it is within RESUME_DEG of h_in (out-and-back side track: two turn-backs);
  return          : not resume and the distance to the take-off (first coarse point) at the end of the leg is smaller than at the turn-back;
  other           : not resume, distance to take-off not decreasing (the route keeps the reversed heading and goes away, e.g. the second leg after a return).
Stage 1 (`--table`): the turn-back table `outcomes.parquet` in the cache. Stage 2 (`--analyse`): per subset (relief80_common.subsets, plus by length class) the shares,
the rates per 100 km (turn-backs, resumes, returns) with two-way bootstrap (pilots x days), the correlation of successive turn-back angles; and the test with
the lobe of C(u) (legs.json route cohorts): one point per subset x length class, Spearman correlation of the lobe minimum with the return rate, the turn-back rate and
the resume rate.

    common/memguard.sh 2 uv run python -m analyses.motion.unified.relief80_outcome --table
    common/memguard.sh 2 uv run python -m analyses.motion.unified.relief80_outcome --analyse
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from analyses.motion import freeze as fz
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import turnbacks as tbm

RESUME_DEG = 60.0
COS_R = np.cos(np.deg2rad(RESUME_DEG))
STEP_M = 250.0
N_BOOT = fz.nboot(500)


def outcomes(cs, cx, cy, tb_s, W=tbm.W_M, step=STEP_M):
    """Per turn-back (arc positions tb_s, in order) of one route: resume_strict, resume_pair, d_P (m, distance to take-off at the turn-back), d_end."""
    tb_s = np.asarray(tb_s, float)
    n = len(tb_s)
    out = np.zeros((n, 4))
    if n == 0:
        return out
    L = cs[-1]
    P = lambda s: (np.interp(s, cs, cx), np.interp(s, cs, cy))
    x0, y0 = cx[0], cy[0]

    def unit(dx, dy):
        r = np.maximum(np.hypot(dx, dy), 1e-9)
        return dx / r, dy / r

    for k in range(n):
        sk = tb_s[k]
        (xi, yi), (xb, yb) = P(sk), P(sk - W)
        hx, hy = unit(xi - xb, yi - yb)
        e = tb_s[k + 1] if k + 1 < n else L
        ss = np.arange(sk + W / 2, e - W, step)
        strict = False
        if len(ss):
            xs, ys = P(ss)
            xe, ye = P(ss + W)
            ux, uy = unit(xe - xs, ye - ys)
            strict = bool(((ux * hx + uy * hy) >= COS_R).any())
        pair = strict
        if not pair and k + 1 < n:
            s2 = tb_s[k + 1]
            (xa, ya), (xz, yz) = P(s2), P(min(s2 + W, L))
            ux, uy = unit(xz - xa, yz - ya)
            pair = bool(ux * hx + uy * hy >= COS_R)
        xe_, ye_ = P(e)
        out[k] = (strict, pair, np.hypot(xi - x0, yi - y0), np.hypot(xe_ - x0, ye_ - y0))
    return out


def build_table():
    fl_n = 0
    rows = []
    for f in rc.chunk_files():
        z = np.load(f)
        nf = len(z["i"])
        n_c, n_t = z["n_coarse"], z["n_tb"]
        oc, ot = np.r_[0, np.cumsum(n_c)], np.r_[0, np.cumsum(n_t)]
        cs, cx, cy, ct, tbs, tba = (z[k].astype(float) for k in ("cs", "cx", "cy", "ct", "tb_s", "tb_ang"))
        for r in range(nf):
            e0, e1 = ot[r], ot[r + 1]
            if e1 == e0:
                continue
            a, b = oc[r], oc[r + 1]
            o = np.argsort(tbs[e0:e1])
            s, ang = tbs[e0:e1][o], tba[e0:e1][o]
            res = outcomes(cs[a:b], cx[a:b], cy[a:b], s)
            end = np.r_[s[1:], cs[b - 1]]  # arc at the end of the leg that follows each turn-back
            t_at = lambda x: np.interp(x, cs[a:b], ct[a:b])
            rows.append(pd.DataFrame({"flight": fl_n + r, "k": np.arange(len(s)), "s": s, "ang": ang, "t_s": t_at(s), "resume_strict": res[:, 0] > 0,
                                      "resume_pair": res[:, 1] > 0, "d_P": res[:, 2], "d_end": res[:, 3], "leg_after_m": end - s,
                                      "leg_after_s": t_at(end) - t_at(s), "leg_before_m": s - np.r_[0.0, s[:-1]],
                                      "leg_before_s": t_at(s) - t_at(np.r_[0.0, s[:-1]])}))
        fl_n += nf
    t = pd.concat(rows, ignore_index=True)
    t["resume"] = t["resume_pair"]
    t["return"] = ~t["resume"] & (t["d_end"] < t["d_P"])
    t["other"] = ~t["resume"] & ~t["return"]
    t["return_strict"] = ~t["resume_strict"] & (t["d_end"] < t["d_P"])
    t.to_parquet(rc.CACHE / "outcomes.parquet")
    print(len(t), "turn-backs;", t[["resume_strict", "resume", "return", "other"]].mean().round(3).to_dict())


# --- stage 2 ------------------------------------------------------------------------------------------------------------------------------

def two_way(table_flights):
    """(a, b): bootstrap counts of pilots and days per flight, (N_BOOT, flights); the data row is not included."""
    rng = np.random.default_rng(rc.SEED + 7)
    pc = np.unique(table_flights["pilot"], return_inverse=True)[1]
    dates = table_flights["date"].fillna("").to_numpy().astype(object)
    dates = np.where(dates == "", ["flight %d" % i for i in range(len(dates))], dates)
    dc = np.unique(dates, return_inverse=True)[1]
    out = []
    for codes in (pc, dc):
        n = codes.max() + 1
        w = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT).astype(np.float32)
        out.append(w[:, codes])
    return out[0] * out[1]


def band(v):
    return [float(np.nanpercentile(v, fz.PCT[0])), float(np.nanpercentile(v, fz.PCT[1]))]


def agg_block(F, mask, W):
    """Rates and shares of the flights `mask` (F: per-flight table with L, counts); W (N_BOOT, flights) bootstrap weights (restricted to the mask here)."""
    f = F[mask]
    w = W[:, mask]
    L = f["L_c"].to_numpy(float)
    res = {"n_flights": int(len(f)), "length_km": float(L.sum() / 1e3)}
    for k in ("n_tb", "n_resume_strict", "n_resume", "n_return", "n_other"):
        c = f[k].to_numpy(float)
        v = rc.rate100(c.sum(), L.sum())
        d = 1e5 * (w @ c) / (w @ L)
        res[f"rate_{k[2:]}"] = {"value": float(v), "band": band(d)}
    c = f
    for k in ("resume_strict", "resume", "return", "other"):
        num = f[f"n_{k}"].to_numpy(float)
        den = f["n_tb"].to_numpy(float)
        v = num.sum() / den.sum() if den.sum() else np.nan
        d = (w @ num) / np.maximum(w @ den, 1e-9)
        res[f"share_{k}"] = {"value": float(v), "band": band(d)}
    res["share_flights_with_return"] = float((f["n_return"] > 0).mean())
    return res


def export_events():
    """The per-flight table of turn-backs for the group analysis: /Volumes/SSD_DATA/xc-lab/motion/relief80/turnbacks_events.parquet + PARAMETERS.md."""
    fl = rc.load_flights(with_profile90=False)
    t = pd.read_parquet(rc.CACHE / "outcomes.parquet")
    f = fl.iloc[t["flight"].to_numpy()].reset_index(drop=True)
    ev = pd.DataFrame({"flight_id": f["flight_id"].to_numpy(), "k": t["k"].to_numpy(), "t_since_start_s": t["t_s"].to_numpy(), "s_m": t["s"].to_numpy(),
                       "u_over_L": (t["s"].to_numpy() / f["L_c"].to_numpy()), "route_length_m": f["L_c"].to_numpy(), "angle_rad": t["ang"].to_numpy(),
                       "abs_angle_deg": np.rad2deg(np.abs(t["ang"].to_numpy())), "outcome": np.where(t["resume"], "resume", np.where(t["return"], "return", "other")),
                       "outcome_strict": np.where(t["resume_strict"], "resume", np.where(t["return_strict"], "return", "other")),
                       "dist_takeoff_m": t["d_P"].to_numpy(), "leg_before_m": t["leg_before_m"].to_numpy(), "leg_before_s": t["leg_before_s"].to_numpy(),
                       "leg_after_m": t["leg_after_m"].to_numpy(), "leg_after_s": t["leg_after_s"].to_numpy(),
                       "terrain": f["profile_80"].to_numpy(), "region": f["region"].to_numpy(), "type": f["type"].to_numpy(), "closed": f["closed"].to_numpy(),
                       "pilot": f["pilot"].to_numpy(), "date": f["date"].to_numpy()})
    dest = rc.CACHE.parent / "turnbacks_events.parquet"
    ev.to_parquet(dest)
    (rc.CACHE.parent / "turnbacks_events.PARAMETERS.md").write_text(f"""# turnbacks_events.parquet (relief80)

One row per turn-back of the {fl["flight_id"].nunique()} declared flights (open and closed) of the three Hammond terrains (profile_80), {len(ev)} rows.
Written by `analyses/motion/unified/relief80_outcome.py --export` from the cache `{rc.CACHE.name}` (detector: coarse route d0 = 500 m, chords W = 3 km, threshold 120 deg,
merge within W; `analyses/motion/unified/turnbacks.py`).

Columns: flight_id (FFVL), k (order in the flight), t_since_start_s (time since the first cleaned fix, s), s_m (arc position on the coarse route, m), u_over_L = s_m / route_length_m,
route_length_m, angle_rad (signed, left +) and abs_angle_deg, outcome: `resume` (the heading before the turn-back is taken back within 60 deg inside the leg, or by the next
turn-back: a detour), `return` (not resume and the distance to the take-off at the end of the leg is smaller than at the turn-back), `other`; outcome_strict: resume only inside the leg;
dist_takeoff_m (distance of the turn-back to the first coarse point), leg_before_m / leg_before_s and leg_after_m / leg_after_s (arc length and time of the legs on each side; the
first leg starts at the take-off, the last ends at the landing), terrain (lowland / low mountains / high mountains), region, declared type, closed, pilot (catalog name), date.
Parameters: RESUME_DEG = {RESUME_DEG}, leg end = next turn-back or the end of the flight. Code: relief80_outcome.py at xc-lab 6bebb2e + uncommitted.
""")
    print(len(ev), "events ->", dest)


def main_analyse():
    fl = rc.load_flights(with_profile90=False)
    t = pd.read_parquet(rc.CACHE / "outcomes.parquet")
    for k in ("resume_strict", "resume", "return", "other"):
        fl[f"n_{k}"] = np.bincount(t["flight"], weights=t[k].to_numpy(float), minlength=len(fl))
    W = two_way(fl)
    ok = (fl["L_c"] > 0).to_numpy()
    sets = {k: m & ok for k, m in rc.subsets(fl).items()}
    kcl = rc.length_class(fl["L_c"].to_numpy())
    out = {"groups": {}, "by_length": {}, "angle_corr": {}}
    for name, m in sets.items():
        if m.sum() >= 50:
            out["groups"][name] = agg_block(fl, m, W)
    for name, m in sets.items():
        for i, (lo, hi) in enumerate(rc.LENGTH_CLASSES_KM):
            mm = m & (kcl == i)
            if mm.sum() >= 100:
                out["by_length"][f"{name}|{lo}-{hi}"] = agg_block(fl, mm, W)
    # successive turn-back angles (signed: left +, right -), consecutive turn-backs of the same flight
    t = t.sort_values(["flight", "s"]).reset_index(drop=True)
    nxt = t["flight"].shift(-1) == t["flight"]
    a0, a1 = t["ang"].to_numpy(), t["ang"].shift(-1).to_numpy()
    gap = (t["s"].shift(-1) - t["s"]).to_numpy()
    for name, m in sets.items():
        sel = m[t["flight"].to_numpy()] & nxt.to_numpy()
        if sel.sum() < 100:
            continue
        x, y = a0[sel], a1[sel]
        r_s, _ = stats.pearsonr(x, y)
        r_a, _ = stats.pearsonr(np.abs(x), np.abs(y))
        out["angle_corr"][name] = {"n_pairs": int(sel.sum()), "pearson_signed": float(r_s), "pearson_abs": float(r_a),
                                   "share_same_side": float((np.sign(x) == np.sign(y)).mean()), "median_gap_km": float(np.median(gap[sel]) / 1e3)}
    # share of the high-mountain turn-backs by what follows, by the position u/L of the turn-back
    t["u"] = t["s"] / fl["L_c"].to_numpy()[t["flight"].to_numpy()]
    hm = sets["high mountains"][t["flight"].to_numpy()]
    out["position_high"] = {k: np.histogram(t.loc[hm & t[k].to_numpy(), "u"], bins=10, range=(0, 1))[0].tolist() for k in ("resume", "return", "other")}
    out["params"] = {"resume_deg": RESUME_DEG, "step_m": STEP_M, "w_m": tbm.W_M, "n_boot": N_BOOT, "bootstrap": "two-way pilots x days"}
    out["lobe_test"] = lobe_test(out)
    rc.write_json("outcome", out)
    for n_, v in out["groups"].items():
        print(f"{n_:36s} n={v['n_flights']:6d} tb {v['rate_tb']['value']:.2f} resume {v['rate_resume']['value']:.2f} return {v['rate_return']['value']:.2f} "
              f"other {v['rate_other']['value']:.2f} shares r/R/o {v['share_resume']['value']:.2f} {v['share_return']['value']:.2f} {v['share_other']['value']:.2f}")


def lobe_test(out):
    """Points = subset x length class with a route cohort in legs.json. Spearman correlation of the lobe minimum with the rate of returns / turn-backs / resumes."""
    f = rc.OUT / "legs.json"
    if not f.exists():
        return None
    legs = json.load(open(f))["groups"]
    res = {}
    for label, names in (("pooled_open_closed", ["lowland", "low mountains", "high mountains/alps", "high mountains/pyrenees"]),
                         ("open_closed_split", [f"{b}/{oc}" for b in ("lowland", "low mountains", "high mountains/alps", "high mountains/pyrenees") for oc in ("open", "closed")]),
                         ("classes_40_160", None)):
        pts = []
        for name in (names or ["lowland", "low mountains", "high mountains/alps", "high mountains/pyrenees"]):
            for lo, hi in rc.LENGTH_CLASSES_KM:
                if label == "classes_40_160" and (lo, hi) not in ((40, 80), (80, 160)):
                    continue
                ob = out["by_length"].get(f"{name}|{lo}-{hi}")
                lg = legs.get(name, {}).get("route_cohorts", {}).get(f"{lo}-{hi}")
                if ob and lg:
                    pts.append({"group": name, "class_km": [lo, hi], "lobe_min": lg["min"]["C"]["value"], "lobe_u_over_L": lg["min"]["u_over_L"]["value"],
                                "rate_tb": ob["rate_tb"]["value"], "rate_return": ob["rate_return"]["value"], "rate_resume": ob["rate_resume"]["value"],
                                "share_return": ob["share_return"]["value"], "n": ob["n_flights"]})
        r = {"points": pts}
        for k in ("rate_return", "rate_tb", "rate_resume", "share_return"):
            if len(pts) >= 4:
                x, y = [p[k] for p in pts], [p["lobe_min"] for p in pts]
                r[f"spearman_{k}"] = float(stats.spearmanr(x, y)[0])
                r[f"pearson_{k}"] = float(stats.pearsonr(x, y)[0])
        res[label] = r
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    if a.table:
        build_table()
    if a.export:
        export_events()
    if a.analyse:
        main_analyse()
