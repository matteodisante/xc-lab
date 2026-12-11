"""Phase C report: the ground-frame ladder against the motion macros, in the three groups declared here BEFORE the runs, with no pass count.

Groups (`GROUPS`):
  input        numbers the inputs fix or the calibration reproduces by construction: the turn-back rate of the open flights, p_0 at 10 km; (also by construction, in `inputs`: S(l), C_0 at 1-2 km, mean
               cosine, ShareOpen, the return-time law, the alignment of the way home)
  consistency  what follows from the inputs through the renewal, factorization, detector and selection: C at 10 km, C_min, alpha* of the open flights, C of the returned flights, C(10 km, 10 km) of
               the way back, the existence (and value) of the half-crossing lag and of the lobe radius R*
  test         alpha* at 9350 s of ALL flights (and alpha*(tau)), the split of the non-open flights (ShareRet, ShareBtw), the turn-back rate of the returned flights, the half-crossing lag, the
               retracing difference, the share of open flights reaching 50 km, and the terrain contrasts of these
Data values and bands: every one is read at run time from the CURRENT story/motion/motion_numbers.tex (`numbers.band`) and, for the alpha*(tau) curves, from relief80dep_summary.json; the sha256 of the macro file is
stamped into the params (`motion_numbers_sha256`), and test_ground.py fails when the frozen targets_ground.json no longer match the macros.
Measures: difference model - data (points for shares and p_0, plain for alpha*, C and the retracing difference) and log-ratio (rates, lags, lengths). The data band is the macro's band; the model band
is the 2.5-97.5% range of the 30 input draws (10% subsample, common random numbers) carried to the full-run point: point + quantiles(draw - median of the draws). A model value is "inside" when it lies inside the data band, "bands overlap" when the model band meets the data
band; no count is made. Wind classes (WindG*, WindRetGround*) are not scored: the ground route contains the wind.

    XC_FREEZE=1 common/memguard.sh 1 python -m analyses.motion.model.report_ground
"""

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np

from analyses.motion import freeze as fz
from analyses.motion.model import estimate as es
from analyses.motion.model import ladder as ld
from analyses.motion.model import numbers as nb

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "runs")
SHARED = Path("/Volumes/SSD_DATA/xc-lab/motion/model/freeze")
TEX = Path(__file__).resolve().parents[3] / "story" / "model" / "model_numbers_ground.tex"
DATA_SUMMARY = Path("/Users/matteodisante/local_master_thesis/xc-lab/analyses/motion/paper/out/freeze/relief80dep_summary.json")
TERR = es.TERR
LONG = {"LL": "lowland", "LM": "low", "HM": "high"}  # keys of relief80dep_summary.json
GROUPS = {
    "input": ("RateTbOpen", "PZeroOpenTenKm"),
    "consistency": ("CAllOpenTenKm", "CMinOpen", "AlphaOpenNineThreeFiveZero", "CMinRet", "CrossTenDataRet", "EndlessRStarKmRet"),
    "test": ("AlphaFlightNineThreeFiveZero", "ShareRet", "ShareBtw", "RateTbRet", "HalfCrossMinRet", "RetraceOneDiffAll", "ReachShareFiveZeroKmOpen"),
}
LOGRATIO = ("RateTbOpen", "RateTbRet", "HalfCrossMinRet", "EndlessRStarKmRet")
SCALE = {"ShareRet": 1.0, "ShareBtw": 1.0, "PZeroOpenTenKm": 1.0, "ReachShareFiveZeroKmOpen": 100.0}  # difference in points (shares are in %, reach is a fraction)
CLOSE = {"diff": 0.05, "points": 5.0, "logratio": float(np.log(1.15))}  # declared tolerance for "close": 0.05, 5 points, 15%
POINTS = ("ShareRet", "ShareBtw", "PZeroOpenTenKm", "ReachShareFiveZeroKmOpen")
CONTRAST = GROUPS["test"]
RUNS = ("g0", "g1", "g2", "g3", "g4", "g_loo_bend", "g_loo_rev", "g_loo_home", "g4_open")
WORD = {"g0": "GZero", "g1": "GOne", "g2": "GTwo", "g3": "GThree", "g4": "GFour", "g_loo_bend": "LooBend", "g_loo_rev": "LooRev", "g_loo_home": "LooHome", "g4_open": "GFourOpen", "M5": "BFive"}
INGREDIENT = {"g_loo_bend": "bending", "g_loo_rev": "reversals", "g_loo_home": "homing", "g3": "clock"}
CALIBRATED = ("C_0 of the outward route at 1 and 2 km", "mean cosine of the detected outward turn-backs", "detected outward S(l)", "way-home mean cosine")


def kind(prefix):
    return "logratio" if prefix in LOGRATIO else ("points" if prefix in POINTS else "diff")


def measure(prefix, model, data):
    """model - data (times SCALE) or ln(model / data); None where undefined."""
    if model is None or data is None or not np.isfinite(model) or not np.isfinite(data):
        return None
    if prefix in LOGRATIO:
        return float(np.log(model / data)) if model > 0 and data > 0 else None
    return float((model - data) * SCALE.get(prefix, 1.0))


def read(name):
    for d in (OUT, SHARED):
        if (d / f"{name}.json").exists():
            return json.loads((d / f"{name}.json").read_text())
    return None


def centred_band(draws, point):
    """2.5-97.5% band of `draws` carried to `point`: point + quantiles(draw - median(draws)). The draws run on a 10% subsample, whose own offset from the full-sample point is a bias, not a spread
    (M6 of the model review): only the spread of the draws around their median is kept. None when the point or the draws are not finite."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if point is None or not np.isfinite(point) or not len(d):
        return None
    return [float(point + np.percentile(d - np.median(d), q)) for q in (2.5, 97.5)]


def draws_band(name, points=None):
    """{macro: [lo, hi]} of the input draws `name`: centred on `points` ({macro: full-run value}) when given, else the raw 2.5-97.5% range of the draws."""
    d = read(name)
    if d is None:
        return {}
    keys = next(iter(d["draws"].values())).keys()
    out = {}
    for k in keys:
        v = [x[k] for x in d["draws"].values()]
        if points is None:
            out[k] = [float(np.nanpercentile(v, q)) for q in (2.5, 97.5)]
        elif k in points and (b := centred_band(v, points[k])) is not None:
            out[k] = b
    return out


def rows_of(metrics, band):
    """{macro: {...}} the test, consistency and input macros of one run: model, data, data band, measure, model band measure, status."""
    out = {}
    for g, prefixes in GROUPS.items():
        for p in prefixes:
            for code in TERR:
                n = p + code
                if n not in metrics:
                    continue
                v, lo, hi = nb.band(n) if n in nb.macros() else (None, None, None)
                m = metrics[n] if np.isfinite(metrics[n]) else None
                mb = band.get(n)
                row = {"group": g, "kind": kind(p), "model": m, "data": v, "data_band": [lo, hi] if lo is not None else None, "model_band": mb,
                       "measure": measure(p, m, v), "measure_model_band": [measure(p, mb[0], v), measure(p, mb[1], v)] if mb else None}
                tol = CLOSE[row["kind"]]
                row["close"] = bool(row["measure"] is not None and abs(row["measure"]) <= tol)
                row["inside_data_band"] = bool(m is not None and lo is not None and min(lo, hi) <= m <= max(lo, hi)) if lo is not None else None
                row["bands_overlap"] = bool(mb is not None and lo is not None and mb[0] <= max(lo, hi) and mb[1] >= min(lo, hi)) if lo is not None else None
                out[n] = row
    return out


def contrasts(rows, metrics_draws=None):
    """Terrain contrast LL -> HM (and LL -> LM) of the test observables: difference (log-ratio for rates), model against data; model band from the draws."""
    out = {}
    for p in CONTRAST:
        a, b = rows.get(p + "LL"), rows.get(p + "HM")
        if not a or not b or None in (a["model"], b["model"], a["data"], b["data"]):
            continue
        f = (lambda x, y: float(np.log(y / x))) if p in LOGRATIO else (lambda x, y: float((y - x) * SCALE.get(p, 1.0)))
        try:
            dm, dd = f(a["model"], b["model"]), f(a["data"], b["data"])
        except (ZeroDivisionError, ValueError):
            continue
        row = {"model": dm, "data": dd, "kind": kind(p), "same_sign": bool(dm * dd > 0), "within_25pct": bool(abs(dm - dd) <= 0.25 * abs(dd))}
        if metrics_draws:
            vals = []
            for d in metrics_draws.values():
                try:
                    vals.append(f(d[p + "LL"], d[p + "HM"]))
                except (KeyError, ZeroDivisionError, ValueError):
                    pass
            if vals:
                row["model_band"] = centred_band(vals, dm)  # centred on the contrast of the full run
        out[p] = row
    return out


def alpha_curves(name):
    """alpha*(tau) of all flights per terrain, model (sums of the run) and data (relief80dep_summary.json), at the lags of the data."""
    z = np.load(OUT / f"{name}_sums.npz") if (OUT / f"{name}_sums.npz").exists() else np.load(SHARED / f"{name}_sums.npz")
    out = {}
    D = json.loads(DATA_SUMMARY.read_text()) if DATA_SUMMARY.exists() else None
    for t, code in enumerate(TERR):
        lags, a = es.alpha_series(z["M"], z["F"], [es.cell(t, c) for c in range(3)])
        row = {"lags": lags.tolist(), "model": a["flight"].tolist(), "model_route": a["route"].tolist()}
        if D is not None:
            d = D["terrains"][LONG[code]]["alpha"]
            dl = d["lags"]
            row["data_lags"] = dl
            row["data"] = d["series"]["flight"]["value"]
            row["data_band"] = d["series"]["flight"].get("band")
            mod = {int(l): v for l, v in zip(lags, a["flight"])}
            row["model_at_data_lags"] = [mod.get(int(l)) for l in dl]
            ok = [(m, v) for m, v in zip(row["model_at_data_lags"], row["data"]) if m is not None and np.isfinite(m)]
            row["rms_difference"] = float(np.sqrt(np.mean([(m - v) ** 2 for m, v in ok]))) if ok else None
            row["min_model"], row["min_data"] = (float(np.nanmin([m for m, _ in ok])), float(np.nanmin([v for _, v in ok]))) if ok else (None, None)
        out[code] = row
    return out


def build():
    runs = {k: r for k in RUNS + ("M5",) if (r := read(f"{k}_full")) is not None}
    band = draws_band("g4_draws", runs["g4"]["metrics"]) if "g4" in runs else {}
    bandB = (draws_band("M5_draws_draws", runs["M5"]["metrics"]) or draws_band("M5_draws", runs["M5"]["metrics"])) if "M5" in runs else {}
    res = {"groups": {g: list(p) for g, p in GROUPS.items()}, "calibrated_before_the_run": list(CALIBRATED), "kinds": {p: kind(p) for g in GROUPS.values() for p in g},
           "close_tolerance": CLOSE, "runs": {}}
    drawsB = read("M5_draws_draws")
    for k, r in runs.items():
        bd = band if k == "g4" else (bandB if k == "M5" else {})
        res["runs"][k] = {"flights": r.get("flights"), "wall_min": r["wall_s"] / 60, "rows": rows_of(r["metrics"], bd)}
    if "g4" in runs:
        d = read("g4_draws")
        res["contrast_g4"] = contrasts(res["runs"]["g4"]["rows"], d["draws"] if d else None)
        res["alpha_curves_g4"] = alpha_curves("g4_full")
        res["effects_of_ingredients"] = effects(res["runs"])
    if "M5" in runs:
        res["contrast_phaseB"] = contrasts(res["runs"]["M5"]["rows"], drawsB["draws"] if drawsB else None)
        res["alpha_curves_phaseB"] = alpha_curves("M5_full")
    res["inputs"] = inputs_table()
    res["air_vs_ground"] = air_vs_ground()
    res["open_vs_all_outward"] = open_vs_all(res["runs"])
    res["surrogate"] = surrogate_summary()
    res["params"] = {"n_boot": 0, "level": None, "runs": {k: r["params"].get("git_sha") for k, r in runs.items()}}
    fz.stamp(res, "relief80, flights with a departure, simulated once each (ground frame, phase C; phase B for comparison)", n_boot=0,
             motion_numbers_sha256=hashlib.sha256(nb.TEX.read_bytes()).hexdigest(), data_summary_mtime=DATA_SUMMARY.stat().st_mtime if DATA_SUMMARY.exists() else None)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "targets_ground.json").write_text(json.dumps(res, indent=1, default=float))
    if fz.FREEZE:
        SHARED.mkdir(parents=True, exist_ok=True)
        (SHARED / "targets_ground.json").write_bytes((OUT / "targets_ground.json").read_bytes())
    return res


def effects(runs):
    """What each leave-one-out changes: per ingredient and observable, the shift of the measure against g4; "breaks" when it exceeds the tolerance of the kind (and the model band of g4 when there is one)."""
    base = runs["g4"]["rows"]
    out = {}
    for k, ing in INGREDIENT.items():
        if k not in runs:
            continue
        o = {}
        for n, row in runs[k]["rows"].items():
            b = base.get(n)
            if not b or row["measure"] is None or b["measure"] is None:
                continue
            shift = row["measure"] - b["measure"]
            w = 0.0
            if b["measure_model_band"] and None not in b["measure_model_band"]:
                w = (b["measure_model_band"][1] - b["measure_model_band"][0]) / 2
            if abs(shift) > max(CLOSE[row["kind"]], w):
                o[n] = {"group": row["group"], "g4": b["measure"], "without": row["measure"], "shift": shift}
        out[ing] = o
    return out


def open_vs_all(runs):
    """g4 (inputs of the outward part of all flights) against g4_open (inputs of the open flights only): per observable the two model values and the data."""
    if "g4" not in runs or "g4_open" not in runs:
        return None
    a, b = runs["g4"]["rows"], runs["g4_open"]["rows"]
    return {n: {"group": a[n]["group"], "kind": a[n]["kind"], "all_outward": a[n]["model"], "open_only": b[n]["model"], "data": a[n]["data"], "measure_all": a[n]["measure"], "measure_open": b[n]["measure"]} for n in a if n in b}


def surrogate_summary():
    """alpha*(tau) of all flights on the real tracks and with the way home replaced (surrogate.json): per terrain the value at 9350 s and the lowest value over the lags up to 9350 s with at least 100 * frac
    flights, each with its 95% band, whether the bands of real and surrogate overlap at 9350 s, and the macro of the data."""
    d = read("surrogate")
    if d is None:
        return None
    M = nb.macros()
    out = {"frac": d["params"]["frac"]}
    for code, t in d["terrains"].items():
        row = {"pieces": t["pieces"], "flights": t["flights"], "nonopen_flights": t["nonopen_flights"], "data_macro_9350": M.get(f"AlphaFlightNineThreeFiveZero{code}")}
        for k in ("real", "surrogate"):
            lags, a, f = np.array(t[k]["lags"]), np.array(t[k]["alpha"]), np.array(t[k]["flights_at_lag"])
            lo, hi = np.array(t[k]["band"][0]), np.array(t[k]["band"][1])
            ok = (lags <= 9350) & (f >= 100 * d["params"]["frac"])
            i = int(np.nanargmin(np.where(ok, a, np.inf)))
            j = int(np.flatnonzero(lags == 9350)[0])
            row[k] = {"alpha_9350": float(a[j]), "band_9350": [float(lo[j]), float(hi[j])], "min_alpha": float(a[i]), "min_lag": int(lags[i]), "min_band": [float(lo[i]), float(hi[i])],
                      "lags_below_half": [int(x) for x in lags[ok & (a < 0.5)]], "flights_at_9350": int(f[j])}
        r, s_ = row["real"]["band_9350"], row["surrogate"]["band_9350"]
        row["bands_overlap_9350"] = bool(r[0] <= s_[1] and s_[0] <= r[1])
        out[code] = row
    return out


def inputs_table():
    """The measured inputs (outward part, all flights and open flights only) and the calibrated parameters, as read from the frozen files."""
    try:
        o, c = nb.frozen("outward_legs.json"), nb.frozen("calibration_ground.json")
        brk, eta = nb.frozen("break_speed.json"), nb.frozen("eta.json")
    except FileNotFoundError:
        return None
    res = {}
    full = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
    for code in TERR:
        L = {}
        for g in ("open", "all", "nonopen"):
            cell = o["cells"].get(f"{ {'LL': 'lowland', 'LM': 'low mountains', 'HM': 'high mountains'}[code] }/{g}")
            if cell:
                L[g] = {"flights": cell["flights"], "rate_per_100km": cell["rate_per_100km"], "S_at_km": cell["legs"]["S_at_km"], "x_end_km": cell["legs"]["x_end_km"], "kept_fit": cell["legs"]["kept"],
                        "home_cos": cell["home_cos"], "C_0_at_km": cell.get("C_0", {}).get("at_km"), "mean_cos_turnback": cell.get("C_0", {}).get("mean_cos_turnback")}
        cal = c["terrains"][code]
        res[code] = {"outward": L, "break_speed_ground": brk["terrains"][full[code]]["v_ground_mean"]["value"], "eta_median_nonopen": eta["terrains"][full[code]]["not_open"]["median"]["value"],
                     "calibrated": {k: cal[k] for k in ("kappa", "ell_d_m", "eps_scale_rad", "kappa_h")},
                     "hazard_ratio": {"mean": float(np.mean(cal["ratio"])), "min": float(np.min(cal["ratio"])), "max": float(np.max(cal["ratio"]))}, "fit": cal["fit"]}
    return res


def air_vs_ground():
    """The turn-backs of the open flights between 40 and 80 km after the departure, counted on the same flights in the air frame and on the ground (air_legs.json): per terrain flights, turn-backs, km after
    the departure and rate per 100 km with the 95% band of the motion freeze (three factors)."""
    try:
        cells = nb.frozen("air_legs.json")["cells"]
    except FileNotFoundError:
        return None
    out = {}
    for code in TERR:
        c = cells[f"{code}/open/40-80km"]
        out[code] = {k: {"flights": c[f]["flights"], "turnbacks": c[f]["turnbacks"], "km_after": c[f]["km_after"], "rate_per_100km": c[f]["rate_per_100km"]["value"],
                         "rate_band": c[f]["rate_per_100km"].get("band")} for k, f in (("air", "a"), ("ground", "g"))}
    return out


def fmt(v):
    if v is None or not np.isfinite(v):
        return None
    return f"{v:.3g}" if abs(v) < 100 else f"{v:.0f}"


def tex_lines(res):
    rows = []
    for k, r in res["runs"].items():
        w = WORD[k]
        for n, row in r["rows"].items():
            if (s := fmt(row["model"])) is not None:
                rows.append((f"MG{w}{n}", s, f"targets_ground.json:runs/{k}/rows/{n}/model"))
            if k in ("g4", "M5") and row["model_band"]:
                for j, e in enumerate(("Lo", "Hi")):
                    rows.append((f"MG{w}{n}{e}", fmt(row["model_band"][j]), f"targets_ground.json:runs/{k}/rows/{n}/model_band"))
            if k in ("g4", "M5") and (s := fmt(row["measure"])) is not None:
                rows.append((f"MG{w}{n}Measure", s, f"targets_ground.json:runs/{k}/rows/{n}/measure"))
    for k in ("g4", "M5"):
        for p, c in res.get("contrast_g4" if k == "g4" else "contrast_phaseB", {}).items():
            for key in ("model", "data"):
                if (s := fmt(c[key])) is not None:
                    rows.append((f"MG{WORD[k]}Contrast{p}{key.capitalize()}", s, f"targets_ground.json:contrast/{p}/{key}"))
    for code, c in (res.get("surrogate") or {}).items():
        if code == "frac":
            continue
        for k, w in (("real", "Real"), ("surrogate", "Surr")):
            rows.append((f"MGSurr{w}Alpha{code}", fmt(c[k]["alpha_9350"]), f"targets_ground.json:surrogate/{code}/{k}/alpha_9350"))
            rows.append((f"MGSurr{w}Alpha{code}Lo", fmt(c[k]["band_9350"][0]), f"targets_ground.json:surrogate/{code}/{k}/band_9350"))
            rows.append((f"MGSurr{w}Alpha{code}Hi", fmt(c[k]["band_9350"][1]), f"targets_ground.json:surrogate/{code}/{k}/band_9350"))
    for ing, o in res.get("effects_of_ingredients", {}).items():
        rows.append((f"MGBreaks{ing.capitalize()}", str(len(o)), f"targets_ground.json:effects_of_ingredients/{ing} (count of observables)"))
    for code, c in (res["inputs"] or {}).items():
        for k, v in c["calibrated"].items():
            rows.append((f"MGCal{k.replace('_', '')}{code}", fmt(v), f"targets_ground.json:inputs/{code}/calibrated/{k}"))
        rows.append((f"MGBreakSpeed{code}", fmt(c["break_speed_ground"]), f"targets_ground.json:inputs/{code}/break_speed_ground (break chord speed on the ground, m/s)"))
        rows.append((f"MGEtaMedian{code}", fmt(c["eta_median_nonopen"]), f"targets_ground.json:inputs/{code}/eta_median_nonopen (median of t_h/T, flights that do not stay open)"))
        for g, w in (("open", "Open"), ("nonopen", "Nonopen"), ("all", "All")):
            if g in c["outward"]:
                rows.append((f"MGOutwardRate{w}{code}", fmt(c["outward"][g]["rate_per_100km"]["value"]), f"targets_ground.json:inputs/{code}/outward/{g}/rate_per_100km/value (outward turn-backs per 100 km, point value)"))
    for code, c in (res.get("air_vs_ground") or {}).items():
        for fr, w in (("air", "Air"), ("ground", "Ground")):
            d = c[fr]
            src = f"targets_ground.json:air_vs_ground/{code}/{fr}"
            rows += [(f"MGFrame{w}TbCount{code}", fmt(d["turnbacks"]), src + "/turnbacks"), (f"MGFrame{w}Km{code}", fmt(d["km_after"]), src + "/km_after"), (f"MGFrame{w}TbRate{code}", fmt(d["rate_per_100km"]), src + "/rate_per_100km")]
            if d["rate_band"]:
                rows += [(f"MGFrame{w}TbRate{code}Lo", fmt(d["rate_band"][0]), src + "/rate_band"), (f"MGFrame{w}TbRate{code}Hi", fmt(d["rate_band"][1]), src + "/rate_band")]
    return [r for r in rows if r[1] is not None]


def write_tex(res):
    rows = tex_lines(res)
    lines = ["% Numbers of the model paper, phase C (ground frame): generated by analyses/motion/model/report_ground.py from out/freeze/targets_ground.json; do not edit.",
             f"% code version {res['params'].get('git_sha', '?')}; MG<Rung><Macro>: model value; Lo/Hi: 2.5-97.5% of the 30 input draws, centred on the model value (value + quantiles of draw - median); Measure: difference or log-ratio to the data."]
    for name, val, src in rows:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}} % {src}")
    TEX.write_text("\n".join(lines) + "\n")
    return rows


def show(res):
    for k in ("g4", "M5"):
        if k not in res["runs"]:
            continue
        print(f"== {k} ({res['runs'][k]['flights']} flights)")
        for g in GROUPS:
            for n, r in res["runs"][k]["rows"].items():
                if r["group"] == g:
                    mb = r["model_band"]
                    print(f"  {g:11s} {n:34s} model {r['model'] if r['model'] is None else round(r['model'], 3)} {[round(x, 3) for x in mb] if mb else ''} data {r['data'] if r['data'] is None else round(r['data'], 3)} {[round(x, 3) for x in r['data_band']] if r['data_band'] else ''} "
                          f"measure {r['measure'] if r['measure'] is None else round(r['measure'], 3)} inside {r['inside_data_band']} overlap {r['bands_overlap']} close {r['close']}")


if __name__ == "__main__":
    r = build()
    rows = write_tex(r)
    print(len(r["runs"]), "runs,", len(rows), "macros")
    show(r)
