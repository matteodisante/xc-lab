"""out/relief80_departure.json: the departure check (cross-country from the first exit beyond 3 km from the take-off, departure.py) against the headline motion numbers.

Inputs: the departure table (departure.py --table), the turn-back and duration parts (departure.py --turnbacks / --durations; exact, whole population), the sample caches
of departure_sample.py (alpha* and the route / clock split need the sums of the cut pieces, so they are measured on a random sample, with and without the cut, on identical
flights) and the whole-population values (decomposition.json of the run, i.e. relief80_summary.json) with their bands.

Per terrain (and open / closed) and quantity: `without_cut` (whole population) and its 90% `band`; `shift` = cut - uncut on the sample flights (alpha*, shares) or exact on the
whole population (durations, turn-back rate); `with_cut` = without_cut + shift; `verdict` within / outside: with_cut inside the band of the uncut value or not.

    MOTION_POPULATION=relief80 common/memguard.sh 2.5 uv run python -m analyses.motion.paper.departure_json [--sample-only] [--workers 3]
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dp

HERE = Path(__file__).parent
OUT = fz.out("relief80_departure.json")
OUT_SAMPLE = fz.out("relief80_departure_sample.json")
MOTION = HERE.parent
LAG = 9350  # s; the lag of the headline alpha* (2.6 h)
SUBSETS = tuple(f"{t}/all/{oc}" if oc else t for t in ("lowland", "low", "high") for oc in (None, "open", "closed"))
METRICS = ("alpha_flight", "alpha_route", "alpha_clock", "topology_share", "dynamics_share")


def at_lag(q, lags, lag=LAG):
    """(value, [lo, hi]) of the quote q ({"value": per lag, "band": [lo per lag, hi per lag]}) at `lag` of `lags`; (None, None) if the chain stops before it."""
    if lag not in lags or len(q["value"]) <= lags.index(lag):
        return None, None
    i = lags.index(lag)
    return q["value"][i], [q["band"][0][i], q["band"][1][i]]


def extract(res):
    """The METRICS at LAG of an aggregate result (or a decomposition.json): {metric: {"value", "band"}} (None where the chain stops before LAG)."""
    lags = res["chain"]["lags"]
    src = {"alpha_flight": res["chain"]["alpha"]["flight"], "alpha_route": res["chain"]["alpha"]["route"], "alpha_clock": res["chain"]["alpha"]["clock"],
           "topology_share": res["topology_share"], "dynamics_share": res["dynamics_share"]}
    out = {}
    for k in METRICS:
        v, b = at_lag(src[k], lags)
        out[k] = {"value": v, "band": b}
    return out


def verdict(value, band, shift):
    """within / outside: value + shift inside band; None if one of them is missing."""
    if value is None or band is None or shift is None or not np.isfinite([value, shift, *band]).all():
        return None
    return "within" if band[0] <= value + shift <= band[1] else "outside"


def entry(without, band, shift, sample=None):
    """The JSON record of one quantity: the uncut value and band, the shift, the cut value, the verdict, and (shifts of the sample) the sample values."""
    if shift is not None and not np.isfinite(shift):
        shift = None
    out = {"without_cut": without, "band_without_cut": band, "shift": shift, "with_cut": None if shift is None or without is None else without + shift,
           "verdict": verdict(without, band, shift)}
    if band is not None and shift is not None:
        out["shift_over_half_band"] = shift / ((band[1] - band[0]) / 2) if band[1] > band[0] else None
    if sample:
        out["sample"] = sample
    return out


def _aggregate_one(job):
    from analyses.motion.decomposition import aggregate

    variant, subset = job
    files = sorted((dp.TABLE.parent / "departure_3km_sample" / variant).glob("chunk_*.npz"))
    cat = pd.read_csv(aggregate.selection.PARA / "catalog/catalog.csv", usecols=["flight_id", "takeoff"], dtype=str)
    takeoff = cat.drop_duplicates("flight_id").assign(flight_id=lambda d: d["flight_id"].astype(np.int64)).set_index("flight_id")["takeoff"]
    res = aggregate.aggregate(files, takeoff, subset=subset)
    return variant, subset, {"metrics": extract(res), "counts": res["counts"], "dropped": res["dropped"], "lags": res["chain"]["lags"],
                             "flights_at_lag": res["chain"]["flights"][res["chain"]["lags"].index(LAG)] if LAG in res["chain"]["lags"] else None}


def sample_aggregates(workers):
    """{variant: {subset: {metrics, counts, ...}}} of aggregate.aggregate on the three sample caches, cached in OUT_SAMPLE."""
    jobs = [(v, s) for v in ("uncut", "uncut_dep", "cut") for s in SUBSETS]
    with Pool(workers) as pool:
        got = pool.map(_aggregate_one, jobs, chunksize=1)
    out = {}
    for v, s, r in got:
        out.setdefault(v, {})[s] = r
    OUT_SAMPLE.write_text(json.dumps(out))
    return out


def full_values():
    """{subset: extract(decomposition.json)} of the whole-population run."""
    out = {}
    for s in SUBSETS:
        f = MOTION / "decomposition" / "out" / "relief80" / s.replace("/", "_") / "decomposition.json"
        out[s] = extract(json.loads(f.read_text()))
    return out


def validate_departure(tab):
    """Departure time of the sample flights from the pre-processed fixes (file clock) against the coarse route of the departure table: difference of the times
    (t_dep_file - shift - t_first [= elapsed since the first fix] minus the coarse t_dep), median and 95th percentile of |difference|."""
    root = dp.TABLE.parent / "departure_3km_sample" / "meta"
    m = pd.concat([pd.read_parquet(f) for f in sorted(root.glob("chunk_*.parquet"))], ignore_index=True)
    m = m.merge(tab[["flight_id", "t_dep", "duration"]].rename(columns={"duration": "duration_coarse"}), on="flight_id", how="left")
    both = m["t_dep_file"].notna() & m["t_dep"].notna()
    d_first = (m["t_dep_file"] - m["t_first"] - m["t_dep"])[both]
    d_viewer = (m["t_dep_file"] - m["shift"] - m["t_dep"])[both]
    return {"flights": int(len(m)), "both_have_departure": int(both.sum()), "only_fixes": int((m["t_dep_file"].notna() & m["t_dep"].isna()).sum()),
            "only_coarse": int((m["t_dep_file"].isna() & m["t_dep"].notna()).sum()),
            "elapsed_since_first_fix": {"median_abs_s": float(d_first.abs().median()), "p95_abs_s": float(d_first.abs().quantile(0.95)), "median_s": float(d_first.median())},
            "viewer_clock": {"median_abs_s": float(d_viewer.abs().median()), "p95_abs_s": float(d_viewer.abs().quantile(0.95)), "median_s": float(d_viewer.median())},
            "duration_diff_median_s": float((m["duration"] - m["duration_coarse"]).abs().median())}


def build(sample, light=False):
    """The JSON of the module. `light` (the number freeze, XC_FREEZE=1): only the time to departure and the turn-back rates before / after the cut; the uncut-against-cut alpha*
    split and durations need the uncut aggregates and the 20% sample, which the freeze does not rerun."""
    tab = pd.read_parquet(dp.TABLE)
    full = None if light else full_values()
    tb = json.loads(dp.OUT_TB.read_text())
    du = None if light else json.loads(dp.OUT_DUR.read_text())
    res = {"definition": "departure = first time the route is at least 3 km (straight line) from the take-off; cross-country = flight after departure; a flight that never gets 3 km away "
                         "has no cross-country and leaves the cut populations",
           "time": dp.summary_time(tab), "sample_validation": None if light else validate_departure(tab),
           "alpha_split": {}, "durations": {}, "turnbacks": {}}
    for s in SUBSETS:
        key = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}[s.split("/")[0]] + (("/" + s.split("/")[2]) if "/" in s else "")
        if light:
            t = tb[key]
            res["turnbacks"][s] = {"rate_all": entry(t["rate_all"], t["rate_all_band"], t["rate_after"] - t["rate_all"]),
                                   "rate_before_departure": {"value": t["rate_before"], "band": t["rate_before_band"], "turnbacks": t["turnbacks_before"], "km": t["km_before"]},
                                   "rate_after_departure": {"value": t["rate_after"], "band": t["rate_after_band"], "turnbacks": t["turnbacks_after"], "km": t["km_after"]},
                                   "share_turnbacks_before": t["share_turnbacks_before"], "share_km_before": t["share_km_before"]}
            continue
        unc, dep, cut = sample["uncut"][s], sample["uncut_dep"][s], sample["cut"][s]
        r = {"sample_flights": {"uncut": unc["counts"]["flights"], "cut": cut["counts"]["flights"]}, "flights_at_lag_cut": cut["flights_at_lag"], "flights_at_lag_uncut": unc["flights_at_lag"],
             "metrics": {}}
        for k in METRICS:
            u, d, c = (x["metrics"][k] for x in (unc, dep, cut))
            shift = None if u["value"] is None or c["value"] is None else c["value"] - u["value"]
            parts = None if d["value"] is None or u["value"] is None or c["value"] is None else {"drop_no_departure": d["value"] - u["value"], "trim_pieces": c["value"] - d["value"]}
            r["metrics"][k] = entry(full[s][k]["value"], full[s][k]["band"], shift,
                                    {"uncut": u, "uncut_departing": d, "cut": c, "shift_parts": parts})
        res["alpha_split"][s] = r
        key = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}[s.split("/")[0]] + (("/" + s.split("/")[2]) if "/" in s else "")
        res["durations"][s] = {ph: entry(du[key]["all"][ph]["median"], du[key]["all"][ph]["band"], du[key]["after_departure"][ph]["median"] - du[key]["all"][ph]["median"],
                                         {"after_departure_band": du[key]["after_departure"][ph]["band"], "events_after": du[key]["after_departure"][ph]["events"]})
                               for ph in dp.PHASES}
        t = tb[key]
        res["turnbacks"][s] = {"rate_all": entry(t["rate_all"], t["rate_all_band"], t["rate_after"] - t["rate_all"]),
                               "rate_before_departure": {"value": t["rate_before"], "band": t["rate_before_band"], "turnbacks": t["turnbacks_before"], "km": t["km_before"]},
                               "rate_after_departure": {"value": t["rate_after"], "band": t["rate_after_band"], "turnbacks": t["turnbacks_after"], "km": t["km_after"]},
                               "share_turnbacks_before": t["share_turnbacks_before"], "share_km_before": t["share_km_before"]}
    if light:
        return res
    # headline verdicts
    res["verdicts"] = {"alpha_split": {s: {k: v["verdict"] for k, v in r["metrics"].items()} for s, r in res["alpha_split"].items()},
                       "durations": {s: {k: v["verdict"] for k, v in r.items()} for s, r in res["durations"].items()}}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--reuse", action="store_true", help="read out/relief80_departure_sample.json instead of aggregating the sample caches again")
    a = p.parse_args()
    sample = None if fz.FREEZE else json.loads(OUT_SAMPLE.read_text()) if a.reuse else sample_aggregates(a.workers)
    res = build(sample, light=fz.FREEZE)
    fz.stamp(res, "relief80, flights with a departure (dep3km table)", bootstrap="none (shares and medians of the departure table)")
    OUT.write_text(json.dumps(res, indent=1))
    print(OUT)


if __name__ == "__main__":
    main()
