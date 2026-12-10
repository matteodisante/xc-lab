"""Assembles the final JSONs of two deciding tests from the runs of deciding_alpha.py (parts) and deciding_variants.py:

  out/freeze/deciding_returned_duration.json   returned flights per terrain in duration cohorts and t_return cohorts: alpha* at 2760 s, the lag where alpha* first falls below 1/2 (with the earliest / latest
                                               crossing the band allows), and the crossing in units of the cohort's median t_return (the rescaling tau / t_return)
  out/freeze/deciding_takeoff_cluster.json     the bands of AlphaFlightNineThreeFiveZeroHM, AlphaOpenNineThreeFiveZeroLL / HM and the HM air turn-back rate under pilots x days (frozen),
                                               take-off site x days and pilots x take-off site, with the width ratios to the frozen band

    XC_FREEZE=1 common/memguard.sh 1 uv run python -m analyses.motion.paper.deciding_assemble
"""

import os

os.environ.setdefault("XC_FREEZE", "1")
os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import json

from analyses.motion import freeze as fz

F = fz.PAPER_OUT / "freeze"
TERR = ("lowland", "low", "high")
SHORT = {"lowland": "LL", "low": "LM", "high": "HM"}


def width(b):
    return b[1] - b[0]


def cell(p):
    """The numbers of one cohort run kept in the final JSON."""
    if "alpha" not in p:
        return {k: p.get(k) for k in ("status", "counts", "median_t_return_s")}
    out = {"flights": p["counts"]["flights"], "flights_at_2760": p["flights_at_lag"]["2760"], "min_flights": p.get("min_flights"), "last_lag_s": p["last_lag_s"],
           "alpha_2760": p["alpha"]["2760"], "alpha_1000": p["alpha"]["1000"], "below_half_lag_s": p["below_half"]}
    if "median_t_return_s" in p:
        med = p["median_t_return_s"]
        out["median_t_return_s"] = med
        b = p["below_half"]
        out["below_half_over_t_return"] = {k: (v / med if v else None) for k, v in b.items()}
        out["alpha_at_fraction_of_t_return"] = {f: p["alpha"].get(f"{x * med:g}") for f, x in (("0.5", 0.5), ("1", 1.0), ("2", 2.0))}
    return out


def returned_duration(parts):
    out = {"definition": "returned flights (rho < 0.2, dep3km cut) per terrain; duration cohorts = time after departure; t_return cohorts = time of the maximum distance after departure; alpha* of the flight, "
                         "95% band pilots x days; a cohort with fewer than 100 flights keeps a lag while >= 30 flights reach it (min_flights); below_half_lag_s = first lag where alpha* < 1/2 (value; "
                         "earliest / latest = first lag where the lower / upper band is < 1/2)", "duration": {}, "treturn": {}}
    ref = json.loads((F / "relief80dep_opening.json").read_text())["alpha"]
    long = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}
    out["all_returned"] = {}
    for t in TERR:
        c = ref[f"{long[t]}/returned"]
        i = c["lags"].index(2760)
        q = c["alpha_series"]["flight"]
        out["all_returned"][SHORT[t]] = {"below_half_lag_s": c["flight_below_half_lag_s"], "alpha_2760": {"value": q["value"][i], "band": [q["band"][0][i], q["band"][1][i]]}, "flights": c["counts"]["flights"]}
    for k, v in parts.items():
        if k.startswith("duration/") or k.startswith("treturn/"):
            kind, c, t = k.split("/")
            out[kind].setdefault(c, {})[SHORT[t]] = cell(v)
    out["treturn_bins"] = parts.get("treturn_bins")
    return out


def takeoff(parts):
    from analyses.motion.paper import deciding_alpha as da
    rate = json.loads((F / "deciding_takeoff_rate.json").read_text())
    out = {"definition": "bands of headline numbers under three bootstrap schemes: pilots x days (the two-factor scheme of the earlier freeze, the baseline of this comparison), take-off site x days, pilots x take-off site (sites: take-offs within 2 km, single linkage); "
                         "alpha* at 9350 s, 95% percentile bands; width_ratio = band width / width under pilots x days", "alpha": {}, "air_turnback_rate": {}}
    for name, (_, _, macro) in da.TARGETS.items():
        base = parts[f"takeoff/{name}/pilot_day"]["alpha"]["9350"]
        out["alpha"][name] = {"macro": macro, "flights": parts[f"takeoff/{name}/pilot_day"]["counts"]["flights"]}
        for mode in ("pilot_day", "site_day", "pilot_site"):
            q = parts[f"takeoff/{name}/{mode}"]["alpha"]["9350"]
            out["alpha"][name][mode] = {"value": q["value"], "band": q["band"], "width": width(q["band"]), "width_ratio": width(q["band"]) / width(base["band"]), "sites_or_pilots": parts[f"takeoff/{name}/{mode}"]["counts"]["pilots"]}
    for s, b in rate["schemes"].items():
        base = rate["schemes"]["pilot_day"]
        out["air_turnback_rate"][s] = {"factors": b["factors"]}
        for lab, get in (("HM_rate", lambda x: x["a1_W3000_T120"]["rate"]["HM"]["covered"]), ("LL_rate", lambda x: x["a1_W3000_T120"]["rate"]["LL"]["covered"]),
                         ("HM/LL", lambda x: x["a1_W3000_T120"]["ratio"]["HM/LL"]["covered"])):
            q = get(b)
            out["air_turnback_rate"][s][lab] = {"value": q["value"], "band": q["band"], "width": width(q["band"]), "width_ratio": width(q["band"]) / width(get(base)["band"])}
    return out


def main():
    parts = json.loads((F / "deciding_alpha_parts.json").read_text())
    r = fz.stamp(returned_duration(parts), "relief80, dep3km, returned flights: duration and t_return cohorts")
    (F / "deciding_returned_duration.json").write_text(json.dumps(r, indent=1))
    t = fz.stamp(takeoff(parts), "relief80, dep3km: take-off site bootstrap of four headline numbers",
                 rewrite=False, scheme_comparison=True, factors=["scheme comparison, each two-factor: pilot x day, site x day, pilot x site"])
    (F / "deciding_takeoff_cluster.json").write_text(json.dumps(t, indent=1))
    print("done")


if __name__ == "__main__":
    main()
