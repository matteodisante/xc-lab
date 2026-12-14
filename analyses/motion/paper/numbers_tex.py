"""story/motion/motion_numbers.tex: every number the outline of the motion paper quotes from the freeze outputs, as one LaTeX macro each.

Reads analyses/motion/paper/out/freeze/*.json (run_freeze.sh: pigeonhole bootstrap pilot x calendar day, 1000 draws, 95% percentile bands) and writes one
\\newcommand per number: the value (\\AlphaFlightSixZeroLL), and where the outline quotes a band its ends (\\AlphaFlightSixZeroLLLo, ...Hi). The prose and the full paper take
numbers only from these macros. Names are words (LaTeX macro names have no digits: a lag of 60 s is SixZero); suffixes LL, LM, HM are the terrains, Open, Ret (returned),
Btw (between), All the opening classes, Alps and Pyr the regions. Each macro carries a comment with the JSON file and key it comes from. Rounding is that of the outline
(the decimals of each entry below); a percent is written without the sign (89 for 89\\%); a negative number is \\ensuremath{-0.28}.

    common/memguard.sh 1 uv run python -m analyses.motion.paper.numbers_tex          # writes story/motion/motion_numbers.tex
    NUMBERS_SRC=<folder> ...                                                           # another folder of JSONs (development against the lab outputs)
"""

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SRC = Path(os.environ.get("NUMBERS_SRC", HERE / "out" / "freeze"))
OUT_TEX = HERE.parents[2] / "story" / "motion" / "motion_numbers.tex"
TERR = {"lowland": "LL", "low mountains": "LM", "high mountains": "HM"}
TSHORT = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}  # summary keys -> names
SUMMARY_KEY = {"LL": "lowland", "LM": "low", "HM": "high"}
SUMMARY_KEY_LONG = {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}  # summary key -> name in si_freeze.json
CLS = {"open": "Open", "returned": "Ret", "between": "Btw", "all": "All"}
DIG = "Zero One Two Three Four Five Six Seven Eight Nine".split()
FACT_LARGE = 0.01  # |factorization error| in -ln alpha* that counts as large (see alpha_terrain)
MACROS = {}  # name -> {"value": float, "dec": int, "key": str}


def words(x):
    """CamelCase of a name part: digits spelled out (60 -> SixZero), letters kept, anything else dropped."""
    s = ""
    for ch in str(x):
        s += DIG[int(ch)] if ch.isdigit() else ch if ch.isalpha() else ""
    return s


def name(*parts):
    return "".join(words(p) for p in parts)


_CACHE = {}


def J(file):
    if file not in _CACHE:
        _CACHE[file] = json.loads((SRC / file).read_text())
    return _CACHE[file]


def JL(file):
    """A lab (uncut, 90% band) output of paper/out/, for the numbers that have no frozen source: their macro names carry `Uncut`."""
    return json.loads((HERE / "out" / file).read_text())


def fmt(v, dec):
    if isinstance(v, str):  # a text macro (a phase, a terrain, infinity)
        return v
    s = f"{abs(v):.{dec}f}"
    return f"\\ensuremath{{-{s}}}" if v < 0 and float(s) != 0 else s


def put(nm, v, dec, key, band=None, scale=1.0):
    """One macro for the value (times `scale`, 100 for a percent) and, with `band`=[lo, hi], two more (Lo, Hi). None values are skipped (and reported by the test)."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return
    MACROS[nm] = {"value": float(v) * scale, "dec": dec, "key": key}
    if band is not None and band[0] is not None and band[1] is not None:
        MACROS[nm + "Lo"] = {"value": float(band[0]) * scale, "dec": dec, "key": key + " [band lo]"}
        MACROS[nm + "Hi"] = {"value": float(band[1]) * scale, "dec": dec, "key": key + " [band hi]"}


def vb(q):
    """(value, band) of {"value", "band"} or [value, band]."""
    if q is None:
        return None, None
    if isinstance(q, dict):
        return q["value"], q["band"]
    return q[0], q[1]


def put_text(nm, s, key):
    """A macro that holds words or LaTeX (a phase, a terrain, $\\infty$) instead of a number."""
    MACROS[nm] = {"value": s, "dec": 0, "key": key}


def putq(nm, q, dec, key, band=True, scale=1.0):
    v, b = vb(q)
    put(nm, v, dec, key, b if band else None, scale)


def putt(nm, q, dec, key, scale=1.0):
    """A [value, lo, hi] triple (the layout of main_figures.json)."""
    put(nm, q[0], dec, key, [q[1], q[2]], scale)


def put_band(nm, band, dec, key, scale=1.0):
    """The two band macros (Lo, Hi) of a value whose macro is defined elsewhere (the tests check that its value is the one of `key`)."""
    MACROS[nm + "Lo"] = {"value": float(band[0]) * scale, "dec": dec, "key": key + " [band lo]"}
    MACROS[nm + "Hi"] = {"value": float(band[1]) * scale, "dec": dec, "key": key + " [band hi]"}


# --------------------------------------------------------------------------------------------------------------- sections
def populations():
    S, O, R = J("relief80dep_summary.json"), J("relief80dep_opening.json"), J("relief80dep_same_pilots_rho.json")
    f = "relief80dep_summary.json:populations"
    pop = S["populations"]
    put("NFlightsAll", sum(pop[k]["flights"] for k in ("lowland", "low", "high")), 0, f + " (sum of the three terrains)")
    for t, s in SUMMARY_KEY.items():
        put(name("NFlights", t), pop[s]["flights"], 0, f"{f}/{s}/flights")
    put("NFlightsAlps", pop["high/alps"]["flights"], 0, f + "/high/alps/flights")
    put("NFlightsPyr", pop["high/pyrenees"]["flights"], 0, f + "/high/pyrenees/flights")
    put("NFlightsDepartureTotal", R["params"]["flights"], 0, "relief80dep_same_pilots_rho.json:params/flights")
    put("NFlightsWithDeparture", R["params"]["flights_with_departure"], 0, "relief80dep_same_pilots_rho.json:params/flights_with_departure")
    put("ShareWithDeparture", R["params"]["flights_with_departure"] / R["params"]["flights"], 1, "flights_with_departure / flights (same_pilots_rho params)", scale=100)
    bt = O["counts"]["by_terrain"]
    for t, tt in TERR.items():
        c = bt[t]
        for k, K in CLS.items():
            put(name("N", K, "Flights", tt), c[k], 0, f"relief80dep_opening.json:counts/by_terrain/{t}/{k}")
            if k != "all":
                put(name("Share", K, tt), c[k] / c["all"], 0, f"relief80dep_opening.json:counts/by_terrain/{t}/{k} / all", scale=100)
        put(name("ShareComeHome", tt), (c["returned"] + c["between"]) / c["all"], 0, f"relief80dep_opening.json:counts/by_terrain/{t}: (returned + between) / all", scale=100)
    ct = O["counts"]["crosstab_cfd"]
    for t, tt in TERR.items():
        a = ct[t]["agreement"]
        put(name("CfdClosedLabelGivenRet", tt), a["closed_label_given_returned"], 0, f"relief80dep_opening.json:counts/crosstab_cfd/{t}/agreement/closed_label_given_returned", scale=100)
        put(name("CfdOpenLabelGivenOpen", tt), a["open_label_given_open"], 0, f"relief80dep_opening.json:counts/crosstab_cfd/{t}/agreement/open_label_given_open", scale=100)
        put(name("RetGivenCfdClosed", tt), a["returned_given_closed_label"], 0, f"relief80dep_opening.json:counts/crosstab_cfd/{t}/agreement/returned_given_closed_label", scale=100)
        put(name("OpenGivenCfdOpen", tt), a["open_given_open_label"], 0, f"relief80dep_opening.json:counts/crosstab_cfd/{t}/agreement/open_given_open_label", scale=100)
        put(name("CfdClosedNotRet", tt), 1 - a["returned_given_closed_label"], 0, f"1 - returned_given_closed_label ({t})", scale=100)
        put(name("CfdOpenNotOpen", tt), 1 - a["open_given_open_label"], 0, f"1 - open_given_open_label ({t})", scale=100)


def ln_defined_lags(T):
    """The lags of a terrain summary where -ln alpha* and its split are defined: the pooled alpha*(flight) is > 0 and the split of -ln alpha* (terms/series/flight) is finite. One rule for the
    macro LastLagLnDefined and for the lags the split figure draws (referee_figures.split_terrain_v2)."""
    return [l for l, a, b in zip(T["alpha"]["lags"], T["alpha"]["series"]["flight"]["value"], T["terms"]["series"]["flight"]["value"])
            if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and a > 0]


def clock_above_route(T):
    """The lags above 60 s where the clock term (dynamics) of -ln alpha* exceeds the route term (topology), of a terrain summary."""
    top, dyn = T["terms"]["series"]["topology"]["value"], T["terms"]["series"]["dynamics"]["value"]
    return [l for l, a, b in zip(T["alpha"]["lags"], top, dyn) if a is not None and b is not None and l > 60 and b > a]


def alpha_terrain():
    """alpha* of the flight per terrain and region at the quoted lags, the terms of -ln alpha*, the memory fits, the clock."""
    S = J("relief80dep_summary.json")
    for t, s in SUMMARY_KEY.items():
        T = S["terrains"][s]
        f = f"relief80dep_summary.json:terrains/{s}"
        for obj, O in (("flight", "Flight"), ("route", "Route"), ("clock", "Clock")):
            for lag in ("60", "1000", "9350", "longest"):
                a = T["alpha"]["at"][obj][lag]
                put(name("Alpha", O, "Lag" if lag == "longest" else lag, t), a["value"], 3, f"{f}/alpha/at/{obj}/{lag}", a["band"])
                if lag == "longest" and obj == "flight":
                    put(name("LongestLag", t), a["lag"], 0, f"{f}/alpha/at/flight/longest/lag")
        for term, K in (("topology", "Topology"), ("dynamics", "Intermittency"), ("breaks", "Breaks"), ("composition", "Factorization"), ("flight", "TotalLn")):
            for lag in ("1000", "9350"):
                a = T["terms"]["at"][term][lag]
                put(name("Term", K, lag, t), a["value"], 3, f"{f}/terms/at/{term}/{lag}", a["band"])
        for lag in ("1000", "9350"):  # table cell: breaks + factorization error
            put(name("Term", "BreaksPlusFact", lag, t), T["terms"]["at"]["breaks"][lag]["value"] + T["terms"]["at"]["composition"][lag]["value"], 3, f"{f}/terms/at/breaks + composition/{lag}")
        # the lags where the clock exceeds the route (topology), beyond the lags of the breaks
        lags = T["alpha"]["lags"]
        hit = clock_above_route(T)
        if hit:
            put(name("ClockAboveRouteFrom", t), min(hit), 0, f"{f}/terms/series dynamics > topology, first lag above 60 s")
            put(name("ClockAboveRouteTo", t), max(hit), 0, f"{f}/terms/series dynamics > topology, last lag")
        # -ln alpha* is defined where the pooled alpha* of the flight is > 0 (the series holds NaN beyond): the last such lag with a finite split
        fin = ln_defined_lags(T)
        put(name("LastLagLnDefined", t), max(fin), 0, f"{f}: last lag with the pooled alpha*(flight) > 0 and the split (terms/series/flight) finite")
        # the factorization error is "large" from the first lag, after the lag of its positive maximum, where it is below -FACT_LARGE in -ln alpha*
        # (FACT_LARGE = 0.01, half of its early positive maximum 0.02; the late error is negative: the product of the route and clock terms overshoots)
        comp = T["terms"]["series"]["composition"]["value"]
        pos = [(c, l) for l, c in zip(lags, comp) if c is not None and np.isfinite(c)]
        if pos:
            peak_lag = max(pos)[1]
            late = [l for c, l in pos if l > peak_lag and c < -FACT_LARGE]
            if late:
                put(name("FactLargeFrom", t), min(late), 0, f"{f}/terms/series/composition: first lag after its positive maximum (lag {peak_lag}) where it is < -{FACT_LARGE}")
        # clock
        Q = T["clock"]["quantities"]
        for q, K, d, sc in (("rate_glide", "GlidesPerHour", 1, 1), ("share_climb", "ShareClimb", 0, 100), ("share_glide", "ShareGlide", 0, 100), ("speed", "MeanSpeed", 1, 1)):
            putq(name(K, t), Q[q], d, f"relief80dep_summary.json:terrains/{s}/clock/quantities/{q}", band=False, scale=sc)
        # memory: C at the lags, pooled fits
        for km, a in T["memory"]["at"].items():
            put(name("CPooled", km, "Km", t), a["value"], 2, f"{f}/memory/at/{km}", a["band"])
        r = T["memory"]["regime"]
        put(name("EllExp", t), r["ell_m"] / 1e3, 1, f"{f}/memory/regime/ell_m (km)")
        put(name("BetaPower", t), r["beta"], 2, f"{f}/memory/regime/beta")
        put(name("AlphaLimitPower", t), 1 - r["beta"] / 2, 2, f"1 - beta / 2 ({s})")
    for reg, rr, short in (("high/alps", "Alps", "Alps"), ("high/pyrenees", "Pyr", "Pyr")):
        T = S["regions"][reg]
        f = f"relief80dep_summary.json:regions/{reg}"
        for lag in ("60", "1000", "9350"):
            a = T["alpha"]["at"]["flight"][lag]
            put(name("Alpha", "Flight", lag, short), a["value"], 3, f"{f}/alpha/at/flight/{lag}", a["band"])
        for km, a in T["memory"]["at"].items():
            put(name("CPooled", km, "Km", short), a["value"], 2, f"{f}/memory/at/{km}", a["band"])
        put(name("EllExp", short), T["memory"]["regime"]["ell_m"] / 1e3, 1, f"{f}/memory/regime/ell_m (km)")
    # factorization error bounds quoted as "at most": largest |composition| at 1000 s and 9350 s over the terrains
    for lag in ("1000", "9350"):
        m = max(abs(S["terrains"][s]["terms"]["at"]["composition"][lag]["value"]) for s in SUMMARY_KEY.values())
        put(name("FactMax", lag), m, 3, f"max over terrains of |terms/at/composition/{lag}|")
        mb = max(abs(S["terrains"][s]["terms"]["at"]["breaks"][lag]["value"]) for s in SUMMARY_KEY.values())
        put(name("BreaksMax", lag), mb, 3, f"max over terrains of |terms/at/breaks/{lag}|")


def classes():
    """alpha*, terms and shares per terrain x opening class; the 3 h cohort."""
    O, C = J("relief80dep_opening.json")["alpha"], J("relief80dep_cohort_rho.json")
    for t, tt in TERR.items():
        for k, K in CLS.items():
            if k == "all":
                continue
            c = O[f"{t}/{k}"]
            f = f"relief80dep_opening.json:alpha/{t}/{k}"
            for lag in ("60", "1000", "9350", "longest"):
                a = c["alpha"]["flight"][lag]
                if a:
                    put(name("Alpha", K, "Lag" if lag == "longest" else lag, tt), a["value"], 3, f"{f}/alpha/flight/{lag}", a["band"])
            for term, TK in (("topology", "Topology"), ("dynamics", "Intermittency"), ("breaks", "Breaks"), ("composition", "Factorization"), ("flight", "TotalLn")):
                for lag in ("1000", "9350"):
                    a = c["terms"][term][lag]
                    if a:
                        put(name("Term", K, TK, lag, tt), a["value"], 3, f"{f}/terms/{term}/{lag}", a["band"])
            for lag in ("1000", "9350"):
                b, cmp_ = c["terms"]["breaks"][lag], c["terms"]["composition"][lag]
                if b and cmp_:
                    put(name("Term", K, "BreaksPlusFact", lag, tt), b["value"] + cmp_["value"], 3, f"{f}/terms/breaks + composition/{lag}")
            sh = c["shares"]["topology_share"]["9350"]
            if sh:
                put(name("ShareTopology", K, tt), sh["value"], 0, f"{f}/shares/topology_share/9350", sh["band"], scale=100)
            lags, s = c["lags"], c["alpha_series"]["flight"]
            if 2760 in lags:
                i = lags.index(2760)
                put(name("Alpha", K, 2760, tt), s["value"][i], 2, f"{f}/alpha_series/flight at lag 2760", [s["band"][0][i], s["band"][1][i]])
            put(name("BelowHalfLag", K, tt), c["flight_below_half_lag_s"], 0, f"{f}/flight_below_half_lag_s")
            if c["flight_below_half_lag_s"]:
                put(name("BelowHalfMin", K, tt), c["flight_below_half_lag_s"] / 60, 0, f"{f}/flight_below_half_lag_s / 60")
    # cohort of flights lasting at least 3 h after departure
    for t, tt in TERR.items():
        for k, K in (("open", "Open"), ("returned", "Ret")):
            c = C["cohort_3h"]["cells"].get(f"{t}/{k}")
            if not c or c.get("status") != "ok":
                continue
            for lag in ("1000", "2760", "9350"):
                a = c["alpha"]["flight"].get(lag)
                if a:
                    put(name("CohortAlpha", K, lag, tt), a["value"], 2, f"relief80dep_cohort_rho.json:cohort_3h/{t}/{k}/alpha/flight/{lag}", a["band"])
    # headline (all flights of the class) at 2760 s from the alpha series, for the cohort comparison
    for t, tt in TERR.items():
        h = C["headline"][f"{t}/returned"]["alpha"]["flight"].get("2760")
        if h:
            put(name("HeadAlpha", "Ret", 2760, tt), h["value"], 2, f"relief80dep_cohort_rho.json:headline/{t}/returned/alpha/flight/2760", h["band"])


def selection():
    """Test 'before the farthest point' (relief80dep_selection.py, frozen 95%): alpha* of the way out (departure to the farthest fix) and of the whole flight, per class, at 2760 s
    (key '3000' of the JSON: the nearest lag of the 3000 s target). Thin cells (lowland and low mountains returned) on all flights, the others on the 20% sample of the chunks."""
    S = J("relief80dep_selection.json")["alpha"]
    for t, tt in TERR.items():
        for k, K in (("returned", "Ret"), ("between", "Btw"), ("open", "Open")):
            c = S[f"{t}/{k}"]["cut"]
            for w, W_ in (("outward", "Outward"), ("whole", "SelWhole")):
                a = c[w]["3000"]
                put(name("Alpha", W_, K, 2760, tt), a["value"], 2, f"relief80dep_selection.json:alpha/{t}/{k}/cut/{w}/3000 (lag {a['lag']}; {c['basis']})", a["band"])


def uncut_checks():
    """Numbers whose only source is a lab (uncut) output: median angle of a turn-back (out/relief80_turns.json:angle, every detected turn-back of the whole flights)."""
    A = JL("relief80_turns.json")["angle"]
    for t, tt in TERR.items():
        put(name("MedianTbAngleUncut", tt), A[t]["median_deg"], 0, f"out/relief80_turns.json:angle/{t}/median_deg (uncut lab file, degrees)")


def referee_null():
    """The rho filter and the selection checks on the departure-cut flights (referee_null.py): alpha* of correlated random walks with the measured memory and clock, all walks against
    rho > 0.8, at the paper's lags; the cohorts of routes of 40-80 km, all flights against open flights (test 2a); the filtered walk on the same cohort (test 2b)."""
    N = J("relief80dep_referee_null.json")
    f = "relief80dep_referee_null.json"
    for t, s in SUMMARY_KEY.items():
        a = N["alpha_null"][s]
        put(name("WalkEll", t), a["ell_m"] / 1e3, 1, f"{f}:alpha_null/{s}/ell_m (km)")
        put(name("WalkSpeed", t), a["speed_ms"], 1, f"{f}:alpha_null/{s}/speed_ms")
        put(name("WalkShareOpen", t), a["share_open"], 0, f"{f}:alpha_null/{s}/share_open", scale=100)
        put(name("WalkShareOpenReal", t), a["real_share_open"], 0, f"{f}:alpha_null/{s}/real_share_open", scale=100)
        for lag in ("1000", "2760", "9350"):
            put(name("WalkLagKm", lag, t), a["u_km"][lag], 0, f"{f}:alpha_null/{s}/u_km/{lag} (v tau, km)")
            for k, K in (("all", "All"), ("open", "Open")):
                q = a[k][lag]
                put(name("AlphaWalk", K, lag, t), q["value"], 3, f"{f}:alpha_null/{s}/{k}/{lag}", q["band"])
            put(name("AlphaWalkGain", lag, t), a["open"][lag]["value"] - a["all"][lag]["value"], 3, f"{f}:alpha_null/{s}/open - all at {lag}")
            r = N["real"][s]["open"]["flight"].get(lag)
            if r:
                put(name("AlphaOpenMinusWalk", lag, t), r["value"] - a["open"][lag]["value"], 3, f"{f}:real/{s}/open/flight/{lag} - alpha_null/{s}/open/{lag}")
        c = N["test2a_cohorts"][s]
        for cl, K in (("all", "All"), ("open", "Open")):
            put(name("NCohort", K, t), c[cl]["n_units"], 0, f"{f}:test2a_cohorts/{s}/{cl}/n_units")
            for km in ("5", "10", "20", "40"):
                q = c[cl]["C_at_km"].get(km)
                if q:
                    put(name("CohortC", K, km, "Km", t), q["value"], 3, f"{f}:test2a_cohorts/{s}/{cl}/C_at_km/{km}", q["band"])
        w = N["test2b_filtered_walk"][s]
        put(name("WalkCohortShareOpen", t), w["share_open"], 0, f"{f}:test2b_filtered_walk/{s}/share_open", scale=100)
        put(name("WalkCohortShareOpenReal", t), w["real_share_open"], 0, f"{f}:test2b_filtered_walk/{s}/real_share_open", scale=100)
        for km, q in w["C_at_km"].items():
            for k, K in (("all", "All"), ("open", "Open")):
                i = int(np.argmin(np.abs(np.array(w["u_km"]) - float(km))))
                put(name("WalkCohortC", K, km, "Km", t), q[k], 3, f"{f}:test2b_filtered_walk/{s}/C_at_km/{km}/{k}", [w[k]["band"][0][i], w[k]["band"][1][i]])
            put(name("WalkCohortGain", km, "Km", t), q["gain"], 3, f"{f}:test2b_filtered_walk/{s}/C_at_km/{km}/gain (open - all)")
    for km in ("10", "20"):
        g = [N["test2b_filtered_walk"][s]["C_at_km"][km]["gain"] for s in SUMMARY_KEY.values()]
        put(name("WalkCohortGainMin", km, "Km"), min(g), 2, f"min over terrains of test2b_filtered_walk/*/C_at_km/{km}/gain")
        put(name("WalkCohortGainMax", km, "Km"), max(g), 2, f"max over terrains of test2b_filtered_walk/*/C_at_km/{km}/gain")


def referee_rolled():
    """The rolled-clock test of the factorization error (referee_rolled.py, 20% sample of the departure-cut chunks): error with the own clock, with the rolled clock, and the part of
    the alignment (own - rolled), in ln alpha*, at 1000 and 9350 s."""
    R = J("relief80dep_rolled_clock.json")["terrains"]
    f = "relief80dep_rolled_clock.json"
    for t, s in SUMMARY_KEY.items():
        for key, K in (("factorization_error_own", "Own"), ("factorization_error_rolled", "Rolled"), ("alignment_part", "Align")):
            for lag in ("1000", "9350"):
                q = R[s]["at"][key][lag]
                put(name("RolledFact", K, lag, t), q["value"], 4, f"{f}:terrains/{s}/at/{key}/{lag}", q["band"])
        put(name("RolledNFlights", t), R[s]["counts"]["flights"], 0, f"{f}:terrains/{s}/counts/flights")
    for key, K in (("factorization_error_own", "Own"), ("alignment_part", "Align")):
        for lag in ("1000", "9350"):
            put(name("RolledFact", K, lag, "Max"), max(abs(R[s]["at"][key][lag]["value"]) for s in SUMMARY_KEY.values()), 3, f"max over terrains of |terms {key} at {lag}|")


def referee_tails():
    """Window fits of the duration laws and the leg-length laws (referee_tails.py): rms in ln S of the exponential and of the power law on one window, scales, and the count of heavy tails."""
    T = J("relief80dep_referee_tails.json")
    f = "relief80dep_referee_tails.json"
    ph = {"glide": "Glide", "search": "Search", "climb": "Climb", "break": "Break"}
    for long, t in TERR.items():
        for p, P in ph.items():
            d = T["durations"][long][p]
            fit = d["fit"]
            put(name("DurRmsExp", P, t), fit["exp"]["rms"], 3, f"{f}:durations/{long}/{p}/fit/exp/rms")
            put(name("DurRmsPower", P, t), fit["power"]["rms"], 3, f"{f}:durations/{long}/{p}/fit/power/rms")
            put(name("DurEllExp", P, t), fit["exp"]["ell"], 0, f"{f}:durations/{long}/{p}/fit/exp/ell (s)")
            put(name("DurBetaPower", P, t), fit["power"]["beta"], 2, f"{f}:durations/{long}/{p}/fit/power/beta")
            put(name("DurMedian", P, t), d["median_s"], 0, f"{f}:durations/{long}/{p}/median_s")
        for cl, K in (("all", "All"), ("open", "Open"), ("returned", "Ret"), ("between", "Btw")):
            d = T["legs"][f"{long}/{cl}"]
            fit = d["fit"]
            k = f"{f}:legs/{long}/{cl}"
            put(name("LegFlights", K, t), d["n_flights"], 0, f"{k}/n_flights")
            put(name("LegCount", K, t), d["n_legs"], 0, f"{k}/n_legs")
            put(name("LegMedianKm", K, t), d["median_km"], 0, f"{k}/median_km")
            put(name("LegSEnd", K, t), d["S_end"], 2, f"{k}/S_end")
            put(name("LegXEndKm", K, t), d["x_end_km"], 0, f"{k}/x_end_km")
            put(name("LegRmsExp", K, t), fit["exp"]["rms"], 3, f"{k}/fit/exp/rms")
            put(name("LegRmsPower", K, t), fit["power"]["rms"], 3, f"{k}/fit/power/rms")
            put(name("LegEllKm", K, t), fit["exp"]["ell"], 0, f"{k}/fit/exp/ell (km)")
            put(name("LegBetaPower", K, t), fit["power"]["beta"], 2, f"{k}/fit/power/beta")
            put(name("LegPowerShare", K, t), d["power_share_draws"], 0, f"{k}/power_share_draws", scale=100)
    put("NHeavyDurations", sum(d["heavy"] for v in T["durations"].values() for d in v.values()), 0, f"{f}:count of durations/*/*/heavy")
    put("NHeavyLegsClasses", sum(d["heavy"] for k, d in T["legs"].items() if not k.endswith("/all")), 0, f"{f}:count of legs/*/{{open,returned,between}}/heavy")
    put("NHeavyLegsAll", sum(d["heavy"] for k, d in T["legs"].items() if k.endswith("/all")), 0, f"{f}:count of legs/*/all/heavy")
    put("NLegCells", sum(not k.endswith("/all") for k in T["legs"]), 0, f"{f}:count of legs/*/{{open,returned,between}}")
    put("LegMinXKm", T["params"]["x_min_km"], 0, f"{f}:params/x_min_km")


def referee_misc():
    """Counts that had no macro: plains and hills in the lowland class, the seasons; and the audit table of the uncertainty schemes (bootstrap_audit.json, the freeze run: 1000 draws, 95% bands,
    so Audit in the name)."""
    M = J("relief80dep_referee_misc.json")
    f = "relief80dep_referee_misc.json"
    put("FlightsPlains", M["plains_hills"]["flights_plains"], 0, f"{f}:plains_hills/flights_plains (>= 80% of n1..n4 over plains)")
    put("FlightsHills", M["plains_hills"]["flights_hills"], 0, f"{f}:plains_hills/flights_hills")
    put("MedianHillShareLL", M["plains_hills"]["median_hill_share_lowland"], 2, f"{f}:plains_hills/median_hill_share_lowland")
    put(name("ShareFlightsFrom", 2012), M["seasons"]["share_from_2012"], 0, f"{f}:seasons/share_from_2012", scale=100)
    put("FirstSeason", M["seasons"]["first_full_season"], 0, f"{f}:seasons/first_full_season")
    put("LastSeason", M["seasons"]["last_year"], 0, f"{f}:seasons/last_year")
    put("FlightsBeforeFirstSeason", M["seasons"]["flights_before_2004"], 0, f"{f}:seasons/flights_before_2004")
    for t, T_ in (("all", "All"), ("lowland", "LL"), ("low mountains", "LM"), ("high mountains", "HM")):
        u = M["units"][t]
        put(name("BootPilots", T_), u["pilots"], 0, f"{f}:units/{t}/pilots")
        put(name("BootDays", T_), u["days"], 0, f"{f}:units/{t}/days (an undated flight is its own day)")
    sc, pc = M["flow"]["selection_counts"], M["flow"]["profile_counts"]
    for k, K in (("catalogue", "Catalogue"), ("declared open", "Declared"), ("pre-processed", "Preprocessed"), ("logger up to 5 s", "LoggerFive"), ("labelled by the refit", "Labelled")):
        put(name("NFlow", K), sc[k], 0, f"{f}:flow/selection_counts/{k}")
    for k, K in (("lowland", "LL"), ("low mountains", "LM"), ("high mountains", "HM"), ("mixed", "Mixed"), ("unknown", "Unknown")):
        put(name("NFlowProfile", K), pc[k], 0, f"{f}:flow/profile_counts/{k}")
    put("NFlowProfiled", sum(pc.values()), 0, f"{f}:flow/profile_counts (sum)")
    put("NFlowClassified", sum(pc[k] for k in ("lowland", "low mountains", "high mountains")), 0, f"{f}:flow/profile_counts (lowland + low + high)")
    few = M["flow"]["few_coarse_points"]
    put("NFewCoarsePoints", few, 0, f"{f}:flow/few_coarse_points (flights of the relief80 selection without two points on the coarse route)")
    put("NDroppedCleaning", sc["labelled by the refit"] - sum(pc.values()) - few, 0, f"{f}:flow/selection_counts/labelled by the refit - flow/profile_counts (sum) - few_coarse_points")
    A = J("bootstrap_audit.json")["quantities"]
    qn = {"alpha_HM_open": ("AlphaHMOpen", 4), "rate_HM_open": ("RateHMOpen", 3), "rate_LL_open": ("RateLLOpen", 3), "GA_peak_HM": ("GroupPeakHM", 4)}
    for q, (Q, dec) in qn.items():
        for sch, d in A[q]["schemes"].items():
            put(name("AuditWidth", sch.split()[0].upper(), Q), d["quoted_width"], dec, f"out/bootstrap_audit.json:quantities/{q}/schemes/{sch}/quoted_width (freeze audit: 1000 draws, 95%)")


def crests():
    """Crest lines of the frozen sample (relief80dep_crests.json: high-mountain routes after departure against the crest network, 250 m; C(u) of the route against the crest paths)."""
    C = J("relief80dep_crests.json")
    f = "relief80dep_crests.json"
    for k, B in (("within_real", "Real"), ("within_null", "Null")):
        q = C["share"]["all"]["at_250"][k]
        put(name("CrestShare", B), q["value"], 1, f"{f}:share/all/at_250/{k} (share of route length within 250 m of a crest line)", q["band"], 100)
    for x, X in (("1000", "OneKm"), ("3000", "ThreeKm"), ("10000", "TenKm")):
        a = C["memory"]["all"]["at"][x]
        for key, K in (("route", "CRoute"), ("paths", "CPaths")):
            put(name("Crest", K, X), a[key]["value"], 2, f"{f}:memory/all/at/{x}/{key}", a[key]["band"])
    for x, X in (("3000", "ThreeKm"), ("10000", "TenKm")):
        a = C["memory"]["open"]["at"][x]["route"]
        put(name("Crest", "COpen", X), a["value"], 2, f"{f}:memory/open/at/{x}/route (open flights)", a["band"])
    q = C["share"]["open"]["at_250"]
    for k, B in (("within_real", "Real"), ("within_null", "Null")):
        put(name("CrestShareOpen", B), q[k]["value"], 1, f"{f}:share/open/at_250/{k} (open flights; share of route length within 250 m of a crest line)", q[k]["band"], 100)
    a = C["memory"]["open"]["at"]["1000"]["route"]
    put(name("Crest", "COpen", "OneKm"), a["value"], 2, f"{f}:memory/open/at/1000/route (open flights)", a["band"])
    # C at 21.5 km from the series (the grid point 21540 m is the nearest): the route of all flights, the crest paths, the route of the open flights
    m = C["memory"]
    i = m["all"]["u_m"].index(21540.0)
    for grp, key, K in (("all", "route", "CRoute"), ("all", "paths", "CPaths"), ("open", "route", "COpen")):
        q = m[grp][key]
        put(name("Crest", K, "TwoOneFiveKm"), q["value"][i], 2, f"{f}:memory/{grp}/{key} at u = 21540 m (grid point nearest to 21.5 km)" + (" (open flights)" if grp == "open" else ""),
            [q["band"][0][i], q["band"][1][i]])


def uncut_more():
    """Numbers whose only source is a lab (uncut, 90% band) output: crests (against/out/network.json, mountain sample, flights from take-off), the purity 0.9 check and the uncut
    alpha* and clock window (out/relief80_summary.json)."""
    R = json.loads((HERE.parent / "against" / "out" / "network.json").read_text())
    f = "against/out/network.json"
    for b, B in (("paired", "Real"), ("null", "Null")):
        q = R["follows"]["follow"]["250"][b]["share_of_length"]
        put(name("CrestShare", B, "Uncut"), q["value"], 1, f"{f}:follows/follow/250/{b}/share_of_length (share of route length within 250 m of a crest line; uncut, 90%)", q["band"], 100)
    for x, X in (("1000", "OneKm"), ("3000", "ThreeKm"), ("10000", "TenKm")):
        rd = R["geometry"]["read"][x]
        for key, K in (("C_route", "CRoute"), ("C_paths", "CPaths")):
            put(name("Crest", K, X, "Uncut"), rd[key]["value"], 2, f"{f}:geometry/read/{x}/{key} (uncut, 90%)", rd[key]["band"])
        for key, K in (("share_paths", "ExplainedPaths"),):
            put(name("Crest", K, X, "Uncut"), rd[key]["value"], 2, f"{f}:geometry/read/{x}/{key} (uncut, 90%)", rd[key]["band"])
    U = JL("relief80_summary.json")
    for t, s in SUMMARY_KEY.items():
        T = U["terrains"][s]
        a = T["alpha"]["at"]["flight"]["9350"]
        put(name("AlphaFlight", 9350, t, "Uncut"), a["value"], 3, f"out/relief80_summary.json:terrains/{s}/alpha/at/flight/9350 (uncut, 90%)", a["band"])
        hit = clock_above_route(T)
        if hit:
            put(name("ClockAboveRouteFrom", t, "Uncut"), min(hit), 0, f"out/relief80_summary.json:terrains/{s}/terms/series dynamics > topology, first lag above 60 s (uncut)")
            put(name("ClockAboveRouteTo", t, "Uncut"), max(hit), 0, f"out/relief80_summary.json:terrains/{s}/terms/series dynamics > topology, last lag (uncut)")
    cmp_ = {s: U["robust_p90"][s]["compare_p90_minus_p80"] for s in ("lowland", "low", "high")}
    da = max(abs(v["diff"]) for c in cmp_.values() for k, v in c["alpha_flight"].items() if k != "longest_common")
    dl = max(abs(c["alpha_flight"]["longest_common"]["diff"]) for c in cmp_.values())
    put("PurityNineMaxAlphaDiffLongestUncut", dl, 3, "out/relief80_summary.json:robust_p90/*/compare_p90_minus_p80/alpha_flight/longest_common/diff: max |p90 - p80| over terrains at the longest common lag (uncut)")
    dc = max(abs(v["diff"]) for c in cmp_.values() for v in c["C"].values())
    put("PurityNineMaxAlphaDiffUncut", da, 3, "out/relief80_summary.json:robust_p90/*/compare_p90_minus_p80/alpha_flight/{60,1000,9350}/diff: max |p90 - p80| over terrains and the lags 60, 1000, 9350 s (uncut)")
    put("PurityNineMaxCDiffUncut", dc, 3, "out/relief80_summary.json:robust_p90/*/compare_p90_minus_p80/C/*/diff: max |p90 - p80| over terrains and 1, 10, 30, 60 km (uncut)")


def rates_and_legs():
    O = J("relief80dep_opening.json")
    for t, tt in TERR.items():
        for k, K in CLS.items():
            r = O["rate_per_100km"].get(f"{t}/{k}")
            if r:
                put(name("RateTb", K, tt), r["per_100km"], 2, f"relief80dep_opening.json:rate_per_100km/{t}/{k}/per_100km", r["band90"])
                put(name("ShareWithTb", K, tt), r["share_with_turnback"], 0, f"relief80dep_opening.json:rate_per_100km/{t}/{k}/share_with_turnback", scale=100)
    G = O["legs"]["groups"]
    for t, tt in TERR.items():
        for k, K in CLS.items():
            g = G.get(f"{t}/{k}")
            if not g:
                continue
            d = g["decomp_flight"]
            f = f"relief80dep_opening.json:legs/groups/{t}/{k}/decomp_flight"
            for key, KK in (("C_all", "CAll"), ("C_0", "CZero"), ("C_1", "COne"), ("p_0", "PZero")):
                a = d["at_km"][key].get("10")
                if a and a["value"] is not None:
                    put(name(KK, K, "TenKm", tt), a["value"], 0 if key == "p_0" else 2, f"{f}/at_km/{key}/10", a["band"], 100 if key == "p_0" else 1)  # p_0 in whole percent (referee item 51)
            m = d["min_C_all"]
            if m and m.get("C"):
                put(name("CMin", K, tt), m["C"]["value"], 2, f"{f}/min_C_all/C", m["C"]["band"])
                put(name("CMinAtKm", K, tt), m["u_m"] / 1e3, 0, f"{f}/min_C_all/u_m (km)")
            fz = d["first_nonpositive_u_m"]["C_all"]
            if fz and fz["value"] is not None:
                put(name("CFirstNonPositiveKm", K, tt), fz["value"] / 1e3, 0, f"{f}/first_nonpositive_u_m/C_all (km)", [fz["band"][0] / 1e3, fz["band"][1] / 1e3] if fz["band"][0] is not None else None)
    # the two ways to lose memory: giving open HM routes the lowland's C_0 (or p_0)
    h, l = G["high mountains/open"]["decomp_flight"]["at_km"], G["lowland/open"]["decomp_flight"]["at_km"]
    v = lambda d, k: d[k]["10"]["value"]
    gap = v(l, "C_all") - v(h, "C_all")
    c_a = v(h, "p_0") * v(l, "C_0") + (v(h, "C_all") - v(h, "p_0") * v(h, "C_0"))
    rest = (v(h, "C_all") - v(h, "p_0") * v(h, "C_0")) / (1 - v(h, "p_0"))
    c_b = v(l, "p_0") * v(h, "C_0") + (1 - v(l, "p_0")) * rest
    put("GapClosedByC", (c_a - v(h, "C_all")) / gap, 0, "(p_0 C_0[LL] + rest - C[HM]) / (C[LL] - C[HM]), open flights at 10 km", scale=100)
    put("GapClosedByP", (c_b - v(h, "C_all")) / gap, 0, "(p_0[LL] C_0[HM] + (1 - p_0[LL]) rest[HM] - C[HM]) / (C[LL] - C[HM]), open flights at 10 km", scale=100)


def flown():
    E, V = J("relief80dep_extra.json"), J("relief80dep_extra_v2.json")["flown_rho"]
    for grp, G in (("all", "All"), ("rho_open", "Open"), ("rho_returned", "Ret")):
        for cl, C in (("plains", "Plains"), ("hills", "Hills"), ("low mountains", "LowMtn"), ("high mountains", "HighMtn")):
            r = V["per_100km_by_class"][grp].get(cl)
            if r:
                put(name("RateRelief", G, C), r["per_100km"], 2, f"relief80dep_extra_v2.json:flown_rho/per_100km_by_class/{grp}/{cl}/per_100km", r["band90"])
    for cl, C in (("plains", "Plains"), ("hills", "Hills"), ("low mountains", "LowMtn"), ("high mountains", "HighMtn")):
        r = V["ratio_returned_over_open"].get(cl)
        if r:
            putq(name("RatioRetOpenRelief", C), r, 2, f"relief80dep_extra_v2.json:flown_rho/ratio_returned_over_open/{cl}")


def retrace():
    """Come-back: retrace index, heading reversal, mirror test, thermal reuse."""
    CB = J("relief80dep_comeback.json")["cells"]
    V2 = J("relief80dep_comeback_v2.json")
    reg = {"lowland": "LL", "low mountains": "LM", "high mountains/alps": "Alps", "high mountains/pyrenees": "Pyr"}
    for c, cc in reg.items():
        for k, K in (("all", "All"), ("returned", "Ret"), ("open", "Open")):
            e = CB.get(f"{c}|{k}|return")
            if not e:
                continue
            f = f"relief80dep_comeback.json:cells/{c}|{k}|return"
            put(name("NReturnTb", K, cc), e["n_kept"], 0, f"{f}/n_kept")
            for s, S in (("idx1", "RetraceOne"), ("idx3", "RetraceThree")):
                for part, P in (("data", "Data"), ("null", "Null"), ("diff", "Diff")):
                    q = e[s][part]
                    put(name(S, P, K, cc), q[0], 2, f"{f}/{s}/{part}", q[1])
            for part, P in (("data", "Data"), ("null", "Null"), ("diff", "Diff")):
                q = e["C_10_10"][part]
                put(name("CrossTen", P, K, cc), q[0], 2, f"{f}/C_10_10/{part}", q[1])
            q = e.get("null_A", {}).get("tol1")  # rotated null: the segment after the turn-back turned about it by a uniform random angle (mean of 4 draws)
            if q:
                put(name("RetraceOneRot", K, cc), q[0], 2, f"{f}/null_A/tol1 (rotated null)", q[1])
    for c, cc in reg.items():  # the version of the v2 file (lowland rows with the 20 km on both sides)
        for k, K in (("all", "All"), ("returned", "Ret")):
            e = V2["lowland"].get(f"{c}|{k}|return")
            if not e:
                continue
            f = f"relief80dep_comeback_v2.json:lowland/{c}|{k}|return"
            put(name("V", "NReturnTb", K, cc), e["n_kept"], 0, f"{f}/n_kept")
            q = e["idx1"]["diff"]
            put(name("V", "RetraceOneDiff", K, cc), q[0], 2, f"{f}/idx1/diff", q[1])
            q = e["C_10_10"]["data"]
            put(name("V", "CrossTenData", K, cc), q[0], 2, f"{f}/C_10_10/data", q[1])
            q = e["C_10_10"]["null"]
            put(name("V", "CrossTenNull", K, cc), q[0], 2, f"{f}/C_10_10/null", q[1])
    M = V2["mirror"]
    for d, D in (("mirror", "Mirror"), ("mirror_lat", "MirrorLat"), ("mirror_white", "MirrorWhite"), ("corridor", "Corridor")):
        v, b = M["synthetic"][d]["D"]
        put(name("SynthD", D), v, 2, f"relief80dep_comeback_v2.json:mirror/synthetic/{d}/D", b)
    for c, cc in reg.items():
        e = M["real_and_null"][c]
        put(name("DiagMinusOffDiff", cc), e["D"]["diff"][0], 3, f"relief80dep_comeback_v2.json:mirror/real_and_null/{c}/D/diff", e["D"]["diff"][1])
        put(name("NMirrorTb", cc), e["n_data"], 0, f"relief80dep_comeback_v2.json:mirror/real_and_null/{c}/n_data")
    for k, v in M["mirror_fraction_bound"].items():
        if k.startswith("f_max"):
            put(name("MirrorFraction", k[5:]), v, 0, f"relief80dep_comeback_v2.json:mirror/mirror_fraction_bound/{k}", scale=100)
    # thermal reuse (the corridor-matched set): own way out, same-day and other-day flights of the corridor, rotated null
    for c, cc in reg.items():
        s_ = V2["thermal"][c]["matched"]
        f = f"relief80dep_comeback_v2.json:thermal/{c}/matched"
        put(name("ThermalNTb", cc), s_["n_turnbacks"], 0, f"{f}/n_turnbacks")
        for k, K in (("own500", "Own"), ("same_day500", "SameDay"), ("other_day500", "OtherDay"), ("null500", "Rotated"),
                     ("diff_own500_minus_same_day500", "OwnMinusSameDay"), ("diff_own500_minus_other_day500", "OwnMinusOtherDay")):
            put(name("Thermal", K, cc), s_[k][0], 1, f"{f}/{k} (percent points)", s_[k][1], 100)
    # the same shares on the return climbs that lie inside the corridor (within 1 km of the outward route), which removes the advantage of the own climbs lying on the route
    # (relief80dep_thermals.json, referee round 2, item 25)
    TH = J("relief80dep_thermals.json")["cells"]
    for c, cc in reg.items():
        e = TH.get(c, {}).get("matched")  # the density-matched set of the Thermal macros above
        if not e:
            continue
        f = f"relief80dep_thermals.json:cells/{c}/matched"
        for k, K in (("own_in500", "OwnIn"), ("same_day_in500", "SameDayIn"), ("diff_own_in500_minus_same_day_in500", "OwnMinusSameDayIn")):
            if k in e:
                put(name("Thermal", K, cc), e[k][0], 1, f"{f}/{k} (percent points)", e[k][1], 100)
    # corridor-keeping null (thermal_reuse.shifted_one): the own outward climbs (and the same-day corridor climbs) moved along the outward track by 2-10 km; the data share and the
    # other sets on the same rows, per terrain (LL, LM, HM = Alps + Pyrenees) and pooled, and per cell; bands: the freeze bootstrap
    TT = J("relief80dep_thermals.json")
    groups = {**{cc: ("cells", c) for c, cc in reg.items()}, "LL": ("terrain", "LL"), "LM": ("terrain", "LM"), "HM": ("terrain", "HM"), "All": ("terrain", "all")}
    # exclusion zone (suffix ExTwo / ExFive): the climbs within 2 / 5 km of the turn-back point along the track are ignored on both sides (thermal_reuse.EXCLUSIONS_M), the same statistics on the
    # same turn-backs; the base macros (no suffix) are the same list at no exclusion, so that the three zones read side by side; ExTwo / ExFive exist where the JSON has the key "exclusion"
    zones = [("", "", TT)] + [(f"Ex{words_zone(z)}", f"exclusion/{z}/", TT["exclusion"][z]) for z in sorted(TT.get("exclusion", {}), key=int)]
    for suf, pre, Z in zones:
        for cc, (kind, key) in groups.items():
            e = Z.get(kind, {}).get(key, {}).get("matched")
            if not e or "shift_own500" not in e:
                continue
            f = f"relief80dep_thermals.json:{pre}{kind}/{key}/matched"
            put(name("ThermalReuseNTb", cc) + suf, e["n_turnbacks"], 0, f"{f}/n_turnbacks")
            for k, K in (("own500", "Data"), ("shift_own500", "CorridorNull"), ("null500", "Rotated"), ("same_day500", "SameDay"), ("shift_same_day500", "SameDayCorridorNull"), ("other_day500", "OtherDay"),
                         ("diff_own500_minus_shift_own500", "DataMinusCorridorNull"), ("diff_same_day500_minus_shift_same_day500", "SameDayMinusCorridorNull"),
                         ("diff_own500_minus_null500", "DataMinusRotated"), ("diff_own500_minus_other_day500", "DataMinusOtherDay")):
                if k in e:
                    put(name("ThermalReuse", K, cc) + suf, e[k][0], 1, f"{f}/{k} (percent points)", e[k][1], 100)


def wind():
    """The wind section takes every rate and C from relief80_wind_air.json: open flights whose ground route AFTER DEPARTURE is 40-80 km (and that have a wind estimate), the
    cohort of the text. relief80_wind.json cuts the cohort on the whole-route length L_c (uncut: before departure included), which gives 1.15 instead of 1.01 per 100 km in the
    calm lowland; its cells are no longer quoted here (only the glide airspeed check); the coverage is that of relief80_wind_air.json, on the same cohort."""
    W, A = J("relief80_wind.json"), J("relief80_wind_air.json")
    cn = {"0-2": "Calm", "2-3": "Two", "3-4": "Three", ">4": "Four"}
    for tt in ("LL", "LM", "HM"):
        a = A["cells"][tt]["open"]["40-80km"]
        for k, K in cn.items():
            if k in a:
                put(name("WindGround", K, tt), a[k]["g_rate_per_100km"]["value"], 2, f"relief80_wind_air.json:cells/{tt}/open/40-80km/{k}/g_rate_per_100km", a[k]["g_rate_per_100km"]["band"])
                put(name("WindG", K, tt), a[k]["g_rate_per_100km"]["value"], 2, f"relief80_wind_air.json:cells/{tt}/open/40-80km/{k}/g_rate_per_100km", a[k]["g_rate_per_100km"]["band"])
                put(name("WindAir", K, tt), a[k]["a_rate_per_100km"]["value"], 2, f"relief80_wind_air.json:cells/{tt}/open/40-80km/{k}/a_rate_per_100km", a[k]["a_rate_per_100km"]["band"])
                put(name("WindGC", K, tt), a[k]["g_C_10km"]["value"], 2, f"relief80_wind_air.json:cells/{tt}/open/40-80km/{k}/g_C_10km", a[k]["g_C_10km"]["band"])
                put(name("WindAirC", K, tt), a[k]["a_C_10km"]["value"], 2, f"relief80_wind_air.json:cells/{tt}/open/40-80km/{k}/a_C_10km", a[k]["a_C_10km"]["band"])
        lo = [a[k]["a_rate_per_100km"]["value"] for k in cn if k in a]
        put(name("WindAirMin", tt), min(lo), 1, f"min over wind classes of cells/{tt}/open/40-80km/*/a_rate_per_100km")
        put(name("WindAirMax", tt), max(lo), 1, f"max over wind classes of cells/{tt}/open/40-80km/*/a_rate_per_100km")
        # judges v7 item 10: the turn-back spacing of open routes through the air, 100 km over the air rate (the largest rate gives the shortest spacing)
        put(name("AirSpacingMinKm", tt), 100 / max(lo), 0, f"100 / max over wind classes of cells/{tt}/open/40-80km/*/a_rate_per_100km (km)")
        put(name("AirSpacingMaxKm", tt), 100 / min(lo), 0, f"100 / min over wind classes of cells/{tt}/open/40-80km/*/a_rate_per_100km (km)")
        # judges v7 item 3: returned flights at matched length (ground route of 40-80 km after departure, every wind class with an estimate)
        putq(name("RateTbRetMatched", tt), A["returned_ground_rates"][tt]["40-80km"]["covered"], 2, f"relief80_wind_air.json:returned_ground_rates/{tt}/40-80km/covered")
    for tt in ("LM", "HM"):
        r = A["ratios_vs_lowland"][tt]["open"]["40-80km"]["per_class"]["0-2"]["g_rate_per_100km"]
        putq(name("WindRatioCalm", tt), r, 1, f"relief80_wind_air.json:ratios_vs_lowland/{tt}/open/40-80km/per_class/0-2/g_rate_per_100km")
    r = A["ratios_vs_lowland"]["HM"]["open"]["40-80km"]["at_HM_wind"]["a_rate_per_100km"]
    putq("WindAirRatioHM", r, 2, "relief80_wind_air.json:ratios_vs_lowland/HM/open/40-80km/at_HM_wind/a_rate_per_100km")
    g = A["controls"]["cells"]["LL"]["open"]["40-80km"]
    put("WindRandomFallLL", g["0-2"]["n_rate_per_100km"]["value"] / g[">4"]["n_rate_per_100km"]["value"], 0, "relief80_wind_air.json:controls/cells/LL/open/40-80km: n_rate(0-2) / n_rate(>4)")
    put("WindGroundFallLL", g["0-2"]["g_rate_per_100km"]["value"] / g[">4"]["g_rate_per_100km"]["value"], 0, "relief80_wind_air.json:controls/cells/LL/open/40-80km: g_rate(0-2) / g_rate(>4)")
    # Matteo 2026-12-12: how windy each terrain is, as the share of open 40-80 km flights on calm (0-2 m/s) and windy (>4 m/s) days
    for tt in ("LL", "LM", "HM"):
        a = A["cells"][tt]["open"]["40-80km"]
        for k, K in (("0-2", "Calm"), (">4", "Windy")):
            put(name("WindShare", K, tt), 100 * a[k]["flights"] / a["covered"]["flights"], 0, f"relief80_wind_air.json:cells/{tt}/open/40-80km: 100 flights({k}) / flights(covered) (percent)")
    # referee round 2 (items 1-4, 45): the noise control per class, the covered open flights in both frames, the relief contrast of C(10 km)
    for tt in ("LL", "LM", "HM"):
        c = A["controls"]["cells"][tt]["open"]["40-80km"]
        for k, K in list(cn.items()) + [("covered", "Cov")]:
            if k in c:
                put(name("WindNoise", K, tt), c[k]["p_rate_per_100km"]["value"], 2, f"relief80_wind_air.json:controls/cells/{tt}/open/40-80km/{k}/p_rate_per_100km", c[k]["p_rate_per_100km"]["band"])
                put(name("WindAirCtl", K, tt), c[k]["a_rate_per_100km"]["value"], 2, f"relief80_wind_air.json:controls/cells/{tt}/open/40-80km/{k}/a_rate_per_100km", c[k]["a_rate_per_100km"]["band"])
        rise = [100 * (c[k]["p_rate_per_100km"]["value"] / c[k]["a_rate_per_100km"]["value"] - 1) for k in cn if k in c]
        put(name("WindNoiseRiseMin", tt), min(rise), 0, f"min over wind classes of 100 (p_rate / a_rate - 1), controls/cells/{tt}/open/40-80km (percent)")
        put(name("WindNoiseRiseMax", tt), max(rise), 0, f"max over wind classes of 100 (p_rate / a_rate - 1), controls/cells/{tt}/open/40-80km (percent)")
        v = A["cells"][tt]["open"]["40-80km"]["covered"]
        for st, S_ in (("g_C_10km", "GroundCTen"), ("a_C_10km", "AirCTen"), ("g_C_30km", "GroundCThreeZero"), ("a_C_30km", "AirCThreeZero")):
            put(name("WindCov", S_, tt), v[st]["value"], 2, f"relief80_wind_air.json:cells/{tt}/open/40-80km/covered/{st}", v[st]["band"])
    for st, S_ in (("g_C_10km", "Ground"), ("a_C_10km", "Air")):
        put(name("WindCovContrast", S_), A["cells"]["LL"]["open"]["40-80km"]["covered"][st]["value"] - A["cells"]["HM"]["open"]["40-80km"]["covered"][st]["value"], 2,
            f"relief80_wind_air.json:cells/LL - HM/open/40-80km/covered/{st}")
    for tt in ("LL", "LM"):
        rr = A["returned_ground_rates"][tt]["40-80km"]
        putq(name("WindRetGround", "Calm", tt), rr["0-2"], 1, f"relief80_wind_air.json:returned_ground_rates/{tt}/40-80km/0-2")
        top = [k for k in cn if k in rr and rr[k]["flights"] >= 30][-1]  # the windiest class shown (30 flights or more)
        putq(name("WindRetGround", "Top", tt), rr[top], 1, f"relief80_wind_air.json:returned_ground_rates/{tt}/40-80km/{top} (windiest class with >= 30 flights)")
    rr = A["returned_ground_rates"]["HM"]["40-80km"]
    for k, K in cn.items():
        if k in rr:
            putq(name("WindRetGround", K, "HM"), rr[k], 1, f"relief80_wind_air.json:returned_ground_rates/HM/40-80km/{k}")
    # coverage of the wind estimate (relief80_wind_air.json:coverage: share of the open flights with a departure that have a wind estimate; open of any length after departure,
    # and open with a route of 40-80 km after departure, the cohort of the wind cells)
    for tt in ("LL", "LM", "HM"):
        for k, K in (("open", "Open"), ("open_40-80km", "OpenCohort")):
            c = A["coverage"][tt][k]
            put(name("WindCoverage", K, tt), c["share"], 1, f"relief80_wind_air.json:coverage/{tt}/{k}/share", scale=100)
    # glide airspeed after removing the wind (median over the flights of the covered cells, m/s): the check of the climb-drift wind
    for tt in ("LL", "LM", "HM"):
        put(name("WindAirspeed", tt), W["air_frame"]["terrains"][tt]["covered"]["median_speed_air_ms"], 1, f"relief80_wind.json:air_frame/terrains/{tt}/covered/median_speed_air_ms")


def wind_share():
    """The day's wind per terrain (relief80_wind_share.json, wind_share.py; built only when the JSON exists) and the air / ground route length of the open 40-80 km flights per wind class
    (relief80_wind_air.json:cells/<T>/open/40-80km/<class>/route_length_air_over_ground; `Cov` = all classes pooled)."""
    cn = {"0-2": "Calm", "2-3": "Two", "3-4": "Three", ">4": "Four"}
    for tt in ("LL", "LM", "HM"):
        a = J("relief80_wind_air.json")["cells"][tt]["open"]["40-80km"]
        for k, K in {**cn, "covered": "Cov"}.items():
            if k in a:
                putq(name("WindAirOverGround", K, tt), a[k]["route_length_air_over_ground"], 2, f"relief80_wind_air.json:cells/{tt}/open/40-80km/{k}/route_length_air_over_ground")
    if not (SRC / "relief80_wind_share.json").exists():
        return
    S = J("relief80_wind_share.json")["terrains"]
    f = "relief80_wind_share.json:terrains"
    cov = J("relief80_wind_share.json")["coverage"]
    for tt in ("LL", "LM", "HM"):
        # the wind cache holds few `between` flights; the shares weight each flight by 1 / coverage of its rho class
        put(name("WindCovBetween", tt), 100 * cov[tt]["between"]["share"], 0, f"relief80_wind_share.json:coverage/{tt}/between/share (percent)")
        putq(name("WindMedian", tt), S[tt]["median_wind"], 1, f"{f}/{tt}/median_wind")
        for k, K in cn.items():
            putq(name("WindClassShare", K, tt), S[tt]["class_share"][k], 0, f"{f}/{tt}/class_share/{k}", scale=100)
            if S[tt]["come_home"][k]["value"] is not None:  # a cell under 30 flights is null
                putq(name("WindShareComeHome", K, tt), S[tt]["come_home"][k], 0, f"{f}/{tt}/come_home/{k}", scale=100)
            if S[tt]["returned"][k]["value"] is not None:
                putq(name("WindShareRet", K, tt), S[tt]["returned"][k], 0, f"{f}/{tt}/returned/{k}", scale=100)


def first_passage():
    F = J("relief80_fpt_rho.json")["cells"]
    for t, tt in TERR.items():
        for k, K in (("open", "Open"), ("returned", "Ret")):
            c = F.get(f"{t}/{k}")
            if not c:
                continue
            f = f"relief80_fpt_rho.json:cells/{t}/{k}"
            for r in ("10", "50"):
                if r in c["plateau"]:
                    putq(name("ReachShare", r, "Km", K, tt), c["plateau"][r], 2, f"{f}/plateau/{r}")
                if r in c["median_s"] and c["median_s"][r]["value"] is not None:
                    put(name("ReachMedianH", r, "Km", K, tt), c["median_s"][r]["value"] / 3600, 1, f"{f}/median_s/{r} (h)", [x / 3600 for x in c["median_s"][r]["band"]])
            put(name("NReach", "Fifty", "Km", K, tt), c["n_reach"].get("50"), 0, f"{f}/n_reach/50")
            ends = [int(r) for r, n in c["n_reach"].items() if n >= J("relief80_fpt_rho.json")["min_reach"]]  # the figure draws a curve up to the last radius reached by at least min_reach flights
            put(name("ReachEndKm", K, tt), max(ends), 0, f"{f}/n_reach: last radius (km) reached by >= min_reach ({J('relief80_fpt_rho.json')['min_reach']}) flights, as the end of the curve in the figure")
    lo, ho = F["lowland/open"]["plateau"]["50"]["value"], F["high mountains/open"]["plateau"]["50"]["value"]
    put("ReachRatioLLHM", lo / ho, 1, "plateau/50 of lowland/open over high mountains/open")
    put("ReachRetOverOpenHM", F["high mountains/returned"]["plateau"]["50"]["value"] / ho, 2, "plateau/50 of high mountains returned over open")


def regime_and_departure():
    R = J("regime_map.json")
    for t, tt in TERR.items():
        x = R["crossovers"][t]
        f = f"regime_map.json:crossovers/{t}"
        put(name("CycleMin", tt), x["cycle_s"] / 60, 0, f"{f}/cycle_s / 60")
        put(name("SpacingKm", tt), x["spacing_km"], 0, f"{f}/spacing_km")
        put(name("SpacingH", tt), x["spacing_s"] / 3600, 1, f"{f}/spacing_s / 3600")
        put(name("FlightH", tt), x["flight_s"] / 3600, 1, f"{f}/flight_s / 3600")
        put(name("SpeedMs", tt), x["speed_ms"], 1, f"{f}/speed_ms")
    for row, v in R["rows"].items():
        t, k = row.split("/")
        if v["half_edge_s"]:
            put(name("HalfCrossMin", CLS[k], TERR[t]), v["half_edge_s"] / 60, 0, f"regime_map.json:rows/{row}/half_edge_s / 60")
        put(name("RegimeLastLagH", CLS[k], TERR[t]), v["last_lag_s"] / 3600, 1, f"regime_map.json:rows/{row}/last_lag_s / 3600")
    D = J("relief80_departure.json")
    for t, tt in TERR.items():
        d = D["time"][t]
        put(name("MedianDepartureMin", tt), d["median_t_dep_s"] / 60, 0, f"relief80_departure.json:time/{t}/median_t_dep_s / 60")
        tb = D["turnbacks"][SUMMARY_KEY[tt]]
        f = f"relief80_departure.json:turnbacks/{SUMMARY_KEY[tt]}"
        putq(name("RateTbBefore", tt), tb["rate_before_departure"], 2, f"{f}/rate_before_departure")
        putq(name("RateTbAfter", tt), tb["rate_after_departure"], 2, f"{f}/rate_after_departure")
        put(name("RateTbWhole", tt), tb["rate_all"]["without_cut"], 2, f"{f}/rate_all/without_cut", tb["rate_all"]["band_without_cut"])
        put(name("ShareTbBefore", tt), tb["share_turnbacks_before"], 0, f"{f}/share_turnbacks_before", scale=100)
        put(name("ShareKmBefore", tt), tb["share_km_before"], 0, f"{f}/share_km_before", scale=100)


def same_pilots():
    P = J("relief80dep_same_pilots_rho.json")["pairs"]
    pairs = {"lowland|low mountains": "LLLM", "low mountains|high mountains": "LMHM", "lowland|high mountains": "LLHM"}
    for p, pp in pairs.items():
        e = P[p]
        f = f"relief80dep_same_pilots_rho.json:pairs/{p}"
        put(name("SamePilots", pp), e["pilots_same"], 0, f"{f}/pilots_same")
        r = e["stats"]["rate_per_100km"]
        put(name("SameRateA", pp), r["same_A"]["value"], 2, f"{f}/stats/rate_per_100km/same_A", r["same_A"]["band"])
        put(name("SameRateB", pp), r["same_B"]["value"], 2, f"{f}/stats/rate_per_100km/same_B", r["same_B"]["band"])
        putq(name("SameRatioSame", pp), r["ratio_same"], 1, f"{f}/stats/rate_per_100km/ratio_same")
        putq(name("SameRatioAll", pp), r["ratio_all"], 1, f"{f}/stats/rate_per_100km/ratio_all")
        put(name("SameShareMore", pp), r["paired"]["share_B_greater"], 0, f"{f}/stats/rate_per_100km/paired/share_B_greater", scale=100)
        for km in ("10", "30"):
            c = e["stats"][f"C_{km}km"]
            putq(name("SameCDiffSame", km, pp), c["diff_same"], 2, f"{f}/stats/C_{km}km/diff_same")
            putq(name("SameCDiffAll", km, pp), c["diff_all"], 2, f"{f}/stats/C_{km}km/diff_all")


def detector_null():
    N = J("relief80dep_null_compare.json")["cut"]
    for g, gg in (("lowland", "LL"), ("low mountains", "LM"), ("high mountains", "HM"), ("all", "All")):
        if g not in N:
            continue
        a = N[g]["at_km"]["C_1"]["10"]
        put(name("COneReal", "TenKm", gg), a["real"]["value"] if isinstance(a["real"], dict) else a["real"], 2, f"relief80dep_null_compare.json:cut/{g}/at_km/C_1/10/real", a["real"]["band"] if isinstance(a["real"], dict) else None)
        put(name("COneNull", "TenKm", gg), a["null"]["value"] if isinstance(a["null"], dict) else a["null"], 2, f"relief80dep_null_compare.json:cut/{g}/at_km/C_1/10/null", a["null"]["band"] if isinstance(a["null"], dict) else None)


def radius():
    R = J("relief80_departure_radius.json")
    cls = {"open": "Open", "returned": "Ret"}
    short = {"lowland": "LL", "low mountains": "LM", "high mountains": "HM"}
    for km, cells in R["radii"].items():
        for cell, e in cells.items():
            t, k = cell.split("/")
            nm = name(km, "Km", cls[k], short[t])
            f = f"relief80_departure_radius.json:radii/{km}/{cell}"
            for lag in ("1000", "9350"):
                a = e[f"alpha_{lag}"]
                if a:
                    put(name("RadAlpha", lag, nm), a["value"], 2, f"{f}/alpha_{lag}", a["band"])
            tb = e["turnbacks_per_100km"]
            put(name("RadRateTb", nm), tb["per_100km"], 2, f"{f}/turnbacks_per_100km/per_100km", tb["band"])
            c = e["C10"]
            put(name("RadCTen", nm), c["value"], 2, f"{f}/C10", c["band"])
    for km, kk in R["tb_terrain_ratios"].items():
        for k, v in kk.items():
            for r, x in v.items():
                put(name("RadTbRatio", km, "Km", cls[k], r.replace("_over_", "Over")), x, 1, f"relief80_departure_radius.json:tb_terrain_ratios/{km}/{k}/{r}")


# --------------------------------------------------------------------------------------------------------- referee round 3 (endless flights, legs, checks)
def endless():
    """The endless-flight test (relief80dep_endless.json): the integral I(u) of C of the route per terrain x class, its value at the last supported u, the last u, where the selection
    zone of C starts, u* (where I crosses 0) and the gyration radius R there for the classes with a negative lobe, and the turn-back spacing lambda per terrain. The chosen form of the
    fit is text and has no macro."""
    E = J("relief80dep_endless.json")
    f = "relief80dep_endless.json"
    for t, tt in TERR.items():
        for k, K in CLS.items():
            r = E["rows"][f"{t}/{k}"]
            c = f"{f}:rows/{t}/{k}"
            put(name("EndlessILastKm", K, tt), r["I_last_km"], 1, f"{c}/I_last_km (I at the last supported u, km)", r["I_last_band_km"])
            put(name("EndlessULastKm", K, tt), r["u_last_km"], 1, f"{c}/u_last_km")
            put(name("EndlessSelStartKm", K, tt), r["selection_start_km"], 1, f"{c}/selection_start_km (start of the selection zone of C)")
            if r["lobe"]:
                b = r["lobe_block"]
                put(name("EndlessUStarKm", K, tt), b["u_I_crosses_0_km"], 1, f"{c}/lobe_block/u_I_crosses_0_km (u*)")
                put(name("EndlessRStarKm", K, tt), b["rms_radius_at_I_zero_km"], 1, f"{c}/lobe_block/rms_radius_at_I_zero_km (R at u*)")
        put(name("EndlessLambdaKm", tt), E["terrains"][t]["lambda_km"], 0, f"{f}:terrains/{t}/lambda_km (turn-back spacing)")
        # C(u) of the open routes at the grid point nearest 10 km (the deck's memory slide), with its 95% band; 10 km lies before the selection zone on every terrain
        d = J("relief80dep_opening.json")["legs"]["groups"][f"{t}/open"]["decomp_flight"]
        i = int(np.argmin(np.abs(np.array(d["u_m"], float) - 10e3)))
        q = d["curves"]["C_all"]
        put(name("OpenRouteCTenKm", tt), q["value"][i], 2, f"relief80dep_opening.json:legs/groups/{t}/open/decomp_flight/curves/C_all at u={d['u_m'][i]:.0f} m",
            [q["band"][0][i], q["band"][1][i]])


def leg_correlation():
    """Correlation of the legs between turn-backs (relief80dep_leg_correlation.json), per terrain x class: Spearman of consecutive complete legs (lag 1, with band) and of legs two apart,
    way out against way back (complete legs only, not the censored variants), mean cosine of the reversal angle, share of the reversals within 10 degrees of a full reversal (170-180),
    coefficient of variation of the leg length, and the I_inf that independent legs predict (with the reversal angle, and along the axis alone)."""
    L = J("relief80dep_leg_correlation.json")["cells"]
    f = "relief80dep_leg_correlation.json"
    for t, tt in TERR.items():
        for k, K in CLS.items():
            c = L[f"{t}/{k}"]
            g = f"{f}:cells/{t}/{k}"
            P = c["pairs"]
            putq(name("LegCorrLagOne", K, tt), P["complete"]["spearman"], 2, f"{g}/pairs/complete/spearman")
            put(name("NLegCorrPairs", K, tt), P["complete"]["n_pairs"], 0, f"{g}/pairs/complete/n_pairs")
            if "lag2" in P:
                putq(name("LegCorrLagTwo", K, tt), P["lag2"]["spearman"], 2, f"{g}/pairs/lag2/spearman")
                putq(name("LegCorrPearsonLagTwo", K, tt), P["lag2"]["pearson"], 3, f"{g}/pairs/lag2/pearson (legs two apart, linear correlation of the lengths)")
            putq(name("LegCorrOutBack", K, tt), P["out_back"]["spearman"], 2, f"{g}/pairs/out_back/spearman (way out against way back, complete legs)")
            R = c["reversal"]
            putq(name("LegRevMeanCos", K, tt), R["mean_cos"], 2, f"{g}/reversal/mean_cos")
            i = R["hist_edges_deg"].index(170.0)
            put(name("LegRevShareNear", K, tt), R["hist_share"][i], 0, f"{g}/reversal/hist_share (170-180 deg bin)", [R["hist_band"][0][i], R["hist_band"][1][i]], 100)
            putq(name("LegCV", K, tt), c["legs"]["cv_L"], 2, f"{g}/legs/cv_L")
            putq(name("LegIInfIndep", K, tt), c["prediction"]["I_inf_2d_km"], 1, f"{g}/prediction/I_inf_2d_km (independent legs with the reversal angle, km)")
            putq(name("LegIAxisIndep", K, tt), c["prediction"]["I_axis_km"], 1, f"{g}/prediction/I_axis_km (independent legs, along the axis, km)")


def between_check():
    """The between class against a landing rule (relief80dep_between_check.json): share of between flights landing within 3 km (and 5 km) of take-off, the same for open flights,
    the median farthest distance of the between flights that land within 3 km, and the class shares under the paper rule (rho) and the absolute rule (rho < 0.2 or d_land < 3 km)."""
    B = J("relief80dep_between_check.json")["by_terrain"]
    f = "relief80dep_between_check.json"
    for t, tt in TERR.items():
        b, S_ = B[t], B[t]["stats"]
        g = f"{f}:by_terrain/{t}"
        put(name("NBtwLandThreeKm", tt), b["n_between_lt3"], 0, f"{g}/n_between_lt3")
        putq(name("ShareBtwLandThreeKm", tt), S_["between_lt3"], 0, f"{g}/stats/between_lt3", scale=100)
        putq(name("ShareBtwLandFiveKm", tt), S_["between_lt5"], 0, f"{g}/stats/between_lt5", scale=100)
        putq(name("ShareOpenLandThreeKm", tt), S_["open_lt3"], 2, f"{g}/stats/open_lt3", scale=100)
        putq(name("DmaxBtwLandThreeMedianKm", tt), S_["dmax_between_lt3_median_km"], 1, f"{g}/stats/dmax_between_lt3_median_km (between flights with d_land < 3 km)")
        for src, R_ in (("paper", "Paper"), ("alt", "Abs")):
            for k, K in (("returned", "Ret"), ("between", "Btw"), ("open", "Open")):
                putq(name("ShareRule", R_, K, tt), S_[f"{src}/{k}"], 1, f"{g}/stats/{src}/{k} (class share under the {'paper' if src == 'paper' else 'absolute'} rule)", scale=100)


def rho_by_label():
    """Bands of the CFD-label disagreement (relief80dep_rho_by_label.json). The values are those of CfdClosedNotRet* / CfdOpenNotOpen* (from relief80dep_opening.json, the same
    flights): only the band macros are added here, the test checks that the values agree."""
    R = J("relief80dep_rho_by_label.json")["terrains"]
    f = "relief80dep_rho_by_label.json"
    for t, tt in TERR.items():
        for key, N in (("closed_not_returned", "CfdClosedNotRet"), ("open_not_open", "CfdOpenNotOpen")):
            put_band(name(N, tt), R[t][key]["band"], 0, f"{f}:terrains/{t}/{key}", 100)


SLICES = (("ZeroFive", "0-5"), ("FiveTen", "5-10"), ("TenFifteen", "10-15"), ("FifteenTwenty", "15-20"))  # km after the turn-back


def main_figures():
    """Numbers the main-text figures show that the text quotes (main_figures.json). Most are macros already, under another name: turn-back rates (RateTb*, RateRelief*), p_0 and
    C_0 (PZero*, CZero*), alpha* by class (AlphaOpen/Btw/Ret) with the cohort and walk (CohortAlpha*, AlphaWalk*), the glide and climb shares (ShareGlide/Climb), the duration scales
    (DurEllExp*, LegEllKm*), the median times to 10 and 50 km (ReachMedianH*), alpha* of the Alps and the Pyrenees (AlphaFlight*Alps/Pyr), C(10, 10) of the data and the detector
    null (CrossTen*), D of the mirror and corridor tests (SynthD*), and the number of turn-backs of the slices (NReturnTbAll*). Only the missing ones are added."""
    M = J("main_figures.json")
    f = "main_figures.json"
    cm = M["clock_main"]
    for t, tt in TERR.items():
        for ph, P in (("search", "Search"), ("break", "Break"), ("glide", "Glide"), ("climb", "Climb")):
            q = cm[f"share_{ph}"][t]
            if ph in ("glide", "climb"):  # the value is the macro ShareGlide / ShareClimb (summary): only the band is new
                put_band(name("Share", P, tt), q[1:], 0, f"{f}:clock_main/share_{ph}/{t}", 100)
            else:
                putt(name("Share", P, tt), q, 0, f"{f}:clock_main/share_{ph}/{t}", scale=100)
        for k, K in (("open", "Open"), ("between", "Btw"), ("returned", "Ret")):
            put(name("LegShortOverExp", K, tt), cm["leg_short_over_exp"][t][k], 2, f"{f}:clock_main/leg_short_over_exp/{t}/{k} (survival at the first leg length of the fit over the exponential law)")
        # C_1 of the real routes against the random-sign null at 10 km, as the figure draws it (relief80dep_null_curves.json; differs a little from COneReal / COneNull of null_compare)
        r, n = M["memory_split"]["C1_real_10km"][t], M["memory_split"]["C1_null_10km"][t]
        putt(name("FigCOneReal", "TenKm", tt), r, 2, f"{f}:memory_split/C1_real_10km/{t}")
        putt(name("FigCOneNull", "TenKm", tt), n, 2, f"{f}:memory_split/C1_null_10km/{t}")
        put(name("FigCOneGap", "TenKm", tt), r[0] - n[0], 2, f"{f}:memory_split/C1_real_10km - C1_null_10km ({t})")
        # the lag where the alpha* of the returned flights first falls below 1/2, from the figure's own series (BelowHalfLag* is that of the table of the opening classes)
        b = M["below_half"][t]["returned_cross_half_s"]
        put(name("BelowHalfFigLag", "Ret", tt), b, 0, f"{f}:below_half/{t}/returned_cross_half_s (s)")
        put(name("BelowHalfFigMin", "Ret", tt), None if b is None else b / 60, 0, f"{f}:below_half/{t}/returned_cross_half_s / 60")
    # censored MLE exponential and Lomax (power-tail) fits of the durations, conditional on x0 = 15 s (durations.json via main_figures.py), 90% band, 200 draws
    dm, ds = cm["dur_mle"], cm["dur_mle_summary"]
    g = f"{f}:clock_main/dur_mle"
    for t, tt in TERR.items():
        for ph, P in (("glide", "Glide"), ("search", "Search"), ("climb", "Climb"), ("break", "Break")):
            c = dm[t][ph]
            put(name("DurExpThetaMle", P, tt), c["exp_theta_s"][0], 0, f"{g}/{t}/{ph}/exp_theta_s (s, censored MLE exponential, 90% band, 200 draws)")
            nm = name("DurLomaxMu", P, tt)
            if c["lomax_at_limit"]:
                put_text(nm, r"$\infty$", f"{g}/{t}/{ph}/lomax_at_limit (Lomax mu at the optimizer bound 3000: the exponential limit)")
            else:
                put(nm, c["lomax_mu"][0], 1, f"{g}/{t}/{ph}/lomax_mu (censored MLE, 90% band, 200 draws)")
    m = ds["lomax_mu_min"]
    gs = f"{f}:clock_main/dur_mle_summary"
    put("DurLomaxMuMin", m["value"], 1, f"{gs}/lomax_mu_min/value (smallest Lomax mu among the cells not at the limit; 90% band, 200 draws)")
    put("DurLomaxMuMinLo", m["lo"], 1, f"{gs}/lomax_mu_min/lo (90% band, 200 draws)")
    put("DurLomaxMuMinHi", m["hi"], 1, f"{gs}/lomax_mu_min/hi (90% band, 200 draws)")
    put_text("DurLomaxMuMinPhase", {"glide": "glides", "search": "searches", "climb": "climbs", "break": "breaks"}[m["phase"]], f"{gs}/lomax_mu_min/phase")
    put_text("DurLomaxMuMinTerrain", m["terrain"], f"{gs}/lomax_mu_min/terrain")
    put("NDurLomaxAtLimit", ds["n_lomax_at_limit"], 0, f"{gs}/n_lomax_at_limit (cells where the Lomax mu runs to the bound 3000)")
    put("NDurCells", ds["n_cells"], 0, f"{gs}/n_cells (terrains x phases)")
    # come-back figure: C(10, 10) of the mirror and corridor tests, D (diagonal against off-diagonal) of the data and the detector null in the Alps, retrace excess per 5 km slice
    C = M["comeback_matrix"]
    put(name("CrossTen", "Mirror", "Alps"), C["C_mirror"]["10_10"], 2, f"{f}:comeback_matrix/C_mirror/10_10")
    put(name("CrossTen", "Corridor", "Alps"), C["C_corridor"]["10_10"], 2, f"{f}:comeback_matrix/C_corridor/10_10")
    putt(name("DiagMinusOff", "Data", "Alps"), C["D"]["alps_data"], 3, f"{f}:comeback_matrix/D/alps_data")
    putt(name("DiagMinusOff", "Null", "Alps"), C["D"]["alps_null"], 3, f"{f}:comeback_matrix/D/alps_null")
    for rg, cc in (("lowland", "LL"), ("low mountains", "LM"), ("Alps", "Alps"), ("Pyrenees", "Pyr")):
        e = C["excess_slices"][rg]
        for i, (sname, km) in enumerate(SLICES):
            put(name("RetraceSlice", sname, cc), e["value"][i], 2, f"{f}:comeback_matrix/excess_slices/{rg}/value[{i}] (retrace excess, data - null, {km} km after the turn-back)", [e["lo"][i], e["hi"][i]])


def pooled_vs_chained():
    """Pooled against chained alpha* (relief80dep_pooled_vs_chained.json): both at 9350 s with bands, their difference, the last lag up to which they agree within 0.05 at every lag,
    and the largest difference over the lags."""
    P = J("relief80dep_pooled_vs_chained.json")
    f = "relief80dep_pooled_vs_chained.json"
    for tt, s in SUMMARY_KEY.items():
        T = P[s]
        a = T["at_lag"]["9350"]
        put(name("AlphaChained", 9350, tt), a["chained"][0], 3, f"{f}:{s}/at_lag/9350/chained", a["chained"][1])
        put(name("AlphaPooled", 9350, tt), a["pooled"][0], 3, f"{f}:{s}/at_lag/9350/pooled", a["pooled"][1])
        put(name("AlphaPooledMinusChained", 9350, tt), a["diff"], 3, f"{f}:{s}/at_lag/9350/diff")
        last = None
        for lag, c, p in zip(T["lags"], T["chained"]["value"], T["pooled"]["value"]):
            if c is None or p is None:
                continue
            if abs(p - c) > 0.05:
                break
            last = lag
        put(name("PooledAgreeMaxLag", tt), last, 0, f"{f}:{s}: last lag (s) up to which |pooled - chained| <= 0.05 at every lag")
        put(name("PooledMaxDiff", tt), T["max_abs_diff"]["value"], 2, f"{f}:{s}/max_abs_diff/value")
        put(name("PooledMaxDiffLag", tt), T["max_abs_diff"]["lag_s"], 0, f"{f}:{s}/max_abs_diff/lag_s")


def diffusivity():
    """D(tau) = MSD*/4 tau of the flight (relief80dep_diffusivity.json, 10^3 m^2/s): at 60 s and 9350 s for all and open flights with bands, the pooled D at 9350 s and its ratio to the
    chained one, the span of K = MSD*/tau^(2 alpha*) in decades, and for the high mountains the peak of D over the lags and its value at the last lag."""
    Dj = J("relief80dep_diffusivity.json")
    f = "relief80dep_diffusivity.json"
    for tt, s in SUMMARY_KEY.items():
        T = Dj[s]
        putq(name("Diff", "All", 60, tt), T["all"]["at"]["60"]["D"], 2, f"{f}:{s}/all/at/60/D")
        putq(name("Diff", "All", 9350, tt), T["all"]["at"]["9350"]["D"], 0, f"{f}:{s}/all/at/9350/D")
        if "open" in T:
            putq(name("Diff", "Open", 60, tt), T["open"]["at"]["60"]["D"], 2, f"{f}:{s}/open/at/60/D")
            putq(name("Diff", "Open", 9350, tt), T["open"]["at"]["9350"]["D"], 0, f"{f}:{s}/open/at/9350/D")
        P = T["pooled"]["at"]["9350"]
        putq(name("Diff", "Pooled", 9350, tt), P["D_pooled"], 0, f"{f}:{s}/pooled/at/9350/D_pooled")
        put(name("Diff", "Pooled", "Over", "Chained", tt), P["pooled_over_chained"], 2, f"{f}:{s}/pooled/at/9350/pooled_over_chained")
        put(name("K", "Span", "Decades", tt), T["all"]["K_span_decades"], 1, f"{f}:{s}/all/K_span_decades")
    H = Dj["high"]["all"]
    putq("DiffAllMaxHM", H["max"]["D"], 0, f"{f}:high/all/max/D")
    put("DiffAllMaxLagHM", H["max"]["lag_s"], 0, f"{f}:high/all/max/lag_s")
    putq("DiffAllLastHM", H["last"]["D"], 1, f"{f}:high/all/last/D")


def si_extra():
    """Numbers of the Supplementary figures (si_freeze.json) that had no macro: the cohort of 40-80 km, the structure functions (zeta), the rates of searches and climbs, the detector
    null per terrain and region, the legs, the axial memory, the growth of the range, the outcome of the turn-backs. The others (pooled C, selection checks, radii, thermal reuse, same
    pilots) are macros already."""
    S = J("si_freeze.json")
    f = "si_freeze.json"
    for tt, s in SUMMARY_KEY.items():
        t = SUMMARY_KEY_LONG[s]
        Z = S["zeta_terrain"][s]
        for key, nm_ in (("flatness_320s", name("ZetaFlatness", 320, tt)), ("flatness_3380s", name("ZetaFlatness", 3380, tt)), ("dev_q4", name("ZetaDevFour", tt))):
            putq(nm_, Z[key], 2, f"{f}:zeta_terrain/{s}/{key}")
        put(name("ZetaKsMax", tt), Z["ks_three_lags"], 3, f"{f}:zeta_terrain/{s}/ks_three_lags (largest KS distance over the lags 300, 1200, 3600 s)")
        put(name("ZetaKsPair", tt), Z["ks_300_3600"], 3, f"{f}:zeta_terrain/{s}/ks_300_3600 (KS distance between 300 and 3600 s)")
        c = S["memory_terrain_cohort"][s]
        put(name("NCohortTerrain", tt), c["flights"], 0, f"{f}:memory_terrain_cohort/{s}/flights (routes of 40-80 km)")
        putq(name("CohortTerrainC", "TenKm", tt), c["C_10km"], 2, f"{f}:memory_terrain_cohort/{s}/C_10km")
        putq(name("CohortTerrainC", "TwoZeroKm", tt), c["C_20km"], 2, f"{f}:memory_terrain_cohort/{s}/C_20km")
        for key, K in (("rate_search", "SearchesPerHour"), ("rate_climb", "ClimbsPerHour")):
            putq(name(K, tt), S["clock_terrain"][s][key], 1, f"{f}:clock_terrain/{s}/{key}")
        put_band(name("GlidesPerHour", tt), S["clock_terrain"][s]["rate_glide"][1], 1, f"{f}:clock_terrain/{s}/rate_glide")
        put(name("NLegsTerrainFlights", tt), S["legs_terrain"][s]["flights"], 0, f"{f}:legs_terrain/{s}/flights")
        putq(name("DetCOneDiff", "TenKm", tt), S["detector_null"][t]["C1_diff_10km"], 2, f"{f}:detector_null/{t}/C1_diff_10km (real - random-sign null)")
    for rg, rr in (("alps", "Alps"), ("pyrenees", "Pyr")):
        d = S["detector_null"][f"high mountains/{rg}"]
        for key, K in (("C1_real_10km", "DetCOneReal"), ("C1_null_10km", "DetCOneNull"), ("C1_diff_10km", "DetCOneDiff")):
            putq(name(K, "TenKm", rr), d[key], 2, f"{f}:detector_null/high mountains/{rg}/{key}")
    for t, tt in TERR.items():
        for k, K in (("open", "Open"), ("returned", "Ret")):
            a, g = S["memory_axial"][f"{t}/{k}"], f"{f}:memory_axial/{t}/{k}"
            putq(name("AxialC", 2, "Route", "TenKm", K, tt), a["C2_route_10km"], 2, f"{g}/C2_route_10km")
            putq(name("AxialC", 2, "Legs", "TenKm", K, tt), a["C2_legs_10km"], 2, f"{g}/C2_legs_10km")
            putq(name("AxialC", "Legs", "TenKm", K, tt), a["C_legs_10km"], 2, f"{g}/C_legs_10km")
            r, g = S["range_growth"][f"{t}/{k}"], f"{f}:range_growth/{t}/{k}"
            for obj in ("D", "R"):
                m = r[f"{obj}_tau_3h"]
                putq(name("Range", obj, "ThreeH", "Km", K, tt), [m[0] / 1e3, [x / 1e3 for x in m[1]]], 1, f"{g}/{obj}_tau_3h / 1000 (median at 3 h, km)")
                putq(name("RangeSlope", obj, "Tau", K, tt), r[f"slope_{obj}_tau"], 2, f"{g}/slope_{obj}_tau (log-log slope against the lag)")
                putq(name("RangeSlope", obj, "Path", K, tt), r[f"slope_{obj}_s"], 2, f"{g}/slope_{obj}_s (log-log slope against the path length)")
        for k, K in (("open", "Open"), ("between", "Btw"), ("returned", "Ret")):
            o = S["turnback_outcome"][f"{t}/{k}"]
            for key, O in (("share_detour", "Detour"), ("share_return", "Return"), ("share_other", "Other")):
                putq(name("ShareOutcome", O, K, tt), o[key], 0, f"{f}:turnback_outcome/{t}/{k}/{key}", scale=100)


def regions_terms():
    """Judges v7 item 18: the route (topology) and clock (intermittency, key dynamics) terms of -ln alpha* at 1000 s in the Alps and the Pyrenees, from departure."""
    R = J("relief80dep_extra.json")["regions_terms"]
    for reg, rr in (("high/alps", "Alps"), ("high/pyrenees", "Pyr")):
        T = R[reg]["cut"]["terms"]
        for k, K in (("topology", "TermTopology"), ("dynamics", "TermIntermittency")):
            putq(name(K, 1000, rr), T[k]["1000"], 3, f"relief80dep_extra.json:regions_terms/{reg}/cut/terms/{k}/1000")


AIR_LEGS = HERE.parent / "model" / "out" / "freeze" / "air_legs.json"


def air_legs():
    """Legs of open flights in the air frame against the ground frame (analyses/motion/model/out/freeze/air_legs.json, same pigeonhole freeze): turn-back rate per 100 km,
    Kaplan-Meier leg survival at the end of the window (and that end, km), share of draws where a power law beats the exponential, mean cosine of the reversal, lag-one
    Spearman correlation of successive complete legs. Names AirLeg<quantity><Air|Ground><terrain>."""
    A = json.loads(AIR_LEGS.read_text())["cells"]
    f = "model/out/freeze/air_legs.json:cells"
    for tt in ("LL", "LM", "HM"):
        for fr, F in (("a", "Air"), ("g", "Ground")):
            c, g = A[f"{tt}/open/all"][fr], f"{f}/{tt}/open/all/{fr}"
            putq(name("AirLegRate", F, tt), c["rate_per_100km"], 2, f"{g}/rate_per_100km")
            putq(name("AirLegSEnd", F, tt), c["legs"]["S_end"], 2, f"{g}/legs/S_end")
            put(name("AirLegXEndKm", F, tt), c["legs"]["x_end_km"], 0, f"{g}/legs/x_end_km")
            put(name("AirLegPowerShare", F, tt), c["legs"]["power_share_draws"], 0 if c["legs"]["power_share_draws"] >= 0.01 else 1, f"{g}/legs/power_share_draws (percent)", scale=100)
            putq(name("AirLegSpearman", F, tt), c["pairs"]["pairs"]["complete"]["spearman"], 2, f"{g}/pairs/pairs/complete/spearman")
            putq(name("AirLegRevCos", F, tt), c["pairs"]["reversal"]["mean_cos"], 2, f"{g}/pairs/reversal/mean_cos")


def between_variant():
    """The classes under the rule abs (returned if d_land < 3 km or rho < 0.2; relief80dep_between_variant.json): alpha* of the flight at 9350 s, turn-backs per 100 km after departure
    and the flights with a departure per class. The paper rule's values are the existing AlphaOpen/Btw/Ret..., RateTb... and N...Flights macros."""
    B = J("relief80dep_between_variant.json")["by_terrain"]
    f = "relief80dep_between_variant.json"
    for t, tt in TERR.items():
        for k, K in (("open", "Open"), ("between", "Btw"), ("returned", "Ret")):
            c = B[t][k]["abs"]
            g = f"{f}:by_terrain/{t}/{k}/abs"
            put(name("AlphaAbs", K, 9350, tt), c["alpha"]["value"], 3, f"{g}/alpha", c["alpha"]["band"])
            put(name("RateTbAbs", K, tt), c["rate"]["value"], 2, f"{g}/rate", c["rate"]["band"])
            put(name("NAbs", K, tt), c["n_flights"], 0, f"{g}/n_flights")


# --------------------------------------------------------------------------------------------------------------- deciding tests (judges v7)
SCALES = {"a0.8": "Down", "a1": "Nom", "a1.2": "Up"}  # wind multiplied by 0.8 / 1.0 / 1.2


def deciding_wind_scale():
    """Air-frame turn-back rate of open 40-80 km flights with every wind scaled by 0.8 / 1.0 / 1.2 (deciding_wind_scale.json): rates per terrain, HM/LL pooled over the wind
    classes (covered) and standardised at the winds of HM. Names WindScale<Rate|Ratio|RatioStd><Down|Nom|Up><terrain>."""
    W = J("deciding_wind_scale.json")["scales"]
    f = "deciding_wind_scale.json:scales"
    for s, S in SCALES.items():
        for tt in ("LL", "LM", "HM"):
            putq(name("WindScaleRate", S, tt), W[s]["rate"][tt]["covered"], 2, f"{f}/{s}/rate/{tt}/covered")
        putq(name("WindScaleRatio", S, "HM"), W[s]["ratio"]["HM/LL"]["covered"], 2, f"{f}/{s}/ratio/HM/LL/covered")
        putq(name("WindScaleRatioStd", S, "HM"), W[s]["ratio"]["HM/LL"]["at_HM_wind"], 2, f"{f}/{s}/ratio/HM/LL/at_HM_wind")


def deciding_detector_sens():
    """Turn-back rates of open 40-80 km flights with a wind estimate, ground and air (scale 1), chord W 1.5 / 3 / 6 km and threshold 100 / 120 / 140 deg (deciding_detector_sens.json).
    Per variant DetSens<Rate|Ratio|Order><Ground|Air>W<chord m>T<deg>[terrain]; summaries DetSensOrderMin (percent of draws with LL < LM < HM, worst variant), DetSensAirRatioMin/Max
    (air HM/LL) and DetSensAirRatioBandMin (lowest lower band end of the air HM/LL)."""
    V = J("deciding_detector_sens.json")["variants"]
    f = "deciding_detector_sens.json:variants"
    air = []
    for k, v in V.items():
        F = {"g": "Ground", "a": "Air"}[v["frame"]]
        tag = (F, "W", int(v["chord_m"]), "T", int(v["thr_deg"]))
        for tt in ("LL", "LM", "HM"):
            putq(name("DetSensRate", *tag, tt), v["rate"][tt]["covered"], 2, f"{f}/{k}/rate/{tt}/covered")
        r = v["ratio"]["HM/LL"]["covered"]
        putq(name("DetSensRatio", *tag), r, 2 if F == "Air" else 1, f"{f}/{k}/ratio/HM/LL/covered")
        put(name("DetSensOrder", *tag), v["order_LL<LM<HM_share_of_draws"], 1, f"{f}/{k}/order_LL<LM<HM_share_of_draws (percent)", scale=100)
        if F == "Air":
            air.append(r)
    put("DetSensOrderMin", min(v["order_LL<LM<HM_share_of_draws"] for v in V.values()), 1, f"min over {f}/*/order_LL<LM<HM_share_of_draws (percent)", scale=100)
    put("DetSensAirRatioMin", min(r["value"] for r in air), 1, f"min over the air variants of {f}/*/ratio/HM/LL/covered")
    put("DetSensAirRatioMax", max(r["value"] for r in air), 1, f"max over the air variants of {f}/*/ratio/HM/LL/covered")
    put("DetSensAirRatioBandMin", min(r["band"][0] for r in air), 2, f"min over the air variants of {f}/*/ratio/HM/LL/covered [band lo]")


def deciding_returned_duration():
    """Returned flights by duration and by the time of their farthest point (deciding_returned_duration.json): alpha* at 2760 s per duration cohort (RetDurAlpha<cohort><terrain>), and the
    range over t_return cohorts and terrains of the lag where alpha* falls below 1/2 in units of t_return (RetCrossOverTReturnMin/Max)."""
    R = J("deciding_returned_duration.json")
    f = "deciding_returned_duration.json"
    for c, C in (("2-3h", "TwoThree"), ("3-4h", "ThreeFour"), ("4-6h", "FourSix")):
        for tt in ("LL", "LM", "HM"):
            putq(name("RetDurAlpha", C, tt), R["duration"][c][tt]["alpha_2760"], 2, f"{f}:duration/{c}/{tt}/alpha_2760")
    x = [R["treturn"][c][tt]["below_half_over_t_return"]["value"] for c in R["treturn"] for tt in ("LL", "LM", "HM")]
    put("RetCrossOverTReturnMin", min(x), 1, f"min over {f}:treturn/*/*/below_half_over_t_return/value")
    put("RetCrossOverTReturnMax", max(x), 1, f"max over {f}:treturn/*/*/below_half_over_t_return/value")


def deciding_takeoff_cluster():
    """Bands with take-off sites as a factor (deciding_takeoff_cluster.json; sites = take-offs within 2 km): the range of the width ratio to pilot x day over the site x day and pilot x site
    schemes (TakeoffWidthRatioMin/Max), the widest case (alpha* of all HM flights at 9350 s), its site x day band, the air HM/LL rate ratio under site x day, and the HM site count."""
    T = J("deciding_takeoff_cluster.json")
    f = "deciding_takeoff_cluster.json"
    w = [q[s]["width_ratio"] for q in T["alpha"].values() for s in ("site_day", "pilot_site")]
    w += [T["air_turnback_rate"][s][k]["width_ratio"] for s in ("site_day", "pilot_site") for k in ("HM_rate", "LL_rate", "HM/LL")]
    put("TakeoffWidthRatioMin", min(w), 1, f"min over {f}:alpha/*/<site_day|pilot_site>/width_ratio and air_turnback_rate/<site_day|pilot_site>/*/width_ratio")
    put("TakeoffWidthRatioMax", max(w), 1, f"max over {f}:alpha/*/<site_day|pilot_site>/width_ratio and air_turnback_rate/<site_day|pilot_site>/*/width_ratio")
    h = T["alpha"]["headline_HM"]["site_day"]
    put("TakeoffWidthRatioHeadHM", h["width_ratio"], 1, f"{f}:alpha/headline_HM/site_day/width_ratio")
    putq("TakeoffSiteAlphaFlightHM", h, 2, f"{f}:alpha/headline_HM/site_day")
    put("NTakeoffSitesHM", h["sites_or_pilots"], 0, f"{f}:alpha/headline_HM/site_day/sites_or_pilots")
    putq("TakeoffSiteAirRatioHM", T["air_turnback_rate"]["site_day"]["HM/LL"], 2, f"{f}:air_turnback_rate/site_day/HM/LL")


def deciding_crest_match():
    """Crest match (deciding_crest_match.json), bands pilots x days x take-off sites: share of open HM route length within 250 m of a main crest, real, turned in place (rotated) and turned and
    moved (moved), and the excess of real over each null (percent, CrestMatch...); the crest-path C at 3 km, Alps minus Pyrenees, and the Pyrenean route minus crest-path C at 3 km."""
    D = J("deciding_crest_match.json")
    f = "deciding_crest_match.json"
    a = D["a_crest_share"]["pilot_day_site"]["within"]
    for k, K in (("real", "Real"), ("null_rotated", "NullRot"), ("null_moved", "NullMoved"), ("excess_over_rotated", "ExcessRot"), ("excess_over_moved", "ExcessMoved")):
        putq(name("CrestMatch", K), a[k], 1, f"{f}:a_crest_share/pilot_day_site/within/{k} (percent)", scale=100)
    b = D["b_memory"]
    putq("CrestMatchPathsDiffThreeKm", b["alps_minus_pyrenees"]["3000"]["paths"], 2, f"{f}:b_memory/alps_minus_pyrenees/3000/paths")
    putq("CrestMatchRouteDiffPyrThreeKm", b["per_range"]["pyrenees"]["3000"]["diff"], 2, f"{f}:b_memory/per_range/pyrenees/3000/diff")


def air_calibrated():
    """The air frame with the wind scaled by k* of the flight's terrain (relief80_wind_air.json:calibrated; k* from deciding_wind_calibration.json, cohort A, all wind classes): k* per terrain
    (AirCalK<terrain>, with the band of the glide-airspeed calibration), open turn-back rate in the air per 100 km (AirCalRate<terrain>) against the nominal wind on the same flights
    (AirNomRate<terrain>), and the ratios to lowland, covered (AirCalRatio<LM|HM>, AirNomRatio<LM|HM>) and standardised at the wind classes of HM (AirCalRatioStd<LM|HM>, AirNomRatioStd<LM|HM>). Speed-to-fly sensitivity: the
    same at the scale k* (1 + f), f = 0.1 ... 0.5, with the suffix FOne ... FFive (AirCalKLLFOne, AirCalRateHMFTwo, AirCalRatioHMFThree, ...)."""
    C = J("relief80_wind_air.json")["calibrated"]
    K = J("deciding_wind_calibration.json")["cells"]["A_open_40-80km"]
    f = "relief80_wind_air.json:calibrated"
    for tt in ("LL", "LM", "HM"):
        putq(name("AirCalK", tt), K[tt]["all"]["k_star"], 3, f"deciding_wind_calibration.json:cells/A_open_40-80km/{tt}/all/k_star")
        for s, S in (("calibrated", "Cal"), ("nominal", "Nom")):
            putq(name("Air" + S + "Rate", tt), C["rate"][s][tt]["covered"], 2, f"{f}/rate/{s}/{tt}/covered")
    for tt in ("LM", "HM"):
        for s, S in (("calibrated", "Cal"), ("nominal", "Nom")):
            r = C["ratios"][s][f"{tt}/LL"]
            putq(name("Air" + S + "Ratio", tt), r["covered"], 2, f"{f}/ratios/{s}/{tt}/LL/covered")
            putq(name("Air" + S + "RatioStd", tt), r["at_HM_wind"], 2, f"{f}/ratios/{s}/{tt}/LL/at_HM_wind")
    # speed-to-fly sensitivity (referee attack): the wind scale k* (1 + f) per terrain, f = 0.1 ... 0.5 (suffix FOne, FTwo, FThree, FFour, FFive); the scale (AirCalKF..), the rate and the ratios
    # (AirCalRate<terrain>F.., AirCalRatio<LM|HM>F.., AirCalRatioStd<LM|HM>F..), same cohort, flights and draws as the calibrated ones
    for tag, sc in C.get("speed_to_fly_scales", {}).items():
        w = {0.1: "One", 0.2: "Two", 0.3: "Three", 0.4: "Four", 0.5: "Five"}[sc["f"]]
        for tt in ("LL", "LM", "HM"):
            put(name("AirCalK", tt, "F", w), sc["scales"][tt], 3, f"{f}/speed_to_fly_scales/{tag}/scales/{tt}")
            putq(name("AirCalRate", tt, "F", w), C["rate"][tag][tt]["covered"], 2, f"{f}/rate/{tag}/{tt}/covered")
        for tt in ("LM", "HM"):
            r = C["ratios"][tag][f"{tt}/LL"]
            putq(name("AirCalRatio", tt, "F", w), r["covered"], 2, f"{f}/ratios/{tag}/{tt}/LL/covered")
            putq(name("AirCalRatioStd", tt, "F", w), r["at_HM_wind"], 2, f"{f}/ratios/{tag}/{tt}/LL/at_HM_wind")
    # the speed-to-fly bias f itself (deciding_wind_calibration.json:speed_to_fly_climb_sensitivity): the extra airspeed of the MacCready optimum per m/s of headwind (mean over headwinds of 2-4 m/s,
    # quadratic EN-B polar) at a mean climb of 0.5, 1, 1.5, 2 m/s in the next thermal: SpeedToFlyFAtZeroFive, ...One, ...OneFive, ...Two; a model value, no band
    for k, K in (("0.5", "ZeroFive"), ("1", "One"), ("1.5", "OneFive"), ("2", "Two")):
        put(name("SpeedToFlyFAt", K), J("deciding_wind_calibration.json")["speed_to_fly_climb_sensitivity"][f"climb_{k}"], 2, f"deciding_wind_calibration.json:speed_to_fly_climb_sensitivity/climb_{k}")


def out_back():
    """Way out and way back of the returned flights against the open flights (relief80dep_out_back.json): alpha* at 1000 and 2760 s of the open flights (OutBackOpen<lag><terrain>),
    the way out (OutBackOut...) and the way back (OutBackBack...) of the returned flights, with band ends, and the first lag where the way back falls below 1/2 (OutBackBackBelowHalfLag<terrain>, s)."""
    R = J("relief80dep_out_back.json")["terrains"]
    f = "relief80dep_out_back.json"
    for long, tt in TERR.items():
        for part, P in (("open", "Open"), ("way_out", "Out"), ("way_back", "Back")):
            for lag, L in (("1000", "OneZeroZeroZero"), ("2760", "TwoSevenSixZero")):
                q = R[long][part]["at"][lag]
                if q is not None:
                    put(name("OutBack", P, L, tt), q["value"], 2, f"{f}:terrains/{long}/{part}/at/{lag}/value", q["band"])
            # 9350 s (2.6 h, the lag of the paper) from the series, where the curve reaches it (the chain stops at its last lag with 100 flights)
            c = R[long][part]
            if 9350 in c["lags"]:
                i = c["lags"].index(9350)
                v = c["alpha"]["value"][i]
                if v is not None:
                    put(name("OutBack", P, "NineThreeFiveZero", tt), v, 2, f"{f}:terrains/{long}/{part}/alpha at lag 9350", [c["alpha"]["band"][0][i], c["alpha"]["band"][1][i]])
        put(name("OutBackBackBelowHalfLag", tt), R[long]["way_back"]["below_half_lag_s"], 0, f"{f}:terrains/{long}/way_back/below_half_lag_s")


def words_zone(z):
    """Name of an exclusion zone given in metres (key of the JSON): 2000 -> Two, 5000 -> Five (kilometres, spelled out)."""
    return words(int(z) // 1000)


def build():
    MACROS.clear()
    for f in (populations, alpha_terrain, classes, selection, uncut_checks, rates_and_legs, flown, retrace, wind, wind_share, first_passage, regime_and_departure, same_pilots, detector_null, radius, referee_null, referee_rolled, referee_tails, referee_misc, crests, uncut_more, endless, leg_correlation, between_check, between_variant, rho_by_label, main_figures, pooled_vs_chained, diffusivity, si_extra, regions_terms, air_legs,
              deciding_wind_scale, deciding_detector_sens, deciding_returned_duration, deciding_takeoff_cluster, deciding_crest_match, air_calibrated, out_back):
        f()
    return MACROS


def render():
    lines = ["% story/motion_numbers.tex: generated by analyses/motion/paper/numbers_tex.py from analyses/motion/paper/out/freeze/*.json. Do not edit by hand.",
             "% Freeze: pigeonhole bootstrap pilot x calendar day, 1000 draws, 95% percentile bands. One macro per number; ...Lo / ...Hi are the band ends. Percents carry no sign.", ""]
    for nm, m in sorted(MACROS.items()):
        lines.append(f"\\newcommand{{\\{nm}}}{{{fmt(m['value'], m['dec'])}}} % {m['key']}")
    return "\n".join(lines) + "\n"


def main():
    build()
    OUT_TEX.write_text(render())
    print(f"{len(MACROS)} macros -> {OUT_TEX}")


if __name__ == "__main__":
    main()
