"""story/groups/groups_numbers.tex: every number the groups paper may quote from the freeze outputs, as one LaTeX macro each.

Reads analyses/motion/group/out/freeze/*.json (run_freeze.sh: XC_FREEZE=1, pigeonhole bootstrap pilot x calendar day x take-off site, 1000 draws, 95% percentile bands) and writes one
\\newcommand per number: the value (\\GrpItGapWTwoZeroZeroZeroHM) and, where the paper quotes a band, its ends (...Lo, ...Hi). The texts take numbers only from these macros.
Same style as paper/numbers_tex.py: names are CamelCase words (LaTeX macro names have no digits: L = 2000 s is TwoZeroZeroZero), every name starts with Grp so that the file can be
loaded with story/motion/motion_numbers.tex; terrains LL, LM, HM (lowland, low mountains, high mountains); populations S (solo flights), A (alone time of flights with a group), G (group time).
A comment on each macro gives the JSON file and key. A percent is written without the sign; a negative number is \\ensuremath{-0.28}. A name used twice is an error.

Estimand: intent-to-treat (ITT) windows [t, t + L] labelled G or A at t whatever happens afterwards, paired flights, A reweighted to G on position decile x hour tercile
("w"; "raw" is without the reweighting), alpha* of the flight at the lag 0.8 L (710, 1500, 2760 s for L = 1000, 2000, 4000 s). q = 0.1 is the grouping run of the paper; 0.05 and 0.2 are
robustness. ESS (`Ess`) is the Kish effective sample size of the reweighted A set at the point estimate (flights, or windows); it has no band, because the draws of the bootstrap weigh the
flights unequally themselves. "Contained": the ITT windows that stay inside their G or A stretch for L s (the bridge to the old design). "Old design" (`Old`, `Eq`): windows cut from inside the stretches.

    common/memguard.sh 1 uv run python -m analyses.motion.group.numbers_tex          # writes story/groups/groups_numbers.tex
    NUMBERS_SRC=<folder> ...                                                          # another folder of JSONs (development against the lab outputs)
"""

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SRC = Path(os.environ.get("NUMBERS_SRC", HERE / "out" / "freeze"))
OUT_TEX = HERE.parents[2] / "story" / "groups" / "groups_numbers.tex"
TERR = {"lowland": "LL", "low": "LM", "high": "HM"}
POP = ("S", "A", "G")
CLS = {"open": "Open", "returned": "Ret", "between": "Btw", "unknown": "Unk"}
UKM = {"1000": "One", "2930": "Three", "10000": "Ten"}  # memory lags (m) -> km words
DIG = "Zero One Two Three Four Five Six Seven Eight Nine".split()
MACROS = {}  # name -> {"value": float, "dec": int, "key": str}
V4_FILE, EQ_FILE, SUM_FILE = "relief80_groups_v4.json", "relief80_groups_equal.json", "relief80_groups_summary.json"
V5_FILE = "relief80_groups_v5_class.json"  # ITT gaps by opening class (v5_class.py)
V6_FILE = "relief80_groups_v6_past.json"  # ITT gaps with the past-only label and its placebo (v6_past.py)
NEAR_FILE = "relief80_groups_v6_near.json"  # near-miss placebo of the past-only label: G - A, P - A, G - P (v6_near.py)
KEY_OBJ = "flight"
CLS_ALL = {"pooled": "All", "open": "Open", "between": "Btw", "returned": "Ret"}
RUN_WORD = {"q0.1": "q", "q0.05": "qZeroZeroFive", "q0.2": "qZeroTwo"}  # the primary run has no tag in the names; the contact checks do


def words(x):
    """CamelCase of a name part: digits spelled out (60 -> SixZero), letters kept, anything else dropped."""
    s = ""
    for ch in str(x):
        s += DIG[int(ch)] if ch.isdigit() else ch if ch.isalpha() else ""
    return s


def name(*parts):
    return "Grp" + "".join(words(p) for p in parts)


_CACHE = {}


def J(file):
    if file not in _CACHE:
        _CACHE[file] = json.loads((SRC / file).read_text())
    return _CACHE[file]


def fmt(v, dec):
    s = f"{abs(v):.{dec}f}"
    return f"\\ensuremath{{-{s}}}" if v < 0 and float(s) != 0 else s


def put(nm, v, dec, key, band=None, scale=1.0):
    """One macro for the value (times `scale`, 100 for a percent) and, with `band`=[lo, hi], two more (Lo, Hi). None and NaN are skipped, and so is a band end that is not finite; a name used twice is an error."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return
    for n in (nm, nm + "Lo", nm + "Hi"):
        assert n not in MACROS, f"macro {n} defined twice"
    MACROS[nm] = {"value": float(v) * scale, "dec": dec, "key": key}
    if band is not None:  # a band end that is None or not finite (a ratio whose denominator is 0 in some draws has no upper end) gets no macro
        if band[0] is not None and np.isfinite(band[0]):
            MACROS[nm + "Lo"] = {"value": float(band[0]) * scale, "dec": dec, "key": key + " [band lo]"}
        if band[1] is not None and np.isfinite(band[1]):
            MACROS[nm + "Hi"] = {"value": float(band[1]) * scale, "dec": dec, "key": key + " [band hi]"}


def putq(nm, q, dec, key, band=True, scale=1.0):
    """put() of a quote {"value", "band": [lo, hi]} (None is skipped)."""
    if q is None:
        return
    put(nm, q["value"], dec, key, q["band"] if band else None, scale)


# --------------------------------------------------------------------------------------------------------------- the populations S, A, G
def populations():
    S = J(SUM_FILE)
    f = f"{SUM_FILE}:counts"
    for t, tt in TERR.items():
        c = S["counts"][t]
        tot = sum(c[p]["hours"] for p in POP)
        for p in POP:
            put(name("N", "Stretches", p, tt), c[p]["stretches"], 0, f"{f}/{t}/{p}/stretches")
            put(name("N", "Flights", p, tt), c[p]["flights"], 0, f"{f}/{t}/{p}/flights")
            put(name("N", "Pilots", p, tt), c[p]["pilots"], 0, f"{f}/{t}/{p}/pilots")
            put(name("Hours", p, tt), c[p]["hours"], 0, f"{f}/{t}/{p}/hours")
            put(name("ShareHours", p, tt), c[p]["hours"] / tot, 1, f"{f}/{t}/{p}/hours / sum of S, A, G hours", scale=100)
            put(name("MedianMin", p, tt), c[p]["median_s"] / 60, 0, f"{f}/{t}/{p}/median_s / 60")
            put(name("ShareOverHour", p, tt), c[p]["over_one_hour"] / c[p]["stretches"], 0, f"{f}/{t}/{p}/over_one_hour / stretches", scale=100)
        d = S["departure"][t]
        put(name("NFlightsDeparture", tt), d["flights"], 0, f"{SUM_FILE}:departure/{t}/flights")
        for p in POP:
            put(name("ShareBeforeDeparture", p, tt), d["share_before_departure"][p], 2, f"{SUM_FILE}:departure/{t}/share_before_departure/{p}", scale=100)
    for t, tt in TERR.items():
        for c, cc in CLS.items():
            q = S["composition"][t][c]
            for p in POP:
                putq(name("Comp", cc, p, tt), q[p], 0, f"{SUM_FILE}:composition/{t}/{c}/{p}", scale=100)
            putq(name("Comp", cc, "GminusA", tt), q["G-A"], 0, f"{SUM_FILE}:composition/{t}/{c}/G-A", scale=100)
    tp = S["team_proxy"]
    put("GrpNTeamFlightsCatalogue", tp["n_team_flights_catalogue"], 0, f"{SUM_FILE}:team_proxy/n_team_flights_catalogue")
    for t, tt in TERR.items():
        e = tp["terrain"][t]
        put(name("TeamShareFlights", tt), e["team_flight_share"], 1, f"{SUM_FILE}:team_proxy/terrain/{t}/team_flight_share", scale=100)
        for p in POP:
            put(name("TeamShareHours", p, tt), e["hours_share_in_team"][p], 1, f"{SUM_FILE}:team_proxy/terrain/{t}/hours_share_in_team/{p}", scale=100)


def clock_whole():
    """The clock of the whole stretches (clock_sag.py through summary_sag.py), G / A and A / S ratios."""
    S = J(SUM_FILE)
    for t, tt in TERR.items():
        c = S["subsets"][t]["clock"]
        f = f"{SUM_FILE}:subsets/{t}/clock"
        for q, qq in (("rate_glide", "Glide"), ("rate_climb", "Climb"), ("mean_glide", "MeanGlide"), ("share_climb", "ShareClimb"), ("share_search", "ShareSearch")):
            putq(name("ClockWhole", "Ratio", "GA", qq, tt), c["ratio"]["G/A"][q], 3, f"{f}/ratio/G/A/{q}")
            putq(name("ClockWhole", "Ratio", "AS", qq, tt), c["ratio"]["A/S"][q], 3, f"{f}/ratio/A/S/{q}")
        for p in POP:
            put(name("ClockWhole", "GlidesPerHour", p, tt), c["population"][p]["rate_glide"], 2, f"{f}/population/{p}/rate_glide", c["population_band"][p]["rate_glide"])
            put(name("ClockWhole", "ClimbsPerHour", p, tt), c["population"][p]["rate_climb"], 2, f"{f}/population/{p}/rate_climb", c["population_band"][p]["rate_climb"])


# --------------------------------------------------------------------------------------------------------------- the ITT gaps
def Ls(d):
    """The window lengths (strings) of a {L: ...} dict, in order."""
    return sorted(d, key=int)


def itt():
    V = J(V4_FILE)
    put("GrpNFlightsTable", V["params"]["flights_in_table"], 0, f"{V4_FILE}:params/flights_in_table")
    t1 = V["test1_itt"]
    for run, rw in RUN_WORD.items():
        for L in Ls(t1[run]):
            for t, tt in TERR.items():
                r = t1[run][L][t]
                f = f"{V4_FILE}:test1_itt/{run}/{L}/{t}"
                if r:
                    _put_itt("It" if run == "q0.1" else "It" + rw, L, tt, r, f, primary=run == "q0.1")
    for L in Ls(t1["q0.1_contained"]):
        for t, tt in TERR.items():
            r = t1["q0.1_contained"][L][t]
            f = f"{V4_FILE}:test1_itt/q0.1_contained/{L}/{t}"
            if r:
                k = r["key"]["flight"]
                for design, dd in (("raw", "Raw"), ("w", "W")):
                    putq(name("ItContained", "Gap", dd, L, tt), k[design]["gap"], 3, f"{f}/key/flight/{design}/gap")
                put(name("ItContained", "NFlights", L, tt), r["counts"]["flights"], 0, f"{f}/counts/flights")
                e = r["ess_A_reweighted"]["flights"]
                put(name("ItContained", "EssFlights", L, tt), e["point"], 0, f"{f}/ess_A_reweighted/flights/point")
            sc = t1["share_contained"][L][t]
            for p in ("G", "A"):
                put(name("ItShareContained", p, L, tt), sc[p], 0, f"{V4_FILE}:test1_itt/share_contained/{L}/{t}/{p}", scale=100)
            put(name("ItShareLeave", "G", L, tt), 1 - sc["G"], 0, f"{V4_FILE}:test1_itt/share_contained/{L}/{t}/G (1 - share staying in G for L s)", scale=100)


def _put_itt(pre, L, tt, r, f, primary):
    """Macros of one ITT comparison (q, L, terrain): the key-lag numbers and, for the primary run, the counts and the ESS."""
    k = r["key"]["flight"]
    for design, dd in (("raw", "Raw"), ("w", "W")):
        e = k[design]
        putq(name(pre, "Gap", dd, L, tt), e["gap"], 3, f"{f}/key/flight/{design}/gap")
        if primary:
            putq(name(pre, "AlphaG", dd, L, tt), e["alpha_G"], 3, f"{f}/key/flight/{design}/alpha_G")
            putq(name(pre, "AlphaA", dd, L, tt), e["alpha_A"], 3, f"{f}/key/flight/{design}/alpha_A")
            putq(name(pre, "Room", dd, L, tt), e["room_left"], 3, f"{f}/key/flight/{design}/room_left")
            put(name(pre, "SharePos", dd, L, tt), e["share_draws_gap_positive"], 0, f"{f}/key/flight/{design}/share_draws_gap_positive", scale=100)
    if primary:
        put(name(pre, "KeyLag", L, tt), r["key"]["lag"], 0, f"{f}/key/lag")
        c = r["counts"]
        put(name(pre, "NFlights", L, tt), c["flights"], 0, f"{f}/counts/flights")
        put(name(pre, "NWindowsG", L, tt), c["G_windows"], 0, f"{f}/counts/G_windows")
        put(name(pre, "NWindowsA", L, tt), c["A_windows"], 0, f"{f}/counts/A_windows")
        e = r["ess_A_reweighted"]
        put(name(pre, "EssFlights", L, tt), e["flights"]["point"], 0, f"{f}/ess_A_reweighted/flights/point")
        put(name(pre, "EssWindows", L, tt), e["windows"]["point"], 0, f"{f}/ess_A_reweighted/windows/point")


def terrain_contrasts():
    """High - lowland, low - lowland, high - low differences of the ITT gap and of the room-left ratio, with the lowland upper band (the equivalence bound), ITT and old design."""
    T = J(V4_FILE)["test4_terrain"]
    for L in Ls(T["itt_q0.1"]):
        c = T["itt_q0.1"][L]["flight"]
        for design, dd in (("raw", "Raw"), ("w", "W")):
            _contrast(name("ItContrast", dd, L), c[design], f"{V4_FILE}:test4_terrain/itt_q0.1/{L}/flight/{design}")
    for L in Ls(T["current"]):
        c = T["current"][L]["flight"]
        for design, dd in (("raw", "Raw"), ("position_only", "Pos"), ("position_length_hour", "PosLenHour")):
            _contrast(name("OldContrast", dd, L), c[design], f"{V4_FILE}:test4_terrain/current/{L}/flight/{design}")


def _contrast(base, c, f):
    pairs = {"high-lowland": "HMminusLL", "low-lowland": "LMminusLL", "high-low": "HMminusLM"}
    for k, kk in pairs.items():
        putq(base + words("Gap") + words(kk), c.get(f"{k}_gap"), 3, f"{f}/{k}_gap")
        putq(base + words("Room") + words(kk), c.get(f"{k}_room_left"), 3, f"{f}/{k}_room_left")
    put(base + words("LowlandGapUpper"), c.get("lowland_gap_upper95"), 3, f"{f}/lowland_gap_upper95")
    put(base + words("LowlandRoomUpper"), c.get("lowland_room_left_upper95"), 3, f"{f}/lowland_room_left_upper95")
    put(base + words("HighGap"), c.get("high_gap"), 3, f"{f}/high_gap")
    put(base + words("HighRoom"), c.get("high_room_left"), 3, f"{f}/high_room_left")
    put(base + words("LowlandUpperOverHigh"), c.get("lowland_upper95_over_high_gap"), 2, f"{f}/lowland_upper95_over_high_gap")
    put(base + words("LowlandRoomUpperOverHigh"), c.get("lowland_room_left_upper95_over_high"), 2, f"{f}/lowland_room_left_upper95_over_high")


def old_design():
    """The old design: windows cut inside the stretches (v4.py test2) and the equal-window paired design (equal_windows.py), gaps at the key lag / at 0.8 L."""
    V = J(V4_FILE)["test2_current"]
    for L in Ls(V):
        for t, tt in TERR.items():
            for design, dd in (("position_only", "Pos"), ("position_length_hour", "PosLenHour")):
                r = V[L][t][design]
                if not r:
                    continue
                f = f"{V4_FILE}:test2_current/{L}/{t}/{design}"
                k = r["key"]["flight"]
                putq(name("Old", "Gap", "Raw", dd, L, tt), k["raw"]["gap"], 3, f"{f}/key/flight/raw/gap")
                putq(name("Old", "Gap", "W", dd, L, tt), k["w"]["gap"], 3, f"{f}/key/flight/w/gap")
                putq(name("Old", "Room", "W", dd, L, tt), k["w"]["room_left"], 3, f"{f}/key/flight/w/room_left")
                e = r["ess_A_reweighted"]["flights"]
                put(name("Old", "EssFlights", dd, L, tt), e["point"], 0, f"{f}/ess_A_reweighted/flights/point")
    E = J(EQ_FILE)["results"]
    for L in Ls(E):
        for t, tt in TERR.items():
            r = E[L][t]
            f = f"{EQ_FILE}:results/{L}/{t}"
            for gname, nn in (("paired G-A", "Raw"), ("paired_w G-A", "Pos")):
                g = r["gap"].get(gname)
                if g:
                    at = g["flight"]["at_0.8_L"]
                    if at:
                        put(name("Eq", "Gap", nn, L, tt), at["value"], 3, f"{f}/gap/{gname}/flight/at_0.8_L", at["band"])
            c = r["counts"]["paired"]
            put(name("Eq", "NFlightsPaired", L, tt), c["flights"], 0, f"{f}/counts/paired/flights")
            pm = r["position_median"]["paired"]
            put(name("Eq", "PositionMedian", "G", L, tt), pm["G"], 2, f"{f}/position_median/paired/G")
            put(name("Eq", "PositionMedian", "A", L, tt), pm["A"], 2, f"{f}/position_median/paired/A")
            g = r["gap"].get("all A-S")
            if g and g["flight"]["at_0.8_L"]:
                at = g["flight"]["at_0.8_L"]
                put(name("Eq", "GapAS", L, tt), at["value"], 3, f"{f}/gap/all A-S/flight/at_0.8_L", at["band"])


def carryover():
    C = J(V4_FILE)["test3_carryover"]
    for L in Ls(C):
        for t, tt in TERR.items():
            for part, pp in (("before_minus_after", "BeforeAfter"), ("G_minus_A_far", "GFar")):
                r = C[L][t][part]
                if not r:
                    continue
                f = f"{V4_FILE}:test3_carryover/{L}/{t}/{part}"
                k = r["key"]["flight"]
                putq(name("Carry", pp, "Raw", L, tt), k["raw"]["gap"], 3, f"{f}/key/flight/raw/gap")
                putq(name("Carry", pp, "W", L, tt), k["w"]["gap"], 3, f"{f}/key/flight/w/gap")
                e = r["ess_A_reweighted"]["flights"]
                put(name("Carry", pp, "EssFlights", L, tt), e["point"], 0, f"{f}/ess_A_reweighted/flights/point")
                put(name("Carry", pp, "NFlights", L, tt), r["counts"]["flights"], 0, f"{f}/counts/flights")


def clock():
    K = J(V4_FILE)["test5_clock"]
    qs = {"rate_glide": "Glide", "rate_climb": "Climb", "mean_glide": "MeanGlide"}
    for L in Ls(K["itt"]):
        for t, tt in TERR.items():
            r = K["itt"][L][t]
            f = f"{V4_FILE}:test5_clock/itt/{L}/{t}"
            for design, dd in (("raw", "Raw"), ("w", "W")):
                for q, qq in qs.items():
                    putq(name("ClockItt", "Ratio", dd, qq, L, tt), r[design][q]["ratio_G_over_A"], 3, f"{f}/{design}/{q}/ratio_G_over_A")
            for q, qq in qs.items():
                putq(name("ClockItt", "G", qq, L, tt), r["w"][q]["G"], 2, f"{f}/w/{q}/G")
                putq(name("ClockItt", "A", qq, L, tt), r["w"][q]["A"], 2, f"{f}/w/{q}/A")
    for L in Ls(K["equal"]):
        for t, tt in TERR.items():
            r = K["equal"][L][t]["position_hour"]
            if not r:
                continue
            f = f"{V4_FILE}:test5_clock/equal/{L}/{t}/position_hour"
            for q, qq in qs.items():
                putq(name("ClockOld", "Ratio", qq, L, tt), r["w"][q]["ratio_G_over_A"], 3, f"{f}/w/{q}/ratio_G_over_A")


def memory_and_turnbacks():
    M = J(V4_FILE)["test6_memory"]
    for L in Ls(M["memory"]):
        for t, tt in TERR.items():
            r = M["memory"][L][t]
            if not r:
                continue
            f = f"{V4_FILE}:test6_memory/memory/{L}/{t}"
            for u, uu in UKM.items():
                e = r.get(u)
                if not e:
                    continue
                putq(name("Mem", "Gap", "W", uu, "Km", L, tt), e["gap_w"], 3, f"{f}/{u}/gap_w")
                putq(name("Mem", "Gap", "Raw", uu, "Km", L, tt), e["gap_raw"], 3, f"{f}/{u}/gap_raw")
                putq(name("Mem", "CG", uu, "Km", L, tt), e["C_G"], 3, f"{f}/{u}/C_G")
                putq(name("Mem", "CA", uu, "Km", L, tt), e["C_A_w"], 3, f"{f}/{u}/C_A_w")
            e = r["ess_A_reweighted"]["flights"]
            put(name("Mem", "EssFlights", L, tt), e["point"], 0, f"{f}/ess_A_reweighted/flights/point")
            b = M["turnbacks"][L][t]
            if not b:
                continue
            f = f"{V4_FILE}:test6_memory/turnbacks/{L}/{t}"
            for design, dd in (("raw", "Raw"), ("w", "W")):
                putq(name("Tb", "Ratio", dd, L, tt), b[design]["ratio_G_over_A"], 3, f"{f}/{design}/ratio_G_over_A")
                putq(name("Tb", "Diff", dd, L, tt), b[design]["difference"], 3, f"{f}/{design}/difference")
            for p in ("G", "A"):
                putq(name("Tb", "Rate", p, L, tt), b["w"]["rate_per_100km_detectable"][p], 2, f"{f}/w/rate_per_100km_detectable/{p}")
            put(name("Tb", "N", "G", L, tt), b["counts"]["turnbacks_G"], 0, f"{f}/counts/turnbacks_G")
            put(name("Tb", "N", "A", L, tt), b["counts"]["turnbacks_A"], 0, f"{f}/counts/turnbacks_A")


def itt_by_class():
    """ITT gap by opening class of the parent flight (v5_class.py): class shares of G and A windows, distance from the take-off at the window start, gap within class (A reweighted on position x hour),
    gap with the distance quintile added to the weights (`Dist`), with the class added (`Class`, a sensitivity), turn-back ratio G / A within class."""
    if not (SRC / V5_FILE).exists():
        return
    V = J(V5_FILE)
    for L in Ls({k: v for k, v in V.items() if k != "params"}):
        for t, tt in TERR.items():
            r = V[L][t]
            f = f"{V5_FILE}:{L}/{t}"
            for p, pp in (("G", "G"), ("A", "A"), ("A_w", "AW"), ("G-A", "GminusA"), ("G-A_w", "GminusAW")):
                for c, cc in CLS.items():
                    if c in r["shares"][p]:
                        putq(name("ClsShare", pp, cc, L, tt), r["shares"][p][c], 1, f"{f}/shares/{p}/{c}", scale=100)
                putq(name("ClsDistKm", pp, L, tt), r["dist_km"][p], 1, f"{f}/dist_km/{p}")
            for c, cc in CLS_ALL.items():
                g = r["gap"][c]
                if g and "key" in g:
                    putq(name("ClsGap", cc, L, tt), g["key"][KEY_OBJ]["w"]["gap"], 3, f"{f}/gap/{c}/key/flight/w/gap")
                    put(name("ClsNFlights", cc, L, tt), g["counts"]["flights"], 0, f"{f}/gap/{c}/counts/flights")
                tb = r["turnbacks"][c]
                if tb and all(np.isfinite(tb["w"]["ratio_G_over_A"]["band"])):  # too few flights (lowland between / returned): the ratio has no band, so no number
                    putq(name("ClsTbRatio", cc, L, tt), tb["w"]["ratio_G_over_A"], 2, f"{f}/turnbacks/{c}/w/ratio_G_over_A")
            for key, kk in (("turnbacks_dist", "Dist"), ("turnbacks_class", "Class")):  # pooled G / A turn-back ratio, A reweighted on position x hour x distance quintile / x opening class
                if key in r and r[key]:
                    putq(name("ClsTbRatio", kk, L, tt), r[key]["w"]["ratio_G_over_A"], 3, f"{f}/{key}/w/ratio_G_over_A")
            for key, kk in (("gap_dist", "Dist"), ("gap_class", "Class")):
                g = r[key]
                if g and "key" in g:
                    putq(name("ClsGap", kk, L, tt), g["key"][KEY_OBJ]["w"]["gap"], 3, f"{f}/{key}/key/flight/w/gap")
                    e = g["ess_A_reweighted"]["flights"]
                    put(name("ClsEssFlights", kk, L, tt), e["point"], 0, f"{f}/{key}/ess_A_reweighted/flights/point")


TEAM_ITT_FILE = "relief80/team_proxy_itt.json"
TEAM_SETS = {"without": "Without", "only": "Only"}


def team_itt():
    """ITT headline without the proxy team flights (`Without`) and with only them (`Only`) (team_proxy.py --itt): gap of alpha* of the flight, pooled G / A turn-back ratio, flights."""
    if not (SRC / TEAM_ITT_FILE).exists():
        return
    T = J(TEAM_ITT_FILE)
    for L in Ls({k: v for k, v in T.items() if k != "params"}):
        for t, tt in TERR.items():
            for s, ss in TEAM_SETS.items():
                e = T[L][t][s]
                f = f"{TEAM_ITT_FILE}:{L}/{t}/{s}"
                if e["counts"]:
                    put(name("TeamIttNFlights", ss, L, tt), e["counts"]["flights"], 0, f"{f}/counts/flights")
                putq(name("TeamIttGap", ss, L, tt), e["gap"], 3, f"{f}/gap")
                putq(name("TeamIttTbRatio", ss, L, tt), e["turnback_ratio"], 3, f"{f}/turnback_ratio")


PAST_KIND = {"real": ("", "Past"), "union": ("Union", "Past"), "placebo": ("", "PastPl")}  # kind -> (variant prefix of the name, family)
PAST_VAR = {"full": "Full", "nostr": "NoStr", "pos": "Pos"}


def past():
    """Past-only label (v6_past.py): G_past(D) = one contact of the pilot lasted the whole [t - D, t] (`Past`; `Union`: a chain of partners also counts), A_past = no contact in it; D = 10, 20, 38.1 min
    (the name carries 10, 20, 38). `PastPl` = the placebo (contacts of time-shifted null pairs). Variants of the weights of A: Full (elapsed time x hour x distance x past straightness), NoStr (without the
    straightness), Pos (the landing-normalised position instead of the elapsed time). Per L, terrain and D: gap of alpha* (flight, lag 0.8 L), turn-back ratio G / A, heading-memory gap at 1, 3, 10 km,
    flights, G and A windows, Kish ESS of the flights, and the share of G_past windows that the old stretch label also calls G."""
    if not (SRC / V6_FILE).exists():
        return
    P = J(V6_FILE)
    for L in Ls({k: v for k, v in P.items() if k != "params"}):
        for t, tt in TERR.items():
            for Ds, per in P[L][t].items():
                dd = int(float(Ds) / 60)  # minutes, 38.1 -> 38
                for kind, (pre, fam) in PAST_KIND.items():
                    if kind not in per:
                        continue
                    c = per[kind]
                    f = f"{V6_FILE}:{L}/{t}/{Ds}/{kind}"
                    put(name(fam + pre, "NFlights", dd, L, tt), c["counts"]["flights"], 0, f"{f}/counts/flights")
                    put(name(fam + pre, "NG", dd, L, tt), c["counts"]["G_windows"], 0, f"{f}/counts/G_windows")
                    put(name(fam + pre, "NA", dd, L, tt), c["counts"]["A_windows"], 0, f"{f}/counts/A_windows")
                    for v, vv in PAST_VAR.items():
                        a = c["alpha"].get(v)
                        if a and a.get("key"):
                            putq(name(fam + pre, "Gap", vv, dd, L, tt), a["key"][KEY_OBJ]["w"]["gap"], 3, f"{f}/alpha/{v}/key/flight/w/gap")
                            if v == "full":
                                put(name(fam + pre, "EssFlights", dd, L, tt), a["ess_A_reweighted"]["flights"]["point"], 0, f"{f}/alpha/{v}/ess_A_reweighted/flights/point")
                        b = c["turnbacks"].get(v)
                        if b and all(np.isfinite(b["w"]["ratio_G_over_A"]["band"])):
                            putq(name(fam + pre, "TbRatio", vv, dd, L, tt), b["w"]["ratio_G_over_A"], 3, f"{f}/turnbacks/{v}/w/ratio_G_over_A")
                        m = c["memory"].get(v)
                        for u, uu in UKM.items():
                            if m and m.get(u):
                                putq(name(fam + pre, "MemGap", vv, uu, "Km", dd, L, tt), m[u]["gap_w"], 3, f"{f}/memory/{v}/{u}/gap_w")
                if "agreement" in per.get("real", {}) and per["real"]["agreement"]["G_past_with_old_label_G"] is not None:
                    put(name("PastAgreeOldG", dd, L, tt), per["real"]["agreement"]["G_past_with_old_label_G"], 0, f"{V6_FILE}:{L}/{t}/{Ds}/real/agreement/G_past_with_old_label_G", scale=100)


def near():
    """Near-miss placebo (v6_near.py), prefix GrpNear: P_past = the past [t - D, t] is covered by a contact with another pilot of the same day at a time offset of 20 to 60 min, never in real contact.
    Comparisons GA (G_past - A_past), PA (P_past - A_past), GP (G_past - P_past); per L, terrain and D (10, 20, 38): flights, windows of both groups, gap of alpha* (flight, lag 0.8 L, weights Full),
    turn-back ratio reference / other, heading-memory gap at 3 and 10 km, Kish ESS of the flights; per terrain the cells with support and the number of cells where GP shows a gain."""
    if not (SRC / NEAR_FILE).exists():
        return
    P = J(NEAR_FILE)
    for L in Ls({k: v for k, v in P.items() if k not in ("params", "verdict")}):
        for t, tt in TERR.items():
            for Ds, per in P[L][t].items():
                dd = int(float(Ds) / 60)
                for k in ("GA", "PA", "GP"):
                    c = per[k]
                    f = f"{NEAR_FILE}:{L}/{t}/{Ds}/{k}"
                    put(name("Near", k, "NFlights", dd, L, tt), c["counts"]["flights"], 0, f"{f}/counts/flights")
                    put(name("Near", k, "NRef", dd, L, tt), c["counts"]["G_windows"], 0, f"{f}/counts/G_windows")
                    put(name("Near", k, "NOther", dd, L, tt), c["counts"]["A_windows"], 0, f"{f}/counts/A_windows")
                    a = c.get("alpha")
                    if a and a.get("key"):
                        putq(name("Near", k, "Gap", dd, L, tt), a["key"][KEY_OBJ]["w"]["gap"], 3, f"{f}/alpha/key/flight/w/gap")
                        put(name("Near", k, "EssFlights", dd, L, tt), a["ess_A_reweighted"]["flights"]["point"], 0, f"{f}/alpha/ess_A_reweighted/flights/point")
                    b = c.get("turnbacks")
                    if b and "w" in b and all(np.isfinite(b["w"]["ratio_G_over_A"]["band"])):
                        putq(name("Near", k, "TbRatio", dd, L, tt), b["w"]["ratio_G_over_A"], 3, f"{f}/turnbacks/w/ratio_G_over_A")
                    m = c.get("memory")
                    for u in ("2930", "10000"):
                        if m and m.get(u):
                            putq(name("Near", k, "MemGap", UKM[u], "Km", dd, L, tt), m[u]["gap_w"], 3, f"{f}/memory/{u}/gap_w")
    for t, tt in TERR.items():
        v = P["verdict"][t]
        put(name("Near", "NCells", tt), v["n_cells"], 0, f"{NEAR_FILE}:verdict/{t}/n_cells")
        put(name("Near", "NCellsGPGain", tt), v["n_GP_gain"], 0, f"{NEAR_FILE}:verdict/{t}/n_GP_gain")
        put(name("Near", "NCellsPAPlace", tt), v["n_PA_reproduces_GA_and_GP_none"], 0, f"{NEAR_FILE}:verdict/{t}/n_PA_reproduces_GA_and_GP_none")


# --------------------------------------------------------------------------------------------------------------- counts of cells whose band excludes the null
EDGE = 0.001  # a band end this close to the null (0, or 1 for a ratio) is flagged: the rounding to three decimals hides it
DROP_FILE = "relief80_groups_dropped.json"  # windows dropped by the survival rule (itt_dropped.py)


def puts(nm, text, key):
    """One macro that holds a text (a cell list), not a number."""
    assert nm not in MACROS, f"macro {nm} defined twice"
    MACROS[nm] = {"text": text, "key": key}


def dmin(Ds):
    """The past D in minutes as a word: 600 -> 10, 2285 -> 38.1."""
    return f"{round(float(Ds) / 60, 1):g}"


def side(q, null=0.0):
    """+1 if the whole band is above `null`, -1 if below, 0 if it holds `null`, None if the band is not finite."""
    if q is None or not np.all(np.isfinite(q["band"])):
        return None
    lo, hi = q["band"]
    return 1 if lo > null else -1 if hi < null else 0


def near_null(q, null=0.0, eps=EDGE):
    """True if a band end is within `eps` of `null`, on either side."""
    return q is not None and bool(np.all(np.isfinite(q["band"])) and min(abs(q["band"][0] - null), abs(q["band"][1] - null)) < eps)


def tally(prefix, cells, key, null=0.0):
    """Counts of the cells {label: quote} whose 95% band excludes `null`: `prefix`NCells (cells with a band), NExcl, NExclPos (band above null), NExclNeg (below), NEdge (a band end within EDGE of the
    null) and the texts ExclList and EdgeList (the cells, by label). Prefix is a full macro name, e.g. name("Cells", "Past", "HM")."""
    sides = {lab: side(q, null) for lab, q in cells.items()}
    sides = {lab: s for lab, s in sides.items() if s is not None}
    exc = [lab for lab, s in sides.items() if s != 0]
    edge = [lab for lab in sides if near_null(cells[lab], null)]
    put(prefix + "NCells", len(sides), 0, key + " (cells with a finite band)")
    put(prefix + "NExcl", len(exc), 0, key + " (cells whose band excludes " + f"{null:g})")
    put(prefix + "NExclPos", sum(s > 0 for s in sides.values()), 0, key + f" (band above {null:g})")
    put(prefix + "NExclNeg", sum(s < 0 for s in sides.values()), 0, key + f" (band below {null:g})")
    put(prefix + "NEdge", len(edge), 0, key + f" (a band end within {EDGE} of {null:g})")
    puts(prefix + "ExclList", "; ".join(exc) or "none", key + " (labels of the cells that exclude the null)")
    puts(prefix + "EdgeList", "; ".join(edge) or "none", key + f" (labels of the cells with a band end within {EDGE} of the null)")


def _past_alpha(c):
    a = c["alpha"].get("full")
    return a["key"][KEY_OBJ]["w"]["gap"] if a and a.get("key") else None


def _past_mem(c):
    m = (c["memory"].get("full") or {}).get("2930")
    return m["gap_w"] if m else None


def _past_tb(c):
    b = c["turnbacks"].get("full")
    return b["w"]["ratio_G_over_A"] if b and "w" in b else None


def cell_counts():
    """For each design and terrain: how many cells have a 95% band that excludes the null (0 for a gap, 1 for a turn-back ratio), out of how many, which cells, and which sit within 0.001 of it.
    Designs: Eq (design 1: equal windows, paired, position-weighted `Pos` and raw `Raw`), ItW (design 2: ITT windows labelled by the stretch at t, weighted) over L; Past (design 3: past-only label, `full`
    weights) over D x L for alpha*, heading memory at 3 km (`Mem`) and turn-backs (`Tb`), and per D; Near (near-miss comparisons GA, PA, GP) over the cells of the file, for the same three metrics."""
    E, V = J(EQ_FILE)["results"], J(V4_FILE)["test1_itt"]["q0.1"]
    for t, tt in TERR.items():
        for gname, nn in (("paired_w G-A", "EqPos"), ("paired G-A", "EqRaw")):
            cells = {}
            for L in Ls(E):
                g = E[L][t]["gap"].get(gname)
                if g and g["flight"]["at_0.8_L"]:
                    cells[f"L = {L} s"] = {"value": g["flight"]["at_0.8_L"]["value"], "band": g["flight"]["at_0.8_L"]["band"]}
            tally(name("Cells", nn, tt), cells, f"{EQ_FILE}:results/L/{t}/gap/{gname}/flight/at_0.8_L")
        cells = {f"L = {L} s": V[L][t]["key"]["flight"]["w"]["gap"] for L in Ls(V) if V[L][t]}
        tally(name("Cells", "ItW", tt), cells, f"{V4_FILE}:test1_itt/q0.1/L/{t}/key/flight/w/gap")
    if (SRC / V6_FILE).exists():
        P = J(V6_FILE)
        for t, tt in TERR.items():
            metrics = {"": _past_alpha, "Mem": _past_mem, "Tb": _past_tb}
            for mm, fn in metrics.items():
                null = 1.0 if mm == "Tb" else 0.0
                all_cells, by_d = {}, {}
                for L in Ls({k: v for k, v in P.items() if k != "params"}):
                    for Ds, per in P[L][t].items():
                        q = fn(per["real"])
                        lab = f"D = {dmin(Ds)} min, L = {L} s"
                        all_cells[lab] = q
                        by_d.setdefault(int(float(Ds) / 60), {})[f"L = {L} s"] = q
                f = f"{V6_FILE}:L/{t}/D/real/" + ("alpha/full/key/flight/w/gap" if mm == "" else "memory/full/2930/gap_w" if mm == "Mem" else "turnbacks/full/w/ratio_G_over_A")
                tally(name("Cells", "Past", mm, tt), {k: v for k, v in all_cells.items() if v}, f, null)
                for dd, cells in by_d.items():
                    tally(name("Cells", "Past", mm, dd, tt), {k: v for k, v in cells.items() if v}, f, null)
    if (SRC / NEAR_FILE).exists():
        P = J(NEAR_FILE)
        for t, tt in TERR.items():
            for k in ("GA", "PA", "GP"):
                for mm, ky in (("", "alpha_gap"), ("Mem", "C_gap_3km"), ("Tb", "tb_ratio")):
                    cells = {}
                    for L in Ls({a: b for a, b in P.items() if a not in ("params", "verdict")}):
                        for Ds, per in P[L][t].items():
                            q = near_metrics(per[k]).get(ky)
                            if q:
                                cells[f"D = {dmin(Ds)} min, L = {L} s"] = q
                    tally(name("Cells", "Near", k, mm, tt), cells, f"{NEAR_FILE}:L/{t}/D/{k}/" + ("alpha" if mm == "" else "memory/2930" if mm == "Mem" else "turnbacks") , 1.0 if mm == "Tb" else 0.0)


def near_metrics(c):
    """The three decision metrics of a near-miss comparison {alpha_gap, C_gap_3km, tb_ratio} as quotes (as v6_near.metrics, without importing it)."""
    if not c or not c.get("alpha") or not c["alpha"].get("key"):
        return {}
    out = {"alpha_gap": c["alpha"]["key"][KEY_OBJ]["w"]["gap"]}
    m = (c.get("memory") or {}).get("2930")
    out["C_gap_3km"] = m["gap_w"] if m else None
    tb = c.get("turnbacks")
    out["tb_ratio"] = tb["w"]["ratio_G_over_A"] if tb and "w" in tb else None
    return out


def near_verdicts():
    """The pre-set rule of v6_near.py per terrain (`verdict` of the JSON): cells with support, cells where G - P shows a gain (company), cells where P - A reproduces the gain with none in G - P (place),
    the verdict word, the cells listed by D and L, and the number of company cells per D and per metric."""
    if not (SRC / NEAR_FILE).exists():
        return
    P = J(NEAR_FILE)
    for t, tt in TERR.items():
        v = P["verdict"][t]
        f = f"{NEAR_FILE}:verdict/{t}"
        puts(name("Near", "Verdict", tt), v["verdict"], f"{f}/verdict")
        company, place, support, per_metric = [], [], [], {"alpha_gap": 0, "C_gap_3km": 0, "tb_ratio": 0}
        by_d = {int(float(Ds) / 60): 0 for Ds in sorted({c.split("/")[1] for c in v["cells_with_support"]}, key=float)}
        for cell in v["cells_with_support"]:
            L, Ds = cell.split("/")
            d = P[L][t][Ds]["decision"]
            lab = f"D = {dmin(Ds)} min, L = {L} s"
            support.append(lab)
            if d["GP_shows_gain"]:
                company.append(lab)
                by_d[int(float(Ds) / 60)] += 1
            if set(d["PA_gain_metrics"]) & set(d["GA_gain_metrics"]) and not d["GP_shows_gain"]:
                place.append(lab)
            for m in per_metric:
                per_metric[m] += bool(d["flags"]["GP"].get(m))
        puts(name("Near", "SupportList", tt), "; ".join(support) or "none", f"{f}/cells_with_support")
        puts(name("Near", "CompanyList", tt), "; ".join(company) or "none", f"{f}/cells_with_support where decision/GP_shows_gain")
        puts(name("Near", "PlaceList", tt), "; ".join(place) or "none", f"{f}/cells_with_support where PA reproduces GA and GP shows none")
        for dd, n in by_d.items():
            put(name("Near", "NCompany", dd, tt), n, 0, f"{f}: cells of D = {dd} min where G - P shows a gain")
        for m, mm in (("alpha_gap", "Alpha"), ("C_gap_3km", "Mem"), ("tb_ratio", "Tb")):
            put(name("Near", "NCompany", mm, tt), per_metric[m], 0, f"{f}: supported cells where G - P shows a gain in {m}")
        e = [P[c.split("/")[0]][t][c.split("/")[1]].get("excluded_by_old_label") for c in v["cells_with_support"]]
        if e and all(e):
            put(name("Near", "UntouchedOldG", tt), sum(x["untouched_but_old_label_G"] for x in e), 0, f"{f}: sum over the supported cells of excluded_by_old_label/untouched_but_old_label_G")


def counts_to_check():
    """Counts the paper types by hand: the flights of the three terrains against the total of the companion paper, the manifest, the memory at 3 km of A (the paper's % of the memory gain),
    the windows kept out of A_past by the stretch label, and the windows the survival rule drops (itt_dropped.py)."""
    S = J(SUM_FILE)
    tot = sum(S["departure"][t]["flights"] for t in TERR)
    put("GrpNFlightsDepartureSum", tot, 0, f"{SUM_FILE}:departure/*/flights (sum of the three terrains)")
    man = HERE.parent / "paper" / "out" / "freeze" / "manifest_flights.txt"
    if man.exists():
        put("GrpNFlightsManifest", len(man.read_text().split()), 0, "analyses/motion/paper/out/freeze/manifest_flights.txt (number of ids)")
    put("GrpNFlightsWithGroupTimeSum", sum(S["counts"][t]["G"]["flights"] for t in TERR), 0, f"{SUM_FILE}:counts/*/G/flights (sum of the three terrains)")
    if (SRC / V6_FILE).exists():
        P = J(V6_FILE)
        for L in Ls({k: v for k, v in P.items() if k != "params"}):
            for t, tt in TERR.items():
                for Ds, per in P[L][t].items():
                    dd = int(float(Ds) / 60)
                    a = per["real"].get("agreement") or {}
                    f = f"{V6_FILE}:{L}/{t}/{Ds}/real"
                    if "untouched_but_old_label_G" in a:
                        put(name("PastUntouchedOldG", dd, L, tt), a["untouched_but_old_label_G"], 0, f"{f}/agreement/untouched_but_old_label_G")
                        put(name("PastUntouchedOldGShare", dd, L, tt), a["untouched_but_old_label_G"] / (a["untouched_but_old_label_G"] + per["real"]["counts"]["A_windows_before_pairing"]), 1,
                            f"{f}/agreement/untouched_but_old_label_G / (that + counts/A_windows_before_pairing)", scale=100)
                    m = per["real"]["memory"].get("full")
                    if m and m.get("2930"):
                        putq(name("PastMemCA", "ThreeKm", dd, L, tt), m["2930"]["C_A_w"], 3, f"{f}/memory/full/2930/C_A_w")
    if (SRC / DROP_FILE).exists():
        D = J(DROP_FILE)
        for L in Ls({k: v for k, v in D.items() if k != "params"}):
            for t, tt in TERR.items():
                for lab, c in D[L][t].items():
                    f = f"{DROP_FILE}:{L}/{t}/{lab}"
                    nm = name("Drop", lab, L, tt)
                    put(nm + words("N"), c["n"], 0, f"{f}/n")
                    put(nm + words("NDropped"), c["n_dropped"], 0, f"{f}/n_dropped")
                    put(nm + words("Share"), c["n_dropped"] / c["n"] if c["n"] else None, 1, f"{f}/n_dropped / n", scale=100)


DEC_FILE = "relief80_groups_decisive.json"  # decisive tests of the groups paper (decisive.py): past-only eligibility, known-null look-ahead designs, same-draw differences, near-miss from the past, yardstick
DEC_VARIANT = {"ref": "Ref", "nopair": "NoPair", "afc": "AfterFirstContact", "lag240": "LabelLagTwoFourZero"}
DEC_DESIGN = {"d1": "DesignOne", "d2": "DesignTwo", "d1c": "DesignOneContained"}
DEC_FRAME = {"old": "Frozen", "real_tstar": "RealTauStar", "real_t20": "RealTwenty", "plc_tstar": "PlaceboTauStar", "plc_t20": "PlaceboTwenty", "near_tstar": "NearTauStar", "near_t20": "NearTwenty"}
DEC_NEAR = {"near_all": "All", "near_past": "PastOnly"}
DEC_PAIR = {"LLminusHM": "LLHM", "LLminusLM": "LLLM"}


def _dec_cell(parts, c, f):
    """Gap (3 decimals, band) and counts of one comparison of the decisive JSON; `parts` = name parts after the quantity (..., L, terrain); a cell with no estimate (too few flights) gets only its counts."""
    if not c or not c.get("counts"):
        return
    pre, rest = parts[0], parts[1:]
    put(name(pre, "NFlights", *rest), c["counts"]["flights"], 0, f"{f}/counts/flights")
    put(name(pre, "NG", *rest), c["counts"]["G_windows"], 0, f"{f}/counts/G_windows")
    put(name(pre, "NA", *rest), c["counts"]["A_windows"], 0, f"{f}/counts/A_windows")
    if c.get("gap"):
        putq(name(pre, "Gap", *rest), c["gap"], 3, f"{f}/gap")


def decisive():
    """decisive.py: GrpDecPast (past-only variants), GrpDecKnownNull (designs 1 contained and 2 on real / placebo / near-miss contacts), GrpDecDesignOne (design 1 on the common draws), GrpDecDiff (look-ahead
    minus past-only on the same draws), GrpDecNear (near-miss label from all offsets / the past only), GrpReliefContrast (alpha* LL - HM and LL - LM at the reading lags), GrpDec...OverContrast (ratios, %)."""
    if not (SRC / DEC_FILE).exists():
        return
    R = J(DEC_FILE)
    for L in Ls(R.get("t1", {})):
        for t, tt in TERR.items():
            for var, vv in DEC_VARIANT.items():
                for Ds, c in R["t1"][L].get(t, {}).get(var, {}).items():
                    _dec_cell(("DecPast" + vv, int(float(Ds) / 60), L, tt), c, f"{DEC_FILE}:t1/{L}/{t}/{var}/{Ds}")
    for L in Ls(R.get("t2", {})):
        for t, tt in TERR.items():
            for des, per in R["t2"][L].get(t, {}).items():
                for fr, c in per.items():
                    _dec_cell(("DecKnownNull" + DEC_DESIGN[des] + DEC_FRAME[fr], L, tt), c, f"{DEC_FILE}:t2/{L}/{t}/{des}/{fr}")
    for L in Ls(R.get("t3", {})):
        for t, tt in TERR.items():
            c3 = R["t3"][L].get(t, {})
            _dec_cell(("DecDesignOne", L, tt), c3.get("d1"), f"{DEC_FILE}:t3/{L}/{t}/d1")
            for k, per in c3.items():
                if "_minus_past" not in k:
                    continue
                look, var = k.split("_minus_past")
                vv = DEC_VARIANT[var.lstrip("_") or "ref"]
                for Ds, q in per.items():
                    nm = name("DecDiff", DEC_DESIGN[look] + "MinusPast" + vv, int(float(Ds) / 60), L, tt)
                    putq(nm, q, 3, f"{DEC_FILE}:t3/{L}/{t}/{k}/{Ds}")
                    put(nm + words("SharePositive"), q["share_draws_positive"], 0, f"{DEC_FILE}:t3/{L}/{t}/{k}/{Ds}/share_draws_positive", scale=100)
                    puts(nm + words("ExcludesZero"), "yes" if q["excludes_zero"] else "no", f"{DEC_FILE}:t3/{L}/{t}/{k}/{Ds}/excludes_zero")
    for L in Ls(R.get("t4", {})):
        for t, tt in TERR.items():
            for kind, per_d in R["t4"][L].get(t, {}).items():
                for Ds, per in per_d.items():
                    for comp, c in per.items():
                        _dec_cell(("DecNear" + DEC_NEAR[kind] + comp, int(float(Ds) / 60), L, tt), c, f"{DEC_FILE}:t4/{L}/{t}/{kind}/{Ds}/{comp}")
    Y = R.get("t5")
    if Y:
        for lag, per in Y["contrast"].items():
            for pair, q in per.items():
                putq(name("ReliefContrastAtLag", lag, DEC_PAIR[pair]), q, 3, f"{DEC_FILE}:t5/contrast/{lag}/{pair}")
        for L, lag in {"1000": "710", "2000": "1500", "4000": "2760"}.items():
            for pair, q in Y["contrast"][lag].items():
                putq(name("ReliefContrastAtReadLag", L, DEC_PAIR[pair]), q, 3, f"{DEC_FILE}:t5/contrast/{lag}/{pair} (reading lag of L = {L} s)")
        for L, per in Y["ratio"].items():
            for t, tt in TERR.items():
                node = per.get(t, {})
                for Ds, d in node.get("past_upper_over_contrast", {}).items():
                    for pair, v in d.items():
                        if pair == "at_1000_s":
                            for p2, v2 in v.items():
                                put(name("DecPastUpperOverContrastAtThousand", DEC_PAIR[p2], int(float(Ds) / 60), L, tt), v2, 0, f"{DEC_FILE}:t5/ratio/{L}/{t}/past_upper_over_contrast/{Ds}/at_1000_s/{p2}", scale=100)
                        else:
                            put(name("DecPastUpperOverContrast", DEC_PAIR[pair], int(float(Ds) / 60), L, tt), v, 0, f"{DEC_FILE}:t5/ratio/{L}/{t}/past_upper_over_contrast/{Ds}/{pair}", scale=100)
                for look in ("d1", "d2"):
                    for pair, v in node.get(f"{look}_abs_over_contrast", {}).items():
                        if pair == "at_1000_s":
                            for p2, v2 in v.items():
                                put(name("DecAbsOverContrastAtThousand", DEC_DESIGN[look], DEC_PAIR[p2], L, tt), v2, 0, f"{DEC_FILE}:t5/ratio/{L}/{t}/{look}_abs_over_contrast/at_1000_s/{p2}", scale=100)
                        else:
                            put(name("DecAbsOverContrast", DEC_DESIGN[look], DEC_PAIR[pair], L, tt), v, 0, f"{DEC_FILE}:t5/ratio/{L}/{t}/{look}_abs_over_contrast/{pair}", scale=100)


def build():
    MACROS.clear()
    for f in (populations, clock_whole, itt, terrain_contrasts, old_design, carryover, clock, memory_and_turnbacks, itt_by_class, team_itt, past, near, decisive, cell_counts, near_verdicts, counts_to_check):
        f()
    return MACROS


def render():
    factors = " x ".join(J(V4_FILE)["params"].get("factors") or ["(not recorded)"])
    lines = ["% story/groups_numbers.tex: generated by analyses/motion/group/numbers_tex.py from analyses/motion/group/out/freeze/*.json. Do not edit by hand.",
             "% Source JSONs: relief80_groups_v4.json (ITT tests 1-6), relief80_groups_equal.json (equal windows), relief80_groups_summary.json (S/A/G description, clock of the whole stretches),",
             "% relief80_groups_v5_class.json (by opening class), relief80_groups_v6_past.json (past-only label), relief80_groups_v6_near.json (near-miss), relief80/team_proxy_itt.json (team proxy),",
             "% relief80_groups_dropped.json (start points dropped by the survival rule), relief80_groups_decisive.json (decisive tests, decisive.py).",
             f"% Freeze (XC_FREEZE=1, analyses/motion/freeze.py, run_freeze.sh): pigeonhole bootstrap over {factors} (recorded in params/factors of the JSONs), 1000 draws, 95% percentile bands. One macro per number; ...Lo / ...Hi are the band ends.",
             "% ITT = intent-to-treat windows; Gap = alpha*_G - alpha*_A of the flight at 0.8 L; W = A reweighted to G (position x hour), Raw = not reweighted. Percents carry no sign.",
             "% GrpCells...: counts of cells whose 95% band excludes the null (0, or 1 for a ratio) with the cell lists (text macros); NEdge = a band end within 0.001 of the null.", ""]
    for nm, m in sorted(MACROS.items()):
        lines.append(f"\\newcommand{{\\{nm}}}{{{m['text'] if 'text' in m else fmt(m['value'], m['dec'])}}} % {m['key']}")
    return "\n".join(lines) + "\n"


def main():
    build()
    OUT_TEX.write_text(render())
    print(f"{len(MACROS)} macros -> {OUT_TEX}")


if __name__ == "__main__":
    main()
