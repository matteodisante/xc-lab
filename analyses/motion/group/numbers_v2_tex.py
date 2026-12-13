"""story/groups/groups_v2_numbers.tex: every number of the groups paper v2 (story/groups/judges/judges_groups_v6/decision_v2.md) as one LaTeX macro each, from the frozen outputs of v7, v8 and v9.

Sources (all under analyses/motion/group/out/, three-factor pigeonhole bootstrap pilot x day x take-off site, 1000 draws, 95% percentile bands):
  v7_clock/clock_past.json        clock of the past-only label: G - A (`GA`, real), near miss P - A (`PA`), G - P (`GP`), 12 quantities, L, D, terrain, yardsticks (HM - LL, LM - LL)
  v8_lead/lead.json               leader and follower of a contact pair: role swap and DiD, lead windows and side-by-side windows, yardsticks, the 0/66 tally
  v8_lead/role_alternation.json   how fast the roles alternate (role_alternation.py, from the windows cache of v8_lead): the 69% and the 22% of decision_v2
  v8_thermal/thermal.json         counts of the arrivals at the hotspots (v8_thermal)
  v9_decisive/decisive_clock.json landing within L (G - A, P - A, G - P) and the search cells without the straightness filter (`Nostr`, thick enough for the near miss)
  v9_decisive/decisive_lead.json  landing of follower and leader, role swap
  v9_decisive/decisive_thermal.json  Mantel-Haenszel (MH), arrival-weighted and equal-weight contrasts oc, or, rc on found, t_climb, ...; four set definitions
  v9_decisive/decisive_tally.json the tallies "hits / cells" of v7 and v8 without the degenerate cells
  v2_gate/v2_gate.json            hotspots, matched sets, contact pairs, C(0) and share of followers behind
  freeze/relief80_groups_decisive.json  the November design (v1) on near misses and on real groups (decisive.py, t2)

Names: `Gv` followed by letters only (a digit is spelled out: 2000 is TwoZeroZeroZero, D = tau* is TauStar); terrains LL, LM, HM; comparisons GA (group - alone), PA (near miss - alone), GP (group - near miss).
A name that carries a value has `...Lo` and `...Hi` beside it when the JSON has a band. Each line ends with a `% file:key` comment (keys with a slash inside, like all/lead/role_swap, are one key). A percent or a
percentage-point value is written without the sign. A name used twice is an error. Derived numbers (value / yardstick) say `computed` in their comment.
Every JSON number goes through MACROS[name]["ref"] = (file, path, field, scale), which test_numbers_v2_tex.py re-reads independently.

    common/memguard.sh 1 uv run python -m analyses.motion.group.numbers_v2_tex      # writes story/groups/groups_v2_numbers.tex
    NUMBERS_V2_SRC=<folder> ...                                                       # another out/ folder
"""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from analyses.motion.group.numbers_tex import DIG, fmt

HERE = Path(__file__).parent
OUT_TEX = HERE.parents[2] / "story" / "groups" / "groups_v2_numbers.tex"


def _src():
    """The out/ folder with the frozen JSONs: NUMBERS_V2_SRC, else this checkout's out/, else the main checkout's (a git worktree has no out/)."""
    if os.environ.get("NUMBERS_V2_SRC"):
        return Path(os.environ["NUMBERS_V2_SRC"])
    if (HERE / "out" / "v7_clock").exists():
        return HERE / "out"
    common = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    return (Path(common).resolve().parent / "analyses" / "motion" / "group" / "out") if common else HERE / "out"


SRC = _src()
TERR = {"lowland": "LL", "low": "LM", "high": "HM"}
CMP_V7 = {"real": "GA", "near": "PA", "GP": "GP"}
CMP_LAND = {"G_past-A_past": "GA", "P_past-A_past": "PA", "G_past-P_past": "GP"}
D_WORD = {"600": "SixZeroZero", "1200": "OneTwoZeroZero", "2285": "TauStar"}
QUANT = ["share_glide", "share_search", "share_climb", "rate_glide", "rate_search", "rate_climb", "search_found", "search_end_climb", "mean_search", "climb_rate", "glide_loss", "glide_speed"]
LEAD_CELLS_SKIP = ("climb_rate",)  # left out of the tally of lead cells
LEAD_OUT = ["share_glide", "share_search", "share_climb", "rate_search", "search_found", "mean_search", "climb_rate", "glide_loss", "glide_speed", "net_speed", "tb_rate"]
DEC = {"share_glide": 3, "share_search": 3, "share_climb": 3, "rate_glide": 2, "rate_search": 2, "rate_climb": 2, "search_found": 3, "search_end_climb": 3, "mean_search": 1, "climb_rate": 3,
       "glide_loss": 1, "glide_speed": 2, "net_speed": 2, "tb_rate": 3, "found": 4, "t_climb": 1, "rate3": 3, "dz": 1, "speed": 2, "z": 1, "land30": 4, "srch": 4}  # thermal shares to 4 decimals (the MH estimate of found is -0.0005)
MACROS = {}
_CACHE = {}


def J(file):
    if file not in _CACHE:
        _CACHE[file] = json.loads((SRC / file).read_text())
    return _CACHE[file]


def at(file, *path):
    """The node of a JSON at a path of keys; None when a key is missing or a node is None."""
    node = J(file)
    for k in path:
        if node is None:
            return None
        try:
            node = node[k]
        except (KeyError, TypeError, IndexError):
            return None
    return node


def camel(x):
    """One name part: digits spelled out, anything that is not a letter or a digit dropped, the first letter of each piece capitalised (GA, MH stay as they are)."""
    out = []
    for piece in str(x).replace("-", "_").replace(".", "_").split("_"):
        s = "".join(DIG[int(c)] if c.isdigit() else c for c in piece if c.isalnum())
        out.append(s[:1].upper() + s[1:])
    return "".join(out)


def name(*parts):
    return "Gv" + "".join(camel(p) for p in parts)


def _finite(v):
    return v is not None and isinstance(v, (int, float)) and np.isfinite(v)


def put(nm, v, dec, key, ref=None):
    """One macro with a value (`ref` = (file, path, field, scale) when it is a JSON number, None when computed)."""
    if not _finite(v):
        return
    assert nm not in MACROS, f"macro {nm} defined twice"
    MACROS[nm] = {"value": float(v), "dec": dec, "key": key, "ref": ref}


def putn(nm, file, path, dec, scale=1.0, ci=True):
    """The macro of the JSON node at `path`: a number, or {"value" | "est", "band": [lo, hi]} (then ...Lo and ...Hi too)."""
    node = at(file, *path)
    if node is None:
        return
    key = f"{file}:{'/'.join(path)}"
    if isinstance(node, dict):
        field = "value" if "value" in node else "est"
        put(nm, None if node.get(field) is None else node[field] * scale, dec, key, (file, tuple(path), (field,), scale))
        if ci and node.get("band"):
            for i, suf in enumerate(("Lo", "Hi")):
                b = node["band"][i]
                put(nm + suf, None if b is None else b * scale, dec, key + (" [band lo]" if i == 0 else " [band hi]"), (file, tuple(path), ("band", i), scale))
    else:
        put(nm, None if node is None else node * scale, dec, key, (file, tuple(path), (), scale))


# ------------------------------------------------------------------------------------------------------------------------------ v7: clock of the past-only label
CLOCK = "v7_clock/clock_past.json"


def clock():
    p = at(CLOCK, "params")
    put("GvClockFlightsInTable", p["flights_in_table"], 0, f"{CLOCK}:params/flights_in_table", (CLOCK, ("params", "flights_in_table"), (), 1.0))
    put("GvClockTauStarSeconds", p["tau_star_s"], 0, f"{CLOCK}:params/tau_star_s", (CLOCK, ("params", "tau_star_s"), (), 1.0))
    put("GvClockBootstrapDraws", p["n_boot"], 0, f"{CLOCK}:params/n_boot", (CLOCK, ("params", "n_boot"), (), 1.0))
    for L in ("1000", "2000"):
        y = at(CLOCK, L, "yardstick")
        for k in ("HM-LL", "LM-LL"):
            for q in QUANT:
                putn(name("YardClock", k.replace("-", ""), q, L), CLOCK, (L, "yardstick", k, q), DEC[q])
        for t, tt in TERR.items():
            put(name("YardClockWindows", tt, L), y[t]["windows"], 0, f"{CLOCK}:{L}/yardstick/{t}/windows", (CLOCK, (L, "yardstick", t, "windows"), (), 1.0))
            for q in QUANT:
                putn(name("YardClockMean", tt, q, L), CLOCK, (L, "yardstick", t, q), DEC[q])
        for t in ("high", "low"):
            tt = TERR[t]
            for D, dw in D_WORD.items():
                for c, cc in CMP_V7.items():
                    cell = at(CLOCK, L, t, D, c)
                    if cell is None:
                        continue
                    for f in ("flights", "ref_windows", "oth_windows"):
                        putn(name("ClockN", cc, f, tt, L, dw), CLOCK, (L, t, D, c, "counts", f), 0)
                    for q in QUANT:
                        base = (L, t, D, c, "w", q)
                        putn(name("Clock", cc, q, tt, L, dw), CLOCK, base + ("diff",), DEC[q])
                        putn(name("ClockRef", cc, q, tt, L, dw), CLOCK, base + ("ref",), DEC[q])
                        putn(name("ClockOth", cc, q, tt, L, dw), CLOCK, base + ("oth",), DEC[q])
                        putn(name("ClockOverContrast", cc, q, tt, L, dw), CLOCK, base + ("vs_relief", "gap_over_contrast"), 0, scale=100)
                        putn(name("ClockFarEndOverContrast", cc, q, tt, L, dw), CLOCK, base + ("vs_relief", "far_end_over_contrast"), 0, scale=100)


# ------------------------------------------------------------------------------------------------------------------------------ v9: landing and the search without the straightness filter
DCLOCK = "v9_decisive/decisive_clock.json"
SEARCH_SPEC = {"full_all_years": "FullAllYears", "full_y2004_2017": "FullYearsOne", "full_y2018_2026": "FullYearsTwo", "nostr_real": "NostrGA", "nostr_near": "NostrPA", "nostr_GP": "NostrGP"}


def landing_and_search():
    for L in ("1000", "2000"):
        for t in ("high", "low"):
            tt = TERR[t]
            for D, dw in D_WORD.items():
                for c, cc in CMP_LAND.items():
                    cell = at(DCLOCK, "landing", L, t, D, c)
                    if cell is None:
                        continue
                    for f in ("flights", "ref_windows", "oth_windows"):
                        putn(name("LandN", cc, f, tt, L, dw), DCLOCK, ("landing", L, t, D, c, "counts", f), 0)
                    w = ("landing", L, t, D, c, "w", "landed")
                    putn(name("Land", cc, tt, L, dw), DCLOCK, w + ("diff",), 1, scale=100)
                    putn(name("LandRef", cc, tt, L, dw), DCLOCK, w + ("ref",), 1, scale=100)
                    putn(name("LandOth", cc, tt, L, dw), DCLOCK, w + ("oth",), 1, scale=100)
        for D, dw in D_WORD.items():
            for spec, sw in SEARCH_SPEC.items():
                cell = at(DCLOCK, "search", L, "high", D, spec)
                if cell is None:
                    continue
                for f in ("flights", "ref_windows", "oth_windows"):
                    putn(name("SearchN", sw, f, "HM", L, dw), DCLOCK, ("search", L, "high", D, spec, "counts", f), 0)
                for q in ("mean_search", "share_search", "rate_search"):
                    base = ("search", L, "high", D, spec, "w", q)
                    putn(name("Search", sw, q, "HM", L, dw), DCLOCK, base + ("diff",), DEC[q])
                    putn(name("SearchRef", sw, q, "HM", L, dw), DCLOCK, base + ("ref",), DEC[q])
                    putn(name("SearchOth", sw, q, "HM", L, dw), DCLOCK, base + ("oth",), DEC[q])


# ------------------------------------------------------------------------------------------------------------------------------ v8: leader and follower
LEAD = "v8_lead/lead.json"
DLEAD = "v9_decisive/decisive_lead.json"
GATE = "v2_gate/v2_gate.json"
ALT = "v8_lead/role_alternation.json"
YARD_KEY = {"high": "HM-LL", "low": "LM-LL"}


def lead():
    p = at(LEAD, "params")
    put("GvLeadBootstrapDraws", p["n_boot"], 0, f"{LEAD}:params/n_boot", (LEAD, ("params", "n_boot"), (), 1.0))
    for k in ("gate_windows", "lead_before_table", "side_before_table", "lead", "side"):
        putn(name("LeadWindows", k), LEAD, ("counts_windows", k), 0)
    for k in ("lead", "side"):
        putn(name("LeadWindowsDropped", k), LEAD, ("counts_windows", "dropped_outside_flight_table", k), 0)
    for t, tt in TERR.items():
        for k in ("lead", "side"):
            putn(name("LeadWindows", k, tt), LEAD, ("counts_windows", t, k), 0)
    for L in ("1000", "2000"):
        for k in at(LEAD, "drops", L):
            putn(name("LeadDrops", k, L), LEAD, ("drops", L, k), 0)
        for yk in ("HM-LL", "LM-LL"):
            for o in LEAD_OUT:
                putn(name("YardLead", yk.replace("-", ""), o, L), LEAD, ("yardstick", L, yk, o), DEC[o])
        for t, tt in TERR.items():
            for o in ("net_speed", "tb_rate"):
                putn(name("YardLeadMean", tt, o, L), LEAD, ("yardstick", L, "value_extra", t, o), DEC[o])
    for sub in ("all", "no2020", "dt_le2"):
        for t, tt in TERR.items():
            if sub != "all" and t != "high":
                continue
            for L in ("1000", "2000"):
                for kind in ("lead", "side"):
                    if sub != "all" and kind != "lead":
                        continue
                    base = (sub, t, L, kind)
                    for f in ("pilot_pair_days", "role_swap_windows_follower", "role_swap_windows_leader", "did_windows", "windows"):
                        putn(name("Swap", sub, kind, "N", f, tt, L), LEAD, base + ("counts", f), 0)
                    for est in ("role_swap", "did"):
                        for o in LEAD_OUT:
                            putn(name("Swap", sub, kind, est, o, tt, L), LEAD, base + (est, o), DEC[o])
                            node = at(LEAD, *base, est, o)
                            yard = at(LEAD, "yardstick", L, YARD_KEY.get(t, ""), o) if t in YARD_KEY else None
                            if node and yard and yard["band"][0] * yard["band"][1] > 0 and sub == "all" and kind == "lead":  # the contrast excludes 0
                                put(name("Swap", sub, kind, est, o, "OverContrast", tt, L), 100 * node["value"] / yard["value"], 0,
                                    f"computed: {LEAD}:{'/'.join(base + (est, o))}/value over {LEAD}:yardstick/{L}/{YARD_KEY[t]}/{o}/value, in percent")
                                far = max(abs(node["band"][0]), abs(node["band"][1]))
                                put(name("Swap", sub, kind, est, o, "FarEndOverContrast", tt, L), 100 * far / abs(yard["value"]), 0,
                                    f"computed: larger band end of {LEAD}:{'/'.join(base + (est, o))} over |{LEAD}:yardstick/{L}/{YARD_KEY[t]}/{o}/value|, in percent")
    # cells whose band excludes zero, recounted from the bands without the climb rate (both pilots of a pair share the thermal: not an outcome of the leader-follower contrast, 2026-12-13);
    # lead.json's own "excluding_zero" counts all 11 outcomes (66 cells) and is no longer quoted
    for key in at(LEAD, "excluding_zero"):
        sub, kind, est = key.split("/")
        n = k = 0
        for t, byL in J(LEAD)[sub].items():
            for L, bysrc in byL.items():
                cell = bysrc.get(kind)
                for o, qd in (cell[est].items() if cell else ()):
                    if o in LEAD_CELLS_SKIP or not np.all(np.isfinite(qd["band"])):
                        continue
                    n += 1
                    k += int(qd["band"][0] > 0 or qd["band"][1] < 0)
        key_c = f"computed: cells of {LEAD}:{key} without {'/'.join(LEAD_CELLS_SKIP)}"
        put(name("SwapCells", sub, kind, est, "cells"), n, 0, key_c)
        put(name("SwapCells", sub, kind, est, "exclude_zero"), k, 0, key_c)
        put(name("SwapCells", sub, kind, est, "ExpectedByNoise"), round(0.05 * n, 1), 1, key_c)


def landing_swap():
    for L in ("1000", "2000"):
        for t, tt in TERR.items():
            for f in ("windows", "valid_both", "pilot_pair_days"):
                putn(name("LandSwapN", f, tt, L), DLEAD, (L, t, f), 0)
            for f in ("landed_follower", "landed_leader"):
                putn(name("LandSwap", f, tt, L), DLEAD, (L, t, f), 1, scale=100)
            putn(name("LandSwap", "RoleSwap", tt, L), DLEAD, (L, t, "role_swap"), 1, scale=100)
            putn(name("LandSwap", "Raw", tt, L), DLEAD, (L, t, "raw"), 1, scale=100)


def alternation():
    if not (SRC / ALT).exists():
        print(f"warning: {ALT} missing (run role_alternation.py): no role-alternation macros")
        return
    for g in ("pooled", "lowland", "low", "high"):
        gg = {"pooled": "All", **TERR}.get(g, g)
        for f, dec, sc in (("lead_windows", 0, 1), ("n_runs", 0, 1), ("single_run_share", 0, 100), ("median_run_windows", 0, 1), ("mean_run_windows", 1, 1), ("n_pairs_of_windows_2000", 0, 1),
                           ("flip_2000", 0, 100), ("n_pairs_of_windows_adjacent", 0, 1), ("flip_adjacent", 0, 100), ("pairs_with_lead_windows", 0, 1), ("pairs_with_both_leaders", 0, 1)):
            putn(name("Role", f, gg), ALT, (g, f), dec, scale=sc)


def gate():
    for t in ("LL", "LM", "HM"):
        for sub in ("all", "dt_le2"):
            base = ("A", f"{t}/{sub}")
            for f, dec, sc in (("contact_pairs_all_intervals", 0, 1), ("intervals_all", 0, 1), ("pair_windows", 0, 1), ("clear_windows", 0, 1), ("pairs_with_clear", 0, 1), ("clear_median_c0", 2, 1),
                               ("follower_behind_share", 0, 100), ("clear_median_abs_delta_s", 0, 1), ("median_dist_m", 0, 1)):
                putn(name("Gate", sub, f, t), GATE, base + (f,), dec, scale=sc)
        for f in ("hotspots", "arrivals", "occupied", "empty", "mixed", "hotspot_days_with_arrival", "matched_sets", "arrivals_in_matched_sets", "hotspot_days_with_occupied", "hotspot_days_with_empty"):
            putn(name("Gate", f, t), GATE, ("B", t, f), 0)


# ------------------------------------------------------------------------------------------------------------------------------ v8 + v9: thermal
THERM = "v8_thermal/thermal.json"
DTHERM = "v9_decisive/decisive_thermal.json"


def thermal():
    for t in ("LL", "LM", "HM"):
        for f in ("arrivals", "occupied", "recent", "cold", "mixed", "arrivals_in_sets"):
            putn(name("ThermalAll", f, t), THERM, (t, "full", "counts_all", f), 0)
    sub_out = at(DTHERM, "params", "subsets")
    for t in ("HM", "LM"):
        for cl in ("occupied", "recent", "cold"):
            for f, dec, sc in (("arrivals", 0, 1), ("found", 1, 100), ("srch", 1, 100), ("land30", 1, 100), ("z_mean", 0, 1), ("z_median", 0, 1)):
                putn(name("ThermalClass", t, cl, f), DTHERM, (t, "full", "classes", cl, f), dec, scale=sc)
        for sub, outs in sub_out.items():
            base = (t, "full", "subsets", sub)
            putn(name("ThermalN", sub, "Arrivals", t), DTHERM, base + ("arrivals",), 0)
            for cl in ("occupied", "recent", "cold"):
                putn(name("ThermalN", sub, cl, t), DTHERM, base + ("per_class", cl), 0)
            for ct in ("oc", "or", "rc"):
                putn(name("ThermalN", sub, ct.upper(), "Sets", t), DTHERM, base + ("contrasts", ct, "sets"), 0)
                for o in outs:
                    node = at(DTHERM, *base, "contrasts", ct, o)
                    if node is None:
                        continue
                    for sch in ("mh", "arrival", "equal"):
                        putn(name("Thermal", t, sub, ct.upper(), o, sch.upper() if sch == "mh" else sch), DTHERM, base + ("contrasts", ct, o, sch), DEC[o])
                    if sub == "all":
                        for f, nf in (("mean_1", "MeanFirst"), ("mean_0", "MeanSecond"), ("sets", "Sets"), ("n_1", "NFirst"), ("n_0", "NSecond")):
                            putn(name("Thermal", t, sub, ct.upper(), o, nf), DTHERM, base + ("contrasts", ct, o, f), DEC[o] if f.startswith("mean") else 0)


# ------------------------------------------------------------------------------------------------------------------------------ v9: tallies
TALLY = "v9_decisive/decisive_tally.json"
FREEZE_DEC = "freeze/relief80_groups_decisive.json"


def tally():
    for src in ("v7", "lead"):
        for key, per in at(TALLY, src).items():
            for scope, node in (per.items() if src == "v7" else [("", per)]):
                parts = key.replace("/", "_")
                for f in ("cells", "degenerate", "hits_all", "hits_nondegenerate"):
                    putn(name("Tally", src, parts, scope, f), TALLY, (src, key) + ((scope,) if src == "v7" else ()) + (f,), 0)
                putn(name("Tally", src, parts, scope, "ExpectedByNoise"), TALLY, (src, key) + ((scope,) if src == "v7" else ()) + ("expected_by_noise_nondegenerate",), 1)


def old_design():
    """The November design (v1) on near misses and on real groups, HM, L = 1000 s, label read to 20 min (decisive.py t2, design 1 contained)."""
    for kind, kk in (("near_t20", "Near"), ("real_t20", "Real")):
        putn(name("Old", kk, "Gap", "HM", "OneZeroZeroZero"), FREEZE_DEC, ("t2", "1000", "high", "d1c", kind, "gap"), 3)


def build():
    MACROS.clear()
    for f in (clock, landing_and_search, lead, landing_swap, alternation, gate, thermal, tally, old_design):
        f()
    return MACROS


def render():
    lines = ["% story/groups_v2_numbers.tex: generated by analyses/motion/group/numbers_v2_tex.py from the frozen JSONs of analyses/motion/group/out/ (v7_clock, v8_lead, v8_thermal, v9_decisive, v2_gate, freeze). Do not edit by hand.",
             "% Three-factor pigeonhole bootstrap (pilot x day x take-off site), 1000 draws, 95% percentile bands. One macro per number; ...Lo / ...Hi are the band ends. Names: Gv + letters; terrains LL, LM, HM;",
             "% GA = group - alone, PA = near miss - alone, GP = group - near miss; landing, over-contrast and alternation numbers are percents or percentage points without the sign.",
             "% D = TauStar is the memory time tau* = 2285 s of the grouping; Nostr = the search cells without the straightness filter of the availability weights; MH = Mantel-Haenszel within hotspot x day.", ""]
    for nm, m in sorted(MACROS.items()):
        lines.append(f"\\newcommand{{\\{nm}}}{{{fmt(m['value'], m['dec'])}}} % {m['key']}")
    return "\n".join(lines) + "\n"


def main():
    build()
    OUT_TEX.write_text(render())
    print(f"{len(MACROS)} macros -> {OUT_TEX}")


if __name__ == "__main__":
    main()
