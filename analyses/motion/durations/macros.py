"""The macros and the table of the durations for the note, from out/full/durations.json (fit.py):
story/generated/durations_macros.tex (one \\newcommand per number, names of letters only, prefix du) and
story/generated/durations_table.tex.

    uv run python -m analyses.motion.durations.macros [--json PATH] [--out DIR]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analyses.motion.decomposition.macros import count, percent
from common.laws import FIVE

HERE = Path(__file__).parent
GENERATED = HERE.parent / "story" / "generated"
PHASE = {"glide": "Glide", "search": "Search", "climb": "Climb", "break": "Break"}
LABEL = {"glide": "glide", "search": "found search", "climb": "climb", "break": "break"}
FAMILY = {"exponential": "Exponential", "gamma": "Gamma", "weibull": "Weibull", "lognormal": "Lognormal", "lomax": "Lomax"}
WORD = {"exponential": "exponential", "gamma": "gamma", "weibull": "Weibull", "lognormal": "lognormal", "lomax": "Lomax"}
# the parameters of each family (common/laws.PARAM_NAMES order): macro tag and the word of the note
PARAM = {"exponential": (("Scale", "scale"),), "gamma": (("Shape", "shape"), ("Scale", "scale")),
         "weibull": (("Shape", "shape"), ("Scale", "scale")), "lognormal": (("Mu", "$\\mu$"), ("Sigma", "$\\sigma$")),
         "lomax": (("Tail", "tail exponent"), ("Scale", "scale"))}
ORDINAL = ("One", "Two")
INFINITY = "$\\infty$"  # a Lomax fit with no finite maximum is the exponential: tail exponent and scale are infinite
# his tail exponents mu of the survival, paragliders, in the paper (arXiv:2601.01293), as quoted in README_vilpellet.md
VILPELLET_MU = {"Glide": 3.93, "Search": 3.88, "Climb": 8.28}  # why: his transition is our glide; the same survival exponent as the Lomax tail exponent


def sig(x, digits=3):
    """x to `digits` significant digits, without exponent."""
    if x == 0:
        return "0"
    decimals = max(digits - 1 - int(np.floor(np.log10(abs(x)))), 0)
    return f"{x:,.{decimals}f}".replace(",", "\\,")


def est(m, name, value, band, fmt=sig):
    """name, nameLo and nameHi: an estimate and the ends of its 90% band."""
    m[name], m[name + "Lo"], m[name + "Hi"] = fmt(value), fmt(band[0]), fmt(band[1])


def seconds(x):
    return count(round(x))


def macros(r):
    m, pop = {}, r["population"]
    x0, x1 = (str(x) for x in r["params"]["x0"])
    m.update(Phases=count(pop["phases"]), Pieces=count(pop["pieces"]), Flights=count(pop["flights"]), Pilots=count(pop["pilots"]),
             Blocks=count(pop["blocks"]), Cells=count(pop["cells"]), NBoot=count(r["params"]["n_boot"]), Draws=count(3 * r["params"]["n_boot"]),
             XZero=x0, XZeroAlt=x1, TailPercent=count(100 * r["params"]["tail_p"]), HorizonPercent=count(100 * r["params"]["horizon_p"]),
             Exits=count(r["exits"]["count"]), ExitsMedian=seconds(r["exits"]["median"]),
             ExitsShare=percent(r["exits"]["count"] / sum(r["search_classes"].values())))
    for k, tag in (("found", "Found"), ("refound", "Refound"), ("failed", "Failed"), ("cut", "Cut"), ("unknown", "Unknown")):
        m[tag + "Searches"] = count(r["search_classes"][k])
    m.update(VilpelletMu=sig(VILPELLET_MU["Glide"]), OurMu=sig(r["phases"]["glide"]["fits"][x0]["laws"]["lomax"]["params"][0]))
    for name, tag in PHASE.items():
        d, fits = r["phases"][name], r["phases"][name]["fits"]
        main, alt = fits[x0], fits[x1]
        n = d["events"] + d["censored"]
        m.update({f"{tag}Total": count(n), f"{tag}Events": count(d["events"]), f"{tag}Censored": count(d["censored"]),
                  f"{tag}CensoredShare": percent(d["share_censored"], 1), f"{tag}EventsAbove": count(main["events"]),
                  f"{tag}CensoredAbove": count(main["censored"]), f"{tag}Horizon": seconds(d["horizon"]),
                  f"{tag}LawAic": WORD[main["best_aic"]], f"{tag}LawTail": WORD[main["best_tail"]],
                  f"{tag}Agree": "agree" if main["agree"] else "differ",
                  f"{tag}LawAicAlt": WORD[alt["best_aic"]], f"{tag}LawTailAlt": WORD[alt["best_tail"]],
                  f"{tag}Changes": "changes" if alt["best_aic"] != main["best_aic"] else "does not change"})
        est(m, f"{tag}Median", d["km"]["median"]["value"], d["km"]["median"]["band"], seconds)
        est(m, f"{tag}Mean", d["km"]["mean"]["value"], d["km"]["mean"]["band"], seconds)
        est(m, f"{tag}TailStart", d["km"]["xt"]["value"], d["km"]["xt"]["band"], seconds)
        for law, ftag in FAMILY.items():
            f = main["laws"][law]
            infinite = law == "lomax" and law in main["limit"]
            m[f"{tag}{ftag}Daic"] = count(round(f["daic"]))
            m[f"{tag}{ftag}Ltail"] = count(round(f["ltail"])).replace("-", "$-$")
            m[f"{tag}{ftag}Rank"] = str(f["ltail_rank"])
            for i, (ptag, _) in enumerate(PARAM[law]):
                if infinite:
                    m[f"{tag}{ftag}{ptag}"] = m[f"{tag}{ftag}{ptag}Lo"] = m[f"{tag}{ftag}{ptag}Hi"] = INFINITY
                else:
                    est(m, f"{tag}{ftag}{ptag}", f["params"][i], f["band"][i])
        m[f"{tag}LomaxFinite"] = "no" if "lomax" in main["limit"] else "yes"
        for suffix in ("", "Lo", "Hi"):
            m[f"{tag}Tail{suffix}"] = m[f"{tag}LomaxTail{suffix}"]
        best = FAMILY[main["best_aic"]]
        for i, (ptag, word) in enumerate(PARAM[main["best_aic"]]):
            for suffix in ("", "Lo", "Hi"):
                m[f"{tag}Best{ORDINAL[i]}{suffix}"] = m[f"{tag}{best}{ptag}{suffix}"]
            m[f"{tag}Best{ORDINAL[i]}Name"] = word
    return m


def table(r, m):
    """One row per phase: phases, share censored, the ΔAIC of the five laws, the l_tail rank of the law of lowest AIC, the
    Kaplan-Meier median and the mean restricted to the horizon."""
    x0 = str(r["params"]["x0"][0])
    rows = []
    for name, tag in PHASE.items():
        main = r["phases"][name]["fits"][x0]
        rank = main["laws"][main["best_aic"]]["ltail_rank"]
        rows.append(f"{LABEL[name]} & {m[f'{tag}Total']} & {m[f'{tag}CensoredShare']} & "
                    + " & ".join(m[f"{tag}{ftag}Daic"] for ftag in FAMILY.values())
                    + f" & {WORD[main['best_aic']]}, {rank} & {m[f'{tag}Median']} & {m[f'{tag}Mean']} ({m[f'{tag}Horizon']}) \\\\")
    return "\n".join([
        "\\begin{table}[H]", "\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\caption{Durations of the phases. $n$: phases of the kind, \\% of them cut by a gap (censored); a found search counts "
        "the found and refound searches as events, the failed and the cut as censored. $\\Delta$AIC: the AIC of each law minus the lowest "
        "(0 for the law of lowest AIC), on the phases above \\duXZero~s. Tail: the law of lowest AIC and its rank by $\\ell_\\mathrm{tail}$ "
        "(1: it has the highest). Median and mean (up to the horizon in brackets): Kaplan--Meier, in s.}",
        "\\label{tab:durations}",
        "\\begin{tabular}{lrrrrrrrrrr}", "\\toprule",
        "phase & $n$ & cens. & \\multicolumn{5}{c}{$\\Delta$AIC} & tail & median & mean (horizon) \\\\",
        " & & & exp. & gamma & Weibull & lognormal & Lomax & & & \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", type=Path, default=HERE / "out" / "full" / "durations.json")
    p.add_argument("--out", type=Path, default=GENERATED)
    args = p.parse_args()
    r = json.loads(args.json.read_text())
    m = macros(r)
    assert all(k.isalpha() for k in m), [k for k in m if not k.isalpha()]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "durations_macros.tex").write_text("".join(f"\\newcommand{{\\du{k}}}{{{v}}}\n" for k, v in sorted(m.items())))
    (args.out / "durations_table.tex").write_text(table(r, m))
    print(f"{len(m)} macros and the table in {args.out}")


if __name__ == "__main__":
    main()
