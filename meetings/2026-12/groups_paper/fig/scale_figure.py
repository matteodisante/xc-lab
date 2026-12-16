"""(2026-12-16, later: the fake row dropped from the slide; data() still reads it.) Scale figure of the groups deck (2026-12-16): group differences in physical units next to the terrain difference of the same quantity.

High mountains. Rows:
  terrain    lowland minus high mountains, all flights / all windows, no label (the scale; positive in every panel)
  November   G - A with the November (look-ahead) label
  real       G - A with the past-only label, D = 10 min, L = 2000 s (95% bands)
  fake       P - A with the past-only label: the "fake companion" of the known-null slide (another pilot passed the same points 20-60 min apart,
             pilot i alone), i.e. the place without company (95% bands)
Panels:
  persistence     alpha* at 1500 s. November: relief80_groups_equal.json via macro GrpEqGapPosTwoZeroZeroZeroHM (the November rule on today's flights);
                  real/fake: out/freeze/relief80_groups_v6_near.json 2000/high/600 GA/PA (A clean of near misses); terrain: decisive t5 contrast at 1500 s
  climbs per hour November: meetings/2026-11/group_story/tikz/phases_main_b.tex, high mountains, G - A +1.00 [0.89, 1.11] (November run and flights, 90% band);
                  real/fake: out/v7_clock/clock_past.json 2000/high/600 real/near w rate_climb; terrain: its yardstick HM-LL, sign flipped
  search -> climb share of searches entered from a glide that end in a climb, points. November: same table, +6.83 [5.75, 7.92]; real/fake/terrain as above (search_found)
The November clock values come from the November run (other flight set, 90% bands): drawn open and grey, as in the deck's footnote.

    common/memguard.sh 1 uv run python meetings/2026-12/groups_paper/fig/scale_figure.py
"""

import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import slide_figures_v2 as sf

ROOT = sf.ROOT
G = ROOT / "analyses" / "motion" / "group" / "out"
NOV_CLOCK = {"climbs": (1.00, 0.89, 1.11), "found": (6.83, 5.75, 7.92)}  # phases_main_b.tex, high mountains, G - A


def q(x, s=1.0):
    v, (a, b) = x["value"] * s, x["band"]
    return v, min(a, b) * s, max(a, b) * s


def macro(name):
    tex = (ROOT / "story" / "groups" / "groups_numbers.tex").read_text()
    get = lambda n: float(re.search(r"\\newcommand\{\\" + n + r"\}\{(?:\\ensuremath\{)?([-0-9.]+)", tex).group(1))
    return {"value": get(name), "band": [get(name + "Lo"), get(name + "Hi")]}


def data():
    near = json.loads((G / "freeze" / "relief80_groups_v6_near.json").read_text())["2000"]["high"]["600"]
    dec = json.loads((G / "freeze" / "relief80_groups_decisive.json").read_text())["t5"]["contrast"]["1500"]["LLminusHM"]
    clock = json.loads((G / "v7_clock" / "clock_past.json").read_text())
    assert clock["params"]["freeze"]
    clk = clock["2000"]
    a = lambda k: near[k]["alpha"]["key"]["flight"]["w"]["gap"]
    c = lambda k, name: clk["high"]["600"][k]["w"][name]["diff"]
    neg = lambda x: {"value": -x["value"], "band": [-x["band"][1], -x["band"][0]]}  # HM - LL -> LL - HM
    yard = clk["yardstick"]["HM-LL"]
    return {
        "alpha": {"terrain": q(dec), "nov": q(macro("GrpEqGapPosTwoZeroZeroZeroHM")), "real": q(a("GA")), "fake": q(a("PA"))},
        "climbs": {"terrain": q(neg(yard["rate_climb"])), "nov": NOV_CLOCK["climbs"], "real": q(c("real", "rate_climb")), "fake": q(c("near", "rate_climb"))},
        "found": {"terrain": q(neg(yard["search_found"]), 100), "nov": NOV_CLOCK["found"], "real": q(c("real", "search_found"), 100),
                  "fake": q(c("near", "search_found"), 100)},
    }


ROWS = ["terrain", "nov", "real"]
LABEL = {"terrain": "terrain", "nov": "November", "real": "new label", "fake": "new: fake"}
COL = {"terrain": "black", "nov": sf.OLD_LAB, "real": sf.NEW_LAB, "fake": sf.PA}
PANELS = [("alpha", "persistence", "\u0394\u03b1*, 25 min"), ("climbs", "climbs per hour", "\u0394 per hour"),
          ("found", "search \u2192 climb", "\u0394 points")]


def main():
    d = data()
    for k, rows in d.items():
        for r, (v, lo, hi) in rows.items():
            print(f"{k:7s} {r:8s} {v:+8.3f} [{lo:+8.3f}, {hi:+8.3f}]")
    with sf.fd.rc(sf.SIZE):
        fig, axes = plt.subplots(1, 3, figsize=(5.7, 1.85), sharey=True, gridspec_kw=dict(wspace=0.16))
        ys = {r: -i - (0.45 if i > 0 else 0) for i, r in enumerate(ROWS)}
        for ax, (key, title, unit) in zip(axes, PANELS):
            rows = d[key]
            t = rows["terrain"][0]
            ax.axvspan(-0.1 * t, 0.1 * t, color=sf.f2.GREY_BAND, zorder=0, lw=0)
            sf.frame(ax, (ys["real"] - 0.6, 0.6))
            ax.axhline(-0.72, color="#b0b0b0", lw=0.8, ls=(0, (3, 2)))
            for r in ROWS:
                v, lo, hi = rows[r]
                sf.dot(ax, ys[r], v, lo, hi, COL[r], "s" if r in ("terrain", "fake") else "o", filled=(r not in ("nov", "fake")))
            hi_all = max(rows[r][2] for r in ROWS)
            ax.set_xlim(-0.35 * t, 1.12 * hi_all)
            ax.set_title(title, fontweight="bold", loc="left", pad=3)
            ax.set_xlabel(unit, labelpad=1)
            ax.xaxis.set_major_locator(plt.MaxNLocator(3))
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        axes[0].set_yticks([ys[r] for r in ROWS])
        axes[0].set_yticklabels([LABEL[r] for r in ROWS])
        for tl, r in zip(axes[0].get_yticklabels(), ROWS):
            tl.set_color(COL[r])
        sf.fits(fig, "scale_slide", 0.62)


if __name__ == "__main__":
    main()
