# Verifier report: story/paper_groups_outline.tex (v4)

## 1. Macro values against source JSON
- 285 macro names resolved from the outline (incl. Lo/Hi). 266 checked mechanically against the JSON key in the macro comment (value, Lo, Hi, sign, rounding, x100 for percents): 0 mismatches.
- 19 names have a derived source (comment says "/ 60", "sum of S,A,G", ...) and were recomputed by hand: all OK
  (CycleMinHM 487 s/60=8.1; SpacingH HM 6696/3600=1.86, LM 14919/3600=4.14; ShareHours 14.4/10.3/14.5; median G/A HM 46.9/26.6 min;
  ItShareLeaveG 1-0.294=71%; NFlightsAll 12575+19218+94719=126512; RateTbOpen 0.119/0.961/2.250; ClockWholeRatioGAClimb 1.092 [1.081,1.103]).
  "Name/NameLo/NameHi" are the macro definitions (\nm{#1}), not data.
- Cosmetic: ClsTbRatioClassOneLM prints Hi = 1.000 (true 0.99965, band does exclude 1 but looks touching); TbRatioWTwoHM Lo prints 1.000 (check true value if "same turn-backs" ever needs strictness).

## 2. Claims
OK:
- Lowland null at every L: bands [-0.005,0.004], [-0.002,0.004], [-0.003,0.004] all include 0; "at most +0.004 at 25 min" (Hi 0.004, L=2000, lag 1500 s) OK.
- LL room upper 0.111 > LM 0.094: "not excluded" OK (L=1000 upper 0.077 < 0.094, but text states L=2000 only).
- LM gains +0.008 [0.002,0.014], +0.011 [0.002,0.019]: bands exclude 0; L=4000 +0.007 [-0.008,0.021] includes 0 (text lists, does not claim excluded).
- LM TB ratios 0.685/0.785/0.873: all Hi < 1 (0.998 at L=4000). "an eighth to a third fewer" OK (12.7% to 31.5%). "a fifth less" at L=2000 (21.5%; dist 17.8%; class 13.6%) OK loosely.
- All nine class x L LM turn-back ratios < 1 (0.86,0.76,0.92 / 0.81,0.81,0.91 / 0.76,0.91,0.93): OK; range 0.76-0.93 correct.
- "At L=4000 both bands reach 1": dist [0.778,1.007], class [0.825,1.050]: OK.
- HM turn-backs "same": 1.020 [0.967,1.079], 1.035 [1.000,1.075], 1.048 [1.018,1.083]; the L=4000 excess explained by distance weights 1.008 [0.978,1.040]: OK (L=4000 band excludes 1 but text says so: "few percent more").
- LM heading memory: +0.024 [0.008,0.040], +0.031 [0.001,0.059]: excludes 0 OK. HM -0.015, -0.021 bands exclude 0 OK; +0.012 at 1 km OK.
- Clock ~2% faster: glides x1.019 [1.011,1.027], climbs x1.015 [1.006,1.022]; LL and LM ratios all contain 1 (checked 12 bands): OK.
- "Half of the alpha gain is composition" (LM): 0.011 -> 0.005 at L=2000 (58% removed); L=1000 0.008->0.003 (66%); L=4000 0.007->-0.001 (all). OK at L=2000, understated elsewhere.
- Between-class gain +0.018 [0.002,0.034] excludes 0; open 0.000, returned +0.002: OK.
- Distance: LM G-A 0.2 [-1.2,1.4] km no difference OK; HM G nearer (-3.5 [-4.2,-2.8]) OK; LL -11.0 [-15.6,-6.5] OK.
- Class and distance weights keep HM loss: -0.011 [-0.015,-0.006], -0.007 [-0.012,-0.003] OK.
- Contained design: +0.022 [0.016,0.028]; richer weights +0.026 (not smaller) OK; ITT kept inside +0.013 [0.009,0.016] vs all ITT -0.001 [-0.004,0.002] OK (selection explains 0.014 of 0.022; remaining 0.009 is the other window scheme).
- Staying-in-state shares: G 80/59/29 < A 89/79/63 ("group ends sooner") OK; 80% "most stay" and 71% "most left" OK.
- Cycle ~8 min on every terrain: 507/503/487 s OK. L=4000 s = 1.11 h < spacings 1.9 h (HM), 4.1 h (LM) OK.
- "ten times": 0.943-0.809 = 0.134; / 0.011 = 12, / 0.010 = 13, / 0.014 (raw LM) = 9.6; but / 0.018 (LM between-class) = 7.4. OK for pooled ITT gaps; loose for the class gap.
- delta=0.01 -> 10^0.01 = 1.023 = about 2% OK. HM -0.0098 -> 2.3% per decade OK.
- Share of room HM -0.062 = -0.0098/(1-0.842) OK.
- Share of flights with group time: HM 26.4% (quarter), LL 17.6%, LM 13.9% ("a sixth" is 16.7%; LM is nearer a seventh): OK loosely.
- 126512 - 126438 (sum of departure counts) = 74 flights: "a few dozen fewer" OK.
- Most group hours in HM (40235 vs 3590, 4025) OK. Before departure 0.012% and 0.016%: "0.01-0.02%" OK.
- Team proxy "without" keeps point estimates with wider bands (HM -0.010 -> -0.008, width .010 -> .012; LM 0.011 -> 0.011, width .017 -> .025), about half the flights (LM 964/2354 = 41%, HM 10673/22979 = 46% at L=2000): OK.
- Carry-over ESS "LL and LM under 350": max 335 (LM L=1000): OK.
- q=0.05 / 0.2 same signs: HM -0.011, -0.009 (bands exclude 0); LM +0.010 [0.000,0.019], +0.015; LL Hi 0.005: OK.
- Curve claims: HM L=4000 falls steadily to 46 min (-0.0020 at 1 min ... -0.0098 at 46 min, monotone after ~90 s): OK; "stays near zero for a few minutes": it is already -0.002 to -0.004 from the first lags: loose. LM "grows from about 5 min on": L=2000 grows from the start (0.0022 at 5 min -> 0.0112), L=4000 flat until ~12 min: loose.

WRONG or overstated:
1. W1 (abstract l.61 "negative in every opening class"; Sec. HM l.355 "The loss is in every class"; Take l.376 "inside every kind of flight"): point estimates are all negative (open -0.006, between -0.017, returned -0.009) but the open band is [-0.014, 0.003], which includes 0. Only between and returned exclude 0. Say "negative in every class, clear in two".
2. W2 (Sec. HM Q, l.337 "the gap is zero at short L"): HM L=1000 is +0.003 [0.001,0.005], band excludes 0 (small positive). L=2000 is -0.001 [-0.004,0.002]. Sec. itt l.263 lists +0.003 without comment. Use "near zero (+0.003 at 12 min)".
3. W3 (Sec. itt l.246-248: "L=1000 s spans one to two cycles", "L=4000 s spans about six cycles"): with the 8.1 min cycle, L=1000 s is 2.1 cycles and L=4000 s is 8.2 cycles. "About six" and "one to two" fit the key lags (710 s = 1.5; 2760 s = 5.7), not L. Reword to "the key lag".
4. W4 (soft, Sec. pops l.181-183 and Sec. HM l.357): "HM group time sits on open flights about as often as alone time": hour shares 14 [13,15] vs 11 [10,12] (bands do not overlap) and windows 11.6 [10.4,13.0] vs 9.9 [8.8,11.2] (17% relative). The paired difference is not a macro; "about as often" is not supported by the first pair. Add a G-A macro for HM or soften.

## 3. Typed numbers that should be macros (line numbers of the .tex)
- l.59 and l.375: "2\%" faster clock (from ClockIttRatioWGlide/Climb 1.019/1.015).
- l.93: "$\delta=0.01$ ... about 2\%" (illustration, derived 10^0.01); l.364: "about 2\% per decade of lag" (from the HM gap -0.0098: should be a macro, 2.3%).
- l.284 and l.381: "$\pm0.01$" (max |gap| 0.011 / 0.010 / raw 0.014).
- l.167-168: "$\tau^*=38.1$~min" and "10\%"; l.419: "$\tau^*=38.1$~min", "q=0.1" (result of the null, not a design constant).
- l.385: "corridor of 1--3~km" (motion paper number).
- l.303: "17--33~min" (derived from L=1000 and 2000 s).
- l.502: "under 350" (ESS of LL, LM: 276, 88, 335, 92).
- l.285 and l.62: "ten times" (words; derived from 0.134 / gap).
- Parameters kept as typed (design constants, fine): 2 min, 500 m, 300 m, 45 deg, 120 s, 300 s, 1000/2000/4000 s, 0.8L, 1000 draws, 95%, 80%, 0.2/0.8 opening, 3 km, 120 deg, 1 h, q = 0.05 and 0.2, 17, ... lag labels (12, 25, 46 min; 5 min; 1, 3, 10 km).
- Date l.41 "2026-12-10" fine.

## 4. Tests
`uv run pytest -q analyses/motion/group/test_numbers_tex.py analyses/motion/group/test_groups_v5.py` through memguard: 15 passed, 10 skipped (the skips are the tests needing the ITT chunk caches on SSD_DISANTE: "v5 JSON or caches not built", "team_proxy_itt.json or caches not built"). v4 suite not run. The tests that cover the numbers in the outline against the JSON passed; the cache-dependent recomputations did not run.
