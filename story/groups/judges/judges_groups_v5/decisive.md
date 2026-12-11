# Decisive tests for the groups paper (answer to attack.md: H1, H2, H4, M2, M3, yardstick), 2026-12-11

Code: `analyses/motion/group/decisive.py` (+ `test_groups_decisive.py`, macros in `numbers_tex.decisive()`), landed in baa9414 (cherry-pick of b7930fa).
Run: `XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 4.5 uv run python -m analyses.motion.group.decisive` (15 min, 1.8 GB peak), log `out/freeze/logs/decisive.log`.
Output: `out/freeze/relief80_groups_decisive.json` (new file; stamped, factors pilot x day x site, 1000 draws, 95% band, git_dirty false) and `..._decisive_draws.npz` (gap draws of every cell, so differences are on the same draws).
Macros: `story/groups_numbers.tex`, prefixes `GrpDecPast*`, `GrpDecKnownNull*`, `GrpDecDesignOne*`, `GrpDecDiff*`, `GrpDecNear*`, `GrpReliefContrast*`, `GrpDec*OverContrast*` (2469 new macros, nothing else changed).
Checks in the tests: the recomputed frozen estimate (ref), design 2, the contained bridge and design 1 equal the frozen JSONs (value and band to 1e-12; design 1 point to 1e-9); `near_all` PA/GP at L = 2000 equal the frozen v6_near cells.
All gaps are alpha*_G - alpha*_A of the flight object at the reading lag (710, 1500, 2760 s for L = 1000, 2000, 4000), weights as in the paper. "excl 0" = the 95% band excludes 0.

## T1 (H2): the past-only gap without the eligibility conditions. HM, past D in min.

| L (s) | D | frozen (paired) | no pairing | A after first contact, no pairing |
|---|---|---|---|---|
| 1000 | 10 | +0.007 [+0.003, +0.011] | +0.005 [+0.001, +0.009] | +0.006 [+0.002, +0.010] |
| 1000 | 20 | +0.005 [+0.001, +0.009] | +0.002 [-0.002, +0.007] | +0.002 [-0.004, +0.008] |
| 1000 | 38.1 | +0.004 [-0.004, +0.011] | +0.003 [-0.003, +0.009] | +0.003 [-0.005, +0.012] |
| 2000 | 10 | +0.006 [-0.001, +0.014] | +0.001 [-0.007, +0.010] | +0.001 [-0.008, +0.011] |
| 2000 | 20 | +0.008 [+0.002, +0.015] | +0.002 [-0.004, +0.010] | +0.002 [-0.006, +0.012] |
| 2000 | 38.1 | +0.007 [-0.004, +0.020] | +0.006 [-0.003, +0.015] | +0.007 [-0.003, +0.020] |
| 4000 | 10 | +0.008 [+0.001, +0.017] | +0.000 [-0.008, +0.011] | -0.001 [-0.010, +0.011] |
| 4000 | 20 | +0.010 [-0.001, +0.020] | +0.002 [-0.007, +0.013] | +0.003 [-0.008, +0.014] |
| 4000 | 38.1 | +0.008 [-0.009, +0.027] | +0.005 [-0.008, +0.019] | +0.006 [-0.012, +0.026] |

Low mountains D = 38.1: L = 1000 -0.004 [-0.030, +0.022] -> -0.000 [-0.015, +0.014]; L = 2000 +0.004 [-0.033, +0.036] -> +0.004 [-0.017, +0.022]; L = 4000 +0.006 [-0.057, +0.073] -> +0.007 [-0.023, +0.038] (afc: +0.002 [-0.030, +0.035]). Lowland: all cells include 0 in all variants.
Verdict: the eligibility conditions (flights with both labels) were not hiding a gap. Dropping them moves the HM point at D = 10 and 20 min from +0.005..+0.010 down to 0.000..+0.002 (every HM band then includes 0 except L = 1000, D = 10), and at D = 38.1 by at most 0.003; upper band ends never rise (HM D = 38.1: 0.015 / 0.019 vs 0.020 / 0.027 at L = 2000 / 4000; LM L = 4000: 0.038 vs 0.073). Conditioning both labels on a past contact (afc) gives the same as no pairing. The text should say that pairing is dropped in the checklist and that the 0.027 and 0.073 bounds are conservative; the remaining look-ahead of the label is only the 4 min of T4.

## T2 (H4): look-ahead designs on contacts where company is impossible. HM (the cells with support), 95% band.

Frames: real = raw pair intervals of the identification; plc = time-shifted null pairs (placebo_contacts.py); near = same place, 20-60 min apart (near_miss_contacts.py). "Lasting" = interval of at least tau; tau* = 38.1 min or 20 min (20 min has the power). Placebo and near windows are alone for all of [t, t + L] in reality (stretch A at t, no real contact of any duration in the window). Design 1 = the contained bridge of v4 test 1 (a window is kept only while the contact lasts) on the ITT windows, position x hour weights; design 2 = label by the lasting contact that holds t.

| design, L | real, tau* | placebo, tau* | near-miss, tau* | real, 20 min | placebo, 20 min | near-miss, 20 min |
|---|---|---|---|---|---|---|
| 1 (contained), 1000 | +0.010 [+0.005, +0.013] | +0.025 [-0.027, +0.074] (145 fl) | +0.033 [+0.016, +0.051] (778 fl) | +0.012 [+0.007, +0.015] | +0.032 [+0.006, +0.056] (611 fl) | +0.030 [+0.020, +0.041] (2892 fl) |
| 1 (contained), 2000 | +0.013 [+0.007, +0.020] | no estimate (33 fl) | +0.015 [-0.027, +0.070] (210 fl) | +0.014 [+0.006, +0.023] | no estimate (37 fl) | +0.032 [-0.025, +0.098] (243 fl) |
| 2, 1000 | +0.004 [-0.001, +0.008] | +0.025 [-0.015, +0.057] (210 fl) | +0.022 [+0.008, +0.037] (1129 fl) | +0.005 [+0.001, +0.008] | +0.017 [+0.001, +0.032] (1105 fl) | +0.016 [+0.007, +0.023] (4451 fl) |
| 2, 2000 | +0.001 [-0.005, +0.007] | no estimate (86 fl) | +0.012 [-0.014, +0.041] (517 fl) | -0.001 [-0.008, +0.008] | +0.016 [-0.024, +0.052] (503 fl) | +0.014 [-0.002, +0.030] (2342 fl) |
| 2, 4000 | -0.010 [-0.019, -0.002] | no estimate (26 fl) | +0.002 [-0.058, +0.084] (164 fl) | -0.010 [-0.020, +0.001] | -0.028 [-0.144, +0.067] (150 fl) | -0.003 [-0.039, +0.027] (824 fl) |

(frozen pipeline check, HM: design 2 with the old label -0.001 at L = 2000, +0.003 at L = 1000; contained bridge +0.013 at L = 2000, +0.009 at L = 1000.) Low mountains and lowland: no placebo or near cell with 100 flights, nothing to read.
Verdicts, one line each:
- Design 1 gain at L = 1000 (HM): manufactured by the label. Where company is impossible, the same window rule gives +0.030 [+0.020, +0.041] (near-miss, 20 min) and +0.033 [+0.016, +0.051] (near-miss, tau*), at least 2.5 times the real +0.010..+0.012; the placebo (random shifts) agrees in sign with wide bands.
- Design 1 at L = 2000: not decided (placebo has 33-37 flights; near-miss bands -0.027..+0.098 contain both 0 and the real +0.013); the one-change test of the paper stays the only evidence there.
- Design 2 gain at L = 1000: also manufactured (near-miss +0.022 [+0.008, +0.037], +0.016 [+0.007, +0.023] against real +0.004, +0.005). At L = 2000 near-miss 20 min +0.014 [-0.002, +0.030] is borderline.
- Design 2 loss at L = 4000 (the one cell): cannot be tested. Lasting placebo or near-miss contacts of 4000 s are too rare (26-824 flights), bands +-0.03 to +-0.1 contain 0 and -0.010. The loss stays "one cell, source not isolated".
- Caveat for the text: contacts of the near-miss frame pass the same alignment rule, so the windows follow a corridor; the manufactured gain is the label plus the corridor, not company, which is what "company impossible" means here.

## T3 (H1): look-ahead minus past-only on the same draws (same Dm, same pilots, days, sites). Value [95% band].

Design 1 here = windows cut inside stretches, position weights (the frozen EqGapPos point: +0.014 [+0.006, +0.022] at L = 1000, +0.022 [+0.011, +0.032] at L = 2000 in HM). Past-only = frozen paired estimate, same L.

| terrain, L | design | minus past D = 10 | minus past D = 20 | minus past D = 38.1 |
|---|---|---|---|---|
| HM, 1000 | 1 | +0.007 [-0.001, +0.015] | +0.009 [+0.000, +0.018] excl 0 | +0.011 [-0.000, +0.022] |
| HM, 1000 | 2 | -0.004 [-0.009, +0.000] | -0.002 [-0.008, +0.002] | -0.001 [-0.009, +0.007] |
| HM, 2000 | 1 | +0.016 [+0.003, +0.028] excl 0 | +0.014 [+0.002, +0.024] excl 0 | +0.015 [+0.000, +0.028] excl 0 |
| HM, 2000 | 2 | -0.007 [-0.015, -0.000] excl 0 | -0.009 [-0.017, -0.002] excl 0 | -0.008 [-0.021, +0.003] |
| HM, 4000 | 2 | -0.018 [-0.027, -0.011] excl 0 | -0.020 [-0.031, -0.009] excl 0 | -0.018 [-0.036, -0.001] excl 0 |
| LM, 2000 | 1 | +0.018 [-0.010, +0.052] | +0.020 [-0.009, +0.055] | +0.019 [-0.020, +0.069] |
| LM, 1000 / 2000 / 4000 | 2 | +0.003..+0.012 (all bands include 0) | | |
| lowland, any L | 1, 2 | all bands include 0 | | |

Against the no-pairing past-only estimate the HM differences are the same or larger (design 1, L = 2000: +0.022 [+0.006, +0.035]; design 2, L = 4000: -0.010 [-0.020, -0.003], -0.015 [-0.029, -0.002]).
Verdict: in high mountains the two look-ahead estimates differ from the past-only one beyond sampling, in the signs they were quoted (design 1 +0.014..+0.016 above it at L = 2000; design 2 -0.007..-0.009 below it at L = 2000 and -0.018..-0.020 at L = 4000); the paired differences exclude 0 in 9 of the 15 HM cells (design 1: 4 of 6, design 2: 5 of 9; the band ends of D = 38.1 at L = 1000 and 2000 touch 0). Overlap of the separate bands (attack H1) is therefore not the test; the paired difference is, and it excludes 0 in HM. In low mountains and lowland nothing is distinguishable. Design 2 and the past-only design use different samples, so this is a difference of designs plus samples (the one-change test is still the clean part).

## T4 (M2, M3): look-ahead of the contacts and of the near-miss label

Contact rule, maximum look-ahead (methods/group-identification/contacts.py):
- `contacts.py:88` lags = -120..+120 s (delta = 120) and `:94` `tj = ti + lags`: the contact at t compares the pilot with the partner's position up to t + 120 s; `:129` `a = np.union1d(ti, tj)` puts the instants of both pilots in the contact set, so the interval of one pilot at t can come from a match whose other member is 120 s later.
- `contacts.py:116-119` `runs_of`: gaps shorter than gap = 120 s are joined (gaps up to 115 s on the 5 s grid), so t can lie inside a joined gap that closes with a contact instant up to 115 s later, itself decided with fixes up to 120 s later: at most ~235 s, i.e. 4 min (not 2). `grid.py:105-106` interpolates between fixes up to h_max = 10 s apart: <= 10 s more.
- `contacts.py:99-100` the heading rule applies when both are in glide; the glide state is Vilpellet's phase decoding (`grid.py:77`, `:130`) on the whole track, so it is not past-only either.
- `contacts.py:146` the interval is cut at the landing (future), which matters only at the end of a flight.
Sensitivity (`lag240` in the JSON: both labels read 240 s before t, windows unchanged): HM D = 38.1 L = 1000 / 2000 / 4000: +0.004 [-0.004, +0.013] / +0.008 [-0.004, +0.020] / +0.007 [-0.010, +0.027] against +0.004 / +0.007 / +0.008; D = 10, 20: unchanged to 0.001. Verdict: the 4 min are immaterial; say "at most 4 min plus the phase decoding".

Near-miss label from the past only (rows of near_miss_contacts where the other pilot passed 20-60 min EARLIER: the second row of each interval pair, 1.71 M of 3.50 M intervals). HM, L = 2000, alpha* (D in min; GP = G - P, PA = P - A, GA = G - A):

| D | label | GA | PA | GP |
|---|---|---|---|---|
| 10 | all offsets (frozen, recomputed) | +0.007 [-0.001, +0.015] | -0.002 [-0.015, +0.011] (6554 fl) | +0.005 [-0.003, +0.016] (11629 fl) |
| 10 | other pilot earlier only | +0.012 [+0.005, +0.019] | +0.003 [-0.010, +0.018] (4744 fl) | +0.003 [-0.008, +0.018] (7340 fl) |
| 20 | all offsets | +0.008 [-0.002, +0.017] | -0.002 [-0.037, +0.028] (1429 fl) | +0.008 [-0.010, +0.025] (3491 fl) |
| 20 | other pilot earlier only | +0.014 [+0.006, +0.022] | +0.001 [-0.045, +0.045] (898 fl) | +0.012 [-0.019, +0.042] (1885 fl) |

GA rises because A keeps the windows that only a LATER passer touched. (Low mountains: 143-230 flights in PA, bands +-0.2: nothing to read.) Cost: the past-only label needed only the parity of the cached rows, no recomputation (the run is 15 min in all).
Verdict: with a strictly past-only near-miss label the conclusion is the same: no GP and no PA cell excludes 0 (P is neither different from A nor from G), so place cannot be separated from company; "explains as well as" is still not supported, and "company is a lead" is not supported either.

## T5 (yardstick): the relief contrast at the reading lag

alpha* of all flights (motion freeze, `relief80dep_summary.json`, 95% three-factor band; the contrast band combines the two terrain bands as independent, an approximation since they share pilots and days).

| lag (s) | read for | LL - HM | LL - LM |
|---|---|---|---|
| 710 | L = 1000 | 0.115 [0.101, 0.135] | 0.083 [0.066, 0.101] |
| 1000 | the paper's yardstick | 0.133 [0.117, 0.154] | 0.091 [0.071, 0.111] |
| 1500 | L = 2000 | 0.175 [0.154, 0.198] | 0.108 [0.084, 0.134] |
| 2760 | L = 4000 | 0.261 [0.229, 0.295] | 0.158 [0.114, 0.209] |

Ratios at the SAME lag (percent of the LL - HM contrast), HM terrain:

| L | past-only upper end D = 10 / 20 / 38.1 | design 1 point | design 2 point | past-only upper end of D = 38.1 at the 1000 s yardstick |
|---|---|---|---|---|
| 1000 | 9 / 8 / 10 | 12 (+0.014) | 3 (+0.003) | 8 |
| 2000 | 8 / 9 / 11 | 13 (+0.022) | 0 (-0.001) | 15 |
| 4000 | 6 / 8 / 10 | | 4 (-0.010) | 20 |

Low mountains, D = 38.1, against the LL - LM contrast at the same lag: past-only upper end 27 / 33 / 46 % at L = 1000 / 2000 / 4000 (frozen paired bound; 19 / 20 / 28 % of LL - HM); the no-pairing variant has 0.014, 0.022, 0.038 over 0.083, 0.108, 0.158 = 17 / 20 / 24 %.
Verdict: at the same lag the HM past-only bound (10-11%) is as large as the design-1 gain (12-13%) and larger than the design-2 loss (0-4%); the "large look-ahead share against a small past-only bound" came from dividing the look-ahead points at 1000 s and the bounds at 2.6 h (the contrast grows 0.115 -> 0.261 with lag). The paper needs one yardstick at the reading lag; "1/6 and 1/13" and "3-6%" must be replaced by the same-lag ratios above (macros `GrpDecAbsOverContrast*`, `GrpDecPastUpperOverContrast*`, `GrpReliefContrastAtReadLag*`).

## Decision (2026-12-11 night) — supersedes story/judges_groups_v4/decisions_threefactor.md where they differ
- Message: a group label that reads the future manufactures a company gain: on near-miss contacts (company impossible)
  look-ahead design 1 finds +0.030 [+0.020, +0.041] in α* at L = 1000 s, about three times its estimate for real groups;
  design 2 +0.022 [+0.008, +0.037] vs real +0.004. On the same draws, switching from a look-ahead to the past-only label
  moves the high-mountain estimate by 0.01-0.02 (paired bands exclude 0 in 9 of 15 cells). Labelled from the past only,
  with every flight kept (no pairing), company leaves no detectable change in how soaring flights spread, except one
  cell (HM, L = 1000 s, 10-min past, +0.005 [+0.001, +0.009]); upper band ends ≈ 10% of the relief contrast at the
  same lag. Place and company stay unseparated (past-only near-miss label: GP and PA include 0).
- Headline estimator: past-only, no pairing (all flights). Paired estimator → SI as a conservative variant.
- Yardstick: the relief contrast at the same reading lag (GrpReliefContrastAtReadLag*), never 1000 s vs 2.6 h.
- Design 2's loss (L = 4000) is reported as a look-ahead estimate that the placebo cannot test (low support).
- Limits: contact detection looks ~4 min ahead; glide state from whole-track phase decoding — both minutes, ≪ D.
- Title kept: "Group labels that read the future can manufacture group effects in movement tracks".
