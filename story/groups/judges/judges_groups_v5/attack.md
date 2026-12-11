# Groups paper, adversarial final review (attack), 2026-12-10

Products: story/paper_groups_full.tex (F), paper_groups_prose.tex (P), paper_groups_outline.tex (O),
meetings/2026-12/groups_paper/groups_paper_slides.tex (S), story/tikz/groups_path.tex (path).
Line numbers are those of the files after commits 728b72c / 521c0fd. F, O and S were being edited while this review ran;
the content checked is unchanged, but a line may have shifted by a few.
Numbers come from the compiled PDFs and from the frozen JSONs (analyses/motion/group/out/freeze).

Counts: 6 high, 11 medium, 8 low.

## HIGH

**H1. The yardstick contradicts the message "large look-ahead effect vs. a past-only gap of a few hundredths".**
F:60, 305, 344-349, 446-449; O:82-91, 287, 341, 416; S:109, 150, 272, 297, 356-357; path:21, 24.
- Look-ahead effects: 1/6 (17%) and 1/13 (8%) of the relief contrast at 1000 s, described as "each a large share" (path box 4).
- Past-only upper band ends: 15-27% of the same contrast (F abstract). The high-mountain bound, 0.027, is 1/5 of the contrast.
  The low-mountain bound at D = 38.1 min, 0.073, is 1/2 of it (Table II).
- So the past-only design cannot exclude a company effect as large as the design-1 gain. Fig. 4 shows this: its grey strip
  (±0.027) contains both look-ahead points, +0.022 and −0.010.
- The bands also overlap at the same L:
  - design 1, +0.022 [0.011, 0.033], against past-only HM D = τ*, L = 2000 s: 0.007 [−0.004, 0.020];
  - design 2, −0.010 [−0.019, −0.002], against past-only, L = 4000 s: 0.008 [−0.009, 0.027].
- Under the paper's own rule, those pairs are "not distinguishable". "The choice of label moved the estimate more than company
  did" (F:69, 449; P:54, 322; O:91, 417; S closing frame) therefore claims a known size for company that the data only bound.
  Company is bounded at ≤ 0.020-0.036, which is as large as the spread between labels.
- The take-home slide (S:357) and the deck subtitle use the 2.6 h yardstick (3-6%) for the past-only bound. The look-ahead
  effects are sized at 1000 s. That is a cherry-picked yardstick.

Fix:
- Use one yardstick for both, at the same lag.
- Drop "large share" and "a few hundredths at most", or apply them to both.
- Replace the label-vs-company sentence with what the one-change test supports. For example: "selecting windows on the group
  lasting moved the gap by +0.014, a change as large as the 95% bound on any company effect".

**H2. The past-only design still selects eligibility on the future, at the flight level.** This contradicts Sec. II
(F:132-133, "the decision to keep the window depend[s] on the tracks up to t only") and checklist item 1 (F:490).
- (a) The ITT cache cuts windows only at start points labelled A or G in some run (itt_windows.py:4-7, label_at:89-100),
  where A means "S of a flight that has a group". A flight has a group only if it contains a contact that lasts ≥ τ*.
  So an alone window before the first group is eligible only because the pilot will later meet a lasting group.
  This is the "ever-exposed cohort" form of immortal time: the pilot cannot land before that group.
- (b) v4.paired_idx (v4.py:296-300) keeps only flights that have both a G_D and an A_D window. Whether a flight qualifies
  depends on windows after t. In high mountains at L = 2000 s with D = τ* this keeps 46 340 of the 168 725 G_D windows (27%)
  and 71 477 of the 136 086 A_D windows (52%) (v6_past.json counts).
- Neither condition is listed among the "two parts [that] still look ahead" (F:236-241) or in the Limits (F:478-485).
- The design-1 supplement shows that these flights differ: α*_A − α*_S runs from +0.043 to +0.101 (S5).

Fix (deciding test, Sonnet):
- Rerun v6_past (i) with A_D restricted to windows after the pilot's first contact (the condition is then in the past), and
  (ii) with no flight pairing, using flight-clustered weights only.
- If the gaps move by less than their bands, say so. Otherwise report it as a remaining look-ahead.
- In either case, add "no restriction to ever-exposed tracks, or to tracks with both labels" to checklist item 1.

**H3. The selection argument is misstated, both in general and for the survival rule.**
- F:136-137: "when S_t depends on Y_t the difference carries that dependence even if company changes nothing". This is
  incomplete. Bias needs S to depend on Y and on the label, or on a cause of the label (a collider); S = f(Y) alone does not
  bias the comparison. This is the mechanism of the cited Hernán 2004.
- F:439-442, O:406, P:107 and 316, O:169, S:534: "it can bias the gap only through an effect of company on how long a flight
  lasts after t". This is wrong. A cause of the label that also shortens or lengthens flights is enough: day strength, or
  open flights, which carry +3 [1, 5] pp more group hours. Remaining time is then a collider of that cause and of Y.
  Example: on weak days there are fewer groups, and the flights that survive are the straighter ones.
- Matching on elapsed time does not match remaining time. The rule drops about twice as many A as G start points
  (HM, L = 2000 s: 32.4% vs 17.0%; L = 4000 s: 51.4% vs 32.2%). The paper itself says that late flight time bends routes (F:188).

Fix:
- State the collider condition.
- Replace "only through" by "through company's effect on duration, or through any common cause of the label and of
  duration".
- Add one sensitivity, for example both labels restricted to start points with ≥ 2L remaining, or remaining time added to the
  weights, flagged as a look-ahead check.

**H4. Two standards of evidence, and an "either sign" claim that rests on one untested cell.**
F:284, 300-305, 451-461; O "Why the sign"; S:356; path:21 ("the sign follows the future the label reads").
- The design-2 loss excludes zero only at HM, L = 4000 s. Elsewhere its bands include zero:
  - L = 2000 s: −0.001 [−0.006, 0.005];
  - q = 0.2: −0.009 [−0.018, 0.001];
  - every low-mountain and lowland cell.
- The design-1 gain does not hold at L = 4000 s (+0.019 [−0.009, 0.045]) or in LM and LL.
- The release rule (F:262-263) would block both effects if they came from the past-only design, yet both are quoted as what
  "a study would report".
- "No test isolates" the design-2 loss (F:298-299). Its explanation also fails to distinguish design 2 from the past-only
  design: "71% of its group windows contain the end of their group" (F:452-455) holds as well for past-only G_D windows,
  which are also followed whatever happens.
- Only one sign, the gain, is shown to be manufactured, by the one-change test.

Fix:
- Base "can manufacture" on the one-change test.
- Call the design-2 loss "one cell, source not isolated".
- Soften "No fixed direction" and the path box to "the cohort argument does not fix the sign here".
- Better, a known-null test (Sonnet): run designs 1 and 2 on the time-shifted placebo contacts, where company is impossible.
  A design-1 gain there would make "manufacture" decisive for MEE.

**H5. The outline and deck overclaim on place, and part of that wording is in the prose abstract.**
O:89 ("Pilots at the same places 20-60 min apart gain as much: shared place explains it as well as company"), O:395;
S:152, 312 (frame title "Near misses gain as much as groups"), S:322; P:53 ("is matched by pilots at the same places").
- In α*, near misses match groups in 1 of the 6 supported cells only (D = 10 min, L = 1000 s). Elsewhere:
  - L = 2000 s: P−A −0.002 [−0.015, 0.011] against G−A +0.007;
  - L = 4000 s: G−P +0.013 against P−A +0.002.
- The pre-set rule as run returns verdict "company" (v6_near.json verdict/high: n_GP_gain 3, place 0).
- "Explains as well as" asserts an equality. The data only fail to exclude place.
- S:316 says "No cell excludes zero" right next to G−A +0.010 [0.005, 0.014], a band that does exclude zero.

Fix: use the wording of F (F:398, 471-472): "cannot separate company from shared place; place is not excluded". In S:316,
write "no G−P or P−A cell".

**H6. Causal verbs and certainty on an observational design.**
- "Company moves α* by a few hundredths at most": O:87, O:341, S:109 (deck subtitle), S:297, S:357.
- "company makes routes straighter": F:58, O:82, P:48. These are quoted as what the designs report, which is acceptable in F,
  but O:82 says the designs "find" it.
- This breaks the decisions file ("never company causes") and F's own Limits ("an association at time t"). A 95% band end is
  also not an "at most".

Fix: "Group and alone windows differ in α* by no more than ~0.02-0.04 (95% upper band ends)".

## MEDIUM

**M1. Weights read the future through the coarse route.**
- v6_past.route_at / past_straightness and v5.distance_at interpolate linearly in time between coarse points.
- The next coarse point is "the first fix ≥ 500 m from the last kept one" (run_turnbacks.py:179). In a climb, that point lies
  minutes after t.
- So distance from take-off and past straightness at t use the position at the end of the current climb. This contradicts
  "Every variable is known at t" (F:589).
- Fix: use the last coarse point at or before t, or the fix at t. Rerun the full weights.

**M2. The look-ahead of the contact rule is understated.**
- The text says 2 min (F:238-239, 480; v6_past docstring: "the only look-ahead left").
- The contact uses partner fixes within ±120 s, and gaps < 120 s are joined. An interval can therefore cover t because of a
  fix up to about 4 min later.
- "In glide" uses HMM states decoded on the whole track.
- Fix: state "≤ 4 min plus the phase decoding". Add a sensitivity requiring coverage of [t−D, t−4 min].

**M3. The near-miss label reads another pilot's future by up to 60 min.**
- Both orders are used (near_miss_contacts.py:6-8). Fig. 3b draws P as "same points 20-60 min later".
- The P label of pilot i at t then depends on where j is up to t + 60 min.
- Fix: disclose it. Add the r < 0 half (earlier passers only) as a strictly past-only P.

**M4. The yardstick does not match the gaps in lag or estimator.**
- The contrast is whole-flight α* at 1000 s from the motion paper.
- The gaps are window-chained MSD slopes read at 710, 1500 and 2760 s. "Close to the lags where the gaps are read" (F:217)
  is false for 2760 s, and the contrast grows with lag (0.134 → 0.640).
- Fix: compute the relief contrast of α*_A of the windows themselves at each key lag, in the same pipeline.

**M5. Distance from take-off is misread.**
- F:186-188 says "the bands overlap" when comparing the marginal medians.
- The paired difference G−A is −3.3 [−6.0, −1.7] km (v5_class.json 2000/high/dist_km/G-A), which excludes zero.
- Fix: report the difference.

**M6. The estimator is misdescribed (reproducibility).**
- M10 (F:614; O:490) says "the gap is taken flight by flight".
- v4.compare_alpha instead computes α* from pooled weighted chained-MSD sums of all G windows minus all A windows. "flight" in
  the JSON key and in the axis label "(flight, high mountains)" is the MSD object (route_clock / flight / route).
- Eq. 1 is written as a mean of per-window Y_t.
- Fix: describe the ratio-of-sums estimator. Rename the axis label.

**M7. The time-shifted placebo cannot test offsets of the size that matters.**
- Its band is [−0.028, 0.023], 3.5 times wider than the real one, and it is run in one terrain and one past.
- It cannot exclude an offset as large as the design-1 gain (0.022) or the HM bound (0.027).
- "Rules out large offsets" / "no large offset" (F:402, O:395, S:322) needs the number.
- Fix: write "excludes design offsets beyond about ±0.025 only".

**M8. "Small and positive on every terrain" (F:61, 324; O:84, 297; P:50, 240) holds only at L = 2000 s.**
- Table S1 has −0.004 (LM, 38.1 min, L = 1000 s), −0.002 and 0.000 at LM, L = 4000 s.
- All 18 LL and LM bands include zero.
- Fix: "point estimates at L = 2000 s are positive (0.003-0.008); no LL or LM band excludes zero".

**M9. Gaps in the checklist (Box 1, F:490-501) that limit its use in other studies.**
- Item 1: forbid restricting to ever-exposed tracks or to tracks with both labels (H2).
- Item 4: forbid smoothed or interpolated positions and states across t (M1, M2).
- Item 6: report the smallest offset the placebo can exclude (M7).
- Item 7: offset longer than any accepted contact, taken from the past side only (M3); say how to choose it for other taxa.
- Item 8: yardstick with the same estimator and lag (M4).

**M10. MEE fit: the one-change test has no difference band, and there is no known-null demonstration.**
- The contained windows are a subset of all windows, so +0.013 against −0.001 is not an independent comparison.
- Fix: report the band of (contained − all) within the same draws.
- See H4 for the placebo-contact run, which is the simulation-free known null that MEE referees will ask for.

**M11. Not yet submittable as compiled.**
- The red "[TODO: Matteo: confirm deposit and licence]" shows in the PDF (F:508).
- "[affiliation]" is still a placeholder.
- The yardstick and the methods depend on a companion paper listed "in preparation" (bib motion).
- Fix: resolve all three, or cite a preprint of the motion paper.

## LOW

- **L1.** "1/13" is computed from the rounded macro −0.010. The JSON value is −0.00976, which gives 0.134/0.00976 = 13.7,
  i.e. 1/14. More generally, \calc runs on rounded macros, and "3 times wider" is 3.47. Compute ratios in numbers_tex.py from
  the unrounded values.
- **L2.** P−A = +0.008 [0.000, 0.015] (F:413; S:316): the lower end is −0.0004. Printing "0.000" suggests the band touches or
  excludes zero. Print −0.000 or use 4 decimals.
- **L3.** The effective sample 2113 (F:308) is outside its own bootstrap band [210, 483] (median 345,
  v6_past.json ess_A_reweighted/flights). Report the band or explain it.
- **L4.** The hour covariate is the hour of the middle of the window, t + L/2 (v4.hour_of_day). It is deterministic and
  harmless, but M7 implies the hour at t.
- **L5.** The v6_past.py docstring (line 24) says "pigeonhole pilot x day". The JSON params say pilot, day, site. The
  docstring is stale.
- **L6.** F:288-289: the "29% stay in a group" figure is for design-2 windows at L = 4000 s, but it sits in the design-1
  paragraph, which quotes L = 2000 s.
- **L7.** Eq. 3 and "at most 11%" (F:351-353) assume |Δ| ≤ 0.027 at every lag from 1 to 46 min. The bound is a band end at the
  key lag only. Say "if the gap stays within the bound at all lags".
- **L8.** M12 does not state the distribution of the pigeonhole counts (Poisson(1)? multinomial?), so the bootstrap cannot be
  reproduced from the text.

## Macro provenance (spot-check, 25 macros): all match their JSON keys

- Eq. 0.022 [0.011, 0.033]; It(4000) −0.010 [−0.019, −0.002]; contained +0.013 [0.006, 0.020]; It(2000) −0.001.
- Past HM τ*/2000 0.007 [−0.004, 0.020]; past HM 20/2000 0.008 [0.002, 0.015]; past LM τ*/4000 0.006 [−0.057, 0.073].
- Near PA 0.008; near GP(4000) 0.013 [−0.003, 0.027]; placebo −0.001 [−0.028, 0.023].
- Drop A 32.4 (39421/121512); drop G 17.0 (34506/203256). The "A > G in every cell" claim holds in all 27 cells.
- Share contained 29; untouched 862 and 3 (share max 0.28%, so "at most 0.3%" is correct); agreement 66 and 100.
- Flights 6562; ESS 2113; Eq. paired flights 19774; flights with group time 25001.
- Memory gap 0.028 [0.016, 0.039]; turn-back ratio 0.938 [0.873, 0.991].
- Open-flight composition G−A 3; distance G 15.4 and A 18.8; near-miss verdict 3/6 company, 0 place.
- All 7 JSONs record factors pilot, day, site.

## Consistency across the four products

- Numbers, figure order (path, problem, design, ladder, bounds, near miss) and the 7-box diagram agree across F, O, P and S.
- The wording does not agree:
  - F says "not excluded"; O and S say "explains as well as" (H5).
  - O and S use "company moves" (H6).
  - S's take-home switches yardstick (H1).
