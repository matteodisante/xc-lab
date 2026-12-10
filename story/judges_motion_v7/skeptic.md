# Skeptic referee, motion outline v9 (2026-12-10)

Scope: story/paper_motion_outline.tex (O, line numbers of the current file), numbers from story/motion_numbers.tex
(value [Lo, Hi], 95%), JSONs in analyses/motion/paper/out/freeze/, code in analyses/motion/{paper,decomposition}/.
Points settled in story/judges_motion_v6/ are not repeated unless the fix is missing or wrong.
Format: `section/line | question | answer found | fix`, most serious first. 13 OPEN, 3 ANSWERED.

1. **OPEN.** Abstract O 65, s:turns O 278-279, Take O 334, title note O 47 | Is the "reverse order of rates" of
   returned flights a terrain effect or a length effect? A returned flight needs at least one reversal to come home,
   so a short returned route gets a high rate per 100 km, and returned lowland flights are the shortest (median D at
   3 h 7.0 / 12.7 / 18.2 km). | At matched length the order goes away. relief80_wind_air.json
   `returned_ground_rates`, routes of 40-80 km: LL 4.42 [3.56, 5.41], LM 4.01 [3.76, 4.29], HM 4.01 [3.93, 4.09];
   calm days only 3.82 / 3.71 / 4.02. Not distinguishable. The headline 6.22 / 3.68 / 2.69 comes from pooling over
   length (HM all lengths 2.68 against 4.01 at 40-80 km). | Quote returned rates at matched length, or turn-backs per
   flight against route length. Drop "the reverse order of rates" from the abstract and the Takes, or write "pooled
   over length; at matched length (40-80 km) the returned rates are not distinguishable". Revisit the title note at
   O 47, which rests on this.

2. **OPEN.** s:split O 241-245, Discussion O 522-523, S:durations O 773-776 | Do the legs really have "exponential
   tails within each class where the tail is observed"? | The script's own criteria do not support it
   (relief80dep_referee_tails.json, referee_tails.py: RMS_OK = 0.15 in ln S, S_TAIL = 0.1). Open HM: the power law is
   kept on the data (rms 0.165 against exp 0.174, beta 0.48, so infinite mean) in 61% of draws. Returned LL: power law
   kept on the data (beta 0.81, 91% of draws), and the tail is observed (S_end 0.10). The exponential fails RMS_OK in
   all four HM cells (rms 0.17 open, 0.24 returned, 0.21 between, 0.28 all) and in LM between (0.16). "None of 9 heavy"
   comes from an asymmetric rule: power needs ≥95% of draws, while the exponential is the default. The fit is least
   squares on a binned Kaplan-Meier ln S, whose points are correlated; that is not a model test. | Write "no law fits
   the high-mountain leg tails; the power law is kept on the data in open HM (beta about 0.5) and returned LL". In the
   Discussion, keep "no Lévy tail in the clock" and drop "or in the classes whose leg tails are observed". If a test is
   kept, use a censored MLE with x_min and a likelihood-ratio (Vuong) test.

3. **OPEN.** Abstract O 58-59, 69-70; s:home O 365-367, Take O 383; M6 O 585-586 | Who is in α* at 2.6 h? A piece
   enters lag τ only if T ≥ τ/0.8. The ±0.25-decade slope window around 9350 s reaches 16 630 s, which needs gap-free
   pieces of about 5.8 h. | Flights at 9350 s (relief80dep_cohort_rho.json `headline/flights_at_lag`): HM returned
   17 758 of 40 936, HM open 3 189 of 16 344, LL open 1 625 of 11 218. Among HM flights that reach 9350 s, 63% are
   returned, against 43% overall. So "high-mountain flights as a whole" means the long ones. The 3 h cohort is in the
   freeze, but the outline quotes it only for open flights, and it moves the returned values a lot. α* at 2760 s: LL
   0.75 against 0.50, LM 0.73 against 0.61, HM 0.785 against 0.70. So the crossing times 46 / 62 / 92 min, and
   "latest in high mountains", mostly reflect how long returned flights last in each terrain. Those crossing times
   still have no band (v6 calibration #10 not applied). | Abstract: "high-mountain flights that last beyond about 3 h".
   Quote the returned α* of the 3 h cohort beside the headline, and give crossing times only from the cohort, with
   bands, or drop the times. In M6, state the window reach and the flights at each quoted lag.

4. **OPEN.** s:turns O 302-307, abstract O 63-64, Discussion O 541-544 | Is the air-frame lowland rate an artefact of
   the wind estimate? Two controls are run: random direction, and isotropic 1 m/s noise. Neither tests a bias in wind
   speed along the track, for example climb drift that includes the pilot's own downwind search. Subtracting too much
   wind along a downwind route moves each climb back upwind and can create 3 km reversals. | The data point that way.
   Open LL, 40-80 km (`controls`): calm class, ground 1.01 [0.51, 1.67] against air 1.56 [0.87, 2.33], so the
   correction alone adds about half. Above 4 m/s: ground 0.06, air 1.86, random direction 0.18. The air turn-backs
   come from the component of the correction along the track, which is exactly the component a speed bias would
   inflate. The noise control does not change HM (3.09 against 3.14) and raises LL 11-30%, so the noise argument
   holds only for zero-mean error. | Rerun with W scaled by 0.8 and 1.2, or check W against an independent source
   (reanalysis winds). Quote how far the LL air rate and the HM/LL ratio move. Until then, "about twice" stands only
   if the climb-drift wind is unbiased: say so.

5. **OPEN.** s:endless O 508-511, Take O 515-516, Discussion O 551 | "Lowland plausibly superdiffusive": in which
   frame? Over the ground, the drift makes it ballistic, trivially (O 513). In the air, the outline's own numbers put
   open LL reversals at 1.5-1.9 per 100 km, a spacing of about 55-65 km, well inside flight lengths. λ = 837 km is the
   ground spacing. | Unanswered. Item (i) says the legs were not measured in the air, yet the conclusion keeps the
   ground λ. | Write "over the ground ballistic by drift; in the air the lowland turns back about every 60 km, and its
   asymptote is as undecided as that of the mountains". Or drop the lowland hypothesis. Point 4 adds to the doubt.

6. **OPEN.** M turns O 615-617, s:turns O 267-282; full paper F 1122 | Every rate and ratio depends on W = 3 km and the
   120° threshold. The full paper says "the chord length and the threshold are varied in \ref{s:null}", but that
   section (F 1783-1792) has only the C1 null. Triangle courses turn by about 64-148° at their corners (interior
   angles of FAI triangles), which straddles 120°, and they are common among returned and closed flights. | A grid
   exists only in the old pipeline: unified/run_turnbacks.py, W ∈ {1.5, 3, 6} km × thr ∈ {90, 120, 150}°, counts only,
   not frozen. | Freeze the open and returned rates and the HM/LL ratio (ground and air) on that grid after the
   departure cut. Report the share of turn-backs at scored triangle corners (unified/relief80_course.py already finds
   turn points). Fix F 1122 or add the section.

7. **OPEN.** s:turns O 326-330, abstract O 66, Take O 333 | Does "along crest lines more often than chance" survive a
   null that keeps where pilots fly? | The null turns each route about its centroid and moves it to a random place in
   the mountain mask (relief80dep_crests.py:8, `pairing.null_route`). Pilots fly near take-offs, ridges and good
   relief, so 58.3% against 37.8% mixes "follows crests" with "flown where crests are dense". | Add a null that keeps
   the location: rotate about the centroid without moving it, or shift by at most a few km. Until then, write "more
   than routes placed at random in the high-mountain area".

8. **OPEN.** M hmm O 575-577 (full F 915-925), s:split O 237-240, abstract O 56-58 | The HMM features use windows
   counted in fixes (30 and 90), and it was refit on 1 Hz flights only. For 2-5 s loggers those windows are 2-5 times
   longer in time. Does the logger mix by terrain move the clock numbers (7.1 / 7.1 / 7.4 glides per hour, climb
   shares) and the 60 s order (LM 0.933 [0.931, 0.935] against HM 0.928 [0.927, 0.930], 0.005 apart)? | Unanswered:
   no stratification by logging interval in the paper or the freeze. | Repeat the clock quantities and α* at 60 s on
   1 Hz flights only, or set the windows in seconds. If LM and HM at 60 s then overlap, drop "already orders it at
   60 s" for LM against HM.

9. **OPEN.** M6 O 585-586, M memory O 607-608 | What is a piece, and how is it weighted? Outline M6 does not say. The
   full paper (F 852-853) defines it: a gap longer than max(4 s, 2 × interval) ends a piece. The MSD gives one weight
   per piece (aggregate.py docstring), while C(u) gives one weight per flight. Long lags need one gap-free stretch of
   τ/0.8, so they select on logger quality as well as duration. Gappy flights weigh more at short lags (1.5-2.2
   pieces per flight, e.g. 90 462 pieces for 40 936 HM returned flights). | Partly answered by the full paper. | Define
   a piece in M6. State the weighting. Check α* at 9350 s with one weight per flight, or bridge short gaps.

10. **OPEN.** O 313-314 (GapClosedByC/P, TODO-MACRO still there), O 462-465 and Table t:order (TermBreaksPlusFact*),
    O 291 (WindGroundFallLL "17-fold"), O 305 (WindRandomFallLL "7-fold"), O 429 and 442 (ReachRatioLLHM 2.4) | Do the
    claims built on band-less numbers hold? The ranks "2 the clock, 3 breaks and error" rest on HM 1000 s 0.041
    against 0.024 and LM 0.040 against 0.016, with no band on the second term. The factorization error alone reaches
    0.021, half the clock term. The fold changes are ratios of noisy rates: 1.01 [0.51, 1.67] / 0.06 [0.03, 0.10]
    allows about 5- to 55-fold, and the random-direction fall about 3- to 15-fold. | v6 #20 not applied; no band for the
    rest. | Freeze bands from the same draws for all of these. Until then: "about an order of magnitude", and "the clock
    term exceeds breaks plus error" only where their bands separate.

11. **OPEN.** s:pheno O 178-184, abstract | Why 60, 1000 and 9350 s? 9350 s is a grid point picked in
    paper/summary.py:37 (`LAGS_S`) with no stated reason, and the "2.6 h" verdict on HM rests on that single lag. |
    Unanswered. | Justify the lag (for example, the last lag where every all-flight curve keeps ≥1000 flights), or
    quote the lag where HM all flights cross ½ (`flight_below_half_lag` in the aggregator), with its band.

12. **OPEN.** s:fpt O 438-443, Take O 442-443 | "And sooner": the median among arrivals conditions on arriving (44%
    against 19% arrive). It compares two differently selected subsets. | Unanswered. | Quote the cumulative incidence at
    a fixed time (share reaching 50 km within 2.5 h, open LL against open HM) instead of conditional medians, or write
    "those that arrive do so sooner".

13. **OPEN.** s:pilots O 342-350 | The same-pilot comparison uses open flights only. Those are 17% of HM flights and
    89% of LL flights, a selected minority in the mountains. Does the contrast hold on all flights of the same
    pilots? | Unanswered. | Add the same-pilot ratio on all flights. It is also the quantity that point 1 makes
    length-sensitive, so match lengths there too.

14. **OPEN (minor).** S:thermals O 759-760, O 323-325, O 291-293 | One cell among many: "LM own below same day"
    (−2.3 [−3.7, −0.8]) is one of about four region cells; "only LL differs" in C1 is one of five cells; "LM rises"
    reads the windiest class with ≥30 flights (62 flights, 6.3 [4.7, 7.9]). | Not corrected for the number of cells. |
    Say how many cells were looked at, and call the LM thermal deficit "one cell of four, not replicated"; or apply
    Holm.

15. **OPEN (minor).** s:turns O 289-307 | The wind sample is open and returned flights of 40-80 km, selected by
    distance flown, an outcome. On windy days, an open lowland flight of 40-80 km is a short flight for that wind. The
    calm LL class has 85 flights (62 air turn-backs). | Unanswered. | Say so in M wind. Check the air ratio with a
    duration cohort instead of a length cohort.

16. **ANSWERED.** M boot O 674-675, state box O 87-88 | Are the bands clustered on calendar days, as stated, or on
    site-days or group blocks? | Under XC_FREEZE, the pigeonhole is pilot × calendar day (decomposition/twoway.py
    docstring; paper/bootstrap_audit.md: within 5% of the widest scheme). Years and device eras are not a cluster
    level. | None needed. Optionally, one line saying seasons are not resampled as blocks.

17. **ANSWERED.** O 160-169, S:between, S:uncut | Do the ρ cut-offs (0.2 / 0.8) and the 3 km departure decide the
    results? | The landing-distance variant leaves α* and the open measures within their bands, and moves only the
    returned and between rates (stated). The 3→10 km radius lowers open rates by a quarter to two fifths, and the
    order holds. | None, apart from point 1.

18. **ANSWERED.** S1 O 692-695 | Pooled against chained MSD. | They agree up to 2250-4150 s and diverge after, with
    pooled LL 1.151 at 9350 s; the chain is used. The chain still conditions on long flights; that is point 3, not
    the pooled problem.
