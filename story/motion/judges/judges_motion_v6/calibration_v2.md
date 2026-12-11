# Claim calibration v2, motion outline + full paper (2026-12-10, Opus auditor)

Scope: text changed since 1789b3b (`git diff 1789b3b HEAD`). Line numbers refer to HEAD 1297deb:
F = story/paper_motion_full.tex, O = story/paper_motion_outline.tex. Numbers are macros of story/motion_numbers.tex
(value [Lo, Hi], 95%). Format: lines | verdict | numbers | corrected wording.

Fixes of calibration.md (v1): 1, 4-10, 12-15, 18-22 and most of 23 survived. Back in the text: v1-2 (O 373),
v1-11 (O 327, F 803, F 1414), v1-16 (F 872), v1-17 (F 56, F 225, O 51, O 180, O 184). v1-3 half: the corridor-keeping
thermal null was dropped in 00cacf2 for lack of a frozen source, and "most of these sources recur" now rests on the
rotated null (item 4).

1. F 51, O 47, O 326 | OVERSTATED (scope) | "Most of this order comes from the share of flights that come home" follows
   the 1 min and 20 min statements, but it holds only at long lags. 60 s: open 0.956 / 0.942 / 0.928
   (AlphaOpenSixZero*) against all 0.954 / 0.933 / 0.928, so the gap is all inside open flights. 1000 s: open
   LL-HM gap 0.099 (0.949 against 0.850) of a pooled 0.134 (AlphaFlightOneZeroZeroZero*), three quarters inside open
   flights. 9350 s: open gap 0.14 (0.981 [0.977,0.984] against 0.843 [0.827,0.856]) of a pooled 0.64 (0.975 against
   0.335) | "At 2.6 h most of this gap comes from the share of flights that come home: open flights alone differ by
   0.14, all flights by 0.64. Up to twenty minutes the order is nearly the same within open flights."

2. F 41, O 34 (title) | OVERSTATED (scope) | Holds for all flights and for open flights on both mountain classes:
   turn-backs LL 0.44 [0.36,0.54], LM 2.71 [2.55,2.89], HM 3.10 [3.00,3.21] (RateTbAll*); alpha* at 9350 s 0.975 /
   0.656 / 0.335; open rates 0.12 / 0.96 / 2.25, open alpha* 0.981 / 0.930 / 0.843. Reversed within returned flights:
   rates 6.22 [5.42,7.12] / 3.68 [3.44,3.94] / 2.69 [2.60,2.78] (RateTbRet*; same order under the landing-distance
   rule, 6.51 / 4.31 / 3.15, RateTbAbsRet*), and they spread more in the mountains (alpha* at 2760 s 0.50 [0.41,0.58] /
   0.61 [0.58,0.63] / 0.70 [0.69,0.71]; median net displacement at 3 h 7.0 / 12.7 / 18.2 km). Between flights: rates
   4.14 [3.41,5.13] / 4.72 / 4.28, not distinguishable | Title: "Taken together, soaring flights turn back more often
   and spread less over mountains than over lowland". Abstract, one added sentence: "Flights that come home show the
   reverse order."

3. F 369-370 (caption f:rates) | OVERSTATED | "an order of magnitude more often ... wherever the flight comes from": by
   the relief under the route 0.39 [0.26,0.55] / 0.48 [0.39,0.58] against 2.62 [2.47,2.77] / 3.12 [3.02,3.23], 5 to 8
   fold (RateRelief*); open flights 8 and 19 fold; returned flights reversed (item 2) | "Open mountain routes turn back
   8 to 19 times as often as open lowland routes, and over mountain relief the rate is 5 to 8 times that over plains
   and hills, whatever class the flight belongs to."

4. F 59-60, O 57-58, O 373-374, F 578-579, F 781-784 | UNSUPPORTED | Abstract "climbs where other pilots of the same
   day climb" and "so most of these sources recur from day to day". Return climbs within 500 m: own 17.3 [16.6,18.0]%,
   same day 17.5 [16.9,18.1]%, other days 14.5 [14.0,15.0]%, rotated 3.0 [2.8,3.2]% (Thermal*Alps). Only a sixth of the
   climbs match. The rotated null leaves the corridor, and no frozen null keeps it (the detector-null share, 8.3
   [7.9,8.7]% in v1, was dropped in 00cacf2), so fixed sources and the density of climbs along a 2 km corridor are not
   separated. Discussion 781-783 states valley and slope winds as the mechanism, while F 582 calls them untested |
   Abstract: "in the Alps half of the way back lies within 1 km of the way out, and about a sixth of its climbs lie
   within 500 m of a climb of the way out, as often as near climbs of other pilots that day." F 579: "Other pilots give
   17.5% on the same day and 14.5% on other days." Then either freeze the corridor-keeping null and quote it, or add
   "how much of this is fixed sources and how much is the density of climbs along the corridor is not measured." F 781:
   "Thermal sources sit at places fixed by the ground~\cite{scacco2019}, and valley and slope winds can line them up
   along a corridor~\cite{whiteman2000}; the data do not test this. The reuse shows no sign of a memory of the pilot's
   own way out."

5. F 61-62, F 720, F 740, F 777, O 59-61, O 447, O 455, O 472 | OVERSTATED | Endless flight "on every terrain" rests
   on "exponential tails within every class", but the open lowland leg tail is not observed: survival 0.86 at the end of
   the window (LegSEndOpenLL), lambda 837 km beyond any flight, I_inf 17.9 [7.4,29.7] km from 74 leg pairs, lag-one
   0.01 [-0.37,0.38]. F 720 contradicts F 279. The leg law, reversal cosines and leg correlations are measured on the
   ground route; only the rate is measured in the air | "Extrapolated from its measured ingredients, exponential legs,
   reversals close to 180 degrees and uncorrelated open legs, a flight that went on forever would diffuse in the air
   frame in the mountains. In the lowland the leg tail is not observed, and the same conclusion assumes it is
   exponential. The leg ingredients come from the ground route."

6. F 721-725, F 1571, O 448-449, O 60 | OVERSTATED | "Reversals are near exact ... and the same in the other classes";
   "successive complete legs are independent". Mean cosine open -0.86 [-0.88,-0.84] / -0.89 / -0.90 [-0.90,-0.89],
   about 150 degrees; returned HM -0.92 [-0.92,-0.92], apart from open HM. Lag-one open HM -0.01 [-0.07,0.05], LM 0.05
   [-0.13,0.21] (459 pairs), LL 0.01 [-0.37,0.38] (74 pairs) | "Reversals are close to full: the mean cosine across a
   turn-back is -0.86 to -0.90 in open flights (about 150 degrees) and -0.87 to -0.92 in the other classes. Successive
   open legs show no rank correlation (-0.01 [-0.07, 0.05] in high mountains); in the lowland and low mountains the
   bands include 0 and are wide."

7. F 763-765, F 768, F 774-776, O 478-480 | OVERSTATED (causal) | "The relief acts on the route: it multiplies
   turn-backs and bends the legs ... along crest lines", "a route whose memory the relief shapes", "a drift, which
   keeps open lowland routes near ballistic". Observational design; F 473-474 calls the crest result an association;
   alpha* in the air frame is not measured, and the air route keeps C(30 km) 0.35 [0.32,0.39] (WindCovAirCThreeZeroLL)
   against 0.78 over the ground | "Over relief the route turns back more often and its legs bend more; in high
   mountains it runs along crest lines more often than chance." "...a route whose memory differs with the relief..."
   "...a drift, which carries up to about half of the lowland heading memory at 30 km, and homing, which bounds the
   returned flights."

8. F 56, F 224-225, O 51, O 180-181, O 184-185 | OVERSTATED (v1-17 back) | "as strongly as all pilots", "by as much as
   all pilots do", "the same contrast", "Other pairs alike": ratio LL-HM 21.6 [16.1,29.5] against 18.8 [15.4,23.2];
   LL-LM 7.7 [5.0,12.0] against 8.0 [6.4,10.1]; LM-HM 2.4 [1.9,2.8] against 2.3 [2.1,2.6]; Delta C(30 km) -0.51
   [-0.57,-0.45] against -0.47 [-0.50,-0.45] (SameRatio*, SameCDiff*) | "Pilots who fly both terrains show a contrast
   that the bands cannot tell apart from that of all pilots." O 181: "Other pairs agree within the bands."

9. F 286-288, O 211, O 214-215 | OVERSTATED | Intermittency "falls about tenfold while the lag grows ninefold, as the
   1/tau fade ... predicts": LL 0.032 -> 0.004 [0.001,0.006] (8x), LM 0.040 -> 0.003 [0.000,0.006] (13x, band to 0),
   HM 0.041 [0.040,0.042] -> 0.006 [0.006,0.007] (6-7x) over a 9.35x lag (TermIntermittency*) | "It falls six- to
   thirteenfold while the lag grows ninefold. The lowland and low-mountain values agree with the 1/tau fade of a renewal
   clock with finite variance; the high-mountain value falls about sevenfold, slower than 1/tau." O 211 title: "The
   clock costs little, and its cost fades with the lag."

10. F 55, F 498-499, F 650, O 49-50, O 323-324, O 340, t:targets | UNSUPPORTED (no band) | Crossing times 46 / 62 /
   92 min (HalfCrossMinRet*) have no Lo/Hi macros, and "later the higher the relief" rests on them. At 2760 s returned
   alpha* is 0.50 [0.41,0.58] / 0.61 [0.58,0.63] / 0.70 [0.69,0.71]: LL and LM bands touch | Freeze bands for
   half_edge_s. Until then: "Returned flights fall below 1/2 after about 46, 62 and 92 min; at 46 min their alpha* is
   0.50 [0.41, 0.58], 0.61 [0.58, 0.63] and 0.70 [0.69, 0.71]."

11. F 278-279, F 1638-1639, F 770-771, O 208-209, F 324 (caption) | OVERSTATED | "most open legs in the lowland and low
   mountains end at the landing": survival at the end of the window 0.86 (LL) and 0.42 (LM) (LegSEndOpen*). Caption
   324 "and so do the legs of the route within each class" while the LL open tail is unobserved | "In the lowland most
   open legs reach the landing (survival 0.86 at the end of the window), so their tail is not observed; in low
   mountains 0.42 survive the window." Caption: "...and so do the legs of the route within each class where their tail
   is observed."

12. O 327, F 803, F 1414, F 436-437, O 265 | OVERSTATED (v1-11 back) | "Selection does not build the open values",
   "builds only a small part". Filter gain on alpha* at 9350 s 0.023 / 0.076 / 0.067 (AlphaWalkGain*) against open
   data minus unfiltered walk 0.147 / 0.316 / 0.275: 16-24%. On C(20 km), "a fifth to a quarter": gain 0.080 / 0.079
   against open minus all data 0.42 / 0.46 (17-19%), or against open data minus unfiltered walk 0.35 / 0.25 (23-31%) |
   O 327: "Selection builds at most a quarter of the open values." F 803, 1414: "builds a fifth to a quarter of it
   (0.08 of 0.32 in low mountains, 0.07 of 0.28 in high mountains)." F 436: "a fifth to a third of the open excess,
   depending on the baseline."

13. F 57-58, O 54-56, O 309-310 | OVERSTATED (scope, mild) | "twice as often at every wind": per-class air ratios
   HM/LL 2.02, 1.78, 2.16, 1.96 (WindAir{Calm,Two,Three,Four}*), weighted 1.96 [1.47,2.79] (WindAirRatioHM); per-class
   ratio bands are not frozen; the sample is open flights of 40-80 km, and returned flights do not straighten |
   "Through the air, open high-mountain routes turn back about twice as often as open lowland routes in every wind
   class (1.96 [1.47, 2.79] at the winds of high mountains); over the ground the wind's drift straightens open routes,
   most in the windy lowland."

14. F 59, O 55-56 | OVERSTATED (scope, mild) | "Mountain routes run along crest lines": crests are extracted only in
   the Alps and Pyrenees; 58.3 [58.0,58.5]% against 37.8 [37.7,37.9]% (CrestShare*) | "High-mountain routes run along
   crest lines more often than chance."

15. F 274 | WRONG | "None of the \NHeavyDurations{} duration laws" prints "None of the 0 duration laws";
   NHeavyDurations is the count of heavy laws | "None of the duration laws has the heavy tail of a Lévy walk."

16. F 872 | OVERSTATED (v1-16 back) | plains "turn routes back as rarely as hills": 0.39 [0.26,0.55] against 0.48
   [0.39,0.58] | "...and their rate cannot be told apart from that over hills (\ref{s:plains})."

17. O 373 (Take) | OVERSTATED (v1-2 back) | "keeps within 1-3 km of the way out": within 1 km 0.49 [0.48,0.51],
   within 3 km 0.69 [0.68,0.69] | "In the Alps half of a way back lies within 1 km of the way out and two thirds within
   3 km, without mirroring it."

18. F 732, F 1572, F 812, O 452 | OVERSTATED (mild) | "pair each way out with a way back of similar length": way out
   with next leg 0.42 / 0.55 / 0.40 (LegCorrOutBackRet*), lag one 0.23 / 0.41 / 0.26 | "In returned flights the way
   back grows with the way out (rank correlation 0.40 to 0.55)."

19. F 471, O 276 | OVERSTATED (mild) | crests "slightly lower at 3 km": 0.51 [0.50,0.52] against 0.54 [0.52,0.56],
   bands touch | "The heading memory of open routes agrees within the bands with that of the crest paths at 3 and
   10 km."

20. F 444-446, O 268-269 | UNSUPPORTED (no band, mild) | "legs that bend lose more memory than turn-backs": 52% against
   32% (GapClosedByC, GapClosedByP) have no bands; a rough propagation of the p0 and C0 bands gives about +-3 points
   each, so the order likely holds | Freeze bands for g_C and g_p and quote them.

21. F 624 (caption f:fpt) | OVERSTATED (mild) | "returned flights take about the same time on every terrain": 10 km LL
   1.0 [0.9,1.1] h against HM 0.8 [0.8,0.8]; 50 km LM 2.5 [2.2,2.8] against HM 2.9 [2.8,2.9] (ReachMedianH*Ret*) |
   "returned flights take times within about a quarter of each other." Caption 617 "reaches any distance": "any
   distance beyond a few kilometres".

22. F 813 | OVERSTATED (mild) | "the only source of the negative lobe": only independent reversals were tested against
   it | "In the data the negative lobe belongs to the flights that come home; independent reversals do not make it."

23. Minor | F 280: pooled legs look like a power law only in the lowland and low mountains (SI 1644 says so); add it.
   F 179: "fall below 1/2 within the same hour" has no crossing numbers; give them or drop. F 580: "adds nothing" ->
   "adds nothing detectable" (Pyrenees +0.7 [-1.8,3.1]). F 61, F 662, O 59, O 431: "No class reaches diffusion within a
   flight" next to "fall below diffusion" reads as a contradiction; write "no class settles at alpha* = 1/2 within a
   flight."

Calibrated: about 140 other changed sentences, including "the relief orders the flights from the first minute" (LM
0.933 [0.931,0.935] against HM 0.928 [0.927,0.930], apart), "Within open flights the relief still orders persistence",
"slightly faster in high mountains" (7.4 [7.3,7.4] against 7.1), "four fifths as often", "the contrast does not come from
who flies where", "the reversal is stronger than the null's on every terrain and range" (paired C(10,10) differences
exclude 0, LL -0.27 [-0.52,-0.02]), "at most about 3% of Alpine returns mirror", "Flights alone give bands about half as
wide" (0.44-0.47), "within about 5% of the widest scheme", "Open rates fall by a quarter to two fifths", "In this frame
the rate shows no trend with the wind" and "the drift's share, about half, is an upper bound".
