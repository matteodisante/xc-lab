# Motion panel v7: decisions (2026-12-10)

Inputs: critic.md (with Round 2), storyteller.md (with Round 2), skeptic.md, dropped.md, cold_reader.md,
../judges_motion_v6/recompute.md, deciding_tests.md (filled when the tests end). Where a judge file and this list
disagree, this list wins. Items marked [TEST] wait for the deciding tests.

## Message and title
1. Message: over mountains open routes turn back about twice as often as over lowland (air frame, every wind class;
   calm-day ground check 2.7 [1.6, 5.2]), with nearly the same glide rhythm; the long-time gap of all flights is the
   share of flights that come home (8 / 27 / 43%), a descriptive fact (task and terrain mixed, causes stated as open).
2. Title [TEST]: "Over mountains, soaring flights turn back more often, in any wind" if wind_scale and detector_sens
   keep the order with bands; if crest_match passes all of (a)-(c), the panel's crest title becomes the candidate and
   I choose. Keep the other candidates in the comment.
3. Drop the "reverse order" of returned flights everywhere (abstract, Takes, title note): at equal length 40-80 km the
   rates are 4.42 / 4.01 / 4.01, not distinguishable; the raw reverse order follows flight length. Say so in one line.
4. Drop the 46 / 62 / 92 min crossing times as a terrain result; give the >= 3 h cohort values (returned alpha* at
   2760 s 0.75 / 0.73 / 0.785) and say crossing follows flight duration [TEST returned_duration gives the numbers].
5. Drop "ordered from the first minute" as a hook; keep the 60 s values as a description.

## Order and figures
6. Body order: pheno -> home -> split -> turns -> (crests, inside turns) -> asym; endless becomes one paragraph in the
   body plus its SI section. s:pilots, s:back, s:fpt become points inside turns/home with figures in SI.
7. Body figures: at most 10. Keep those that carry items 1-2 and the split; the rest to Methods/SI with pointers,
   identical in outline and full. Redraw or simplify Figs. flagged by the cold reader (4a, 6a, 10, 11a, 12, 16) so
   each reads at a glance (max 3-4 curves per panel).
8. Define every term before its first use (alpha*, MSD, C(u), open/returned/between, LL/LM/HM, p0/C0/C1, air frame);
   a two-line reading key in Box 1. Remove "Matteo note N" tags and status boxes from the outline.

## Claims to fix
9. "Exponential tails of the legs": unsupported by referee_tails' own criteria (power wins in open HM and returned LL,
   exponential fails the fit threshold in all four HM cells; the rule is asymmetric). Say the tail form is not decided.
10. Endless (lowland): the plausible-superdiffusion hypothesis must use the air-frame spacing (about 60 km), not the
    ground 837 km; keep it a hypothesis.
11. Rescaled distributions (s:zeta, lines ~204-205): they collapse in LM and HM (KS 0.055, 0.026), not in LL (0.28);
    use the ZetaKs macros.
12. Promised sensitivity (m:turns -> s:null): fill it with detector_sens [TEST], or remove the promise.
13. Methods precise enough to reimplement (recompute.md): rho on the coarse route; turn-back detection on the whole
    route, counted after departure, turn angle at coarse vertices, greedy merge; which cleaned table.
14. Typed numbers with macros: 27524 -> NDroppedCleaning, 56 -> NFewCoarsePoints; GapClosedByC/P: give their source
    or drop; delete unused AlphaLimitPower*.
15. "What travels to other movers": open with the selection-by-outcome lesson; each concept gets one practical test a
    reader can run on their own tracks. Do not oversell (the critic: they are known tools; say what is new is their
    measurement on one large data set across terrains).
16. Model link in the Discussion: "These measured ingredients and targets define a test for a model: whether they
    alone reproduce the facts above, and which of them carries each." No claim that a model fixes the asymptote.
17. Bands [TEST takeoff_cluster]: if take-off clustering widens bands materially, say so in Methods and use the wider
    bands where a claim depends on them.
18. Small restorations from dropped.md: Alps vs Pyrenees route term (0.223 vs 0.141 at 1000 s) in SI with macros;
    share of flights with at least one turn-back (open 5 / 28 / 64%) in the body next to the rates.

## Not taken
- Wind-scale and crest tests decide items 2, 12; HMM windows in fixes by logger: one Limits line, no new analysis.
- The critic's alpha* collapse in tau / t_return: run as part of returned_duration; quoted only if it collapses.

## Deciding tests (2026-12-10 16:10, analyses/motion/paper/out/freeze/deciding_*.json, merged)
T1 wind_scale: the air-frame HM/LL ratio depends on the wind estimate (x0.8: 3.59 [3.09, 4.18]; x1.0: 1.81
   [1.62, 2.02]; x1.2: 0.90 [0.83, 0.97]); the LL air rate moves 0.84 / 1.73 / 3.61. -> "about twice in the air in
   every wind class" holds only if the wind estimate is right to about 10%. The wind-free evidence is the calm-day
   ground ratio (2.7 [1.6, 5.2]) and the ground ratio. Every air-frame claim (rates, leg tails, endless in the air,
   model inputs) carries this sensitivity in one sentence and an SI line with the three scalings.
T2 detector_sens: LL < LM < HM in all 10 variants (>= 99.8% of draws), air HM/LL 1.5-1.9 with bands above 1. Fills the
   promised sensitivity (item 12): one SI table, one Methods line.
T3 returned_duration: within duration cohorts the crossing lag and alpha* at 2760 s show no terrain order; in units of
   t_return the crossing sits at 0.7-0.9 t_return on every terrain. -> returned flights fall below 1/2 when they turn
   for home, whatever the terrain (one sentence + SI figure if cheap). Frozen all-returned crossings are 56/69/104 min.
T4 takeoff_cluster: site x day bands are 1.2-3.5x wider (HM alpha* at 9350 s 3.5x); contrasts survive. -> the release
   freeze uses the three-factor pigeonhole bootstrap pilot x day x take-off site (2 km clusters) for every number.
T5 crest_match: (a) passes (rotated-in-place excess 17.0 [15.3, 18.6] points); (b) fails (C_crest does not differ
   between ranges, so "routes follow crest memory" cannot be tested; Pyrenees route below crest at 3 km). -> keep
   "routes lie along crest lines more than chance" (body, inside s:turns, with the new null); the memory match becomes
   "similar values", no causal or "keeps the memory of" wording; the crest title is out.
Title (item 2): "Over mountains, soaring flights turn back more often" (holds over the ground, on calm days and in
   the air at the nominal wind; "in any wind" dropped by T1). Other candidates stay in the comment.

## Wind calibration (2026-12-10 17:10, deciding_wind_calibration.json)
k* (wind scale that makes glide airspeed independent of heading): LL 1.099 [1.079, 1.119], LM 1.057 [1.029, 1.083],
HM 0.899 [0.868, 0.929]; speed-to-fly biases k* down (true scale = k* + f, f ~ 0 to 0.3). With per-terrain
calibration the air-frame HM/LL turn-back ratio falls from 1.81 to about 1.2 (0.9 with f = 0.1): interpolated from
deciding_wind_scale.json, not recomputed. In HM the "wind" from thermal drift may differ from the flow along slopes,
so k* mixes estimator bias and local flow.
Decision: the air-frame contrast is not a result of the paper. The evidence that relief adds turn-backs beyond the
wind's drift is the calm-day ground ratio (2.7 [1.6, 5.2]) and the ground ratio; the air frame is reported as a
bounded sensitivity: HM/LL between about 0.9 and 1.8 depending on the wind calibration (body: one sentence; SI: k*
table and the scaled ratios). Recompute the ratio at k* per terrain in the release freeze (not interpolated). The
title "Over mountains, soaring flights turn back more often" stands (ground and calm days). The endless air-frame
statement and the model's air inputs carry the same caveat.

## Framing (Matteo, 2026-12-10 17:50)
The paper is a terrain-resolved study of how the motion of soaring flight changes with relief: what changes (route:
turn-backs, crest lines, crest-like memory of open routes; share coming home, with the retraced way back carrying the
long-time gap), what barely changes (the clock), at which time scales (regimes). Turn-backs are one finding among these.
Title: "How the motion of soaring flight changes with relief".
