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
