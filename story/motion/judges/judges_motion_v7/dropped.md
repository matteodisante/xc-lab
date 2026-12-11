# What did we drop: motion paper (judge report, 2026-12-10)

Scope: `story/paper_motion_full.tex` at HEAD 1b517e5 against the freeze (`analyses/motion/paper/out/freeze/`, 50 files, 40 figures), `story/motion_numbers.tex` (4372 macros), `story/plan.md`, `analyses/motion/README.md` (there is no `analyses/motion/paper/README`, which CLAUDE.md asks for), `turns_plan.md`, the old reports (`mountain_motion`, `lowland`) and the text at 1789b3b. Format of each line: `item | where it lives | verdict | why`. Verdicts: restore to X / rightly dropped. "Needs run" means no frozen number exists on the dep3km population.

## 1. Frozen (or in the lab) but not shown

### Deserve a place

1. Rescaled displacement distributions do collapse in the mountains | `si_freeze.json` zeta_terrain: KS(300 s, 3600 s) LL 0.282, LM 0.055, HM 0.026; flatness 320 s -> 3380 s LL 1.63 -> 1.15, LM 1.89 -> 1.64, HM 1.99 -> 1.83; macros `ZetaKsPair*`, `ZetaKsMax*`, `ZetaFlatness*` all unused | restore to SI s:zeta, and calibrate body l.204-205 and s:zeta ("do not collapse", "no single exponent describes the displacements") | the claim holds only in the lowland; HM is near Gaussian (flatness 2 = Rayleigh) and almost collapsed. This is a claim-calibration fault, the one real contradiction found.
2. Detector sensitivity grid, chord W in {1.5, 3, 6} km x threshold {90, 120, 150} deg | old `analyses/motion/unified/out/turnbacks.json` key `grid` (Alps/Pyrenees, uncut, 90% bands); the dep3km version was dropped in 00cacf2 for lack of a frozen number | restore to SI s:null as a small table (needs run on dep3km, 2 flight-set passes), else delete the pointer | m:turns "Why" still says "The chord length and the threshold are varied in s:null", and s:null has no variation: dangling promise. Old numbers: Alps all-flights rate 5.4 / 4.0 / 3.0 per 100 km at W = 1.5 km for 90 / 120 / 150 deg, so rates move by a factor of 2 with the threshold; a referee will ask.
3. Alps against Pyrenees split into route and clock | `relief80dep_extra.json` regions_terms (no macros): topology at 1000 s Pyrenees 0.223 [0.209, 0.237] against Alps 0.141 [0.137, 0.145]; clock 0.053 against 0.040 | restore to SI s:regions, one sentence, add macros | the paper says Pyrenean flights lose persistence sooner and does not say which term carries it; the route does, as everywhere else.
4. Share of flights with at least one turn-back | `relief80dep_opening.json` rate_per_100km/*/share_with_turnback: open 5 / 28 / 64 % (LL / LM / HM), returned 90 / 94 / 96 %, between 84 / 91 / 93 %, all 14 / 61 / 89 %; macros `ShareWithTb*` unused | restore to body s:turns "Turn-back rates", one sentence | 95% of open lowland flights have no turn-back at all; this makes the lowland open rate (0.12 per 100 km) and its wide band readable, and it feeds the model (what fraction of flights turn).
5. Turn-back rate before and after departure per terrain | `relief80_departure.json` turnbacks: before / after per 100 km LL 4.72 / 0.44, LM 5.63 / 2.71, HM 4.08 / 3.10; macros `RateTbBefore*`, `RateTbAfter*` unused (only the lowland shares are quoted) | restore to Methods m:dep, one clause | shows why the cut matters in LL (10x) and hardly in HM; the "Why" quotes shares only.
6. Scope sentence on group flying | old text "We neglect group flying here" and the hook to the groups paper, dropped in the PRX Life reframing | restore to Limits, one sentence | the flights pool solo and group flights; the reader should be told that and that the effect is bounded in the companion paper.
7. Open minus filtered-walk difference with bands | `relief80dep_referee_null.json` real/*: `AlphaOpenMinusWalk*` (3 lags x 3 terrains, with bands) | restore to SI s:selection in place of the two level lists | one band on the paired difference is stronger than comparing two bands by eye; low priority.
8. Coefficient of variation of the legs | `relief80dep_leg_correlation.json` cv_L: open LL 1.62, HM 1.30, returned LL 0.75, HM 0.90; macros `LegCV*` unused | restore to SI s:durations legs paragraph, one clause | CV above 1 for open legs is the signature of the "short legs more frequent than the exponential tail" statement, and CV near 1 matches the exponential; cheap and short.
9. Bands of `GapClosedByC` (52) and `GapClosedByP` (32) | hard-coded macros without JSON source (see `motion_numbers.tex`, `TODO-MACRO` comment at paper l.444); logbook "Non va" already flags it | freeze them in a JSON (restore band to body s:turns) | a body number without a frozen source breaks the rule "every number from a frozen run".
10. Literal numbers where macros exist | m:data prints `27524` and `56` in the text while `NDroppedCleaning` (27524) and `NFewCoarsePoints` (56) are defined from `relief80dep_referee_misc.json` | replace the literals by the macros | one source of truth.
11. Course geometry sets the lobe (triangle, minimum of C near u/L = 0.45, ideal triangle -0.5 between L/3 and 2L/3) | `turns_plan.md` (Alps + Pyrenees, declared type, uncut; `model/run_closed.py`); plan.md v3 asked for a triangle-and-lobe schematic in Box | restore to SI s:axial only if rerun on dep3km by rho class (needs run); otherwise rightly dropped | would back "the lobe is the way home" with the geometry of scored loops; the current text explains the lobe by homing alone.

### Rightly dropped

12. Turn-back rate by declared type (K = 3: Alps 2.71, plains 0.51) and by CFD label | `relief80dep_extra.json` flown/by_class_flown declared_*; old `relief80_extra.json` | rightly dropped | rho replaced the CFD label; s:cfd and s:between give the disagreement.
13. Position of turn-backs along the route, returns, collapse of C on rate x u | lab figures `turnback_where`, `returns`, `collapse`, `collapse_cohorts` (uncut, CFD label), `unified/relief80_where.py`, `relief80_returns.py`, `relief80_collapse.py` | rightly dropped | not redone on dep3km; collapse is redundant with the p0 / C0 / C1 split (f:memsplit); where / returns are minor.
14. Per-class leg and duration tail fits (155 of 183 `referee_tails` macros: `DurRms*`, `DurBeta*`, `LegRms*`, `LegMedian*`) | `relief80dep_referee_tails.json` | rightly dropped | f:tails and the heavy-tail counts (0 of the laws) carry the message; a table would add nothing a claim rests on.
15. Radius sweep detail (C at 10 km per class and radius, 61 unused) | `relief80_departure_radius.json` | rightly dropped | t:radius holds the alpha*, rate and ratio per radius.
16. Retrace slices, mirror-fraction variants, synthetic mirrors per terrain (`RetraceSlice*`, `VCross*`, `SynthDMirror*`) | comeback and comeback_v2 JSON | rightly dropped | the Alps peak and the synthetic mirror are quoted; the rest is in f:back and f:comeback.
17. Wind controls per cell (random-direction wind `WindAirCtl*`, noise per class `WindNoise*`, ground per class) | `relief80_wind_air.json` controls | rightly dropped | t:air and the two controls in the text suffice.
18. Terms of -ln alpha* per class beyond t:order (`TermBtw*`, `TermRetTotalLn*`, 107 macros) | `relief80dep_opening.json` alpha | rightly dropped | t:order shows the rows the argument uses; between flights are not a claim.
19. Endless-flight per-class numbers (`EndlessULastKm*`, `EndlessSelStartKm*`, `EndlessRStarKm*`) | `relief80dep_endless.json` | rightly dropped | in f:endless.
20. Old Alps/Pyrenees pipeline: crest following (pairing, holds, pull, heading cos phi), crest + clock, box dimension D(r), H and zeta(q) as a Hurst story, kinetic MC fits, lowland regions (Normandy, East ...), coast, glide alignment with wind, ceiling plan | `analyses/motion/{against,crests,decomposition,model,unified,lowland,mountain_motion}`, `ceiling_plan.md` | rightly dropped for this paper | belong to the thesis, the model paper or are paused; none supports a claim of the motion paper (the crest share and C along crests are in f:crests). One open clause from the old Crests paragraph ("how often routes jump between crest trees, and whether the heading survives a jump, is open") could go back into Limits; low value.
21. Retrace hypotheses not run (valley width, safety near known fields, valley winds, pilots far from home sites) | plan.md "come back" | rightly dropped as analyses | the text already says they are untested (s:back last paragraph).

## 2. Dropped from the text since 1789b3b that carried something

Mechanical comparison of the macro sets: 582 macros used then, 689 now; 22 used then and not now; 129 new. Paragraph-level check: 8 of 103 old paragraphs of more than 200 characters have under 35% 4-gram overlap with the new text.

22. Group-flying scope sentence | old s:turns closing paragraph | restore to Limits | see item 6.
23. "Open lowland plateau is a drift, mostly the wind's, so alpha* -> 1" | old s:asym | rightly dropped | logbook Correzione: not supported; now a hypothesis in Discussion and s:endless, drift share "about half, an upper bound".
24. Power-law limits alpha* -> 1 - beta/2 (0.97 / 0.74 / 0.55) per terrain | old s:pooled; macros `AlphaLimitPower*` | rightly dropped | the new s:pooled says fits describe the window only; delete the three macros, they are hard-coded and have no JSON source.
25. p0 and C0 over all flights at 10 km (60% and 0.46 in HM) | old "Two ways to lose memory" | rightly dropped | open flights carry the argument; all-flights values are in `f:memsplit` (dashed).
26. Crest numbers from the uncut run (`CrestShareRealUncut` etc.) | old Crests paragraph, dagger | rightly dropped | replaced by the frozen dep3km crest numbers; the dagger and the SI preface about the earlier pipeline are gone, which is right only if no uncut-only number remains (Methods still quote `MedianTbAngleUncut` and purity checks "from take-off", labelled as such).
27. Open-flight turn-back rate by relief under the route (low and high mountain) | old s:turns; `RateReliefOpenLowMtn`, `RateReliefOpenHighMtn` | rightly dropped from text | f:rates(b) shows open and all flights by relief.
28. Detector grid sentence with todo | 00cacf2 removed it, pointer in m:turns stayed | see item 2 | dangling reference.
29. "Lessons for movement data" subsection | old Discussion | rightly dropped as a heading | the four points survive in "What travels to other movers" (detector threshold, homing, pooling, time near the start).
30. Retrace of way back in low mountains, "band includes 0" for a 3 km tolerance (`RetraceThreeDiffAllLM`) | old s:back | rightly dropped | in f:back.

## 3. Macros defined but unused

`motion_numbers.tex` defines 4372 macros: 1920 value macros plus 2452 `Lo` / `Hi` band ends. `paper_motion_full.tex` uses 688 value macros (1026 definitions with their bands). Unused in the full paper: 1232 value macros (64%), 3346 definitions (77%). They may still serve outline, prose or slides. Largest blocks (unused / defined, value macros):

- `relief80dep_opening.json` 198 / 291 (Term by class, legs groups, counts)
- `relief80dep_referee_tails.json` 155 / 183 (tail fits)
- `si_freeze.json` 120 / 123 and `main_figures.json` 47 / 50 (numbers that live inside SI and body figures)
- `relief80dep_comeback.json` 108 / 132 and `comeback_v2` 45 / 74
- `relief80dep_referee_null.json` 92 / 129
- `relief80_departure_radius.json` 61 / 82
- `relief80dep_leg_correlation.json` 57 / 118, `relief80dep_endless.json` 43 / 53, `relief80_wind_air.json` 39 / 123, `relief80_fpt_rho.json` 26 / 36

Notable unused ones that matter: `ZetaKs*` and `ZetaFlatness*` (item 1), `ShareWithTb*` (4), `RateTbBefore*` / `RateTbAfter*` (5), `LegCV*` (8), `AlphaOpenMinusWalk*` (7), `NDroppedCleaning` and `NFewCoarsePoints` (10, literals in the text), `NHeavyLegsAll`, `AuditWidthG*` (variants of the CGM scheme not in t:boot), `CrestC*Uncut`, `CZeroAll*` and `PZeroAll*` (rightly dropped), `AlphaLimitPower*` (hard-coded, delete). Hard-coded with no JSON source: `AlphaLimitPower*` (3, unused), `GapClosedByC` and `GapClosedByP` (used, no band, item 9). One `TODO-MACRO` comment and no `\todo` left in the text.

## 4. Figures generated but unused

- Frozen, `out/freeze/figures/`: 40 stems, 35 used (plus `crests_main` from `out/freeze/`). Unused: `alpha_terrain_dep`, `opening_dep`, `split_terrain_dep` (v1, superseded by `_v2`; rightly dropped), `comeback_uncut` (uncut comparison of the come-back; rightly dropped, the cut run is the paper), `turnback_gallery_v2_slide` (slide variant; rightly kept for the deck only).
- Lab, `analyses/motion/paper/figures/`, not frozen and not used: `alpha_terrain`, `asymptotic_terrain`, `collapse`, `collapse_cohorts`, `first_passage`, `first_passage_full`, `memory_terrain_full`, `open_closed`, `opening`, `returns`, `split_terrain`, `split_terrain_full`, `turnback_gallery`, `turnback_rate`, `turnback_where`, `wind_lowland`, `wind_lowland_full`. All are uncut or CFD-label versions, replaced by their dep3km or rho versions; `asymptotic_terrain` belongs to the model paper. Rightly dropped.
- `story/tikz/flights.tex` is the only unused schematic of 18.

## Order of work if only a few items are done

1 (claim calibration), 2 (dangling pointer), 9 and 10 (numbers without a frozen source), then 3, 4, 6; the rest is optional.
