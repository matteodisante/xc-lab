# Outline coverage of the full paper (2026-12-10, outline v12)

Each result, figure and table of `story/paper_motion_full.tex`, ticked where the terse outline
(`story/paper_motion_outline.tex`) carries it. Same figure and table labels, same order, so the numbers match.

## Figures (same order and placement)
- [x] Body: f:box1, f:path, f:opening, f:alpha, f:half, f:comeback, f:split, f:wind, f:crests, f:regime
- [x] Methods: f:map, f:hmm, f:routeclock, f:chain, f:clocklln, f:pairs, f:detector, f:corridor, f:thermalsch,
      f:winddrift, f:ranges, f:crestsch, f:boot
- [x] SI: f:pooledchained, f:mempooled, f:memcoh, f:loglog, f:selection, f:retdur, f:rholabel, f:between, f:radius,
      f:rates, f:memsplit, f:reach, f:range, f:fpt, f:back, f:thermal, f:clock, f:clockterr, f:tails, f:zeta, f:same,
      f:null, f:legs, f:axial, f:outcome, f:regions, f:endreg, f:endless, f:legsair, f:gallery

## Tables (all eleven, copied from the full paper; S1-S11 in the same order)
- [x] t:radius, t:order, t:windcal, t:windscale, t:air, t:thermals, t:legcorr, t:targets, t:same, t:detsens, t:boot

## Results by section
- s:pheno: [x] data counts by terrain and range; [x] rho shapes and class shares; [x] CFD label vs rho; [x] alpha* at
  60 s and 9350 s, all and open; [x] Alps vs Pyrenees at 1000 s; [x] rescaled-displacement collapse (KS).
- s:home: [x] open alpha* at 9350 s; [x] returned at 2760 s; [x] >= 3 h cohort and no order across cohorts;
  [x] crossing at 0.7-0.9 t_return; [x] way out alpha*; [x] negative lobe only in returned/between; [x] mechanism
  dMSD/ds = 2I; [x] retrace excess Alps/LM/Pyr, LL none; [x] heading reversal (in caption f:comeback b);
  [x] mirror fraction; [x] thermal reuse own vs same day; [x] share coming home; [x] selection by filtered walks;
  [x] reach 50 km.
- s:split: [x] split identity; [x] clock cost bound; [x] glides/h, climbing share, duration tails; [x] clock term at
  1000/9350 s and its 1/tau fade; [x] clock above route window (LL); [x] open route and clock terms; [x] 1000 s leaders;
  [x] factorization error and rolled clock; [x] breaks + error in HM; [x] ground leg tail undecided; [x] air legs.
- s:turns: [x] MSD_g = MSD_a + cross + W^2 tau^2; [x] ground rates open/all; [x] share with >= 1 turn-back;
  [x] plains = hills; [x] r_ret = 100 km / 2D and median D; [x] matched-length returned rates; [x] wind classes, calm
  ratio HM and LM, LL fall; [x] returned do not straighten; [x] air frame as sensitivity range with k* and 0.9-1.8;
  [x] C(10 km), p0, C0; [x] C1 = null; [x] crest shares, both nulls, excess; [x] crest-like memory 3 and 10 km;
  [x] range match untestable; [x] same pilots.
- s:asym: [x] scales (breaks, cycle, ell, spacings ground and air, mean flight); [x] ranks; [x] class curves selected;
  [x] air leg rate, tail, lag-one correlation; [x] endless-flight hypothesis; [x] ground drift ballistic; [x] LL ground tail.
- Discussion: [x] what changes; [x] four transferable concepts with tests; [x] null models and single exponents;
  [x] corridor; [x] limits (six); [x] model test.
- Methods M1-M20: [x] all items, one line each; data flow counts, departure medians and uncut values, detector
  sensitivity, k* calibration, bootstrap weight w_f = a c e and pilot/day counts.
- SI S1-S27: [x] every item. Dropped as secondary detail (in the full paper only): cohort flight counts (NCohort*),
  walk speeds and memory lengths (WalkSpeed*, WalkEll*), wind-noise rates in the non-calm classes (WindNoise*),
  open returning turn-back counts outside the Alps (NReturnTbOpen*), same-pilot raw rates outside the table.
