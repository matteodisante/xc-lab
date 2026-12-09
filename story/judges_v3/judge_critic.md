# Referee critique: motion outline v3 (story/paper_motion_outline.tex), 2026-12-09

Ranked by severity. Numbers checked against analyses/motion/paper/out/*.json where cited.

## 1. "Relief multiplies turn-backs" / "the terrain acts": the wind is not controlled (Abstract, Sec. pilots, turns, wind)
- Objection. The project's own wind cell undercuts the headline. Lowland 40-80 km flights on calm days
  (W < 2 m/s, 112 flights) turn back **2.08 [1.37, 2.88] per 100 km**, with C(30 km) = **0.23 [0.06, 0.37]**
  (relief80_extra.json, wind.cells.lowland.classes."0-2"). That is the high-mountain open level (2.48, C(15 km)
  0.29). Most lowland XC flights happen in wind of 3 m/s or more. So the "relief" contrast may be largely a
  "wind" contrast: lowland flights straight because they are blown, mountain flights because thermals are
  local and calm days dominate. The same-pilot test (Sec. pilots) controls who flies, not the day: the same
  pilot flies the lowland on windy XC days and the Alps on other days. "Windy days may be better days" is
  flagged; "mountain days are calmer days" is not.
- Fix / deciding test. Compare terrains **at matched wind**: rate, C(10 km), C(30 km) and alpha* for open
  flights after departure, in wind bins, LL vs LM vs HM. Use one wind source for every terrain (a reanalysis
  wind at about 850 hPa per flight and hour, e.g. ERA5), since climb drift in mountains is biased by valley
  and slope flows. If calm-day lowland ~ mountains, the title and abstract must say "wind and relief", with
  relief the residual at equal wind. Same-pilot comparison should also be done at matched wind.

## 2. Circularity of the rho classes (Sec. home, Abstract "Coming back makes alpha* < 1/2")
- Objection. rho = |landing - take-off| / dmax uses the endpoint. At lags near the flight duration the MSD
  is the squared take-off-to-landing distance, so "returned flights fall below 1/2 and then below zero" is
  true by definition, and "open flights never approach 1/2" is largely guaranteed (their end is near their
  farthest point). Calling it causal ("coming back makes") is wrong: it is a decomposition of the pooled
  value. What is a finding: (a) the share of each class per terrain (83% of HM not open, 9% of LL); (b) the
  terrain contrast **inside** the open class (0.97 / 0.91 / 0.82) and in turn-back rate; (c) the lag at
  which returned flights cross 1/2 relative to their duration.
  Also: the HM histogram is not U-shaped (relief80_opening_rates.json: bins at 0.2-0.25 hold 5,854 flights,
  monotone decay to ~1,700 at 0.8, then a spike of 10,761 at rho > 0.95). The cut at 0.2 is not "where the
  histogram is thin", and "between" is 39% of HM flights, larger than "open".
- Fix / deciding test. Reword as composition ("the pooled HM value is the mix: 43% returned, 39% between").
  To show classes differ in behaviour and not only in endpoint, measure alpha* and C **on the part of each
  flight before dmax is reached** (or the first half), by rho class: if returned flights already differ
  there, rho marks a different motion; if not, rho only marks the ending. Show observables against
  continuous rho (deciles), not three bins whose edges are not natural in HM.

## 3. Plateau of C(u) -> "drift" -> "ballistic" (Abstract "Long scales", Sec. asym)
- Objection. (i) Selection: open means the end is far; the identity R^2 = 2 int_0^L (L-u) C_L(u) du makes a
  long flight that ends far have high C. C at 65 km comes only from flights longer than 65 km in the open
  class, i.e. the long downwind distance flights. (ii) Finite size: within u < L a plateau cannot be told
  from a slow decay with ell >> L; "ballistic as far as flights go" is fine, "a drift, so alpha* -> 1" is an
  asymptotic claim no finite flight supports. (iii) Physics: C(u) is a per-flight memory. A plateau means
  each flight keeps its own direction (quenched, set at launch by the day's wind), not a drift of a
  stationary process; the ensemble has no mean velocity unless winds share a direction. The ensemble is
  non-ergodic in heading, which is the actual physics.
- Fix / deciding test. (a) C(u) at fixed u for cohorts of fixed L and for all flights (no rho filter) at
  matched L: does the plateau survive without the endpoint filter? (b) C in the air frame (subtract the
  climb-drift wind): if the plateau vanishes, the "drift" is advection, and it should be called that.
  (c) Drop "drift" and "alpha* -> 1"; say "no decay of C detectable within 65 km; the direction is held for
  the whole flight".

## 4. Long-scale statements contradict each other; "diffusive" is never observed (Sec. asym Take, Abstract, regime map)
- Objection. The asym body says HM open stays superdiffusive (0.82-0.84) and diffusion is "not measurable
  here"; its Take says "mountain routes forget their heading within ten kilometres and diffuse". The ell =
  6.9 km exponential is from the pooled mixture (S pooled), which the outline itself calls a mixture
  artefact. Returned flights cross 1/2 on the way to negative values: a crossing is not a diffusive regime.
  No class shows alpha* ~ 1/2 over a decade of lag, so the regime map has no measured "diffusive" cell.
- Fix. Remove "diffuse" from the Take and Discussion; regime map with three measured regimes (ballistic,
  superdiffusive transient, bounded/returning) and "diffusive" only as extrapolation, drawn hatched.

## 5. Definition and estimator of alpha* (Sec. pheno, M alpha)
- Objection. (i) As written, alpha* = d ln MSD / d ln tau gives 2 for ballistic, 1 for diffusion; the text
  uses 1 and 1/2. It must be (1/2) d ln MSD / d ln tau. (ii) The chained MSD at lag tau uses only flights
  longer than tau (one weight per flight): the population changes with lag. alpha* at 9350 s is a property
  of flights of more than 2.6 h, a different set from 1000 s. "After an hour the relief orders them" mixes
  dynamics with survivorship; the drop of alpha* with tau can come from the composition shifting toward
  long, closed HM flights. (iii) The 80% purity rule removes long flights that cross terrains, a
  length-dependent selection at exactly the long lags.
- Fix / deciding test. alpha*(tau) on fixed-duration cohorts (e.g. 3-4 h, 5-6 h flights), as already done
  for C. If the terrain ordering at 1000-9350 s holds inside a cohort, the claim stands.

## 6. Route x clock factorization and "97-98% of -ln alpha*" (Sec. split, Table order)
- Objection. (i) alpha* ~ alpha*_route * alpha*_clock is an ansatz on local exponents, not a theorem. (ii)
  -ln alpha* is undefined where alpha* <= 0, yet Sec. home quotes "topology 86-99% of -ln alpha* in every
  class" including returned HM flights whose alpha* goes negative. (iii) The log metric inflates whatever
  term is large when alpha* is small: "97-98%" is a property of the metric. (iv) "The clock costs little"
  is expected: a renewal clock with light-tailed, finite-mean durations only rescales time (s ~ v t), so
  its cost must vanish at long lags. It is a check, not a finding; say so and cite the renewal argument.
  (v) Route and clock are not independent (mountains climb less of the time, slower speed).
- Fix. Restrict the split to lags with alpha* > 0 per class; give the share also in MSD terms (ratio of
  MSDs); present the clock result as the expected renewal limit, confirmed.

## 7. Turn-back numbers include the phase before departure (Abstract, Sec. turns, same pilots)
- Objection. Methods say turn-backs before departure are counted apart, but the headline rates include
  them. relief80_departure_turnbacks.json (by CFD label): LL open 0.46 all, **0.17 after departure** (65% of
  turn-backs before departure); HM open 2.70 all, 2.59 after. The HM/LL ratio is then ~15, not ~6, and the
  same-pilot ratios (6.1 vs 5.9) carry the same contamination. Also, rates are km-weighted ratios of totals
  (long flights dominate) while C is weighted one per flight; the two observables do not describe the
  same population.
- Fix. Quote after-departure rates by rho class everywhere (the departure run is still by CFD label);
  state the weighting; give a per-flight-weighted rate as a check.

## 8. Come-back section: thermal reuse, axis vs mirror, "corridor" (Sec. back)
- Objection. (i) Thermal reuse 18% vs null 9%: if the way back runs within 1 km of the way out, return
  climbs near outward climbs follow from geometry plus fixed thermal sources (terrain triggers that any
  pilot hits). "Known thermals" implies memory, which is not tested. (ii) "No diagonal peak, so axis and not
  line": over x = 4-15 km legs are nearly straight (C_0 high), so mirror and axis predict the same C(x1,x2).
  The test may have no power. (iii) The detector null is called "generous", unproven. (iv) The Alpine excess
  may come from a few heavily flown valleys.
- Fix / deciding tests. (i) Null matched on path proximity: points sampled on the return path at the same
  distance from the outward path; and a cross-pilot null: share of return climbs within 500 m of climbs of
  **other** pilots' flights through the same place (other days). Memory only if own > others. (ii) Run a
  synthetic perfect mirror retrace through the same pipeline: if it shows no diagonal peak either, drop the
  axis/line claim. (iii) Bootstrap by take-off site or leave-one-valley-out for the Alpine excess.

## 9. Pseudo-replication: sites, not flights, carry the relief (all bands)
- Objection. Bands resample pilots and days. Relief is a property of sites: flights from one take-off share
  geometry, airspace and typical routes. HM is 90% Alps and probably a few dozen dominant take-offs; the
  effective sample for "relief" is the number of sites/valleys. LM vs HM may be Massif Central / Jura vs
  Alps (regions, clubs, airspace), which the same-pilot test does not remove.
- Fix. Add take-off site to the bootstrap (three-way) or report site-level means; leave-one-site-out for
  the HM open rate, C and the retrace excess. Bands will widen; check the ordering survives.

## 10. Terrain or task: scoring and course choice (Sec. pilots, Discussion)
- Objection. The CFD scores closed courses at 1.2/1.4 and an out-and-back as a flat triangle; mountains make
  closing feasible, so pilots plan closed courses there. "Relief turns flights back" may read "pilots choose
  to come back where the relief lets them". plan.md had a "Terrain or task?" section (rate at equal declared
  type, Alps K=3 2.71 vs plain 0.51); v3 dropped it. Prohibited airspace (Grenoble, Chamonix, Geneva) is
  another non-relief driver of turn-backs. Same pilots do not control intent.
- Fix. Restore the test: rates and C within the free-distance type only, per terrain, after departure; and
  an airspace check (turn-backs within a few km of zone boundaries). Use "relief" causally only for what
  survives.

## 11. First passage conditioned on the future (Sec. fpt)
- Objection. "How likely is a pilot to reach r" computed on open flights conditions on the outcome (open =
  ends far). The probability must be unconditional per terrain. Declared flights are also selected: in the
  lowland mostly XC days are declared, in the Alps many local flights. "Two to three times as likely" is a
  statement about declared flights. Range vs s with slope 1.05 inside the open class is selection, as in 3.
- Fix. Cumulative incidence on all flights per terrain (rho classes only as a split), with the declaration
  bias in Limits. "Exponential in r": show the log plot and one alternative.

## 12. The turn-back as a category (Sec. turns, M turns, M null)
- Objection. Median angle 164-172 deg is partly built by the >= 120 deg threshold on 3 km chords. Whether
  turn-backs are a distinct kind of event (and a "rate" exists) depends on the full angle distribution: a
  trough near 120 deg supports a category, a smooth tail makes the rate a threshold choice. The legs-with-
  random-signs null is detector-conditioned; "C_1 carries no evidence the route remembers its way out" also
  sits awkwardly next to Sec. back, which finds such memory beyond the null.
- Fix. Show the chord turning-angle distribution (all angles, per terrain) and the rate against threshold in
  the body. Phrase C_1 as "its value is the detector's"; the memory of the way out is shown by retracing.

## Where a referee attacks first
1 (wind), 2 (rho circularity), 3 (plateau = selection), then 5 (lag-dependent population). These decide the
title, the abstract and the regime map. Points 4, 6, 7 are text fixes and one rerun each.
