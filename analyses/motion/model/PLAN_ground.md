# Model phase C: ground-frame route, calibration and validation kept apart

Decided 2026-12-10 night after phase B (targets.json, commits 0909051/815e1fc).

## What phase B showed
- M5 passes 12/53 targets. It gets the terrain order right (α* flight 0.945/0.733/0.482 vs data 0.975/0.656/0.335;
  ShareBtw all three; ShareRet HM 37.9 vs 43) but open flights are too bent and turn back far too often
  (RateTbOpen LL 1.11 vs 0.12 per 100 km; CMinOpen LL 0.60 vs 0.80; WindGFour LL 1.21 vs 0.06).
- Cause: route inputs measured in the air frame. On the same flights the air route has 1927 turn-backs against 291 on
  the ground (wind-estimate noise, pilots' courses not independent of the wind). Adding wind drift to a noisy air
  route double-counts bending; the calibration (ε at its 1 rad bound, l_φ → ∞) has no handle on ground detections.
- In the data, turn-backs are mostly a goal: open 0.12 vs returned 6.2 per 100 km in LL. Random reversals must be rare
  in lowland and come from terrain (dead-end valleys) in the mountains.
- The pass rule (inside a band from 126k flights, ±0.01) is a test no few-parameter model can pass; it hides what
  the model gets right.

## Design (simplest that can answer)
1. **Route measured on the ground, open flights only, per terrain.** Inputs: leg-length survival S(l) between ground
   turn-backs, the course wobble (bending) from the short-u part of the ground C_0(u) of open flights, the ground
   turn-back rate of open flights. No separate wind drift: the wind is already in the ground route. The wind rung
   becomes a split check: inputs per wind class (calm / strong), not an added drift.
2. **Goal:** homing switched on at a return time drawn from the data distribution of t_return (returned flights);
   one homing strength per terrain, calibrated on ShareRet only.
3. **Clock:** unchanged (data climb/glide intermittency, as in phase B).
4. **Calibration set (declared before running, excluded from validation):** S(l), C_0(u ≤ 2 km) open, RateTbOpen,
   ShareRet. Everything else is **validation**: α* flight and open at 9350 s, α*(τ) curves, CMinOpen, CAllOpenTenKm,
   PZeroOpenTenKm, CMinRet, RateTbRet, ShareBtw, HalfCross, EndlessR*, CrossTenDataRet, RetraceOneDiff, ReachShare,
   first passage, wind classes (WindG*, WindRetGround*).
5. **Scoring, fixed before the run:** per validation target report model, data, band, relative error; classes
   "in band", "close" (|rel. error| ≤ 15%, or ≤ 0.05 absolute for α*, C and p_0 values), "miss". Also the terrain
   contrast: does the model reproduce the LL→HM change (ratio or difference) within 25%? Model bands from the 30
   input draws (bootstrap of the inputs) on a 10% subsample.
6. **Ladder and ablations kept** (one ingredient at a time; leave-one-out of bending, reversals, homing, clock), so
   the paper says which ingredient makes which observable — that is the result, more than the pass count.
7. **Phase B stays** as the air-frame variant in the SI: it shows why the route must be measured where the targets
   are (honest negative).

## Not now (only if needed)
Pilot heterogeneity, wind-dependent courses in the air frame, terrain maps in the simulation.

## Revision after the design critic (2026-12-10 night) — supersedes points 1, 2, 4, 5 above
1. **Inputs on all flights, outward part only** (departure → farthest point), last leg censored (Kaplan–Meier): S(l),
   C_0(u). Open flights are selected on outcome (no late reversal), so open-only inputs understate reversals. Report
   open-only vs all-outward inputs side by side (if they agree within band: "one outward walk").
2. **True reversal hazard fitted so that the DETECTED simulated S(l) matches the data S(l)** (simulation through the
   detector, as for ψ): the wobble must not be counted twice.
3. **Homing, measured directly, not calibrated on shares:** the decision to go home happens with probability
   1 − ShareOpen (input) at a time drawn from t_return of all non-open flights (input); the homing strength comes from
   the measured alignment of the heading with the bearing to take-off on the real way home (mean cosine after the
   farthest point, per terrain). Then ShareRet vs ShareBtw (the split of non-open flights) is a test.
4. **Wind leaves the main model:** ground inputs contain it. Wind stays in the theory (drift term) and phase B
   (air frame) goes to the SI as the variant that fails, with the reason.
5. **Targets in three groups, declared in code:** input (S(l), C_0, rate open, p_0, ShareOpen, t_return, homing
   cosine), consistency (renewal/factorization/detector/selection: CAllOpen, CMinOpen, α* open, PZero, CMinRet,
   CrossTen, existence of HalfCross/R*), **test**: α* at 9350 s and α*(τ) of ALL flights, ShareRet/ShareBtw split,
   RateTbRet and HalfCross lag (timing, with the t_return caveat), RetraceOneDiff, ReachShare50km open, and the
   terrain contrasts of these.
6. **Scoring without a pass count:** forest plot per test observable, model band (30 input draws) vs data band;
   absolute difference for α*, C and shares (points), log-ratio for rates; terrain contrast as a difference (log-ratio
   for rates). The same plot for phase B.
7. **Surrogate test on real tracks (cheap, data only):** replace each non-open flight's way home (after the farthest
   point) with outward legs resampled from the same terrain (same clock), recompute α*(τ) of all flights. If α* < ½
   disappears, homing is necessary without any calibrated model. Bootstrap as the motion freeze.
