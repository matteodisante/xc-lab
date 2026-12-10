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
