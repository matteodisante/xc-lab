# Deck sync after the three-factor refreeze (2026-12-10)

Claims changed in paper_motion_{full,prose,outline}.tex that the deck (meetings/2026-12/motion_paper) must mirror.
Macros only; names below are the macros to quote.

## Air frame (Sec. "turns", abstract, Answer box, Discussion, SI s:air)

- Old: "in the air the ratio lies between about 0.9 and 1.8 depending on the wind calibration" (hand-typed 0.9, 1.2, 1.8).
- New: with the wind calibrated per terrain (k* = \AirCalKLL, \AirCalKLM, \AirCalKHM), open high-mountain routes turn back
  \vb{AirCalRatioHM} times as often as lowland ones through the air (band excludes 1); low mountains are not
  distinguishable from lowland (\vb{AirCalRatioLM}). A larger wind scale lowers the ratio: common scale 1.2 gives
  \vb{WindScaleRatioUpHM} (not distinguishable from 1); scaling 0.8 to 1.2 moves it from \WindScaleRatioDownHM to
  \WindScaleRatioUpHM. The claim rests first on the ground ratio and calm days (\vb{WindRatioCalmHM}).
- Nominal pooled ratio is \vb{WindScaleRatioNomHM}; calibrated at high-mountain winds \vb{AirCalRatioStdHM}.
- Table t:windcal now also holds the air rates at k* (\AirCalRate{LL,LM,HM}) and the ratios.
- No "0.9", "1.2", "1.8", "0.9--1.8" anywhere.

## Thermal reuse promoted to the body ("Also found" of the coming-home section)

- Old: "return climbs reuse the pilot's own climbs as often as other pilots' climbs of that day; with no null that keeps
  the corridor, this stays a description" (SI only).
- New: in high mountains \vb{ThermalReuseDataHM}% of return climbs lie within 500 m of an outward climb, against
  \vb{ThermalReuseCorridorNullHM}% when the outward climbs are moved 2-10 km along the same way out (corridor null):
  excess \vb{ThermalReuseDataMinusCorridorNullHM} points. Same-day other pilots: \vb{ThermalReuseSameDayHM} vs
  \vb{ThermalReuseSameDayCorridorNullHM} moved; other days \vb{ThermalReuseOtherDayHM}; rotated null \ThermalRotatedAlps
  (Alps, leaves the corridor). Reading: the excess is a place shared by the pilots of that day, consistent with thermal
  sources fixed by the relief, no sign of a personal memory. Low mountains and lowland: data and corridor null not
  distinguishable (\vb{ThermalReuseDataMinusCorridorNullLM}, \vb{ThermalReuseDataMinusCorridorNullLL};
  \ThermalReuseNTbLL lowland turn-backs). Wording: "consistent with", never "pilots exploit".
- Figure f:thermal (thermal_reuse) is now a body figure after f:comeback, panels: (a) own vs corridor-shifted null vs
  rotated null; (b) same-day others vs their shifted null vs other days.
- The schematic story/tikz/thermal_reuse.tex (used by the deck at its slide ~608) now has three panels: (a) reuse,
  (b) corridor null (outward climbs moved 2-10 km along the way out), (c) rotated null; it is taller than before.

## Bands that now reach their null (wording changed)

- Retrace excess at 1 km: low mountains \vb{RetraceOneDiffAllLM} and Pyrenees \vb{RetraceOneDiffAllPyr} are "smaller,
  with bands that reach 0" (was "+0.07 / +0.06" quoted as an excess). Alps \vb{RetraceOneDiffAllAlps} unchanged.
- Heading reversal after a returning turn-back exceeds the detector null "in the mountains" (was "on every terrain");
  lowland difference \vb{CrossTenDiffAllLL} not distinguishable from 0.
- Pyrenees vs Alps retrace: not distinguishable (overlapping bands); was "the Pyrenees retrace less".
- Pyrenees alpha at 9350 s \vb{AlphaFlightNineThreeFiveZeroPyr} reaches both 0 and 1/2: only the Alps fall below
  diffusion at 2.6 h (high mountains as a whole still do: \vb{AlphaFlightNineThreeFiveZeroHM}).
- Low mountains own minus same-day thermal share \vb{ThermalOwnMinusSameDayLM}: not distinguishable (was "own lower").
- Noise control: lowland air rates with 1 m/s noise are above the nominal ones in every class but within the nominal
  bands (was "raises the lowland air rate").
