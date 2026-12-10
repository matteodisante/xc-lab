# Model paper: message after phase C (decided 2026-12-11 night)

- Theory (exact, stationary walks): α* < ½ needs the heading memory C to turn negative; random (renewal, Poisson)
  reversals never make it negative; a rhythm (regular legs) or a goal (homing) can. Finite flights and departure break
  stationarity: state it next to every data reading.
- Data, model-free (surrogate on real tracks, surrogate.json): replacing each non-open flight's way home by outward legs
  of the same terrain lifts α*(9350 s) from 0.325 [0.291, 0.359] to 0.747 [0.736, 0.758] in high mountains and from 0.671
  to 0.883 in low mountains; lowland unchanged. The fall below ½ needs the real way home.
- Minimal ground-frame model with measured inputs (targets_ground.json): reproduces the terrain order of α* and of the
  return shares, but not the sizes (α* contrast −0.34 vs −0.64; returned share too low; return timing and return
  turn-back rates with the wrong terrain sign). Ablation: homing carries the mountain fall (α* +0.11/+0.27 without it in
  LM/HM) and the return shares; bending carries memory; the clock is not needed over the ground.
- Phase B (air frame) in the SI as the variant that fails, with the reason (air inputs double-count bending).
- Message for PRR: what makes a walk spread slower than diffusion is a goal or a rhythm, never random reversals; in
  soaring flight it is the way home — shown on the real tracks without a model; a minimal model with measured inputs
  gets the order but misses the timing of the return, which points to terrain-dependent decisions.
- Honest negative kept in the abstract: the model is qualitative.
