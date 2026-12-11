# Model v2: a general stochastic process from a kinetic equation (plan, 2026-12-11)

**Matteo's aim.** Reproducing paragliding is not the point. The point is one stochastic process that describes this
motion and generalizes to other contexts: intermittent, correlated (persistent), constrained by the terrain, and with
turn-backs and a return home. It is written as a kinetic equation and reduced step by step to coarser descriptions
(telegraph, then Fokker-Planck) at growing lags. Where a reduction fails at long lags, say so and use the right coarse
description, keeping the same spirit: from the kinetic level down, one scale at a time.

**Why v1 is not enough** (model-v1-final, 0af9587): it is a simulation of ground routes, qualitative only.
- 22 of 31 observables are outside the data band, sizes are off by ~2×, and the return timing is wrong.
- The worst miss is that open flights have too little heading memory in every terrain (CMinOpen, CAllOpenTenKm,
  PZeroOpenTenKm).
- It has no kinetic equation and no reduction.

What v1 established and v2 keeps:
- the rule (α* < ½ needs C < 0; Poisson reversals with symmetric angles never give it);
- the surrogate on real tracks (way home replaced: HM 0.335 → 0.62-0.75; goal-free model +0.045 only);
- the ablation result (homing carries the mountain fall).

## The process (to be fixed in step 1, after the diagnosis)
Phase-space density f_s(x, θ, t), with internal state s and heading θ (2D).
- **Intermittency (the clock):** a moving state M (glide, speed v) and a stopped state S (climb or search: zero ground
  speed, or wind drift only), switching with rates k_MS and k_SM. These are measured. Check the dwell-time laws:
  exponential gives a Markov switch; a heavy tail gives CTRW-like trapping.
- **Persistence:** in M, heading diffusion D_θ plus jumps (turn-backs) at rate λ with an angle kernel K(Δθ).
- **Terrain:** an axis field n(x) from the relief, the valley direction, where it exists. Turning is anisotropic and
  relaxes toward ±n(x) (an "alignment" potential for θ), and the strength depends on the relief class. This is the
  candidate for the missing open-flight memory: routes follow valleys, so headings stay correlated longer than free
  diffusion allows.
- **Return:** a mode flag, out or home. The switch out→home has a hazard that depends on the time of day (the synthetic
  clock) and on the distance from take-off (measured). In home mode, θ is biased toward the take-off direction (a von
  Mises bias of measured strength).
- **Parameters:** every parameter is measured directly from the tracks, never fitted to a target. The targets (α*,
  C(u), shares, turn-back rates, reach, return timing) are tests only.

Kinetic equation (sketch):
∂t f_M + v e(θ)·∇f_M = ∂θ[D_θ ∂θ f_M + A(x,θ) f_M] + λ ∫ K(θ−θ') f_M(θ') dθ' − λ f_M − k_MS f_M + k_SM f_S,
∂t f_S = k_MS f_M − k_SM f_S (+ wind drift),
with the home-mode copy carrying an extra bias term toward the take-off.

## Reductions (step 3), each with its validity range and crossover lag
1. **Telegraph.** The first angular moment closure (density + flux) with intermittency gives an effective speed
   v·p_M and a persistence time set by D_θ, λ and K. In 2D it closes only for D_θ > 0 (v1 judges, M2: it fails for
   near-full reversals with l_φ = ∞). Handle this explicitly, or use the MSD-level telegraph.
2. **Fokker-Planck at long lags:**
   - Out mode: anisotropic diffusion, with the D tensor from the terrain field.
   - Home mode: a drift toward the take-off, which acts as a time-dependent confining potential. This is where α* < ½
     appears at the FP level, as a transient of confinement, with no anomalous mechanism. Derive α*(τ) from it.
3. **Where FP fails** (heavy-tailed stops, or finite-trip effects): give the right coarse description (fractional or
   CTRW), or the exact finite-time solution, and the lag where the switch happens.

## Steps
0. **Diagnosis, cheap and data only.** Settle why open-flight heading memory is longer than v1's and what sets the
   return timing, before choosing the ingredients.
   - (a) Heading memory C(u) of open flights against alignment with the valley axis (relief-derived n(x)), per relief
     class.
   - (b) The hazard of turning home against clock time, elapsed time and distance.
   - (c) The dwell-time laws of glide/search/climb (Markov or not).
   - Already known from the motion paper (motion-v1-final); reuse it and do not redo it.
     - (c) is answered: glides, climbs and breaks have exponential tails; searches fit neither an exponential nor a
       power law (motion, durations section).
     - (a) is partly answered: routes lie near crest lines (motion Sec. "turns", crest share and the rotated null), but
       matching heading memory to the crest network failed and was dropped. The model needs a local axis field it can
       use in an equation, and the strength with which that field holds headings. These are new input measurements.
     - (b) was left open on purpose (motion is descriptive). The hazard of turning home is a model input.
   - New measurements go in the model paper as measured inputs, citing motion; the motion paper is not reopened.
1. **Fix the process.** The ingredients are those the diagnosis supports; every one carries a claim that depends on it.
   Write the kinetic equation.
2. **Exact simulation** of the kinetic process with the measured parameters.
3. **Analytic reductions** (telegraph, then FP), with their crossovers. Check each against the simulation.
4. **Test against the data:** a forest plot of the targets and an ablation ladder. An ingredient stays only if it
   moves a target beyond its tolerance.
5. **Generalization.** One other system with the same structure: central-place foragers (seabird trips from a colony
   from public Movebank data, or bees), or human mobility with preferential return. Same process, its own measured
   parameters; show which terms matter there.

## Rules
- Simplest model that works.
- No fake fitting.
- Measured and extrapolated kept apart.
- Every claim calibrated to its band.
- The theory is presented as known where it is known (v1 judges, H3: cite Lovely-Dahlquist, Taktikos, Detcheverry,
  Großmann).
- Product: the model paper (PRR), rewritten when steps 0-4 are done.
