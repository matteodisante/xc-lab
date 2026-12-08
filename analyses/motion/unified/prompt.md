# Task: a unified stochastic model of cross-country motion (Alps, Pyrenees, hill, plain): kinetic equation → Fokker-Planck where it exists, turn-backs, group effect, first passage times

You work in xc-lab (read CLAUDE.md; the global rules on delegation, memguard, RAM and tokens apply). Report in English,
chat in Italian. Lab report, not thesis: speed and clarity first.

## Goal
ONE model for the motion of flights in four populations (Alps, Pyrenees, hill, plain; coast out of scope). Same equations
everywhere; populations differ only in parameter values. Start from a kinetic description, reduce it to a telegraph /
drift-diffusion (Fokker-Planck) equation where that limit exists, and say where it does not. FIT some observables,
PREDICT others: the predictions are the test of the model.

The work is split in two sessions. First create `analyses/motion/unified/plan.md` with this whole spec (Parts A and B),
then do Part A only. Part B is for the next chat; leave its recipe in plan.md and in the logbook.

## The model (one parameter group per ingredient)
1. Route topology = heading autocorrelation C(u), u = arc length along the route. Starting hypothesis: heading θ(s) with
   persistence length ℓ, attracted to the course direction φ with von Mises strength κ. For fixed φ,
   C(u → ∞) = c∞ = [I₁(κ)/I₀(κ)]²; the relaxation to c∞ is not a single exponential (solve the angular operator, or
   take the small-fluctuation limit when κ ≫ 1). Measured C drops to ~0.80 within 250-340 m, then decays slowly: a second
   short scale stays only if it moves a predicted curve beyond the tolerance.
2. Clock = two-state renewal (fast/slow phases), light tails, as the data show: no heavy tail (every Lomax has μ > 10 or
   sits at the bound μ = 3000, i.e. exponential; searches are lognormal, so phase-type durations may be needed; laws in
   durations/out/*/durations.json). Parameters: v, fraction moving f_m, duration laws.
   No separate wind term: C is measured on the ground route, which already contains the climb drift (the wind → route
   test is postponed; do not reopen it).
3. Turn-backs at the turn points: the negative lobe of C that pushes α* below ½ in the mountains. Facts to respect:
   - Flights kept are open distances only (DECLARED_OPEN = Dist libre, 1 pt, 2 pts, 3 pts; decomposition/selection.py:38):
     no triangles or closed courses in the data. A closed-course regime is theory only, if mentioned at all.
   - Turns at exponential (Poisson) times with a turn-angle law symmetric about 0 give no negative lobe; same-sense turns
     of angle ψ give C = e^(−λu(1−cos ψ))·cos(λu sin ψ), a weak damped lobe; regular legs give a strong one
     (deterministic: C = 1 − 2u/L for u < L).
   - The measured lobe is a finite-flight effect (turnback_facts.py: the pooled lobe mixes length classes; the lobe
     sits at a fixed u/L). So model turns at fixed fractions of the declared length L, on fixed-L cohorts
     (lowland/cohort_memory.py, model/turnback_facts.py), not as a stationary renewal process.
   - Turn parameter = 0 should describe plain and hill IF the data say so: measure it, do not assume it.
4. Group effect (Part B): test whether "group = shifted parameters" reproduces the SHAPE of the gap G − A against the lag.

Reduction chain (derive on paper, appendix level): kinetic equation in (x, θ, state, course) → moments / Chapman-Enskog →
telegraph → drift-diffusion with drift along the course. Correct coefficients (fixed φ, heading in arc length, A = I₁/I₀,
D_S = diffusion coefficient of the clock in arc length):
D_∥ = A²·D_S + v̄·∫₀^∞ Cov[cos(θ−φ)](u) du,  D_⊥ = v̄·∫₀^∞ ⟨sin(θ−φ) sin(θ'−φ)⟩(u) du.
Then the course: straight (ballistic forever: plain?), legs with turns (diffusive or subdiffusive beyond L). State that
inside real flights of finite length the diffusive limit is not reached in the mountains (α* < ½ comes from turn-backs).
Consistency of the kinetic Monte Carlo against MSD(τ) = E_S[M_R(ΔS(τ))] of model/asymptotic.py is a unit test, not a
result (independence holds by construction). Note: the real flights have a route-own-clock link (factorization bump 2.3%
at 1230 s, 0.7% with the rolled clock; logbook 2026-12-07, commit 831a653) that an independent model cannot produce: say so.

Tolerance (decides whether an ingredient stays): 0.01 in α*, or the half-width of the bootstrap band if larger.

## Part A (this session)
1. Turn-backs in the data: where they happen. Detector on the coarse-grained route (heading change > ~120° within a window
   of a few km; choose and justify), rate per 100 km by population, by declared type, and position u/L along the flight.
   NO existing cache holds positions (model/run_model.py save(): lag sums and 1 s speeds only; pieces are cut by the 90% mask):
   this needs a new streaming pass over the cleaned fixes (decomposition/cleaned.py). Measure one chunk with
   /usr/bin/time -l first; caches on SSD_DATA/xc-lab if SSD_DISANTE is full, folder named by parameters + PARAMETERS.md.
   Write the per-flight coarse routes (time, x, y, declared type, L) so that Part B can reuse them for first passages.
2. Fits per population: route parameters from C(u) on fixed-L cohorts; clock parameters from the duration laws.
3. Kinetic Monte Carlo of the fitted model; PREDICT α*(τ) of route, route + clock and flight, and the turn-back rate;
   compare with decomposition/out/<mode>/<pop>/decomposition.json and the cohort C.
4. STOP: show Matteo in ≤ 15 lines the equations, the parameter table, what is predicted right and wrong. Wait for OK.
5. Report with skill lab-report: analyses/motion/unified/report/unified_model.tex + unified_model_synthetic.tex, macros
   generated by a script with tests, figures over tables. Story: one model → four populations → what it predicts, what
   it misses. Derivations in appendices.

## Part B (next chat; recipe in plan.md)
- First passage: time to first reach distance r from the start (and progress r along the course). Landing is a competing
  event, not independent censoring (slow pilots land): use the cumulative incidence of "reach r before landing" and
  quantiles (median), not Kaplan-Meier and not a mean that may not exist. Model: kinetic Monte Carlo with a landing
  hazard (simplest: landing time drawn from the population's flight-duration law; state the assumption, then test it).
  Analytic guide: progress along a straight course with drift V̄ gives an inverse Gaussian law (mean r/V̄) when
  r·V̄/D ≫ 1; radial distance with random legs is 2D-diffusive (T ~ r²/4D). Compare by population and S/A/G.
- Group: fit the model on the group cache (its C differs from the pooled one: hill pooled C(10 km) .47, S/A/G .56/.66/.72).
  Shape test of G − A only where the band excludes 0 (in the plain it contains 0 at 300 s and 3000 s; gap lags stop at
  9350 s); otherwise qualitative.
- Add both as sections of the same report.

## Known facts (verified 2026-12-08; recheck those you rely on)
- H of the flight (decomposition.json, key window.H.flight.value): plain 0.95, hill 0.92, Alps 0.81, Pyrenees 0.83.
  The H windows differ by population.
- C(u) at 1/10/29/63 km (model/out/{lowland/plain,lowland/hill,mountain/alps,mountain/pyrenees}/autocorr.json,
  route.C.route.value, lags route.u_m): plain .76/.68/.65/.69, hill .69/.47/.41/.54, Alps .66/.29/.07/−.06,
  Pyrenees .61/.24/.11/.08. Tail: exp better only in the Alps; plain and Pyrenees "power".
- The level of C rises with flight length L (selection: long flights are straighter): the pooled rise beyond ~25 km is
  selection. Plain: slow decay with no length scale (cohort_memory.json: exp wins on 20-80 km cohorts, power on 80-320 km;
  exponential ℓ grows 64 → 1049 km). The exponential-tail asymptote of model/asymptotic.py (α* → ½) is not valid for lowland.
- Clock spreads little: α*_clock ≥ 0.95; factorization error ≤ 2.3% mountain, 0.8% plain.
- Group gap G − A in α*: plain 0.009, hill 0.019, Alps 0.026, Pyrenees 0.034; C at 10 km S/A/G plain .74/.77/.78,
  hill .56/.66/.72, Alps A .36 → G .42.

## Read first (only these, then grep)
Newest entry of logbook/2026-12.md; analyses/motion/README.md; the two synthetic reports
(analyses/motion/mountain_motion/mountain_motion_synthetic.tex, analyses/motion/lowland/report/lowland_motion_synthetic.tex).
Reuse, do not rewrite: model/asymptotic.py, model/autocorr.py, model/turnback_facts.py, durations/ (README_vilpellet.md,
durations.json), group/ (model.py, caches), lowland/compare.py, lowland/cohort_memory.py, decomposition/cleaned.py.

## Way of working
- You (main model): design, derivations, briefs, review, report. Sonnet agents (skill agent-brief) for the detector,
  fits, Monte Carlo; independent ones in parallel. Every quoted number has a test_*.py. Data commands via
  common/memguard.sh (8 cores, ≤ 14 GB total).
- Simplicity rule: an ingredient stays only if it moves a predicted curve beyond the tolerance. No rare tool unless a simple
  one fails; then explain it in 3 plain lines.
- One adversarial pair (opus, opposed mandates, at most 2 rounds) only on the final claims of the report.
- Commit only your own files. Logbook entry at the end (skill logbook-entry), with the recipe for Part B, then commit.
- If the context passes ~150k tokens, write the logbook handover and tell Matteo to open a new chat.
