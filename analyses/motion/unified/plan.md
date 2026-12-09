# Unified model of cross-country motion: plan

Status: Part A closed 2026-12-09 with the lab report `report/unified_model.tex` + `_synthetic.tex` (fits v3, MC mc_v3, telegraph v3).
p(L_F) (fits v4, model M5) tried and dropped: no Alpine lobe, alpha* over hours unchanged. Next ingredient to test: a course that
retraces the way out after a turn-back (analyses/motion/turns_plan.md). Part B waits for the model paper (story/plan.md, step 3).

## Spec (from prompt.md, 2026-12-08)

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

## Design decisions of Part A (2026-12-08)

**Route.** Heading θ(s) = φ(s) + δ(s), s the arc length.
- Detours δ: dδ = −κD sin δ ds + √(2D) dW, D = 1/(κ ℓ_d). Stationary law von Mises(κ); for κ ≫ 1 an OU process with
  relaxation length ℓ_d. C_δ(u) = ⟨cos(δ(s+u) − δ(s))⟩ goes from 1 to A² = (I₁/I₀)² with several rates: computed exactly
  from the generator in the Fourier basis (tridiagonal matrix, |n| ≤ 40), not from the small-fluctuation limit.
- Course φ: (i) a slow free wander, dφ = √(2/(c L)) dW, memory length c·L proportional to the route length L of the piece
  (why: the exponential ℓ of the plain cohorts grows with L, and the lobe sits at a fixed u/L); (ii) K = number of turn
  points of the declared type (Dist libre 0, 1 pt 1, 2 pts 2, 3 pts 3); leg fractions ~ Dirichlet(a) (changed 2026-12-08
  from equal legs: the detected turn-backs are spread over the flight, U-shaped in u/L; a → ∞ equal legs, a = 1 uniform
  independent positions, which give no negative lobe for K = 2); each is a
  turn-back with probability p, with |ψ| from the measured law of the detected turn-backs and a random sign, else no turn.
- Independence of δ and φ gives C(u) = C_δ(u)·C_φ(u). Parameters per population: κ, ℓ_d, c, p, a, fitted on the fixed-L
  cohort C(u) (classes of lowland/cohort_memory.py) with the real mix of L and type in each class. p = 0 allowed (plain?).
- Pieces, not whole flights: the cohorts and the fractions k/(K+1) refer to the route length of a kept piece (mountain pieces
  are cut by the 90% mask and gaps). Approximation, stated; the detector reports the share of flight length the pieces cover.

**Clock.** Two-state renewal: fast phase (glide) with the population's glide duration law and arc-length speed v_f; slow
phase (search + climb) with its duration law and net chord speed v_s. Laws from durations/out/<mode>/<pop>/durations.json.
f_m = E[T_f]/(E[T_f] + E[T_s]). Independent of the route by construction.
Duration laws (Matteo, 2026-12-08): one family for every population, parameters per population (same equations, different
values). Gamma for both phases: it is the best AIC for the break in plain, hill and Pyrenees, second in the Alps (ΔAIC 474 to
the lognormal); for the glide it is best in plain, hill and Pyrenees, behind the Lomax in the Alps. Parameters fitted on each
population's durations.json (x0 = 15 s). Check: rerun the MC with durations drawn from the empirical Kaplan-Meier survival of
each population and show that α*(τ) moves less than the tolerance (with light tails only mean and variance matter
asymptotically; the transient is where the Alps could differ).
Later, only if needed: a three-state semi-Markov chain (glide, search, climb; measured transitions; search and climb laws),
if that check differs in the transient or if the physics of the phases becomes the question.

**Turn-back detector.** Coarse route of the cleaned fixes: next point = first fix at ≥ d0 = 500 m from the last kept point
(removes the circles of the climbs, ~100-200 m wide). At each point the angle between the chords of W = 3 km before and after;
a turn-back is a local maximum above 120°, merged within W. Why W = 3 km: above the detours (C drops to 0.8 within 300 m)
and the drift of one climb, below a leg (tens of km). Sensitivity W ∈ {1.5, 6} km, threshold ∈ {90°, 150°}: rates only.
Reference: the K turn points of the best course (`course.best_course`, branch motion-second-round): share of detected
turn-backs within W of a scored turn point. Same detector on the model's route + clock → predicted rate (not fitted).

**Fit / predict.** Fitted: route (κ, ℓ_d, c, p, a) on cohort C; clock on the duration laws. Predicted: α*(τ) of route, route +
clock and flight (flight = route + clock: motion inside slow phases not modelled, compared from 60 s on), the turn-back rate
per 100 km and its position u/L, the cohort C beyond the fit window. Unit test: MC route + clock against
E_S[M_R(ΔS)] (model/asymptotic.py).

**The point of the report (Matteo, 2026-12-08).** The simplest single model that reproduces the largest number of facts,
parameters changing with the terrain, analytic formulas wherever they exist, and a robustness analysis. The kinetic level
must be shown to be needed, not assumed: an ablation ladder of nested models, each adding one ingredient,
M0 straight line at v̄ → M1 + two-speed clock → M2 + detours (κ, ℓ_d) → M3 + course wander (ℓ_φ) → M4 + turn-backs (p, a),
against a list of facts: α* at 60–600 s, H of the flight, α* at long lags (< ½ in the mountains), cohort C(u) with its lobe,
turn-back rate and u/L, factorization route × clock (Part B adds first passage and group gap). The central figure is the
grid fact × model (reproduced within tolerance or not), so each ingredient is justified by the facts it alone brings
(turn-backs: the lobe and α* < ½; heading memory: the ridges in the mountains, the wind in the plain). Robustness: parameter
bands propagated to the predictions; detector W and threshold; fit window and classes; seeds.

**Kinetic equation in the form of an active Brownian particle (Matteo, 2026-12-08).** The report writes the model as the
equation of f_i(r, θ, t) of an active Brownian particle (Wikipedia "Active Brownian particle"): self-propulsion v_i that
switches between two states (rates k_ij, or phase-type states for non-exponential durations), rotational diffusion
D_r,i = v_i D (the heading noise is per metre), a torque −κ D v_i sin(θ − φ) towards the course, φ jumping at the turn
points (fractions of L: s is a variable, or legs one by one), no translational noise in the first version. Then
reduction: kinetic level (all lags) → moments → telegraph → drift-diffusion in r (τ much longer than the relaxation times,
and only where the legs are long enough: not reached inside mountain flights).

**Report figure of real tracks (Matteo, 2026-12-08).** Early in the report, before any statistics: real open flights from
the coarse routes of A1, one per declared type (Dist libre, 1 pt, 2 pts, 3 pts) in the Alps, plus one plain flight, with the
scored turn points (best course) and the detected turn-backs marked. Point: what a turn point is; open types admit up to
3 turn points; a declared open flight can go out and come back, ending near its start, and this is what makes the
negative lobe of C and α* < ½. Pick typical flights (count of turn-backs near the median of their type), not extremes.

## Part B recipe (next chat)

1. Read this plan and the newest logbook entry; the coarse routes of A1 (`/Volumes/SSD_DATA/xc-lab/motion/unified/<A1 folder>`,
   time, x, y every 10 s, type, L, population) are the data.
2. First passage, data: per population and S/A/G, the cumulative incidence F_r(t) of "reach distance r from the start before
   landing" (landing = competing event), median time where F_r crosses half of its plateau; r = 5, 10, 20, 50, 100 km; flight
   bootstrap bands. Same for progress r along the course (the chord start → farthest point).
3. Model: the kinetic MC of A with a landing time drawn from the population's flight-duration law (state it, then test
   whether slow pilots land early: duration vs mean speed). Analytic guides: inverse Gaussian for progress with drift
   (r V̄/D ≫ 1), T ~ r²/4D for radial distance with random legs.
4. Group: fit the route parameters on the group cache (group/run_group.py; S/A/G C differs), shape test of G − A only where
   its band excludes 0; otherwise qualitative.
5. Add both as sections of report/unified_model.tex and the synthetic version; tests for every quoted number.
