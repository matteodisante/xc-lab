# Critic report: story/paper_groups_outline.tex (v4, 2026-12-10)

Verdict: the bias diagnosis in Sec. III is right and well argued. The replacement design is not yet clean. The ITT label is not decided from the past alone, and a crude split of the frozen ITT caches flips the sign of the high-mountain result depending on when a window starts relative to the group's start. Hold the HM "small loss over an hour" as unestablished until a past-only label is run. The LM fewer-turn-backs result is the most robust number in the paper, though its size at short L is probably inflated by the same mechanism. Several class-level claims are forking-path picks.

Line numbers refer to story/paper_groups_outline.tex.

## Major

1. **The ITT label uses the future (L52, L225-226, L433-434: "the label uses only the past", "conditions on nothing that happens after t").**
   - Problem: a pair counts as in contact only if its interval lasts at least τ* = 38.1 min (M3, L418-420; methods/group-identification/contacts.py: "minimum duration tau*" applied afterwards). So labelling t as G requires the contact to continue up to 38 min after t whenever t is in the first τ* of the interval. Labelling t as A likewise means any contact under way at t did not reach τ*. Two smaller leaks: (a) a window exists only if the flight lasts to t+L (itt_windows.flight_windows), which conditions on survival; (b) "position" is (t + L/2 − a)/(b − a) with b the landing (v4.read_itt). That makes it a post-treatment covariate, and it is the window middle, not the start as written at L237 and M5.
   - Evidence (light run on the frozen caches, /private/tmp/claude-501/s/679499283491/scratchpad/itt_split2.py): 55% of G time lies within the first τ* of its G stretch. ITT windows, all terrains pooled (HM dominates), unpaired, no bootstrap, reweighted to the position deciles of the G windows. α* between 1500 and 2760 s at L=4000: A 0.859; G starting < τ* after the stretch start 0.848 (−0.011); G starting ≥ τ* after it 0.876 (+0.017). At L=2000 (710-1500 s): A 0.873, G early 0.873, G late 0.886. The "loss over an hour" sits entirely in the windows whose label depends on the future. Windows that could be labelled online show a gain. Supporting sign: at the same lag the three L give different gaps (Fig. 2; LM at 700 s: L=2000 ≈ +0.006, L=4000 ≈ 0; HM at 700 s: +0.003, 0, −0.003). A pure lag effect would agree across L.
   - Fix (the deciding test):
     - Rerun v4 test1/6 and v5_class with a past-only label: G at t only if the contact has already lasted τ* by t; A at t only if no contact is under way at t.
     - Run a placebo: give the real tracks the same ITT pipeline with labels from the time-shifted null pairs of M3. Any gap there is definitional.
     - Use elapsed time since departure plus distance at start in place of the landing-normalised position.
     - Remove "conditions on nothing after t" until then.
   - Severity: **major**. The title, abstract and Secs. IV and VI rest on it.

2. **At long L an ITT G window contains the group's end, and the group's end is a route divergence by definition (L143-146, L211-214, L365-367).**
   - Problem: Box 1b draws exactly this. The ITT G window "keeps the turn", so 71% of HM G windows at L=4000 hold the bend that ended the group, while 37% of A windows hold a join (an alignment; share_contained A = 0.63). At long L the G−A contrast therefore compares "aligned, then split" with "alone, then often aligned". The HM negative gap growing with the lag and C_G − C_A < 0 at 10 km (L348-350) are the predicted signature of the definition. L367 marks "why joining lowers persistence" as open, but the definition is a ready candidate answer.
   - Fix:
     - The past-only label and the null-pair placebo of point 1.
     - Report the gap by time from the start to the group's end (window holds the end or not).
     - Add the A-side analogue (A window that joins) to Box 1.
     - Word the Reading at L365-367 as "may be the definition" until the placebo is done.
   - Severity: **major**.

3. **"Each is compared with its own alone time" (L48-49, Fig. 1 caption) does not match the estimator.**
   - Problem: G and A windows are pooled across paired flights, and the A weights are bin weights on position × hour (v4.compare_alpha). This is not a within-flight contrast, so flight-level composition leaks in. The paper's own LM result shows it: half the α* gain is open-flight composition (L308-313). The proposed remedy, class weights, conditions on an outcome (the mediator problem the text admits).
   - Fix: make the primary estimator within-flight. Weight each paired flight's A windows to its own number of G windows (then position × hour within the flight), or add a flight fixed effect. This removes flight-type composition without using ρ. Otherwise reword the abstract.
   - Severity: **major**.

4. **Forking paths and overstatement in class and L picks.**
   - (a) L314-316, "within class the gain lives in between flights": 1 of 9 LM class × L cells excludes 0 (L=1000 +0.018 [0.0015, 0.034]; L=2000 +0.019 [−0.002, 0.041]; L=4000 +0.008 [−0.035, 0.054]). Drop it or call it a hint.
   - (b) Abstract L61, L355, Take L376, "negative in every opening class": the open band at L=4000 is −0.006 [−0.014, +0.003], and the effect is present at L=4000 only. Say "negative point estimate in every class; band excludes 0 in between and returned".
   - (c) L267-268: the terrain contrasts are quoted at a hand-picked L for each (LM−LL at 2000, HM−LL at 4000). Quote all three L.
   - (d) L337 says HM is "zero at short L", but L=1000 is +0.003 [0.001, 0.005].
   - (e) Nine terrain × L α* cells: HM L=4000 (z ≈ 4) survives a 9-way correction. LM L=1000/2000 (z ≈ 2.6-2.8) are marginal. Also, the LM α* gain fails with class weights and without team flights at L=2000 (+0.011 [−0.002, 0.023]). Keep LM α* as "small, borderline" and lead LM with turn-backs.
   - (f) L317-319, "all nine ratios below 1": the cells are nested windows of the same flights, not nine independent tests, and 8 of 9 bands include 1.
   - Severity: **major** for (a)-(b), which are in the abstract and Take boxes. Minor for the rest.

5. **The lowland "nothing to decide" clashes with the motion paper's air frame (L384-389, abstract L53-55, L255-259).**
   - Problem: motion Sec. "Relief turns routes back, wind straightens them" finds open lowland routes turn back 1.5-1.9 per 100 km in the air against 3.1-3.7 in HM. The lowland's ground straightness is mostly wind drift. The groups paper measures α*, C and turn-backs over the ground only. Its lowland turn-back ratios (rates 0.04-0.12 per 100 km, bands 0.36-2.2) cannot see air-frame choices, and the α* ceiling (α*_A = 0.976) is drift.
   - Fix: turn-backs and C in the air frame for G/A (the motion pipeline exists, relief80_wind_air). At least remove "over the lowland there is nothing to decide".
   - Severity: **major** for the Discussion hypothesis, minor for the numbers.

## Minor

6. **Effect size context (L91-93, L362-364, L62-65).**
   - The gap is not held over a decade, so "2% per decade" does not apply. Integrating the frozen gap series (rms ratio = exp ∫Δ d ln τ) gives HM L=4000 −2.1% of rms displacement at 46 min, about 0.3 km on ~16 km. About a third of that is a short-lag deficit (−0.003 [−0.005, −0.003] from 10 s, present at every L, so not "near zero for a few minutes", L264). LM L=2000 gives +1.4% (~0.13 km on ~9 km).
   - Put the other ratios in absolute terms. LM turn-backs: 0.43 fewer per 100 km, one fewer per ~230 km of route. HM clock: +0.13 glides per hour (6.85 vs 6.72).
   - "Ten times the relief contrast" compares a 1000 s contrast with gaps at 1500-2760 s. Use the same lag.

7. **L248, "L=4000 spans about six cycles":** 66.7 min / 8 min is about 8 cycles.

8. **L249-250:** the spacing of turn-backs is quoted for open routes, but 64-67% of HM ITT windows are on returned flights. Quote the returned spacing too, or drop the bullet.

9. **L174-176 vs L215-220:** "a G stretch lasts 47 min, an A stretch 27 min" next to "group time ends sooner" reads as a contradiction. Explain that ITT start points sample time (length-biased): A time sits in long pre- and post-group stretches.

10. **L365 "sits on the route"** rests on C(10 km) only. The route-object α* gap is already in the freeze: HM L=4000 −0.0099 [−0.0145, −0.0054] (v4 test1 key, object "route"). Quote it and delete the "Later" item at L525.

11. **L207-210:** +0.022 (equal-windows cache, position only) and +0.026 (v3 cache, position × length × hour) are different window draws, so "leave it at" compares across caches. Fig. 2 has related labelling problems:
    - the bottom row is labelled "current design" while the text says "contained";
    - the bottom row has no L=4000;
    - "dashed" means raw on top and position-only below.
    Fix the labels and the caption.

12. **Fig. 3 caption (L327):** "G and A reweighted". Only A is reweighted; G is only trimmed to common support. The HM turn-back rate also falls 25% from L=1000 to 4000 (2.85 to 2.13 for G, 2.79 to 2.03 for A), more than any G/A effect. Explain it (edge margin, survival to t+L) or check it.

13. **L482-484 (S1):** "A−S grows (+0.10 HM): alone windows lie late and on returned flights". The sign is inconsistent, because late or returned time lowers α*. The contained cut keeps A stretches with T ≥ L, i.e. long cross-country flights. Reword.

14. **L177-179, "No launch gaggle":** the 0.01-0.02% is near zero because the stretch cache is cut at departure. It says nothing about gaggles. Also check whether contact time before the 3 km exit counts toward τ* in the identification run (contacts.py uses the flights' own departure and landing).

15. **L190-191, team proxy:** 55-61% of G hours need a baseline. A hours are 49-56% and S hours 30-38% (team_proxy.json), and the proxy flags 36% of all flights. State that it is weak. The LM turn-back ratio without team flights: 0.662 / 0.825 [0.668, 1.003] / 0.917.

16. **Abstract L47-48, "a sixth" of low-mountain flights:** 2667/19192 = 13.9%, about a seventh.

17. **L261, "grows along each L from about 5 min on":** the L=4000 LM curve stays ≈ 0 until ~17 min (Fig. 2).

18. **Style.**
    - No "A, not B" sentences and no false "A or B?" questions found.
    - Awkward: "the gain is no weighting problem" (L210). Say "richer weights do not remove it".
    - Jargon to define once in plain words or cut: estimand, intent to treat, mediator, common support, Kish ESS, pigeonhole bootstrap.
    - The title carries two findings after a colon. The HM half of it depends on point 1.

## Checked and fine

- Pigeonhole bootstrap at pilot × day keeps a flight's overlapping windows together.
- Weights are recomputed per draw.
- Distance at start is a pre-treatment state, and class weights are correctly called a sensitivity.
- Flight counts: 126 438 vs 126 512, a gap of 74.
- Motion macros match: cycle 8 min on all terrains, spacing 1.9 / 4.1 h, open rates 0.12 / 0.96 / 2.25, α* 0.943 / 0.809.
- HM L=4000 is robust across q (−0.011, −0.009), distance and class weights, and team flights removed (−0.0075). Robust in the statistical sense; the definitional question is points 1 and 2.
- LM turn-backs hold under base, distance and class weights at L ≤ 2000, and without team flights at L=1000.
