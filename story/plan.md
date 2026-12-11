# Plan to the two paper outlines (motion, groups)

Status: opened 2026-12-09. Goal: `paper_motion_outline.tex` and `paper_groups_outline.tex` reliable, clear,
complete and final (bullet points, prose last). Order of the papers: motion, groups, model.
Colours in the outlines: see `\Legend` in `outline_macros.tex`.

## The keystone: turn-backs

They matter for all three papers. Position taken in the motion outline (Sec. "Turn-backs: part of the motion"):
they are real motion and stay in the data. Every result is given on whole flights, plus the split into legs
(route cut at turn-backs) and turn-back rate, per terrain. "Without turn-backs" means the leg statistic,
measured, never a counterfactual flight. Long-lag exponents in the mountains are read as course geometry.

## Steps (in this order)

0. **Populations, decided 2026-12-09** (Matteo left the choice to Claude):
   - All declared flights, open AND closed. The CFD type is computed by the FFVL site from the uploaded
     track (optimised distance; flat triangle x1.2, FAI x1.4, free distance x1.0), so open/closed is a label
     of where the flight ended: selecting open flights selects on the long-lag displacement we measure, and
     drops two thirds of the mountain flights. Open vs closed becomes an analysed split (a driver of the
     route), never a filter.
   - Terrain = Hammond relief class of the WHOLE flight (map of analyses/groups/terrain.py), purity >= 0.8
     (0.9 as robustness): lowland (plains + hills: plains alone has 30 group flights), low mountains (87%
     outside Alps/Pyrenees: Massif Central, Jura, Vosges; new in motion), high mountains (98% Alps/Pyrenees).
     Mixed flights out. Region (Alps, Pyrenees, other) is a second axis, Suppl. only. Coast: motion Suppl.
   - Counts (open flights only, 0.8): lowland 9 293 (group 1 605), low 10 265 (1 482), high 22 760 (6 128),
     mixed 20%. Scratchpad counts of 2026-12-09; the table for all flights is step 0b.
   - Why not the old motion rule: its "hill" (ground 300-800 m) is mostly low mountains by relief.
   b. `common/populations.py` -> per-flight table (cache on SSD_DATA, PARAMETERS.md). Every rerun reads it.
1. **Turn-backs, motion side** (new chat, Opus high; Sonnet agents for runs). Starts from `analyses/motion/turns_plan.md`.
   a. Adversarial check of its five interpretation points (already specified there).
   b. Same cut (legs vs turn-backs) on plain and hill: are the legs alike on every terrain? (Was "later";
      now step 1.) Expected organising result: terrain acts on the route mostly through the turn-back rate.
   c. Turn-back rate at equal declared type, with bands.
   d. Why more turn-backs in the mountains: distance of each turn-back to the end of the massif / to flat
      ground, end-to-start distance by terrain, against the day's wind.
   e. Clock per terrain: rates per hour and time shares (motion Sec. "Route and clock"; feeds groups step 2e).
   No rewrite of the mountain_motion report: results go into the motion outline directly.
2. **Groups with the motion tools** (new chat after 0; can run beside 1).
   a. Rerun the route with the chords of every break (motion definition), then all route figures.
   b. G - A per terrain: alpha*, C*, at all lags; pooled only as first look.
   c. Low mountains: is the late rise of G - A real (flights left, bands, a few pilots or one region)?
   d. G - A on the legs, and turn-back rate of G and A: do turn-backs close the gap in the mountains?
   e. Clock G - A per terrain (Suppl.): same everywhere -> pooled clock stands.
   f. Clock units: rates/h and % of A in the body, seconds in Suppl.; time-budget histogram (slide 17) into the body.
   g. Then the `[to do]` already listed in the outline (four-term split on A and G, durations, thresholds, size).
3. **Model** (the existing chat, time-boxed): finish Part A as a lab report only (telegraph rerun on v3/v4, report
   + synthetic). Part B (first passage, group) waits: it belongs to the model paper, the last one.
4. **Outlines final**: after 1 and 2, turn red/violet points into black or drop them; one adversarial pair on
   each outline's conclusions.

## How every outline is checked (Matteo, 2026-12-09)

A paper is a path, not a set of analyses. Every line is rechecked against: is it really sensible? is it
interesting, and said in an interesting way? is it in the right order? is there one logical thread (each section
answers the question the previous one opened)? is it pleasant to read and to hear? Three readers: the adversarial
pair (numbers and claims) and a cold reader (thread, order, interest, pleasure).

Final panel on each outline, after the reruns, several independent judges (never one), then a reconciliation
round where they disagree:
- a top-physicist critic (strong model): where would a Nobel-level referee attack, and why?
- a storytelling judge: is the way it is told interesting, does it hold attention?
- a "what did we drop" judge, with the full inventory (scratchpad motion_inventory.md and the analysis folders):
  which valuable analyses were left out or buried?
- plus the adversarial pair on the new numbers.
- a skeptical reader who marks every place where they would ask "why did you do it this way?" or "are you
  sure?": each mark is fixed by giving the reason or the evidence at that point (body or Methods).

Closing every disagreement (Matteo, 2026-12-09: agents close them, not Matteo). After round 2, each
point still open is sorted:
- a question of fact (a number, a test, a check that could be run): a Sonnet agent runs the deciding
  test, with the claim and the counter-claim written as the two outcomes in its brief; the result
  closes the point.
- a question of judgement (is it a fair reading, is it supported, is it in the right place): a fresh
  strong arbiter (Opus), who has not seen the debate before, reads both positions with their evidence
  and rules, giving the reason; it may ask for one deciding test as above.
- one arbitration per point; if the arbiter's ruling leaves a point open, the claim is weakened to what
  both sides accept and marked as a hypothesis in the text.
Only choices of taste or of scope (what the paper should be about) go to Matteo, one line each.

Standard for both outlines: the reader gives time, so the messages are few and clear, how each was obtained is
clear, and every analysis choice carries its reason where it is used.

## Later, only if needed

- Wind -> straight plain routes test (recipe in the logbook, 2026-12-07); in the motion outline as "planned".
- Same pilots in plain and mountains (replaces the mixed model of the old outline).

## Decisions for outline v3 (2026-12-09, after cold read, adversarial pair, two judges)

Reports in the session scratchpad (may be cleared): cold_read.md, adv_wrong.md, adv_verify.md, judge_useful.md,
judge_downstream.md, motion_inventory.md. What was decided, to apply when the reruns are back:

Motion
- Lead with the two surprises: a reversal inverts the heading memory (C_1 about -0.42, flat 3-140 km) instead
  of erasing it; the memory length grows with flight length on every terrain. Pyrenees = the test (more
  turn-backs, no lobe, higher alpha*): what follows a turn-back (detour or return) is the variable.
- The usable result: C(u) = sum_n p_n C_n, collapse of all terrains x cohorts on (return rate x u); alpha*(tau)
  from C(u) and the clock. If it holds, this is the law of the paper.
- New body section "Terrain or task?": turn-back rate at equal declared type (exists: K=3 Alps 2.71, plain 0.51
  per 100 km), turn-backs at scored turn points against a null track (circularity), same pilots across
  terrains (from Suppl. to body), wind within the lowland (lowland is windier: confound).
- Detector null: C_1 real minus null; inversion and lobe also on open free-distance flights only. If the
  inversion does not survive, it leaves the abstract.
- Long scales: keep per terrain what is measured (alpha* at the longest lags by course type) and add how the
  range grows within flights (net displacement / gyration radius against L and tau). The extended walk and the
  asymptotic formulas go to the model paper; motion states in one line what the measured ingredients imply.
- Numbers the other papers need, in the body or Suppl.: turn-back rate per terrain x open/closed, leg length
  and duration distributions, angle distribution, C(u) below 0.5 km, everything on LM (by course type).
- A "targets for the model" list in the Discussion.
- Box 1 is the glossary for all three papers (route, clock, alpha*, C, C_2, turn-back, leg, detour, return,
  course). "Detour" is the motion meaning; the model's small heading noise gets another name.

Groups
- Mechanism restated (done in text): beyond the leg scale the shared reversals set the growth of the spread.
- Confound first: group-stretch ends at turn-backs (needs turnbacks_events.parquet from the motion rerun).
- Low mountains: alpha* and C by course type with the lags each type supports (first guess for the late rise:
  at long lags only open, lowland-like flights remain, in different shares for G and A).
- Body still uses four classes and old shares (25% LM): rewrite on the three relief profiles.
- Drop tau_c of the lowland (motion: no memory time exists there); "ridges carry no direction" only as
  motion marks it (doubtful until redone on main lines).

Model (later): run-and-reverse / telegraph along a slowly turning axis, reversals regular or position
dependent; no scored turn points; closed courses included; built only after C_2, leg lengths and out/back
correlation are measured; compared through the same detector on simulated tracks.

Writing: no AI style (no "A, not B", no false oppositions, no triplets for rhythm, no stock phrases), in the
outlines, papers and thesis.

Figures (Matteo, 2026-12-09): real data (plots, real tracks) when they can show a concept; a drawing when they cannot, or when the drawing is clearer.
- Motion: Box 1 schematic (route, clock, leg, turn-back, course); gallery of real routes per terrain with every
  turn-back marked by outcome (detour / return) — being built as paper/figures/turnback_gallery.pdf; schematic of
  C_n (pairs of points with 0, 1, 2 reversals between them, and why C_1 < 0); schematic of route x clock
  (same route, regular and irregular clock: why alpha* = 1 needs both); schematic of a closed triangle and its
  lobe at u/L ~ 0.45.
- Groups: schematic of a flight with S/A/G stretches and its turn-backs (where group stretches sit relative to
  the reversals); the gallery row of group flights with G stretches coloured.

Physics framing (Matteo, 2026-12-09): we are physicists. Both papers speak of transient and asymptotic regimes,
of behaviour at each time scale, and rank the factors by order (0, 1, 2, 3...) of their effect on the motion.
- Motion v3: a regime map (lag x terrain: ballistic / transient / diffusive / bounded, with crossover scales:
  cycle, leg duration, reversal scale, flight duration) and a hierarchy table: for each terrain and lag window,
  the size of each factor's contribution to -ln alpha* (order 0: steady ballistic motion at mean speed;
  then route reversals and returns, leg memory, clock intermittency, detours and motion inside breaks,
  factorization error), measured, with the factor that leads at each scale. The ablation ladder of the model
  plan is the same idea from the model side.
- Groups v3: the group effect placed on the same map (at which scale it enters, at which order, when it fades).

Clarity check, zooming out (Matteo, 2026-12-09), on every draft before handing it over: each sentence (is it
understood? does it say what we mean?), then each paragraph, then each section, then the whole paper (is the
whole understood, does it say what we want to say?). Fix at the lowest level first.

Form of the outlines (Matteo, 2026-12-09): paper outlines with all the substance and no full prose. Bullets
where items are parallel, enumerate where order matters (steps of an argument, a derivation, a procedure),
short connective sentences only where the logic needs them. Claude chooses the form section by section.
Typography for reading (Matteo, 2026-12-09): use bold, boxes and colours freely to carry the messages: one
message box at the top of each section (the answer first), bold for each term at its definition and for the
key number of a bullet, take-home box at the end, status colours of the legend. Never so much that the page
turns noisy.

Notation and colours, shared by the three papers (Matteo, 2026-12-09):
- Colours: `common/palette.py` (figures) and `story/common/palette.tex` (tikz): terrains lowland light green, low
  mountains dark green, high mountains grey (Alps grey, Pyrenees dark grey); S blue, A aqua, G orange, G-A brown;
  open solid / closed dashed; detour violet, return red; terms of -ln alpha* fixed. Never blue/orange for terrain.
- Symbols: tau lag (s); u arc-length separation (km); L flight (route) length; alpha*(tau) persistence (local MSD
  exponent); C(u) heading memory, C_n(u) with n turn-backs between the two points, C_2(u) axial memory, all in arc
  length in both papers (groups' C*(tau) in time becomes C(u), or is converted with tau = u / v and said so);
  r turn-back rate per 100 km; p_n(u) share of pairs with n turn-backs; ell memory length, beta power exponent;
  populations LL / LM / HM, S / A / G. One glossary: motion Box 1.

Split between motion and model papers (Matteo, 2026-12-09): every measurement the model needs is in the motion
paper; the model paper is only the model, citing motion as its experimental base. Motion body keeps what the
story needs; the rest goes to a motion Supplementary section "Ingredients and targets for models" (turn-back
locations and kinds, retracing or not, leg length/duration distributions, out/back leg correlation, angle
distribution, C(u) below 0.5 km, clock duration laws, axis memory), each as a distribution, function or number
with its band. No model fits in motion: the extended walk moves to the model paper; motion states in one line
what the measured ingredients imply.

Later, model paper (noted 2026-12-09): first passage. Data side in motion (cumulative incidence of reaching
distance r before landing; landing is a competing risk, no Kaplan-Meier, MFPT only conditional on arrival).
Model side: analytic MFPT where it exists (1D telegraph / run-and-reverse along an axis, backward Kolmogorov
equations; slowly turning axis as a perturbation), Monte Carlo for the full 2D walk with clock, returns and
landing; path integrals only if needed for rare long-distance tails (large deviations). Group link: does the
group bring a pilot far sooner (G vs A first passage)?

First passage placement (decided 2026-12-09): measured first passage goes in the MOTION body, section on long
scales, next to range growth within flights: per terrain (and course), cumulative incidence of reaching r =
5/10/20/50/100 km from take-off before landing (landing a competing risk) and median time to r; pilot x day
bands. It is a prediction target for the model, never fitted.
Model paper rules (Matteo): physical models with meaningful parameters (each measured in motion); the simplest
model that reproduces what we care about (ablation ladder fact x model, an ingredient stays only if it moves a
curve beyond tolerance); Monte Carlo and analytic calculations side by side; coarse-graining from the kinetic
walk to telegraph to drift-diffusion, each with the scales where it holds; MFPT analytic at the coarsest level
with a closed form, Monte Carlo for the full walk, the gap between them is the cost of coarse-graining. As in
analyses/motion/unified (plan.md there).
Motion analyses still to run for v3 (after the core rerun): measured first passage per terrain x course; range
growth (net displacement / gyration radius vs L and tau); same pilots across terrains; wind within lowland;
lowland turn-backs near take-off (1.3-2 km: launch/winch phase?) explained or cut from the rate.

## CFD rulebook 2024-25: what it changes (read 2026-12-09)

- §6-7.1: the scoring type and turn points are optimised automatically from the track after the
  flight. Open/closed is a label on the outcome, never the pilot's plan: keep it a split.
- §6.2: an out-and-back is scored as a flat triangle. Closing rule: start-end ≤ 3 km or ≤ 5% of
  the distance. FAI: smallest side ≥ 28% of the perimeter. Coefficients 1.0 / 1.2 / 1.4.
  The scoring rewards closing a course, so turn-backs are partly a scoring choice (Methods, motion).
- §3: winch and tow allowed, start counted after release. Candidate explanation of the lowland
  open turn-backs 1.3-2 km from take-off (check: winch take-offs among them).
- §2: prohibited airspace with zero tolerance (Grenoble, Geneva, Chamonix reserves, Montpellier,
  Puy-de-Dôme): a turn-back driver to mention, not to model.
- §15 team flights: ≥2 pilots of one club, same site within 1 h (2 h winch), same course and turn
  points; group score = flight value × pilots. No flag in our data (flights_meta, catalog).
  Proxy from catalog.csv (same date, club, take-off, type): 27% of flights, 38% in lowland,
  26% in mountains. Among group-run flights, G share is 37% with the proxy, 16% without.
  Groups paper: declared teams with a common course are a confound of the lowland G effect
  (a shared plan straightens the route). Test: G − A with and without the proxy, per terrain.

## Why three terrain classes (checked 2026-12-09, Matteo asked)

- Rule: the fewest classes that keep the observables apart beyond their 90% bands, each with
  enough flights for C(u) and alpha* at long lags.
- Low vs high mountains stay apart: open turn-back rate 1.90 [1.77, 2.05] vs 2.70 [2.62, 2.79]
  per 100 km; closed share 43% vs 69%; memory beyond the rate (collapse, open, at r u = 0.5:
  0.33 vs 0.14); the lobe only in high mountains. Merging them would average two motions.
- Plains vs hills: only 1,057 flights are >= 80% plains, 8,971 >= 80% hills; the lowland class
  has a median hill share of 0.94. A plains class is too thin for long lags. Per km flown the
  rate is 0.49 (plains) vs 0.87 (hills), both far below the mountains (2.8-3.2).
- Consequences: (1) the name "lowland" hides that it is mostly hills: write "lowland (plains and
  hills; mostly hills)" in the Data section, and show the plains-only rate as a check in
  Supplementary. (2) Low vs high may be partly region and pilots (Massif Central, Jura, Pre-Alps vs
  Alps): the same-pilot comparison (extra analyses) decides it; say so in Methods.

## Figure pass (2026-12-09): every plot is checked before it enters an outline

Ask of each: is it understood at a glance? Is it the clearest, leanest form of one message?
Verdict on the turn-back figures (analyses/motion/paper/figures), as analysis dumps:
- detector_null: 10 panels, 5 columns. Message "C_1 is a detector artefact, the lobe is real":
  one row, 3 terrains, real vs null. Supplementary.
- legs_terrain: 9 panels. Message "legs hold in lowland, bend in mountains": C_0 of the 3 terrains
  in one semilog-y panel + one linear panel for the lobe. Drop log-log (lowland is flat).
- memory_axial: 8 panels for a modest C_2. One panel, Supplementary.
- turnback_outcome: cryptic labels (Lo, Lc, LMo...): write terrain and course in full; colour
  the scatter by terrain.
- turnback_rate: (a) crowded; (c) too many lines. Keep (b) as the body panel; (a) and (c) to
  Supplementary, fewer series.
- turnback_gallery: good concept; relief background must use the palette (terrain colours, light)
  and lowland examples must show their turn-back marker.
- turnback_where: mixed categories on one axis (low m., Alps, Pyr, HM open, HM closed): one
  grouping only. Supplementary.
- returns, collapse_cohorts: acceptable (Supplementary).
Redraw after outline v3 fixes which message each figure carries: figures follow the path.
- Map (analyses/motion/paper/figures/map_populations.pdf, 2026-12-09): low-mountain take-offs
  (19,328) come from the Massif Central (about 8,300), the Vosges (4,700), the Jura (1,300) and the
  Pre-Alpine fringe outside the Alps mask; only 2,267 lie inside the Alps mask. Regions are compared
  only within one terrain class (old Alps/Pyrenees masks mixed high and low mountains).

## Extra motion analyses returned (2026-12-09, analyses/motion/paper/out/relief80_extra.json)

- Same pilots: the terrain contrast holds within pilots (LL->HM dC(30 km) -0.67 same vs -0.66 all;
  rate ratio 6.1 vs 5.9; LL->LM 3.6 vs 4.1). Terrain acts, not who flies there. The mixed model of
  variance shares is dropped.
- Wind, lowland 40-80 km: turn-backs per 100 km 2.08 -> 0.26 from calm to >4 m/s; windy minus calm
  dC(10 km) +0.18 [0.17, 0.21], within 47 pilots +0.19. Wind straightens lowland routes (caveat:
  windy days may be better days). Mountains: too few windy flights.
- Near take-off: 71% of lowland open turn-backs lie within 3 km of take-off (median 0.8 km,
  39 min in, 255 m above launch, 94% detours): local soaring before leaving, not the winch.
  Decision for v3: the cross-country starts at departure, the first exit from the 3 km disc
  around take-off; turn-backs before it are reported apart ("before departure"). Rates without
  them: LL open 0.46 -> 0.13, LM open 1.90 -> 1.14, HM open 2.70 -> 2.21. Rerun the turn-back
  numbers with this cut.
- First passage: the share reaching r falls about exponentially with r (plateau at 50 km: LL open
  0.43, LM open 0.20, HM open 0.17); median time to 50 km 2.1 / 2.5 / 3.0 h. Body: plateau vs r.
- Range growth against path length s, 5-100 km: slope 1.05 LL and LM open, 0.83 HM open; against
  time slopes > 1 are selection (long flights are fast): use s.
- Figures (first_passage 6 panels, range_growth 4, wind 3) to slim in the figure pass: body keeps
  plateau vs r, D against s, wind panels (a) and (c), same_pilots forest plot.

## Terrain colours changed (2026-12-09)
Atlas convention: lowland #9fd38a green, low mountains #c08a3e ochre, high mountains #5e3b1f brown
(L* 79/61/28). Grey only for references, mixed flights and backgrounds. Region colours (still greys)
and COAST (#c2a35a, near the ochre) to settle in the figure pass. All figures redrawn then.
- Departure cut applies to the whole motion paper (one definition of a flight): in v3, measure how
  much alpha*, the route/clock split and the durations move when flights start at departure; within
  the bands -> a Methods check; outside -> rerun the core with the cut.

## Correction (2026-12-09, relief80_turns.json lobe_min per course)
- "Lobe only in HM" holds only for pooled courses. Per course: closed flights have the lobe in every
  terrain (LL closed -0.20 to -0.33, LM closed -0.26 to -0.30); open flights only in HM, weak and
  growing with length (-0.02 at 20-40 km to -0.16 at 160-320 km); LL and LM open have none.
  So the lobe is mainly the closed course coming home; HM open flights add a smaller return.
  The model report line "it needs flights that come back along their way out" is half of this.
- Cleaning stays as is (cuts only the ground time). The phase before departure is described in the
  motion paper and the thesis as part of a typical flight, and counted apart in the analyses.

## The "come back" per terrain (Matteo, 2026-12-09): to show in the motion paper, then use in the model
Question: when a route comes back, is it closing a course or retracing the outward line, and does
this differ by terrain and region (HM Alps, HM Pyrenees, LM, LL)?
- Observable: retrace index of each turn-back = share of the route after it lying within d (1 km) of
  the route before it, over the next L km; per terrain x region x course, two-way bands; null = the
  same routes with the return leg rotated.
- Then: if retracing is specific to HM, the model gets it as an ingredient (run-and-reverse along
  one line) and the model paper says so; if it is the course everywhere, the model takes closed
  courses as geometry.
- Why retrace (hypotheses, each with its test):
  1. Known thermals: the way back reuses climbs found on the way out -> share of return climbs
     within 500 m of an outward climb, against the null.
  2. Valley confinement: the relief leaves one corridor -> retrace index against the number of
     alternative corridors (crest network density, valley width) along the route.
  3. Safety: known landing fields and terrain on the way out -> retrace higher when the return is
     low above ground; and for pilots far from their home sites (less known terrain).
  4. Valley winds: symmetric up/down-valley flows favour the same line -> retrace against wind
     direction relative to the valley axis.
  Pyrenees: one chain, so retracing may be forced by geometry, not chosen; compare at equal length.
Run in the v3 chat (RAM: not while the core run uses its memguard budget).

## Core rerun returned (2026-12-09, analyses/motion/paper/out/relief80_summary.json)
- alpha* of the flight at 9350 s: LL 0.959, LM 0.646, HM 0.327 (all courses). Open only: LL 0.963,
  LM 0.847, HM 0.622; closed: LL -0.139, LM -0.292, HM 0.122. HM open reaches 0.478 at 25,810 s
  (101 flights). So alpha* < 1/2 is mostly closed courses coming home; open HM flights only touch
  1/2 at the longest lags. The terrain order of pooled alpha* is largely the closed share (9/43/69%).
  v3 must show open and closed side by side everywhere and say this plainly.
- Split at 9350 s: clock toll 0.014/0.009/0.009, topology 0.024/0.423/1.095: the route sets the long
  lags; the clock dominates only in LL between 150 and 1400 s.
- C(u) of the route: LL power law (beta 0.06), LM exp ell 12.5 km, HM exp ell 6.9 km (Alps 7.4,
  Pyrenees 3.6). ICRW limits: exponential tail -> 1/2, power tail LL -> 0.97 (undetermined).
- Clock: 6.6-7.8 events/h everywhere; climb share 0.41/0.36/0.28; mean speed 7.3 vs 6.3 m/s.
- Purity 0.9: alpha* within 0.02, C within 0.013.
- Figures: alpha_terrain, split_terrain, memory_terrain, zeta_terrain, clock_terrain, open_closed
  (12 panels: to slim), asymptotic_terrain.

## Open/closed label is weak: use the measured opening (Matteo's doubt, checked 2026-12-09)
- CFD "closed" means the track contains a scored loop (start/end points chosen on the track), not
  that the pilot lands near take-off. Measured opening rho = |landing - take-off| / max distance from
  take-off (flown.parquet chord / features.parquet dmax_m): U-shaped, peaks at rho < 0.1 (27k) and
  rho > 0.9 (33k); 26% of labelled-closed flights have rho > 0.3, 1,181 have rho > 0.9.
  Label vs rho < 0.3 agree 98% LL, 85% LM, 80% HM.
- Decision for v3: the course axis is the measured opening: returned (rho < 0.2), open (rho > 0.8),
  between (0.2-0.8, reported apart). The CFD label stays as metadata and as a check. Rerun the
  open/closed splits (alpha*, C, turn-backs, lobe) on rho classes; this is what alpha* < 1/2 and the
  lobe depend on physically (coming home), so it must be measured.

## Outline v3 session (2026-12-09 evening): decisions
- Time box: data runs start no later than 19:45, everything stopped and committed by 20:00 (Matteo moved
  the limit from 19:45 to 20:00); what does not fit goes to the logbook "Prossimo".
- Step 1 ran as three Sonnet agents in parallel (RAM 4 GB each): opening.py (rho classes),
  comeback.py (retrace index + C(x1,x2) + thermal reuse), departure.py (cut at first exit of 3 km).
  alpha* per rho class: aggregate with a flight filter if the per-piece sums carry the flight id;
  otherwise a resumable run_objects rerun, stopped by the deadline. Departure cut measured on the same
  flights (10% subsample if a full rerun is needed), never a core rerun in this session.
- v3 layout: body two columns, Methods and Supplementary one column (\onecolumngrid), as Matteo asked.
- Annotations of v1 (story/motion/out/applied/annotations_paper_motion_outline_20261209-145445.md), applied in v3:
  open/closed -> rho classes, returned and open side by side; "topology beyond a quarter of an hour"
  rewritten; scored turn points removed from the body (circular); "pilot, wing, day act on pace"
  made precise (speed, not the regime: same pilots keep the terrain contrast); phases in Methods with
  the four macro phases and the search/exit distinction, 5 s interpolation; relief assignment, the
  three classes and the Alps/Pyrenees masks in Methods; chained MSD and alpha* in Methods; group
  effect one bullet in Discussion (small, transient, through the route, neglected here: not a model
  ingredient); mixed model dropped; crest following and jumps between crests kept in the turn-back
  section with the jumps as a todo; "how would motion be without turn-backs" answered in the
  asymptotic section (legs C_0 alone vs the measured route); exponent formula (power tail C ~ u^-beta
  -> alpha = 1 - beta/2) and exponential tail -> 1/2 stated with the route C(u).
- Numbers verified on the JSONs this session: alpha*(9350 s) LL 0.959 [0.955,0.963], LM 0.646
  [0.596,0.697], HM 0.327 [0.311,0.343]; at 60 s 0.944/0.923/0.923; split at 1000 s LL clock 0.027 vs
  route 0.021 (clock leads), at 9350 s route 0.024/0.423/1.095, clock 0.014/0.009/0.009; C(u) LL power
  beta 0.062, LM exp ell 12.5 km, HM exp ell 6.9 km; turn-back rate per 100 km LL 0.78, LM 3.02, HM 3.17
  (open 0.46/1.90/2.70); angle median 164/169/~172 deg.
- Figure pass, v3 session (PNGs looked at): alpha_terrain kept as is. split_terrain: HM panel clipped
  at 1 and spiking where the flight alpha* < 0.05 -> drop those lags; panel (b) (dominant term per lag)
  carries a message of its own: inside breaks lead below 60 s everywhere, the clock leads only in LL
  150-1400 s. memory_terrain: 5 panels, (b) and (e) repeat -> body = semilog-y, log-log, linear lobe;
  cohorts to Supplementary. first_passage and wind_lowland still in the old palette -> redrawn; body
  keeps the plateau vs r and wind (a) rate + (b) C(10 km) (C(20 km) repeats (b)). Sonnet agent redraws.

## Come-back result (for the model chat)
Source: analyses/motion/paper/out/relief80_comeback.json (comeback.py, run_comeback.py; 2026-12-09).
Turn-backs with outcome "return" and >= 20 km of route on both sides (29% of all turn-backs kept).
- Retrace index (share of the 20 km after within 1 km of the 20 km before), data / detector null /
  random rotation: lowland 0.31 / 0.34 / 0.15 (no excess); low mountains 0.41 / 0.34 (+0.07 [0.05,
  0.09]); Alps 0.50 / 0.35 (+0.15 [0.14, 0.16]); Pyrenees 0.43 / 0.37 (+0.06 [0.03, 0.09]). Same excess
  for returned flights; open HM flights also (+0.13 Alps). At 3 km tolerance the excess shrinks to +0.05
  (Alps): the way back runs close to the way out, mostly within 1-3 km, growing with distance to ~10 km.
- C(x1,x2), x in 4-15 km: the heading after a return stays reversed at every distance (Alps -0.65,
  null -0.43), with no peak on the diagonal x1 = x2 (off-diagonal -0.63). So no point-by-point mirror:
  the route comes back along the same corridor (axis), not along its exact line.
- Thermal reuse: share of return climbs within 500 m of an outward climb, Alps 0.18 vs null 0.09
  (2x), Pyrenees 0.19 vs 0.10, low mountains 0.10 vs 0.07, lowland 0.09 vs 0.09.
- Verdict for the model: add the ingredient as "a return keeps the corridor": after a reversal the
  heading is anti-correlated with the outward heading beyond the detector null, at all distances
  4-15 km, strongest in the Alps, weak in low mountains and Pyrenees, absent in lowland. The mirrored
  retracing of Eq. (mirror) in the model outline (cos = -C_0(|u - 2x_1|)) is not supported: use a
  reversed axis memory (heading after = -(heading before) with an axis that decays over ~10-15 km), not a
  mirror. Pyrenees (one chain) retrace less than the Alps: corridors are not the whole story; thermal
  reuse (2x null) is the measured reason so far. Not tested yet: valley width, safety, valley winds.

## Route to the end (Matteo, 2026-12-09 night): three papers x (bullets, minimal prose, slides)
No time limit; autonomous; every adversarial check. Order (each phase committed, logbook at each phase end):
A. Motion: departure cut finished; deciding tests of the judges (story/motion/judges/judges_v3/): (1) alpha* and C before
   dmax per terrain x rho; (2) fixed-length cohorts of C without the rho filter + C in the air frame (is the
   open plateau a drift or selection?); (3) wind coverage in HM and relief at equal wind for all terrains;
   (4) thermal reuse against a density-matched null (climbs of other flights in the same corridor). Then
   number check against JSON (Sonnet), judges round 2 (critic + reader, fresh Opus), close disagreements
   (Sonnet test / Opus arbiter), outline v4 final.
B. Groups: read the groups outline + Matteo's notes (story/groups/out/applied/annotations_paper_groups_outline_*),
   run G-A per terrain on the relief80 populations with rho classes, team-flight proxy confound, route
   with chords of all breaks; outline v3 groups; judges; close.
C. Model: the model outline/minimal paper (story/model/paper_model_*) belonged to another chat until now; Matteo
   asked for all three here: align it to motion v4 (ingredients measured, come-back = corridor without
   mirror, rho classes, wind), judges, close.
D. Minimal-prose versions: story/<x>/paper_<x>_prose.tex for motion and groups (model already has
   paper_model_minimal.tex: align), same path as the bullets, prose only to link.
E. Slides: three decks in meetings/2026-12/<paper>/ (skill slides-from-report), compiled and checked.
- Coherence (Matteo, 2026-12-09 night): motion is the foundation. Groups and model take from motion its
  definitions (route = glides + chords of every break; departure; rho classes; terrain classes; detector and
  its null), its notation and palette, and its results; they never redefine them. Model: changes are surely
  needed (e.g. how to treat the opening: homing as an ingredient, or the open class only, or rho as a
  parameter); pick the best route by the model rules above (minimal kinetic model, few measured parameters,
  ablation ladder, MC next to analytic), decided after motion v4 closes.
- Same standard for all three papers (Matteo, 2026-12-09 night): the judges panel, the closing of disagreements, the figure pass, the writing rules and the physics framing apply to groups and model exactly as to motion.
- Departure cut result (2026-12-09 night, analyses/motion/paper/out/relief80_departure.json): mountains within
  the bands for alpha* (LM 0.646 -> 0.657, HM 0.327 -> 0.337); lowland outside: alpha* 0.959 -> 0.975, clock
  share of -ln alpha* at 9350 s 0.33 -> 0.14, glide medians +18 to +32 s, turn-backs before departure 48% of
  the lowland ones on 8% of the km. Decision (rule of this plan): rerun the core with the cut (all lags, all
  subsets, rho classes) into separate files (relief80dep_*), keep the uncut ones for the Methods comparison.
  The paper then uses the cut numbers; the phase before departure is described as part of a typical flight.

## Uncertainty bands and shared methods (Matteo, 2026-12-09 night)
- Bands: flights of one pilot share skill and wing; flights of one day share the weather; pilots and days are
  crossed, so a bootstrap over flights is too narrow. The two-way (pigeonhole) bootstrap (Owen 2007): resample
  pilots and days independently with replacement, a flight enters with weight = (times its pilot drawn) x
  (times its day drawn). It is the simplest method that is valid for crossed random effects (slightly
  conservative). It stays. Check to put in Methods/Suppl.: band widths of a few headline numbers by flight /
  pilot-only / day-only / two-way bootstrap (pilots widen 2-4x more than days, as found earlier); and site as a
  third factor (take-off sites correlate across pilots and days) on the same numbers: kept only if it widens
  the bands beyond 20%.
- Level: 95% in the papers (the convention a referee expects), from 1000 draws (200 draws make the 2.5%
  quantiles noisy). The lab keeps 90%/200 while working; the final number freeze of each paper regenerates
  all bands at 95%/1000 in one pass (bootstrap on stored per-block sums, cheap).
- Shared methods: each method is detailed once, in the paper that owns it; the others give a short version
  and cite it. Motion owns: data and cleaning, phases (HMM refit), terrain classes, route and clock, chained
  MSD and alpha*, factorization, heading memory C(u), turn-back detector and its null, opening rho, departure,
  the two-way bootstrap, first passage estimator. Groups owns: pair contact, calibration against chance (q),
  configurations / groups / episodes, S/A/G cut, team-flight proxy. Model owns: the kinetic equations,
  reductions, Monte Carlo, the simulated-detector comparison. A method of groups used by model is detailed in
  groups and cited in model.
- Freeze = when a paper's outline has its deciding tests and the second judges round closed and no number is expected to move; before its prose version and slides (which quote the numbers). Order: motion (after v4), groups, model. A number changed after the freeze is regenerated alone.
- Deliverables per paper (Matteo, 2026-12-09 night, replaces D/E above): (1) bullet outline; (2) minimal prose
  (story/<x>/paper_<x>_prose.tex); (3) full paper ready to submit, all prose needed and methods fully explained
  (story/<x>/paper_<x>_full.tex, revtex); (4) slides for the supervisors: body = only the important messages (few
  slides, one message each, figures), appendix slides = the details and methods to answer questions.
  meetings/2026-12/<x>_paper/. Order per paper after its freeze: prose -> full -> slides.
- Correction to the come-back result (2026-12-09 night, analyses/motion/paper/out/relief80_thermals.json):
  the "thermal reuse 2x null" used a null that leaves the corridor. Against climbs of OTHER flights in the
  same corridor (density-matched), Alps: own 0.178, same-day corridor 0.177, other-day corridor 0.146,
  rotation 0.031 -> own minus other-day +3.2 pp [2.8, 3.6]; Pyrenees +7.0 pp [5.4, 9.3]; low mountains +1.7 pp;
  lowland too few. So thermals sit at fixed places along the corridor (the relief); the pilot's own memory adds
  a few points. For the model: no thermal-memory ingredient; the corridor is the relief's.

## Selection tests (2026-12-09 night, `analyses/motion/paper/selection_tests.py`, `out/relief80_selection.json`)

- alpha* < 1/2 of returned flights is the way back: the outward part (before d_max) stays at 0.76 / 0.83 / 0.84 (LL / LM / HM, 2760 s) and never goes below 1/2.
- Outward returned flights are straightest in the mountains (0.84 HM vs 0.76 LL): the lowland-straighter order belongs to flights that end far.
- Open plateau: in the lowland it is there for all flights (40-80 km cohort, C(40 km) 0.55 all vs 0.63 open). In LM/HM it appears only after the rho filter; an exponential walk with the measured memory plus the same filter gives only +0.02-0.10, below the real open cohort in LL/LM (LM C(20 km) 0.53 real vs 0.28 walk), equal in HM.
- Reading for the paper: open flights are a real class of straighter routes, not a filter artefact; in the mountains the class is selected by how the flight ends. The plateau todo becomes a stated caveat with these numbers.
- Figure `figures/selection.*` (panel b: HM all-flights curve leaves the log axis below 0; fine for Suppl.).

## Groups rerun (2026-12-10, `analyses/motion/group/out/relief80_groups_summary.json`, 61a903f)

- Departure cut applied (cache `..._legstate_dep3km`); G time before departure ~0 by construction (contacts searched after departure), so launch-gaggle time is not measured here.
- G−A in alpha* (flight): peak +0.009 LL (1500 s), +0.019 LM (870 s), +0.027 HM (1230 s), Pyrenees +0.045; LL ~0 beyond 3000 s; HM negative at long lags (−0.016 at 5000 s). LM long-lag pooled gap is rho composition (G 47% open vs A 38%; within class ~0).
- Team proxy (same date+club+take-off): dropping it leaves the peaks unchanged.
- Clock G/A: climbs per hour +8-9%, glides +3.5%, glides 5-7% shorter, same on all terrains.
- Open: A−S is large and grows with lag (HM 0.123 at 3000 s), carried by returned flights. Suspected artefact of cutting flights into stretches (pieces miss the way back, cf. selection tests). Deciding test running: length- and position-matched S* and A* (`relief80_groups_matched.json`). Until it returns, no A−S or long-lag G−A claim goes in the groups outline.

## Core with the departure cut (2026-12-10, `analyses/motion/paper/out/relief80dep_*.json`)

- From now on the motion paper quotes the cut numbers (relief80dep_summary.json, relief80dep_opening.json); uncut stay as a Suppl. check (relief80dep_vs_uncut.json).
- alpha* flight at 60 / 1000 / 9350 s: LL 0.954 / 0.943 / 0.975; LM 0.933 / 0.852 / 0.656; HM 0.928 / 0.809 / 0.335.
- Clock above topology only in LL, 100-1230 s (was 170-1230). Breaks lead below ~60 s everywhere.
- LL memory tail: power, ell 65.9 km (was 39.8); LM exp -> power; HM exp, 6.8 km. C(10 km) 0.69 / 0.28 / 0.17.
- Glide time share 0.48 / 0.54 / 0.58; median glide 192 / 210 / 195 s.
- Turn-backs per 100 km after departure: all 0.44 / 2.71 / 3.10; open 0.12 / 0.96 / 2.25; returned 6.2 / 3.7 / 2.7.
- Open-class lobe minimum rises (LL 0.80, LM 0.53, HM 0.18).
- regions/open_closed/robust_p90 not aggregated with the cut: run them only if the outline needs Alps vs Pyrenees with the cut.
- Regions and extras with the cut (`relief80dep_summary.json` regions, `relief80dep_extra.json`): Alps alpha* 0.929 / 0.815 / 0.336 (60 / 1000 / 9350 s), Pyrenees 0.916 / 0.734 / 0.311; C(10 km) 0.186 / 0.021. Legs at 10 km (cut): C_0 0.78 / 0.53 / 0.47, C_1 −0.26 / −0.44 / −0.49, p_0 0.93 / 0.70 / 0.60. Rate per 100 km flown by Hammond class: plains 0.39, hills 0.48, low mountains 2.62, high mountains 3.12. Legs C_all and autocorr C(10 km) are two estimators: name each.

## Wind for all relief80 flights (2026-12-10, `analyses/motion/paper/out/relief80_wind.json`)

- Coverage now 98-100% for open/returned flights on all terrains (old cache held only the lowland plan's flights).
- Open 40-80 km after departure, HM/LL turn-back ratio per wind class: 2.5 [1.8, 3.8] at 0-2 m/s, 5.9 at 2-3, 7.7 at 3-4. Raw 15.6, weighted to HM winds 3.0 [2.2, 4.3]. Returned: 4-5 per 100 km everywhere, no terrain contrast.
- Air frame (glides minus window wind): LL C(10 km) −0.27; windy LL 0.71 → 0.42 at 10 km; calm air C(10 km) LL 0.44, HM 0.31. Lowland plateau is mostly wind drift.
- For the model: drift (wind) is an ingredient: ground-frame route = air-frame walk + drift. The open-class plateau needs no special memory law. To bring into the model chat with the other corrections.

## Groups: matched-stretch control (2026-12-10, `analyses/motion/group/out/relief80_groups_matched.json`)

- A−S is the cut: with S* windows matched in length and position, A−S* at 3000 s is 0.011 (LM), 0.013 (HM) against 0.051 and 0.123. Drop the A−S "surprise".
- G−A* (A windows matched to G): peak +0.001 LL, +0.004 LM (band spans 0), +0.010 [0.008, 0.012] HM at 580 s; negative at long lags. But A* windows come from longer A stretches (A*−A = +0.03): the control is biased against G. Truth between +0.010 and +0.027 in HM.
- Deciding test launched: equal-length windows for both G and A (and A, S), cut from natural stretches >= L, same flights first; L = 1000, 2000, 4000 s.

## Motion judges round 2 (2026-12-10)

- Critic + reader (fresh Opus) and a Sonnet number check on v4. Agreed and fixed in v5 text: thermal "own memory" was own vs other-day (own = same-day: no own memory); returned rates not flat with wind; reversed heading is generic to returns (lowland −0.52 vs −0.25), mountains add closeness; split and Table t:order per rho class (open HM topology 0.154 of 0.171; open LL clock > route at 1000 s); C_n for open flights (bending legs close ~half of the HM–LL gap at 10 km, p_0 ~a third); hierarchy with coming home at first order; abstract leads with the mix and open values; fpt Take scoped to open flights; 15 number mismatches.
- Running (deciding tests): same pilots by rho on the headline pipeline + survivorship cohorts + per-point rate for open flights + continuous regime map; come-back redraw from the cut run + synthetic mirror + thermal same-day by region; wind route/turn-backs in the air frame; bootstrap audit (one method for three papers); departure radius 3/5/10 km.
- Not taken (scope, noted as limits): independent wind source (reanalysis); task/airspace data for why pilots come home; site as a third cluster unless the audit says >20% wider.

## Uncertainty method decided (2026-12-10, `analyses/motion/paper/bootstrap_audit.md`)

- One method for the three papers: pigeonhole bootstrap, pilot x calendar day (weights a_pilot * b_day), percentile band. Freeze: 1000 draws, 95% (2.5-97.5). Lab: 200, 90%.
- Audit: it is the widest reasonable scheme (CGM 0.62-0.80 of it; one-way 0.42-0.59; pilot x site-day within 5%). Three-way with sites double counts (2-4x wider), not used.
- At the freeze the CGM users (decomposition/aggregate alpha*, terms, clock, all of analyses/motion/group) switch to the pigeonhole helper (relief80_common.TwoWay); bands widen 1.1-1.5x. G-A peak HM still excludes 0.

## Groups: equal-length windows decide (2026-12-10, `analyses/motion/group/out/relief80_groups_equal.json`)

- Symmetric cut (one window of length L from every stretch with T >= L, L = 1000/2000/4000 s), paired flights: G−A at 0.8 L, HM +0.021 / +0.033 / +0.032 (bands ±0.003-0.007); LM +0.007 / +0.028 / +0.009; LL +0.004 / +0.008 / +0.001. The matched-A* result (+0.010) was the A* bias.
- Position: G windows sit early in the flight (HM median 0.32-0.38 of the span), A late (0.57-0.68). Reweighting A to G's position: HM +0.014 / +0.022 / +0.019, still excluding 0. So the group effect in HM is about +0.02, a third of the raw gap is position.
- A−S under the symmetric cut still grows (HM +0.10 at L=4000, returned +0.11, open +0.02); with S* matched in position it is 0.013. So A−S is position in the flight (A late), plus flight type; it is no group effect and is not quoted as one.
- Groups paper headline: within-flight, equal-length, position-reweighted G−A; terrain-resolved; lowland ≈ 0.

## Wind in the air frame on the route (2026-12-10, `analyses/motion/paper/out/relief80_wind_air.json`)

- Same route and detector as the headline, minus the window wind drift. Open 40-80 km: air rate flat with wind (LL 1.5-1.9, LM 2.2-2.4, HM 3.1-3.7 per 100 km); ground LL falls 17x. HM/LL in air 1.96 [1.51, 2.61] at HM winds. Controls: random direction wind behaves like ground; 1 m/s noise changes nothing (adds ~15% turn-backs in LL).
- For the model: the pilot steers an air-frame walk with terrain-set turn-back rate (about 2x HM/LL); the ground track = air walk + wind drift. This replaces any special plateau law. Bring to the model chat.

## Model aligned to motion v5 (2026-12-10; edits in story/model/paper_model_outline.tex v3 and paper_model_minimal.tex, NOT committed: model files belong to the model chat, Matteo decides)

- Decisions: start at departure; air-frame walk + measured wind (MSD_g = MSD_a + <w^2> tau^2 holds only if the air course is independent of wind direction: test it); turn-backs at random places with the measured air rate as a turning operator (declared turn points dropped); homing stage with return share q_T = 1 − open share per terrain (input, the only source of C < 0); no mirror, no thermal memory (corridor only if homing misses the retrace index); bending legs first order, clock second; groups a stated perturbation; ladder M0-M5 + leave-one-out; no fitting on targets.
- Open limits: lowland returned way out less straight than open (0.82 vs 0.98); LM open plateau above the filtered walk; Alpine corridor if homing misses it.
- Next for the model chat: the \todo computations listed in the outline (air-frame C_0/p_0, eta law, simulations by terrain and class, ablation).

## Groups judges round 1 on v3 (2026-12-10) and deciding tests

- Critic + reader (fresh Opus) agree: (1) G straightness may be partly built into the definition (heading within 45 deg, >= 38 min run; a turn the partner does not follow ends G) → intent-to-treat windows (label at start, follow L whatever happens); (2) A windows from shorter parent stretches, later in flight and day → reweight on position x parent length x hour; (3) carry-over −0.022 after-leave is a reweighting artefact of "far" windows (median position 0.76) → lead with before−after and G − A_far, with ESS; (4) lowland null may be power/ceiling: room-left ratio LL 0.14 vs HM 0.15 → HM−LL difference on the scale-free ratio + equivalence bound, retitle if needed; (5) "comparable parts" wrong: windows with no turn-back keep 75% → legs about 3/4, turn-backs about 1/4 (and turn-back counts need an edge margin); (6) clock and memory figure from whole stretches → equal/ITT windows, reweighted; memory lengths 12-14 km clash with motion 6.8 km → drop or refit.
- Text fixes for the writer after the tests: Sec 6 merged into 3 and 5, lowland peak at L=4000 is a one-L fluctuation, "0.8L" is 710/1500/2760 s, define stretch/paired/position at first use, one definition of persistence, flights 126 224 vs motion 126 512 explained, false "A or B?" at L245/283/287, semicolons, Alps line drop.
- Deciding tests running: analyses/motion/group/out/relief80_groups_v4.json.

## Groups deciding tests: ITT decides (2026-12-10, `analyses/motion/group/out/relief80_groups_v4.json`, cd624cb)

- Intent-to-treat windows (label G or A at the start, follow L s whatever happens; A reweighted on position decile x hour tercile), flight alpha* gap at 0.8L: HM +0.003 [0.001, 0.005] (L=1000), −0.001 [−0.003, 0.002] (L=2000); LM +0.008, +0.011 [0.004, 0.019]; LL ≈ 0. The same windows kept only when they stay inside G: HM +0.013 [0.010, 0.016]. Richer weights (position x parent length x hour) on the old design: HM 0.026, so the old headline was not a weighting problem; it is conditioning on G lasting (a group ends when the route bends for one member).
- Clock under ITT: G/A ≈ 1 everywhere (HM glides 1.02, climbs 1.016 per h). Turn-backs G/A at L=2000: HM 1.035, LM 0.79. Carry-over: before−after reweighted 0.000; only G − A_far 0.025 survives (position artefact risk, judges' point 3).
- Decision: ITT is the estimand of the groups paper (it does not condition on the future). New reading: in high mountains a group lasts while its route is straight, and joining one does not straighten the next half hour; the lowland route is straight already; low mountains show a small gain (+0.011, fewer turn-backs 0.79) — kept as a hypothesis until the groups freeze (1000 draws, 95%), with the reading "companions help where the relief leaves a choice of route" stated as a hypothesis only.
- Next: groups freeze on ITT (XC_FREEZE=1, story/groups/groups_numbers.tex), then the groups outline rewritten around ITT, then prose, full paper, slides.

## Groups story v4 decided (2026-12-10, frozen: `analyses/motion/group/out/freeze/relief80_groups_{v4,v5_class,summary,equal}.json`, macros `story/groups/groups_numbers.tex`)

- Estimand: ITT windows (label G/A at the start, follow L whatever happens), A reweighted on position decile x hour tercile; robustness: + distance from take-off quintile; class weights as a sensitivity (class may be a mediator).
- Results (95%, 1000 draws): LL ≈ 0 at every L. LM +0.008 / +0.011 [0.002, 0.019] / +0.007 (L=1000/2000/4000); about half is composition (G sits more on open flights: 45 vs 37%); within class the gain lives in "between" flights; turn-backs G/A 0.69-0.87 pooled, 0.76-0.93 within class (the robust LM effect). HM +0.003 / −0.001 / −0.010 [−0.015, −0.005]; negative inside every class (between −0.017) and after both adjustments; turn-backs G/A ≈ 1.0-1.07; clock slightly faster (glides 1.019, climbs 1.015 per h).
- The old headline (+0.02 HM on windows contained in G) is conditioning on the group lasting: a group ends when one member's route bends away.
- Path of the paper: who flies together and where → why the naive comparison is biased (schematic) → ITT by terrain and L → low mountains: fewer turn-backs → high mountains: same turn-backs, slightly faster clock, a small loss over an hour → discussion tied to motion: the terrain sets where routes turn; companions change turn-backs only where the relief leaves a choice (hypothesis). Model consequence: no group term in the minimal model; at most an LM turn-back rate factor.

## Groups judges on outline v4 (2026-12-10, `story/groups/judges/judges_groups_v4/`)

- Verifier (Sonnet): 285 macros, 0 mismatches; 4 claims too strong ("every class": open band includes 0; HM "zero at short L": +0.003 excludes 0; cycles per L; open HM time shares 14 vs 11%); ~9 typed numbers.
- Critic (Opus): the G/A label uses the future (a contact counts only if it lasts tau* = 38.1 min; 55% of G time is in the first tau* of a stretch; crude split L=4000: early G −0.011, later G +0.017 vs A). HM "loss over an hour" not established; LM fewer turn-backs the most robust. Also: not a within-flight comparison (abstract), forking paths (between = 1 of 9 cells), lowland "nothing to decide" clashes with motion's air-frame turn-backs.
- Deciding test running: past-only label (contact over [t−D, t], D = 10/20/38.1 min), A weights incl. past straightness, placebo with time-shifted null pairs (`analyses/motion/group/v6_past.py`).

## Groups deciding test: past-only label settles it (2026-12-10, `analyses/motion/group/out/freeze/relief80_groups_v6_past.json`)

- Label from the past only (contact over [t−D, t], D = 10/20/38.1 min), ITT follow-up, A weights all pre-treatment (elapsed time since departure x hour x distance from take-off x past straightness). The landing-normalised position used before is post-treatment (it uses the landing time): it is dropped from the weights.
- alpha* gap (95%): HM +0.004 [−0.001, 0.009] / +0.007 [0.000, 0.015] / +0.008 [−0.003, 0.021] (L=1000/2000/4000, D=38.1), same at D=10; LM and LL ≈ 0 with bands ±0.01–0.02. Turn-backs G/A: LM 0.87 [0.75, 1.03], HM ≈ 0.94–1.03. Placebo (time-shifted contacts) has support only in HM at D=10: it wanders ±0.01, like the real gap.
- Decision: flying together leaves the spread of routes unchanged within ~1% of alpha* (HM) and ~2% (LM, LL). Every earlier "effect" came from a label or weight that used the future: windows kept inside G (+0.02 HM), the tau* duration rule in the ITT label (−0.01 HM at L=4000), landing-normalised position. The groups paper becomes: who flies together and where; why each naive design finds an effect (one schematic per bias); the clean design and its bounds; consequence for the model (no group term). LM fewer turn-backs and HM +0.007 are said as not established.

## Motion support pass (2026-12-10, after Matteo's questions and a claim-by-claim audit)

Rule: every result in the paper is shown (figure, table, or number with its 95% band) or dropped; figures carry the messages. The audit found: SI figures still from the earlier uncut pipeline (dagger), claims with nothing shown, main-text sections with no figure.

1. Crests back into the main text (they explain the paper's own finding that bending legs, C_0, lose more memory than turn-backs): rerun on the frozen sample (relief80dep, HM, 95%/1000), figure = map of routes on crests + share within 250 m real vs rotated null + C(u) of routes vs crest paths. Extraction stays in Methods with the schematic. Crest-to-crest jumps: not measured (C of the route already follows the crests up to 10 km; model question if ever).
2. Refresh every dagger SI figure on the frozen sample: zeta + rescaled |dx| densities at 3 lags, same pilots, detector null, legs/axial/turn-back outcome, thermal reuse, clock, pooled memory, departure radius, range, selection.
3. New main-text figures: turn-back rates by terrain x class (+ relief under route); memory: p0(u), C0(u), C1 real vs null; alpha*(tau) by class with way-out, >=3 h cohort and filtered walk; clock panel (shares, duration survival, no heavy tails); come-back C(x1,x2) data/null/mirror/corridor; first-passage median times; Alps vs Pyrenees.
4. Text: drop "often downwind" and "groups last where routes run straight"; cite renewal theory for the fading clock toll; state the leg hazard caveat (short legs above the exponential) in the main text; bands on every comparison; cite S axial and every SI figure; pooled vs chained alpha* shown.
5. Methods split in two (Matteo, 2026-12-10): m:ranges, how the Alps and Pyrenees mountain areas are built (IGN DEM 25 m → 1 km cells, slope and local relief, UNEP-WCMC/Kapos mountain criteria, holes filled, largest piece; macros crests_macros, deck motion_story "Data · The mountain area"); m:crest, how crests are extracted (drainage divides, divide distance d_d, height HR, segments → crest paths) with the schematics of meetings/2026-12/motion_story/tikz/crest_*.
6. Asymptotic regime per terrain stated in one place, with its justification from the measured C(u) (Sec. s:asym already does it; check every terrain has: limit alpha*, the reason, the scale where it is reached or why it cannot be measured).
7. Layout: every compile followed by common/check_layout.sh; deck vbox overflows (8 frames, up to 8.7 pt) to trim.
8. Provenance audit (2026-12-10, two agents; macros regenerate identically, spot checks match). Text fixes for the writer, all four products:
   - "Mountain values stay within their bands" after the cut is wrong for the LM turn-back rate (3.02 → 2.71, outside); say alpha* stays within, the LM rate drops.
   - M:dep: two cut points, same flights: time measures (alpha*, MSD, clock, split, regime) cut at the raw-fix crossing, path measures (route, turn-backs, rho, C(u)) at the coarse-route crossing; a flight enters only with both (279 dropped). Same wording in all four products.
   - Drop the dagger/(uncut)/"earlier run" marks on every SI figure now frozen; rewrite f:same (no end-to-start panel), f:selection, f:memcoh, f:axial (open/returned rows).
   - Wind coverage: one macro on the after-departure cohort in all four products (no hand-typed 98–100%).
   - M:memory step: 250 m for summary/legs, 500 m tangent step for wind, air frame and same pilots (one line in M:wind, M:same).
   - M:boot: two-way draws are over all pilots and days of the relief80 table, not per subset.
   - Crests from relief80dep_crests.json (58.2% vs 37.6% at 250 m) once verified; slides gallery → turnback_gallery_v2.
   - Titles proposed to Matteo: motion "Mountains bend and fold the routes of soaring flights"; groups "Flying in company leaves the routes of soaring flights unchanged"; model "One kinetic model for soaring flight over plains and mountains".

## Paper procedure (2026-12-10, learned on motion; the same for groups and model)

A step starts only when the one before is closed. Commit at the end of each step; logbook at the end of the day.

1. **Freeze.** Every number comes from a frozen run: 95% pigeonhole bands over pilot x day, 1000 draws, params
   {level, n_boot, population, departure} written into each JSON by the code. Same flights as motion (relief80,
   departure population with both cuts, rho classes). Macros generated from the JSON (never typed), one test per
   quoted number, a test that flight counts agree across all JSONs and with motion.
2. **Outline (bullets).** One path of questions; each step answers the question the previous one opened. Every
   result is shown: one figure per result section, or a table, or a number with its band; otherwise dropped. The
   title states the message in one sentence that holds on every terrain the paper covers. Methods in full in the
   owning paper, short versions plus a pointer for methods owned by another paper.
3. **Provenance audit** (two agents, opposed): every figure and macro traced to its script, JSON and run parameters;
   Methods checked against the code; cross-product wording; spot recomputations. Fix everything before step 4.
4. **Judges' panel on the outline** (independent, then round 2 where they disagree): Nobel-level critic, storytelling
   judge (asked: the message in one sentence; does the title say it?), "what did we drop" judge with the full
   inventory, skeptical reader (every "why this way?"/"are you sure?"), cold reader (thread, order, pleasure).
   Open points: deciding test (Sonnet) for facts, fresh arbiter (Opus) for judgement, else weakened to a hypothesis.
   Only taste or scope goes to Matteo.
5. **Derived products** from the same macros and figures: minimal prose, full paper (every method explained),
   slides (body with the key messages, appendix with methods and details). Layout check on each
   (common/check_layout.sh + rendered pages: no overflow, no overlap, figures readable). Last: a cross-product
   consistency check (same claims, same numbers, same method wording).
6. **Claim calibration** (added 2026-12-10 after Matteo caught "the clock beats alike"): on the outline and again on
   every derived product, an auditor checks every qualitative or causal word (alike, same, never, all, only, most,
   explains, sets ...) against the numbers and bands: overlapping bands are "not distinguishable", never "the same";
   causal words need a design that supports them. Every non-calibrated sentence is reworded before release.
7. **Before release** (added 2026-12-10, holes checked against the repo): (a) small effects among many cells are
   claimed only if they hold across all variants of the result (D, L, terrain, design), never from one cell (multiple
   comparisons; groups above all); (b) a full rerun of run_freeze.sh from scratch, macros identical or explained;
   (c) every citation and every novelty sentence ("has not been measured") checked against the source; (d) every figure
   looked at by me, rendered, whatever an agent reported; (e) a threshold gets a sensitivity line only where a result
   of the paper depends on it. Left out on purpose (already covered or perfectionism): band coverage on synthetic
   data, independent re-implementation of the core code.
9. **Theory statements** (added 2026-12-10 after Matteo caught the persistent-random-walk sentence): an auditor checks
   every statement about a model, a limit, a theorem or a cited result against the theory and the source, and states
   its conditions; imprecise ones are rewritten with the conditions explicit. Runs with the claim calibration.
8. **Human voice** (added 2026-12-10): no AI vocabulary (already clean on motion), and no AI structure: no rhetorical
   question closing every section, no one-line aphorism closing every paragraph ("The contrast belongs to the
   terrain."), sentence length varied, transitions carried by content. On every finished product a no-ai-slop pass in
   detection mode; flagged sentences rewritten by hand, keeping the dry tone.

Groups specifics: near-miss placebo closes the two open points; check that the groups code uses the motion flights
(279 without a coarse departure dropped), rerun the freeze if not; then steps 2-5.
Model specifics: targets are motion's frozen numbers (S "Ingredients and targets for models"), recomputed once motion
is final; the model ladder (one minimal kinetic model, ablations, no fitting that hides a missing ingredient) must hit
each target within its band or say which ingredient misses it; no group term (groups paper); then steps 1-5, with
the simulations frozen like the data (seeds, params in the JSON).
   - Opening rho vs the CFD label (Matteo): say in Sec. 2, in plain words, that the metadata give open/closed but the label describes the scored course, so it is not reliable for how a flight ends (HM: 39% of CFD-closed not returned, 49% of CFD-open not open); hence rho. Point to the new SI figure rho_by_label (rho histograms per terrain for CFD-open and CFD-closed).
   - "The clock beats alike everywhere" (abstract, Sec. 4, Discussion) overstates: glide rate 7.10 [6.98, 7.22] LL vs 7.39 [7.32, 7.46] HM (4%, bands apart); climb share 38% vs 27%, mean speed 8.5 vs 6.6 m/s. Say: nearly the same glide rate, different shares and speed, and the clock's toll on alpha* is small at long lags on every terrain. The panel's skeptic must hunt such rounded overstatements everywhere.

## Procedure holes, second opinion (2026-12-10, Opus red team; my triage)

Taken (cheap, and each closes a way an error reached us):
- Release gate script (common/release_gate.sh): fails on \uncut, \todo, \open, [running], "90%", digits typed outside
  macros in result sentences, an unfixed plan item; then a git tag with the PDF hashes. "Delivered" = gate passes.
- Provenance stamp: freeze.stamp() adds git SHA + dirty flag; freeze refuses a dirty tree; zero skipped tests in the
  freeze suite. The clean rerun (step 7b) done once on a 5% flight subsample with empty caches vs the cached pipeline.
- Conditioning on the outcome in motion (rho uses the landing, purity the whole flight, departure needs 3 km, the
  chain keeps T >= tau/0.8): one Methods table "condition / known before or after the outcome / check that bounds
  it" (rho-filtered walk, >= 3 h cohort, departure radius, purity). No new analysis unless a row has no check.
- Multiple comparisons: confirmatory estimands written in plan.md before each freeze (few per paper); claims read
  over a range of lags (e.g. "clock above route 100-1230 s") get a simultaneous band (max-|t| over lags, same
  draws); groups: the null is the spread of many time-shifted placebos.
- "No effect" claims (groups): an equivalence margin stated before the freeze and the minimal detectable effect.
- Independent recomputation: a fresh agent recomputes 5 headline numbers from the raw tables with a minimal script
  that imports nothing from the pipeline.
- Duplicate-track scan (re-uploads, tandems, shared loggers would fake perfect groups) + archive snapshot hash.
- Literature: a real web search (about 6 queries), the 10 closest works and how we differ, every DOI resolved,
  every "first/new/has not been measured" checked.
- Cross-paper manifest: one flight-ID list with its hash and one shared-numbers file read by all three papers;
  a test that counts and shared numbers agree (groups 126,224 vs motion 126,512 today; memory lengths 12-14 km in
  groups vs 6.8 km in motion to reconcile).
- Causal verbs ("sets", "turns back", "straightens") need a design: terrain goes with task choice, era and pilots;
  same-pilot controls the pilot only. Soften to what the design supports, or add a within-course-type check.
  This weighs on the motion title (panel decides).
- Sensitivity only where a result depends on it: rho cuts 0.2/0.8 (±0.05) and d0; one SI line each.

Deferred, on purpose:
- End-to-end recovery on synthetic flights through the whole raw chain: done with the model paper's simulator
  (the model generates tracks; the pipeline must recover the model's known alpha*, rates and split).
- Bootstrap coverage simulation: only if a claim sits at the edge of its band (groups handled by placebos).
- Figure sidecars: the release gate checks each included figure's source JSON params instead.
- HMM refit sensitivity, 1 Hz subset, lag picks: not needed for any claim.
- Code deposit (Zenodo DOI vs "on request"): deferred by Matteo (2026-12-10), to settle before submission; texts keep "on request" meanwhile.
9. "An endless flight" (Matteo, 2026-12-10): rewrite s:asym around the question "if a flight kept its measured dynamics
   forever, which regime would it reach?", per terrain x class, from I(u) = ∫C: I → const > 0 diffusive (D = v I_inf),
   I → 0 confined, I ~ u^(1-beta) superdiffusive, C plateau ballistic. Turn-backs as uncorrelated reversals give
   diffusion (C1 real = random-sign null); confinement needs homing (I → 0). Stated as an extrapolation under explicit
   assumptions (stationary dynamics, renewal clock with finite mean, tail form; "undecided" where fits tie). Figures
   endless_flight + memory_loglog (relief80dep_endless.json); the table of asymptotic targets goes to the model paper.
   Why the clock drops out at infinity (Matteo, 2026-12-10), a three-line derivation in Methods: x(t) = R(S(t)); phase
   durations with finite mean (ours exponential) give <S(t)> = v t and Var S(t) ~ sigma^2 t (renewal theory), so
   std S / <S> ~ t^(-1/2) -> 0: the clock becomes deterministic, MSD(t) ≈ MSD_route(v t), and the asymptotic regime is
   set by I(u) alone. Needs only a finite mean (infinite-mean tails, Lévy walk / CTRW, would keep S(t) random and change
   the exponent: cite Metzler & Klafter 2000, Zaburdaev, Denisov & Klafter 2015, Cox renewal theory). Second assumption:
   route and clock independent (rolled-clock test, factorization error small at long lags). This replaces the
   unsupported sentence "the toll of the clock must fade at long lags".
10. Wind method (Matteo, 2026-12-10): M:wind already explains the climb-drift estimate; add a schematic (a circling
    climb drifting downwind, ground displacement over whole turns = wind x duration) and one limit sentence (wind at
    climb height, hourly mean; estimate errors bias the air frame low, so the drift's share of the plateau is an upper
    bound).
   Endless-flight result and reading (2026-12-10, relief80dep_endless.json, endless.py 3a5cf4b/b9725b4): within flights
   I(u) of returned and between classes crosses 0 at u* = 20-59 km (MSD peak radius R = 7-19 km); open classes keep I
   growing, but their long-lag C rises again by selection (the class is defined by the landing). Decision: the class
   curves are a within-flight description; the asymptote is argued from the class-free ingredients (exponential legs
   with finite mean spacing lambda = 44/104/837 km, uncorrelated reversals: C1 = random-sign null, finite-mean clock):
   diffusive in the air frame on every terrain beyond ~lambda; over the ground a steady wind adds a ballistic drift
   (lowland); confinement needs homing, which in returned flights is the class definition, so it stays open whether
   it belongs to the dynamics. Direct class fits (open HM power beta 0.31, LM/LL plateaus) are not asymptotes and are
   not quoted as such. D, the crossover and the transient: model paper.
11. Between class (Matteo, 2026-12-10, gallery LL: a loop landing ~3 km off take-off has rho 0.36, a loop landing on it
    0.04): rho is scale-free, so short loops landing a few km away fall in "between". Check: share of between flights
    landing within 3 km of take-off (the CFD closing distance), per terrain. If above about a third, say it in the text
    and give in SI the headline numbers with a rule using the absolute distance too (returned if d_land < 3 km or
    rho < 0.2). Gallery now marks landing (square) and farthest point (x).
12. Schematics for the methods (Matteo, 2026-12-10: methods must be understood, drawings make it possible): one TikZ
    schematic per method where it helps (story/motion/tikz/ and story/common/tikz/: wind_drift, chained_msd, turnback_detector, memory_pairs,
    hmm_phases, route_clock, pigeonhole_bootstrap, endless_regimes, clock_lln, thermal_reuse, mountain_area, crest_*),
    placed next to the method in Methods and, for the key ones (route_clock, chained_msd, turnback_detector,
    endless_regimes), also in the main text or the slides. Rule for all three papers: every method gets a drawing
    unless it is a plain count or threshold.
13. Crowded panels (Matteo, 2026-12-10, SI figures): at most 3-4 curves per panel; terrains or classes beyond that go
    to small multiples with shared axes, or to the JSON. After the fix agent finishes, one agent audits every figure
    of the four products (main and SI) and redraws the crowded ones; I look at each.

## Rules for every paper (motion, groups, model), gathered 2026-12-10

Matteo's points of the day, written once so that groups and model start with them (the procedure above says when
each is checked):
- Impact first: each paper sells one sharp message that a reader of the target journal retells in a sentence and
  finds interesting (why it matters beyond paragliding: search and transport physics, animal movement, ecology).
  Title, abstract, first figure, slide 1 and the outline opening carry it; results are ordered by how they serve it.
  Daring within calibration, never overclaiming. Panels and final checks ask "is the message sharp and interesting?".
- Who reads what: outline = the supervisors (minimal text for the whole story); slides = explain the paper to the
  supervisors; prose = Matteo reads it; full = what is submitted.
- Every result is shown (figure, table, or number with its band) or dropped; figures carry the messages; one figure
  per result section.
- Panels: at most 3-4 curves; more go to small multiples or to the JSON. SI held to the main-text standard.
- Every method gets a schematic unless it is a plain count or threshold; methods explained so they are understood.
- Words calibrated to the numbers: overlapping bands are "not distinguishable"; causal verbs only with a design.
- Titles state the message in one sentence that holds on all the data the paper covers, and claim no cause the
  design cannot support. Within that limit they dare a little: written for the target journal's readers and its
  title style, short and striking, never a flat list of findings (Matteo, 2026-12-10).
- A formula where it explains a concept at once, in every paper (motion and groups too), e.g. MSD over the ground
  vs in the air; words where they help more (Matteo, 2026-12-10).
- A visible thread (Matteo, 2026-12-10, as in analyses/motion/story "The path"): every paper shows its chain of
  questions once, near the end of the introduction, as a small tikz diagram (one box per step: question -> answer
  in a few words, arrows to the next) plus one paragraph that walks it; each section opens with the question the
  previous one left and closes with the one it opens. Slides: after the title, one "the story" slide with the same
  diagram, then a thin progress strip on every body slide with the current step highlighted, so the talk reads as
  one story and never as a list of separate analyses. Same diagram in all four products of a paper.
- The outline (bullet paper) is as short as possible in words while carrying every result and analysis of the full
  paper (Matteo, 2026-12-10): one fact per bullet, the number with its band, the figure reference; no prose bullets,
  no repeated context; Methods and SI as terse bullets too. Same figures and placement as the full paper.
  **Understood first (Matteo, 2026-12-10 night: v12 "non si capisce per nulla").** Short is not cryptic. Each bullet
  is a plain sentence a physicist outside the project understands: what was measured, what was found, what it
  means. At most 1-2 numbers per bullet, each labelled in words ("high mountains 0.34, lowland 0.98"), never a bare
  list of triplets; the other numbers live in the figures and tables. No internal labels in the body (M6, S1, ll/hm,
  "route term"): plain names, symbols defined where first used. Each section opens with its question in plain words
  and closes with its answer. A cold reader checks it before it is called done.
  **Conceptual skeleton (Matteo, 2026-12-10 night), following the structure of the prose and full paper.** Opening
  page: the question; why it is interesting (also beyond paragliding); the answer; what we found on the way. Each
  section, with visible labels: *Question* — *Tool* (which and why this one, one line) — *What it shows* (1-2
  labelled numbers, figure) — *Deduction* — *Answer* — *Also found* (only if there is something). Adding text is
  not the goal: the reader must see the chain question → tool → result → deduction → answer.
  **The layout carries the skeleton (Matteo, same night).** Question in a coloured box at the head of each section;
  the labels (Tool, What it shows, Deduction) as a left column of a description list in bold; the Answer in a framed
  box (same colour in every section); "Also found" set apart (lighter box or marker); the figure right after the item
  that cites it, full width; the opening page as four labelled boxes (question, why, answer, also found); a small
  progress marker (box n of the thread diagram) next to each section title; generous vertical space between items,
  no dense paragraphs. Same macros and colours (story/common/palette.tex) in the three outlines.
  **Outline and slides follow the prose and the full paper** (same sections, order, figures, numbers): they carry
  the paper to the supervisors before they read the full version. The slides use the same skeleton per section:
  a question slide, result slides with one large plot each, an answer slide; the rest in the appendix.
- Human voice: no rhetorical question closing every section, no aphorism closing every paragraph, varied sentences.
- Layout: nothing past the margins or frames, nothing overlapping, figures readable (common/check_layout.sh + look).
- Sketches are called sketches; real tracks give date-free ids and the quantities the text uses (rho: mark landing
  and farthest point).
- When a variable from the metadata is replaced by one we compute (CFD label → rho), say why and show it (figure).
- Asymptotic statements: say what is measured and what is extrapolated, from which ingredients, under which
  assumptions (clock with finite mean, stationarity), and keep class definitions that use the outcome out of it.
- Same flights, same definitions and same shared numbers across the three papers (manifest + shared macros).
    Result (relief80dep_between_check.json): between flights landing within 3 km of take-off 35.7% [26.8, 44.5] LL,
    32.4% [29.2, 35.6] LM, 30.0% [28.5, 31.6] HM; between flights are short (median d_max 4.9/5.8/6.7 km). Rule
    "returned if rho < 0.2 or d_land < 3 km": returned 8.7/35.0/55.2%, between 1.9/17.5/27.6%, open unchanged
    (89.4/47.5/17.2%). About a third: say it in Sec. 2 (between flights are mostly short local flights, a third of them
    loops landing within the CFD closing distance) and run one variant only: the returned alpha*(tau) curve under the absolute rule, to say
    whether the abstract's half-crossing times (46/62/92 min) move; SI line. No rho-cut sweep: the cuts sit where the
    histogram is thin and no claim depends on their decimals. To run after the fix agent (pipeline busy).
14. Null-model framing (Matteo, 2026-12-10): "The persistent random walk keeps its heading over a finite memory and
    diffuses beyond it" holds for the classical model (exponential memory) but reads as general. Rewrite in all
    products: what decides is the form of C(u): exponential (length ell) → diffuses beyond ell; power law u^-beta,
    beta < 1 → stays superdiffusive (alpha* → 1 - beta/2); heavy-tailed steps (Lévy walk) → superdiffusive. This
    announces the I(u) criterion of the endless-flight section.
15. When checks run (Matteo, 2026-12-10, "che senso ha farli ora?"): content checks (claim calibration, theory
    statements, citations: bibliographic data and context) run once in full before the writer, so their fixes go in
    one pass; after the writer they run only on the sentences that are new or changed (git diff of the products).
    Form checks (layout, release gate, human voice) run at the end only.
    Leg correlation result (relief80dep_leg_correlation.json, leg_correlation.py): reversals are near-exact (mean
    cos -0.87/-0.90/-0.91, left/right symmetric). Open flights: consecutive complete legs independent (HM Spearman
    -0.01 [-0.07, 0.05]), leg CV 1.3-1.6 → an endless open flight diffuses, route I_inf ≈ 18/11/16 km (LL/LM/HM;
    D = v I_inf / 2 in 2D). Returned and between: out and back legs paired (lag-1 Spearman +0.23 to +0.41, lag 2 ≈ 0)
    → excursions that nearly come back, I_inf several times smaller (fragile factor ≈ 0.2-0.4), still diffusive:
    pairs are independent, so no confinement without a tether to take-off over many pairs. Sentence for the paper:
    "Open flights turn back with independent leg lengths; returned and between flights pair each way out with a
    way back of similar length." Way-out vs way-back including the censored last leg is an artefact: not used.

## Groups near-miss placebo (2026-12-10, out/freeze/relief80_groups_v6_near.json; tests and figure being fixed)

Weighted flight alpha* gap at lag 0.8 L, HM (G = past contact, P = same place 20-60 min apart, A = neither):
L=1000 D=10: GA +0.010 [0.007, 0.013], PA +0.008 [0.003, 0.014], GP +0.000 [-0.003, 0.004] → place.
L=2000 D=10: GA +0.007, PA -0.002, GP +0.005 [0.000, 0.011].
L=4000 D=10: GA +0.013 [0.006, 0.020], PA +0.002 [-0.010, 0.015], GP +0.013 [0.004, 0.023]; D=20: GP +0.018 [-0.001, 0.035].
D=38.1: P too rare (≈50-70 flights). LL: no support; LM: unresolved (P rare).
Reading: in high mountains the short-scale gain (17 min) is shared place; over the next hour a small company gain
remains, alpha* +0.01 to +0.02 (about 2% of alpha*), consistent across L = 2000-4000 and D = 10-20 but at the edge
of the bands in single cells. The groups paper states it as a bound (company changes alpha* by at most about 0.02
in high mountains, nothing measurable elsewhere) and shows the place/company split. Title: "Company barely changes
the routes of soaring flights" (panel to confirm).

## Journals and framing (2026-12-10, decided with Matteo)

Targets, in order of submission: motion PRX Life → J. R. Soc. Interface → PRE; groups Methods in Ecology and Evolution
→ Movement Ecology → J. R. Soc. Interface; model Physical Review Research → New Journal of Physics → PRE (PRX Life only
if motion lands there and the model says something about behaviour). To check before submitting: PRX Life's scope covers
human-piloted movement; MEE word limit. The work does not change: the framing does (title, abstract, first and last
paragraphs, order of the body, which figures sit in the body). Nothing is cut: what leaves the body goes to Methods/SI.

- **Motion, for PRX Life** (physicists of living systems: they want a transport question in a structured medium and a
  concept that travels to other movers). Frame: 126,000 flights as a natural experiment on how a landscape sets the
  spread of an intermittent mover. Concepts that travel: (1) splitting the loss of persistence into route and clock
  (-ln alpha* terms) separates geometry from timing in any intermittent walker (birds, foragers); (2) the terrain acts
  on the route through turn-backs, measured in the air frame against the wind; (3) classes defined by the landing are
  a selection, and coming home is what carries the long-time gap; (4) what an extrapolation beyond the flight can and
  cannot say. Intro opens on transport by intermittent movers in structured landscapes (soaring birds, active
  matter), closes on the gap: no large-sample measure of how relief sets the spread. Discussion ends on the transferable
  concepts and the targets handed to the model. Body figures: the ones that carry (1)-(4); the rest to Methods/SI.
- **Groups, for MEE** (ecologists who label groups from tracks: they want a reusable method and a warning). Frame: a
  method paper with soaring as the worked case. Lead with the problem: a group label that uses the future (contact that
  must last, windows kept while the group lasts, weights scaled by the landing) creates effects; it is the tracking
  analogue of immortal-time bias (check and cite the epidemiology source). Then the clean design (past-only label, fixed
  follow-up, weights fixed at t, placebo), then its result as bounds on the soaring effect. Close with a short checklist
  for any study of groups from tracks, and the code. The near-miss gain stays a hint.
- **Model, for Physical Review Research** (physicists: they want a minimal model, closed forms and a general rule). Frame:
  one kinetic equation, inputs measured, nothing fitted. Lead with the rule that travels: alpha* < 1/2 needs C < 0, and
  reversals at random places never give it; only a reversal tied to a goal (homing) does. Then the reduction ladder
  (kinetic → telegraph → Fokker-Planck with wind) and the predictions checked against motion's frozen numbers.

Titles: 3-4 candidates per paper from the storytelling judge, for the journal above, daring within the calibration
rule. The framing is applied by the writer before the judges' panel, so the panel judges the framed outline.
- Groups flight set (2026-12-10, story/groups/judges/judges_groups_v4/manifest_check.md): frozen groups estimates use 43,429 flights,
  3 outside motion's population (171 of the 279 pruned are still in the groups cache). Negligible for results; at the
  groups release gate filter the loader with dp.population() and rerun summary, v4, v5, v6, numbers (1-2 h, 4-6 GB),
  and write the flight-ID manifest with its hash (not in code yet).
- Bootstrap for every release freeze (2026-12-10, deciding_takeoff_cluster.json): three-factor pigeonhole pilot x day x
  take-off site (2 km clusters); bands 1.2-3.5x wider than pilot x day. Groups and model reruns at their release use it.
