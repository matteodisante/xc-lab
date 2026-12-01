# Plan: the motion of a mountain flight, topology and dynamics

Status: plan, 2026-11-28, after an independent review and a pass on the questions, the group and the fractal dimension.

**Where we are** (final status, 2026-11-29): all steps done, Q1 to Q10 answered. The note is `story/motion_story.pdf`
(48 pages; `story/motion_story.tex` and `story/sections/*.tex`), rewritten as a story on 2026-11-29: a page of story, then
one section per step with four paragraphs (Question, What we did, What we see, Take home) and one appendix of choices and
checks per section. The decisions taken on the way are recorded in the sections of this plan. Open since 2026-12-01:
the second round, two models with a synthetic clock (section below).

**Paused 2026-12-01, resume after the Thursday slides** (the story stays as it is until then; the second round goes
into a separate pdf, not into motion_story). Done and reviewed: step 1 (`turnback.py`), step 2 and the parametric
clock (`synclock.py`, `synfit.py`, variant `par3` chosen), the route memory by class of $L$ (`route_memory.py`).
Interrupted by the usage limit, outputs not reviewed:
(a) `route_types.py`, `course.py`, `run_legs.py`: $C(u\mid L)$ by declared type (verdict on the lobe not yet
reported), then turn points, angle law, leg fractions, joint law within legs, simulation check;
(b) the constant-speed variants of the clock (iv to xi, judged on 200–3 600 s; goal: the two-speed clock).
Resume: rerun or finish (a) and (b), review them, then level 1 and level 2 of step 3 by type and pooled. Scripts, outputs and caches:
[`README.md`](README.md).
 This topic replaces `analyses/ridges/` and
`analyses/phases/`. Keep it simple: a check only where a result depends on it.

## Questions

Inside the flight:

1. How much of the motion of a mountain flight comes from the shape of its path (topology), and how much from the
   way the path is flown in time (dynamics)?
2. Is the motion self-similar: one exponent $H$ for every scale of the increments and every moment?
3. If not, does the topology or the clock break it?
4. Which laws do the durations of glides, searches, climbs and breaks follow?

The flights against the crests:

5. Do the routes have the same geometry as the crests (bend, direction memory, $D$), and how much of the bend do the
   crests explain?
6. Do the flights follow the crests: how close, for how long, with a pull towards them?

Models:

7. A ball on the crests with the clock of the real flights: is it the observed motion?
8. Is the motion an intermittent correlated random walk: the direction memory $C(u)$ of the paths, flown with an
   intermittent clock?
9. Where does $H$ go at lags longer than the flights: is the observed $H$ a crossover or already the limit?
10. Does the group change the model only through its parameters ($C(u)$, the duration laws)? Do they give the
    measured gap between group time and time alone, and which of the two makes it?

| question | step |
|---|---|
| 1, 2, 3 | Decomposition |
| 4 | Durations |
| 5 | Crests; Flights against crests: geometry, fractal dimension |
| 6 | Flights against crests: pairing |
| 7 | Flights against crests: clock on the crests |
| 8, 9 | Model |
| 10 | Group |

## Data

- Paragliders only; declared open flights, logger interval up to 5 s; all mountain flights together.
- Unit: the whole flight (a piece), every mountain flight, grouped or not. Why: the object is the motion of a
  mountain flight; whole flights give the longest lags. Only the step "Group" splits S, A, G.
- A piece is kept when at least 90% of its route lies inside the masks of the Alps or the Pyrenees, and it holds at
  least one glide. Why the glide (2026-11-28): with no glide there is no route, only one chord, and $v = L/T$ can be
  near 0 (one such piece of 1 h carried 73% of $S_4$ of the flight); they are 32% of pieces, 1.9% of the time.
- Positions: the tracks of the refit labels, on their 1 s time base (5 s loggers splined to 1 s). Why: the cache of
  `longlags.py` holds sums on a 10 s grid, too coarse for the objects below; new sums are built.
- Phase labels: our refit (`xc-viewer-data/paragliders/derived/segmentation/refit/`).
- Routes and crest paths resampled every 10 m of arc length. Why: the arc length depends on the resolution; one step
  for both makes $H(s)$ and $D$ comparable.

## Conventions

- MSD: the chained MSD* of `groups/cohorts.chained`. Why: each step $\tau_k \to \tau_{k+1}$ is taken on the same
  pieces (no composition term), and a piece enters the lag $\tau$ when $T \ge \tau/0.8$, as
  in `groups` (decided 2026-11-28). Why 0.8: at $\tau \approx T$ a piece gives only its start-to-end increment.
  $\alpha^*$ is the local $H$, half the log-log slope of MSD*, as in `groups`.
- Main result: the local exponent $\alpha^*(\tau)$, a straight line at 1. $H$: one fit of MSD* $\propto \tau^{2H}$ on
  a window common to every object, from 60 s to the largest lag where all keep enough flights. Why
  60 s: past one turn of a spiral. Why one window: $\alpha^*$ is not flat, so $H$ depends on the window.
- Bands: 90%, the pilot × block draws of `groups/twoway.py`. Comparisons with the crests also resample the crest
  paths.
- Compare exponents, not MSD levels. Why: the level depends on when in the flight the window starts (increments are
  not stationary).
- The error of a model as a share of the observed exponent, lag by lag: $(\alpha^*_\mathrm{model} -
  \alpha^*_\mathrm{flight}) / \alpha^*_\mathrm{flight}$. No pass/fail threshold.
- Matching the exponent does not mean matching the motion: the models drop the motion inside the breaks, so they
  cannot give the MSD conditioned on the phase. Stated in the note.

## Glide and break

A **break** is everything between two glides: searches and climbs in any order. If the track has a gap or ends
during a break, the break ends at its last fix; nothing is joined across a gap.

The break is flown along its **chord**, the straight line from where it starts (end of the glide before) to where it
ends (start of the glide after), at constant speed. Why: time and net displacement stay exact, spirals and drift
inside are dropped, and the motion stays continuous. Why not a stasis + jump (still for the break duration $T_b$,
then a jump of the chord $d$): for $\tau < T_b$ the displacement is 0, or $d$ when the jump falls in the window
(probability $\approx \tau/T_b$), so $\mathrm{MSD} \approx d^2\tau/T_b \propto \tau$, a diffusive-looking artefact;
the chord gives $(d/T_b)^2\tau^2$. Breaks last minutes and the fit starts at 60 s: the artefact would sit in the fit
window. In the note, one figure: $\alpha^*(\tau)$ of route + clock with chords, with stasis + jump, and of the
flight.

First measure (logbook 2026-11-26, 2961 flights in approximate boxes): net speed 8.5 m/s in glide, 2.2 m/s in break;
at equal duration the glide goes 2.0 times farther at 30–60 s, 7.6 times at 10–20 min. Breaks hold 17% of the chord
length; their drift is coherent (0.46) and in open flights points with the flight (12% of the net displacement).

## Decomposition (first step, Q1 to Q3)

The **route** $R(s)$: glides and break chords in turn, against their arc length $s$. $L$ the route length, $T$ the
duration of the piece, $S(t)$ the arc length reached at time $t$.

| name | object | holds |
|---|---|---|
| route | $R(vt)$, $v = L/T$ | topology |
| route + clock | $R(S(t))$: glides at their real speed, breaks along their chord | topology + dynamics |
| clock | $S(t)$ on a straight line | dynamics |
| flight | the real trajectory | + the motion inside the breaks |

$v = L/T$ gives route and route + clock the same duration, ends and mean speed. In arc length they are the same
curve: their difference in time comes only from the clock.

Reading, on the $\alpha^*(\tau)$ curves:

- route: how far the topology bends the path from a straight line;
- route + clock against route: the effect of the clock, read as a ratio, not a difference. Why: with
  $X(t) = R(S(t))$, $|R(s+\Delta s) - R(s)|^2 \sim \Delta s^{2H_R}$ gives $\mathrm{MSD}_X(\tau) \sim
  \langle \Delta S(\tau)^{2H_R} \rangle$; if $\langle \Delta S^q \rangle \propto \tau^{qh}$, then
  $\mathrm{MSD}_X \propto \tau^{2H_R h}$: the exponents multiply, $\alpha^*_\mathrm{route+clock} \approx
  \alpha^*_\mathrm{route} \times h$. Its conditions (local power laws, route independent of the clock, a
  monofractal clock) in an appendix;
- clock: $\alpha^*_\mathrm{clock} = h$ ($\alpha^*$ is the local $H$). $h$ tends to 1 at short lags (inside one glide) and at long ones (the clock
  only moves forward), so the clock acts at intermediate lags;
- flight against route + clock: the error of the chords, as a share.

**Beyond $H$.** The same objects, on the increments $|\Delta r|$ at 60 s, 5 min, 20 min, 1 h:

- distributions rescaled by $\tau^H$: they collapse if the motion is self-similar;
- structure functions $\langle|\Delta r|^q\rangle \propto \tau^{\zeta(q)}$, $q$ from 0.5 to 4: $\zeta(q) = qH$ for a
  monofractal.

Reading of $\zeta(q)$ (Q2), and on which object it departs from $qH$ (Q3):

- linear, $\zeta(q) = qH$: monofractal, $H$ describes the whole motion;
- bilinear, $\zeta(q) = q\nu$ below $q^*$ and $q - c$ above: strong anomalous diffusion, the mark of a Lévy walk
  (Castiglione et al. 1999, Physica D 134, 75; Rebenshtok et al. 2014, PRL 112, 110601). High moments are set by the
  long glides at near constant speed; to read with the duration laws (Q4);
- concave and smooth: a cascade-like multifractal.

If not linear, the $H$ of the MSD is only $\zeta(2)/2$, one moment of the motion: stated in the note. The model (Q8)
must give $\zeta(q)$, not only $H$.

Increments of each piece divided by its $v = L/T$ before pooling. Why: pooling slow and fast pieces makes fat tails;
one scale per piece, independent of $\tau$, puts every piece on the same scale in each moment and histogram. It does not
guard against a false multifractal: equal H with different scales leaves $\zeta(q)$ linear, and different H bend it with
or without the division. The pieces covering
1 h, with their number. $q \le 4$. Why: high moments rest on a few events.

## Durations (second step, Q4)

Laws of the durations of glides, searches, climbs and breaks (search + climb). Searches as in
`groups/phase_terms.py`: found (glide-search-climb) and refound (climb-search-climb) are found searches; failed
(glide-search-glide) ones are censored; exits (climb-search-glide) apart.

- Five families: exponential, gamma, Weibull, lognormal, Lomax (power-law tail). Parameters by maximum likelihood.
- A phase cut by a gap is censored. The last phase of a flight ends at landing: not censored.
- Fit above $x_0 = 15$ s (three intervals of the coarsest logger), conditional on $x > x_0$; repeated at 30 s. Why:
  the shortest phases are mostly flicker of the labelling, in whole seconds, and would steer the fit.
- Choice by AIC. Tail score: $\ell_\mathrm{tail} = \sum_{x_i > x_t} \log[f(x_i)/S(x_t)]$ with the parameters of the
  whole fit, $x_t$ the Kaplan–Meier 90th percentile; censored phases enter with $S(x_i)/S(x_t)$. AIC chooses the law
  that describes the durations, $\ell_\mathrm{tail}$ the law of a simulated clock; a disagreement is stated. Why: the
  long breaks weigh on $H$.
- Mean and median: median from Kaplan–Meier, mean restricted to one horizon (common to S, A, G in "Group").
- One figure per phase: Kaplan–Meier survival with the fits overlaid.

## Crests (third step)

**Method.** Why from the DEM: no complete vector map of the crests exists (OSM and BD TOPO are partial, global
products are 90 m rasters); the existing maps serve as the check. Wanted: the crests between summits, long, not cut
in pieces by small changes; side spurs left out.

The **divide network** of Scherler & Schwanghart (2020, ESurf 8, 245):

1. Streams: D8 flow, cells draining more than a threshold area. Divides: the cell sides between cells draining to
   different stream links. Already in `ridges.py`.
2. Network: endpoints and junctions, broken segments merged, by the node rules of their Table A1. Replaces our
   straight gap joins.
3. Order: the divide distance $d_d$, the longest distance from an endpoint along the sorted network; it grows
   linearly with the distance down both sides to a common stream point, so it measures how main a crest is.
4. Selection (ours): whole segments kept with $d_d$ (at their end) above a threshold and median hillslope relief HR
   above a minimum. Why: main crests have high $d_d$, side spurs low; flat divides have low HR. Never single cells,
   so no gaps.

Three constants: stream threshold, $d_d$, HR. Steps 2–3 written from the paper (TopoToolbox has `DIVIDEobj` only in
MATLAB). Computed on the whole DEM of each range with a margin. Why: $d_d$ is not local; a cut basin makes a false
divide and a short $d_d$. Segments whose $d_d$ starts at the edge are flagged.

Differences from the paper: depressions filled, not carved; RGE ALTI, not SRTM 30 m; the selection of step 4; spline
smoothing; the strokes below. Methods left aside: topological persistence (heavy tool); geomorphons (a raster,
thinning breaks long crests).

**Test of the method**, on a few tiles against the current `ridges`: precision and recall against the OSM lines
`natural=ridge` and `natural=arete` within a distance; pieces per OSM crest; each threshold at ×0.5 and ×2.

**Crest paths.** Changed 2026-11-29 with the user: the good-continuation strokes below gave short paths (median
3 km, longest 28–33 km, in both orders of selection and strokes): in the mountains the divide network is a tree with a
side crest every 3–4 km. Paths now follow the main branch: a longest-path decomposition of the selected network, at
each junction the branch with the largest $d_d$ below it; split only at U-turns (> 135° over 500 m); paths of at least 2 km (Claude, 2026-11-29: shorter
pieces join trunks; OSM scoring uses crests ≥ 2 km). Result: median still ~3 km (side branches), but long trunks:
52/29 paths ≥ 32 km, longest 602/264 km (Alps/Pyrenees); OSM scores as the strokes. Kept (Claude's decision, user
away): the long trunks are what Q5–Q7 need. The text below is the first design. At each junction the path goes on along the branch that turns least, up to a maximum deflection:
the "good continuation" strokes of Thomson & Richardson (1999). Why: a long crest stays one path, and we study open
flights. Each path kept whole. The maximum deflection is fixed before any comparison with the flights, as the one
that keeps the OSM crests in one piece. Why: tuning it on the route lengths would also set $H_\mathrm{crest}$.

- Lengths of the crest paths against the routes; opening (net displacement over length) of both.

**$D$ of the crests.** Local $D(r)$ by box counting of single paths (`boxdim.py`), bands by bootstrap. External
comparisons, each with the method behind its number: basin perimeters, $D \approx 1.06$–$1.12$ by the divider (Breyer
& Snow 1992, Geomorphology 5, 143); main river channels, $d_l \approx 1.1$ (Tarboton, Bras & Rodriguez-Iturbe 1988,
Water Resour. Res. 24, 1317; Rodriguez-Iturbe & Rinaldo 1997, Fractal River Basins, Cambridge UP). Rivers are the
dual of the divides. Also from the earlier `ridges` work: Fehr 2009 (Alps, 1.10) and Rak 2019 (crest network, 1.20;
a network, not a single path). A divider value from the literature is compared with our $1/H_s$ (see "Fractal
dimension"). References and values from memory: checked on the papers when this section is written.

Earlier result (`ridges`, 2026-11-16, paths $\ge$ 32 km, fixed population): $D_\mathrm{box} = 1/H$ within 0.01 for
crests and routes; crests and routes equal on 1–10 km, routes rougher below 1 km. To redo on the new crests.

## Flights against crests (fourth step)

**Geometry (Q5).** Route against crest paths in arc length, $100\ \mathrm{m} \le s \le s_\max$, $s_\max$ from the
path lengths: $\alpha^*(s)$, $\langle\cos\Delta\theta(s)\rangle$. Why 100 m: the cut-off of the crest spline. The
crest path is compared with the route: both hold topology only. The second half of Q5 as a number: the share of the bend explained,
$(1-\alpha^*_\mathrm{crest}(s))/(1-\alpha^*_\mathrm{route}(s))$.

**Fractal dimension.** A secondary quantity: for a self-similar curve $D = 1/H_s$ ($H_s$ the exponent in arc
length; the polymer relation $D_f = 1/\nu$, de Gennes 1979), so $D$ adds nothing to $H_s$. It serves two things: the
language of the external comparisons, and a check of self-similarity. Why not one $D$: for a correlated random walk
$D$ changes with scale (1 below $\ell$, 2 above), and a single $D$ is a poor measure of such paths (Turchin 1996,
Ecology 77, 2086; Benhamou 2004, J. Theor. Biol. 229, 209).

- Local $D(r)$ by box counting on the routes, against $D(r)$ of the crests.
- Check, scale by scale: $D(r)$ against $1/H_s(s = r)$. $H_s$ in arc length, not in time: $D$ belongs to the curve,
  not to the way it is flown.
- Only if they differ: self-similar or self-affine, from the gyration tensor of the stretches of arc length $s$
  (appendix). Eigenvalues $\lambda_1 \ge \lambda_2$. $\lambda_2/\lambda_1$ constant in $s$: self-similar,
  $D = 1/H_s$. $\lambda_2/\lambda_1$ falling: self-affine, $\lambda_1 \propto s^{2H_\parallel}$,
  $\lambda_2 \propto s^{2H_\perp}$, roughness along the main axis $H_\perp/H_\parallel$ and $D = 2 - H_\perp/H_\parallel$ at small
  scales, $D \to 1$ at large ones (Mandelbrot 1985, Phys. Scr. 32, 257). Why the tensor and not the start–end chord: the chord rests on two points,
  and on stretches that turn back (turn points, crests bending as an arc) it is short and its direction arbitrary;
  the tensor uses every point and takes its axes from the data, at the same cost.
- No divider method. It walks the curve in order with a ruler of opening $r$, $L(r) \propto r^{1-D}$; box counting
  covers the plane with squares of side $r$ and counts those touched, $N(r) \propto r^{-D}$, the points only. Why
  not: a ruler step is a chord $r$ whose arc scales as $r^{1/H_s}$, so the divider measures $1/H_s$, which we have;
  box counting is the independent estimate.

References from memory: checked on the papers when this section is written.

**Pairing (Q6).** Each point of the route projected on its nearest selected crest: $d(s)$, the signed horizontal distance.
Distribution of $d$; length held on one crest before a switch. Pull towards the crest: $E[\Delta d \mid d]$ against
$d$, real against the same route moved and turned at random inside the mask. Why: $d$ is bounded, so only the
difference from the null shows a pull.
Heading (added 2026-11-30): $\cos\varphi=-\Delta|d|/\delta s$ on each 10 m step, its mean and the share along the crest
($|\cos\varphi|<0.2$) by bin of $|d|$, real against null. Why: the pull alone cannot tell an attraction (mean
$\cos\varphi>0$) from a route that runs along the crest. Found: no attraction; along the crests when close, across the
valleys when far.

**Clock on the crests (Q7).** Crest route + clock: the clock $S(t)$ of a piece applied to a crest path of the same
range at least as long as its route, 20 draws of (path, start, direction) per piece. Against route + clock: same
clock, only the topology changes; against the flight: the whole answer. Pieces with no path long enough: share
reported by $\tau$, results repeated without them. The crests have no wind: the drift of the breaks is a declared
missing ingredient.

## Model: an intermittent correlated random walk (last step, Q8 and Q9, only if Q7 holds)

The simplified motion, written as a model:

- Geometry: a correlated random walk in arc length (Kareiva & Shigesada 1983; the worm-like chain of polymer
  physics), steps of 10 m whose direction has the memory $C(u) = \langle\cos\Delta\theta(u)\rangle$ of the real
  paths. A glide is many such steps, not one segment: the route follows its real shape.
- Clock: intermittent (Bénichou et al. 2011, Rev. Mod. Phys. 83, 81): fast phases (glides at their speed) and slow
  phases (breaks flown along their chord at constant speed, so the small net advance of a break is kept). It enters
  by subordination: $s \to S(t)$.
- What the model ignores: the motion inside the breaks (spirals, drift off the chord). Zoomed out, a break is one
  slow straight stretch.
- Name: a Lévy walk only if the duration laws come out power-law; otherwise "intermittent correlated random walk".
- Test of independence, without the model: route + other clock, $R(S''(t))$ with $S''(t) = (L/L')\,S'(tT'/T)$ the
  clock of another flight of length $L'$ and duration $T'$, rescaled to the length and duration of this one (it keeps
  the shape of the clock: the alternation of fast and slow). Equal to route + clock: route and clock independent, as
  the model assumes. Why: if the model fails, this says whether a coupling of route and clock is the cause (long
  breaks before long crossings, say).

Can the model say where $H$ goes as $\tau \to \infty$, beyond the length of real flights?

- The geometry follows from $C(u)$ alone: $\mathrm{MSD}(s) = 2\int_0^s (s-u)\,C(u)\,du$. A finite
  $\ell = \int_0^\infty C(u)\,du$ gives $\mathrm{MSD} \to 2\ell s$, $H_\infty = 1/2$; exponential decay is one such
  case (the worm-like chain, $C = e^{-u/\ell}$: ballistic for $s \ll \ell$, diffusive for $s \gg \ell$). The crossover
  sits at $s \approx \ell$, in time at $\tau_c \approx \ell/v$: an $H$ near 0.9 on the lags of the flights means
  $\tau < \tau_c$. $C \sim u^{-\beta}$ with $\beta < 1$ gives $H_\infty = 1 - \beta/2$; $C \to$ a positive constant
  gives $H_\infty = 1$. So the work is the form of the tail of $C(u)$, fitted on the data.
- Form of the tail: $\log C$ against $u$ (straight if exponential) and $\log C$ against $\log u$ (straight if a power
  law). If neither wins on the lengths of the routes, $\ell$ is not seen and the answer is stated as open.
- Why the memory of the route and not of the trajectory (explained in full in the note, with a figure of both).
  The velocity autocorrelation in time, $C_v(\tau) = \langle \mathbf v(t)\cdot\mathbf v(t+\tau)\rangle /
  \langle v^2\rangle$, mixes three things: the turns of the route; the clock, since in a break the net velocity
  drops (2.2 m/s against 8.5 m/s in glide); and the spirals of the climbs, which make $C_v$ oscillate at the period
  of a turn. A drop of $C_v$ can be a turn of the route or a break: the two cannot be told apart. In arc length the
  clock is gone and the spirals are replaced by the chords: $C(u)$ holds the shape alone. The time motion then
  follows by subordination, $X(t) = R(S(t))$, so geometry and clock are read apart, as in the decomposition: the
  tail of $C(u)$ gives $H_\infty$ of the route, the duration laws say whether the clock changes it.
- $C(u)$ of the routes (already in the decomposition; open flights keep a direction by selection, so stated as a
  bias) and of the crest paths (not selected, longer): the two predictions side by side.
- The clock: with a finite mean break the clock goes on linearly and leaves $H_\infty$ unchanged; with an infinite
  mean (power-law tail exponent below 1) $H_\infty$ is lower.
- Simulation only as the check: synthetic paths with the fitted $C(u)$, the simulated clock on them, $\alpha^*(\tau)$
  far beyond the flights.
- Stated limit: beyond the largest real scale the answer follows from the fitted form of $C(u)$, not from data (the
  Alps are finite and bend as an arc). It tells whether the observed $H$ is a crossover or already the limit.

## Group (after the model, Q10)

One model; the group changes only its parameters. Populations as in `groups`: S (flights never in a group), A (the
flights with a group, alone), G (their group time); piece boundaries of `longlags.py`, group run
`d120_eh500_ez300_th45_g120_q0.1`. A phase whose group state changes goes whole to the state where it starts. Why:
simple; its phase at entry and exit differs little from time alone (`phase_joins.py`).

1. Parameters apart for S, A, G: $C(u)$ of the routes and the duration laws. Expected: A close to S, both far from
   G. Why: S − A comes from the flights and days, G − A from the group (A is the control: same pilots, days,
   loggers).
2. The model with the parameters of A, then of G: does it give the measured $\alpha^*_G(\tau) - \alpha^*_A(\tau)$,
   its peak near 1000 s included?
3. Swap: $C_G$ with the clock of A, $C_A$ with the clock of G. Which one gives the gap. Expected: the route, as in
   the group story; here by another method on the same data, so a check, not an independent sample.
4. Long lags: $H_\infty$ from $C_A$ and $C_G$. Does the gap vanish (the same tail of $C$: both lose the memory of
   the start direction past ~1000 s, as the group story suggests) or does a residue remain?
5. The crests as a reference (added 2026-11-30): $C(u)$ and $\ell$ of the crest paths, by the same tail fit as S, A, G
   (lags of `model/corr.KS`, tail from C < 0.5 to the last lag whose band is above 0), bands by resampling the paths.
   Why: it says what the memory of the route means. Alone the route keeps about the memory of the terrain, in a group
   more. The crest paths are cut at a U-turn and end at about 21 km, so their $\ell$ is an upper bound of the terrain's;
   a G above it is conservative, an A or S close to it is read with this caution.

A and G pieces are shorter than whole flights: $C(u)$ and the gap only up to the arc length and lag where enough
pieces remain; stated.

## Second round: two models with a synthetic clock (decided 2026-12-01)

Why: the model borrows the real clocks, so the duration laws generate nothing; and $H_\infty=1/2$ rests on $C(u)$ up
to 46 km, measured on routes that already turn back. Goal: an intermittent correlated random walk with a synthetic
clock, compared with the real flights at every lag.

Decisions:

- Q7 (crest + clock) dropped. Why: for a path $P$ flown with a clock independent of it,
  $\mathrm{MSD}=E[M_P(\Delta S)]$ (Eq. msdx), so $P$ + clock against the flight holds nothing beyond $P$ against the
  route in arc length (Q5) and the clock; and a crest is terrain, not a trajectory. Q5 and Q6 stay as the
  explanation. The questions after Q7 are renumbered when the story is rewritten.
- The topology of both models comes from the routes: $C(u)$ in arc length. Why: the model describes the flights; the
  crest paths differ below 3 km and above 10 km, and their shape depends on our construction. The crests enter only as
  the reference for the tail beyond the routes (step 4).
- One synthetic clock for both models. It matters over minutes (dynamics share 39% at 210 s, clock dip at 470 s); at
  long lags it runs linearly and leaves $H_\infty$ unchanged.
- Stated limit: breaks flown along their chords, no spirals; this costs 2.8% of $\alpha^*$ at 60 s, 0.9% at 320 s.

Steps:

1. **Diagnosis of the turn back.** The negative lobe gives $\int C\,du=-2.2$ km, impossible for a stationary path.
   $C(u)$ by position in the flight (first half against the last part, not conditioned on the direction) and by
   distance from the edge of the mask. Flight plan: turn back near the end, towards the take-off. Confinement: near
   the edge, at any time. Output: which of the two, and the free part of the routes.
   **Found (2026-12-01, `model/turnback.py`):** neither. Near the edge the routes head out ($\cos\psi\approx-0.05$,
   $-0.09$ in the late half): no reflection, so no confinement. The heading to the take-off $h(p)$ stays negative and
   only rises towards the end ($-0.38$ to $-0.18$ far from the start): no homing. The memory depends on the route
   length: $C(46\ \mathrm{km})=0.42$ for $L\ge266$ km, $0.06$ for $L\ge100$ km; the 266 km cohort has no negative
   lobe up to 117 km ($C(100\ \mathrm{km})=0.12$, against $-0.12$ pooled). The pooled lobe is at least partly a
   composition effect: at lag $u$ only routes with $L\ge u$ enter. So the pooled $C(u)$ breaks the fixed-population
   rule at large $u$, and $\ell$ and $H_\infty$ are redone on fixed cohorts. The late half has a slightly shorter
   memory (0.02–0.09), a stated limit, not an ingredient.
2. **Synthetic clock.** Glides and breaks alternate; durations from the laws of "Durations" (glide Lomax, break
   gamma); the phases below $x_0$ from their empirical distribution. Speeds: glide ground speed and break chord speed
   $c_j/T_j$, divided by the $v=L/T$ of the piece, drawn jointly with the duration if correlated (check first).
   Phases independent: $C_{\dot S}$ reaches zero in about one phase, and the coupling of successive durations is
   weak (logbook 2026-11-26). Why the division by $v$: pooled speeds add the variance between pieces to
   $\sigma^2/v^2$ and deepen the dip. Test: $\alpha^*_\mathrm{clock}(\tau)$ and $\zeta_S(q)$ for $q$ in $[1,2]$
   (Eq. msdx uses $q=2H_R$) against the real clocks, 90% bands.
   **Found (2026-12-01, `model/synclock.py`):** with empirical speeds drawn by duration bin, $\alpha^*_\mathrm{clock}$
   within 0.005 up to 5 000 s, dip 0.948 against 0.951 at 470 s; $\zeta_S(q)$ bent about 15% less (constant speed
   inside a phase). Break speed and duration $\rho=-0.50$, glide $+0.08$.
   **Parametric clock (2026-12-01, `synfit.py`, variant `par3`), chosen:** $T$ a lognormal + Weibull mixture (bimodal:
   fragments and flights); $\log v=a+b\log T$ + Gaussian; phases Lomax / gamma cut at $x_0$, share of first glides;
   glide $u$ log-logistic; break $\log u=a+b\log d$ + Gaussian. Against the polynomial laws chosen by AIC it
   differs by at most 0.0017 in $\alpha^*_\mathrm{clock}$ up to 3 600 s, so the simple laws stay. Against the real
   clock: max gap 0.009, dip 0.003 deeper at 470 s, $\zeta_S(q)-qH$ about 10% less bent.
3. **Model 1, the real flights, fully synthetic** (decided 2026-12-01: as synthetic as possible). Every ingredient is a
   law with few parameters, each fitted on its own ingredient, none on $\alpha^*(\tau)$:
   - pieces: a law of $T$ (its tail decides which pieces enter the long lags) and of $v$ given $T$;
   - phases: glide Lomax, break gamma, truncated at $x_0$ (the shorter phases are flicker); the share of first glides;
   - speeds: glide $u=$ speed$/v$ from one law, independent of the duration; break $\log u=a+b\log d+\sigma\varepsilon$;
   - route: $C(u)$ of a parametric form (e.g. two exponentials) whose long memory $\ell$ depends on $L$, measured by
     class of $L$ on fixed cohorts. Why: the memory depends on the length (step 1), and $\ell(L)$ couples route and
     clock through $L=S(T)$, the coupling that route + other clock could not see.
   Generation: $T,v\to$ clock $\to L=S(T)\to\ell(L)\to$ route $\to X(t)=R(S(t))$. Order: each law with its check; the
   parametric clock repeats the test of step 2 (first on the real $(T,v)$, then with the laws of the pieces); then the
   model against the flights, $\alpha^*(\tau)$ and $\zeta(q)$ at every lag, with the chained estimator, with figures:
   first by declared type (Dist libre, 1, 2, 3 pts; the model of a type has its K turn points and the laws of $T$,
   and of $v$ given $T$ if they differ, of that type), then pooled, with the types in their real shares. Why by type:
   the types should differ only by the turn points, so a model that matches the pooled curve but not the types hides
   errors that cancel. The pooled
   lobe and the late memory loss are not built in: the error at long lags says whether they are needed. The
   semi-empirical version (real $(T,v,L)$, empirical speeds) is run only if the synthetic model fails, to find which
   law is to blame.
4. **The tail beyond the routes.** (a) A goal: $C(u)$ on the fixed cohorts of step 3, tail fitted per class. A plateau $c>0$ means ballistic,
   $H_\infty=1$; a fall to zero means the direction is lost. (b) The terrain: the memory of a walk on the whole divide
   network (`run_divides`, not the cut paths) over hundreds of km, with two limit rules at the junctions, follow one
   divide ($H=1/D$) and a random branch (diffusive), and the rule of the routes, measured on them, in between. Says
   whether the topology or the choices of the pilot make the motion diffusive.
   Structure by scale (user, 2026-12-01), mirroring the objects of the decomposition:
   - level 1, topology: the synthetic route flown at constant speed, $R_\mathrm{syn}(vt)$; twin of the route;
     describes the flight from the long lags (about an hour);
   - level 2, + the synthetic clock, $R_\mathrm{syn}(S_\mathrm{syn}(t))$; twin of route + clock; from about 200–300 s;
   - level 3, + the motion inside the breaks (spirals, drift); twin of the flight; future work, below 200 s.
   Each level against its real twin (the error of the model alone) and against the flight (the scale from which the
   level describes the motion), by type and pooled. In level 1, the share of the fall of $\alpha^*$ due to the turn
   points: the same synthetic routes with and without turns. Why: a CRW with $C>0$ cannot go below $\alpha^*=1/2$, so
   the fall of the flights below 0.5 (from about 17 000 s) needs the anticorrelation of the turns, while the fall from
   1 to about 0.5 is the finite memory inside the legs. Order: level 1 first (the route is the main ingredient at long
   lags), then level 2.
   Principle (user, 2026-12-01): the simplest complete model. An ingredient stays only if it changes a curve (for
   the clock laws: more than 0.002 in $\alpha^*$ on lags from 200 s). Target: $\alpha^*(\tau)$ of the flights from
   about 200 s up, by number of turn points and pooled; below 200 s the error of the missing motion inside the
   breaks is accepted. Durations always from the laws; speeds constant (the two-speed intermittent clock) unless a
   test shows a law is needed. The clock serves the short and middle lags, the route memory and
   the turn points the middle and long lags.
5. **Infinity, by type.** Since $\ell_2=3.09\,L^{0.40}$ km grows with $L$, two limits differ. (a) The family of ever
   longer flights: $\mathrm{MSD}(L)\approx2\ell(L)L\propto L^{1.4}$, so $H=0.7$ across lengths; turn points at fixed
   fractions of $L$ change the prefactor, not the exponent. Measurable: take-off to landing distance against $L$, by
   type. (b) One flight that never ends: needs a stated choice of $\ell$ (fixed: $H_\infty=1/2$; growing with no
   bound: ballistic). The turn points act at $u\sim L/(K+1)$, where $\alpha^*$ falls earlier the larger $K$.
   The old step 5 below is read through (a) and (b).
   **Old step 5, model 2, an endless massif.** Alps or Pyrenees statistically the same without end, a pilot who never turns
   back: $C(u)$ per class of length, the tail of step 4, the synthetic clock; $H_\infty$ per class. Against the flights up to about 11 000 s,
   where the turn back does not count; beyond, $\alpha^*(\tau)$ towards $H_\infty$.

Execution: Opus orchestrates and reviews; Sonnet agents implement and run the well-defined tasks (python through
`common/memguard.sh`).

The story changes in one pass at the end of the round, once the numbers exist (the chain of the one-page story
depends on them), with \add/\del:

- Questions, one-page story, Answers: Q7 out and renumbered; Q8 asks for the synthetic model; Q9 per class of $L$.
- Flights against crests: the crest + clock half out (figure `against_clock`, macros `\apErrCrestClock…`); the
  section ends with geometry and pairing.
- Durations: the laws of the pieces and of the speeds join the laws of the phases.
- Model: the two models, the synthetic clock and its test, the weaknesses list rewritten ("the clock is borrowed"
  goes).
- Memory and long lags: $C(u)$ on fixed cohorts by class of $L$, the turn-back diagnosis, $H_\infty$ per class, the
  two tail tests.
- Choices appendix: the checks of each new law.

## Later, only if needed

- No chords (the drift of the breaks).
- The peak and the fall of the group gap near 1000 s: not given by stationary parameters.
- $D$ below 1 km of the crests at 5 m.

## What exists and where it goes

| now | what | goes to |
|---|---|---|
| `ridges/` geo, mountains, ridges, curves, joined, tiled, hgeo, tamsd, boxdim, dem_resolution, compare_dem | crest pipeline, $H_\mathrm{geo}$, $D$ | crests |
| `ridges/` flights, run_flights, `crests/` sections flights_route, dimension | flights in time and along the route | decomposition, Q5 |
| `ridges/` pauses, glide_speed | glides and pauses, laws | durations |
| `ridges/` model, decompose, `intermittency/` | intermittent ball, null models | Q7 |
| `phases/` durations, msd, glide | Vilpellet's statistics reproduced | durations, as the comparison |
| `groups/experienced/` families, lomax | laws of durations | `common/` |
| `groups/` route_arc, route_alpha, legs | route and direction memory by S, A, G | decomposition, Q5 (copied) |

## Document

One LaTeX note, `motion/story/motion_story.tex`, in the line of `groups/story`, shorter: plots, tables, bullets, no prose.

- Opening: the ten questions; the definitions once (break, route, route + clock, clock, flight, MSD*, $H$,
  $\alpha^*$).
- One section per step, always in five blocks: **Question**, **Method and tools**, **Results** (one figure, one
  table if needed), **Observations**, **Take home**. The macros `\Q`, `\Tool`, `\Res`, `\Obs`, `\Home` of
  `groups/story`.
- Every choice with its reason, in one short line (a `\Why` bullet).
- Short, plain sentences: one idea each.
- Numbers only from generated tables and macros (`generated/`), never typed.
- Closing: one bullet per question with its answer. Details and checks in appendices.
- An appendix on the composition $X(t) = R(S(t))$: why the exponents multiply, and its three conditions. Local power
  laws. Route increments independent of the clock (tested by route + other clock). A monofractal clock: otherwise
  the exponent is $\zeta_S(2H_R)$, the moment $q = 2H_R$ of the clock, while "clock" measures $q = 2$; they agree only
  if $\zeta_S(q) = qh$ (Q2, Q3).
- An appendix on the gyration tensor: definition, $G_{ij} = \langle (x_i - \bar x_i)(x_j - \bar x_j) \rangle$ over
  the points of a stretch; eigenvalues as the extents along the principal axes and across; radius of gyration
  $R_g^2 = \lambda_1 + \lambda_2$; shape ratio $\lambda_2/\lambda_1$ and asphericity; why a constant shape ratio
  means self-similarity, and how a falling one gives the self-affine exponents. Uses: the shape of polymers and
  random walks (Šolc 1971, J. Chem. Phys. 55, 335; Rudnick & Gaspari 1986, J. Phys. A 19, L191); the radius of
  gyration of human mobility (González, Hidalgo & Barabási 2008, Nature 453, 779); the asymmetry of single-particle
  tracks (Saxton 1993, Biophys. J. 64, 1766). References from memory, checked when the appendix is written.
- An appendix on the crest method: each step with its reference (Scherler & Schwanghart 2020; O'Callaghan & Mark
  1984 for D8; Thomson & Richardson 1999 for the strokes), and a table of what we take from the paper as it is and
  what we change or add, each with its reason. A short section in the body points to it.
- Each step adds its section as soon as its results exist.

## Order

0. Moves first (were steps 5–6, moved by decision of 2026-11-28): what `groups` imports from `phases/durations.py`
   (`ccdf`, `fit`, `hill`, `log_resample`, `trim`) to `common/`; `families.py`, `lomax.py` and the laws of
   `pauses.py` into one module of `common/`; then `git mv` of `ridges` and `phases` into the parts of `motion/`. The
   caches on disk keep their folder names.
1. Decomposition (route, route + clock, clock, flight), with "Beyond $H$". First section.
2. Durations.
3. Crests: method, test on tiles, paths, $D$.
4. Flights against crests: geometry, fractal dimension, pairing, clock on the crests.
5. Model (intermittent correlated random walk), route + other clock, and asymptotic motion, if the crest + clock model
   reproduces the flights.
6. Group: the model with the parameters of S, A, G; with ch. 7–8 of the group story moved here.
7. "Later, only if needed", as the results ask.

Moved earlier on the user's request (2026-11-29), run beside step 3: the autocorrelations ($C(u)$ of the routes in arc
length, $C_v(\tau)$ of flight, route + clock and route, the autocorrelation of the clock speed) and the asymptotic
$\alpha^*(\tau)$ of route + clock from the model (synthetic routes with the measured $C(u)$, flown with a clock made
of real clocks), far beyond the longest flights. Code in `model/`.

## Decisions (2026-11-28)

- Layout: code by part, one subfolder each (`decomposition/`, `durations/`, `crests/`, `against/`, `model/`,
  `group/`), and one document, `story/motion_story.tex`. An exception to the flat rule of the lab, stated in the
  README. Why: the crest pipeline alone is some thirty files.
- Ch. 7 and 8 of the group story ("How: the dynamics", "How: the geometry") move here, into the step "Group"; the
  group story keeps a short summary and cites this note.
