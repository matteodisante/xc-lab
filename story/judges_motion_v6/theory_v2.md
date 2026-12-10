# Theory audit v2, motion paper (2026-12-10)

Scope: text changed since 1789b3b in story/paper_motion_full.tex (F) and story/paper_motion_outline.tex (O), and the two
changed schematics in story/tikz (T). Numbers checked against story/motion_numbers.tex and the frozen JSON
analyses/motion/paper/out/freeze/relief80dep_leg_correlation.json (script analyses/motion/paper/leg_correlation.py,
analyses/motion/paper/endless.py). Format as in theory.md: file:line(s) | statement | verdict | correct statement and
conditions | reference. Most serious first. Points of theory.md are not repeated; items 4 and 12 below flag fixes of
theory.md that the rewrite undid or did not carry over.

1. F:61-62, F:719-724, F:740, F:776-777, O:59-60, O:447-456, O:472-473 | "an endless flight would diffuse in the air
   frame on every terrain", argued from lambda = 837/104/44 km, the reversal cosines and the leg correlations | WRONG
   (frame) | Every ingredient is measured over the ground: lambda is the ground turn-back spacing of open flights
   (regime_map.json spacing_km = 100/RateTbOpen, 100/0.12 = 837 km), and leg_correlation.py and endless.py read the
   ground route; neither uses the air frame. The ground route of a windy day carries the drift that the next sentence
   (F:741) adds back on top, so ground legs cannot stand for the air walk. Air-frame turn-back rates of open flights of
   40-80 km are 1.5-1.9, 2.2-2.4 and 3.1-3.7 per 100 km (WindAirMin/Max), a spacing of about 55-65, 40-45 and 27-32 km,
   far from 837/104/44. Either recompute legs, reversal angles and leg correlations on the air route, or state the
   conclusion for the ground route with the drift kept in it (then the lowland ground legs, lambda = 837 km, are mostly
   drift-straightened). | Taylor 1922 (the criterion is frame-specific: C(u) of the route actually measured).

2. F:726-728, F:1574-1576, Table t:legcorr, O:450 | "I_inf = Var(L)/(2<L>), lambda/2 for exponential legs ... the
   prediction for open flights is I_inf = 17.9, 10.6, 16.3 km" | WRONG (estimator), and inconsistent within the
   paragraph | E[L] and Var(L) come from complete legs only (both ends turn-backs; leg_correlation.py docstring: "E[L] is
   a little low"). Complete legs are the legs short enough to fit inside a flight, so they are length-biased short: open
   E[L] = 13.3, 12.2 and 18.8 km (242 complete legs out of 11219 lowland open flights) against lambda = 837, 104, 44 km
   and Kaplan-Meier tail scales of 1939, 260 and 109 km. With exponential legs of mean lambda and straight legs,
   I_inf = lambda/(1-c) = about 450, 55 and 23 km; with the decreasing hazard the text reports (CV > 1) it is larger
   still. The quoted 17.9 km for the lowland against lambda/2 = 420 km in the same paragraph shows the bias. Estimate
   <L> and <L^2> with the censoring handled (rate-based mean lambda, Kaplan-Meier moments with a stated tail law), or
   drop the numbers and keep the qualitative claim. | Kaplan & Meier 1958; length-biased sampling, Cox 1962 ch. 5.

3. F:723-726, F:1570-1573, F:732-735, O:449, O:452 | "successive complete legs are independent: their rank correlation
   is -0.01 ... band includes 0 on every terrain"; "a long leg tends to be followed two legs later by a short one", which
   lowers I_inf | MISSING CONDITION / IMPRECISE | (a) A zero rank correlation at lag one is no independence. I_inf of a
   walk of legs with reversal cosine c needs the covariances at all lags: 2 I_inf <L> = Var L + 2 sum_k c^k Cov(L_0,L_k)
   + (cross term of the angles). Say "uncorrelated at lag one". (b) I_inf depends on covariances of L (Pearson on L),
   and ranks can disagree: returned HM lag two has Spearman -0.14 [-0.17,-0.10] but Pearson -0.02 [-0.06,+0.03], so the
   lag-two effect on I_inf has no support in the covariance; open HM lag two has Pearson +0.105 [+0.006,+0.24], a
   positive covariance that excludes 0. (c) Lowland open: 74 pairs from 58 flights, Spearman band [-0.37,+0.38]; "band
   includes 0" there carries no information, and lag two is not measured. (d) The code already computes the memory
   factor 1 + 2 sum_m c^m rho_m: returned HM 0.06, I_axis_memory 0.7 km, near confinement; the text does not quote it.
   | Cox 1962 (renewal reward variance); any text on variance of sums of dependent terms.

4. F:720 "(i) The legs between turn-backs have exponential tails within every class ... with a finite mean spacing";
   F:61 and O:59 "measured ingredients, exponential legs" | MISSING CONDITION; undoes theory.md item 9 (fixed at F:278-280
   and F:770-771) | Diffusion of a reversal walk needs a finite leg variance. In open LL and LM flights 86% and 42% of the
   Kaplan-Meier survival is left at the end of the window (LegSEndOpen), so the tail law, and with it the finite
   variance, is an assumption there. Say: exponential tails are observed in the returned, between and open HM
   classes; for open LL and LM legs a light tail is an assumption, and the lowland asymptote rests on it.

5. F:721-723, O:448, O:60 | "Reversals are near exact: the mean cosine ... is -0.86 ... -0.90" | IMPRECISE | The cosine
   is taken only over angles the detector accepts (|theta| >= 120 deg). A uniform angle on 120-180 deg already gives
   <cos> = -0.83, so most of the "near exact" is set by the threshold. The walk's I_inf also needs every heading change
   between leg directions; bends below 120 deg (C_0 < 1) are left out by the straight-leg formula, which then gives an
   upper bound on I_inf. For HM, where the bend length (6.8 km) is far below lambda (44 km), the bound is loose. Say:
   detected turn-backs reverse to within about 20 deg on average (mean |theta| 156-161 deg); I_inf from straight legs is an
   upper bound when legs bend. | Kareiva & Shigesada 1983 (CRW with turning-angle distribution).

6. F:741-742, O:455-456 | "Over the ground a steady wind W adds a drift, MSD = 4Dt + W^2 t^2, ballistic beyond
   t ~ 4D/W^2" | MISSING CONDITION | The sum holds when the air-frame displacement is uncorrelated with the wind, so the
   cross term 2t <W . x_air(t)> vanishes, and with W^2 read as <W^2> over flights. Lowland open flights are chosen
   downwind, so the cross term is likely positive. "Steady" must hold over the whole extrapolated time; a wind that
   decorrelates over a time T_W makes the ground motion diffusive again beyond T_W, with D_ground = D + (1/2) int <W(0).W(t)> dt
   (in 2D). | Taylor 1922.

7. F:690-692, O:437-438 | three assumptions, then "MSD(t) -> MSD_route(vt)" | MISSING CONDITION | The limit is
   MSD(t)/MSD_route(vt) -> 1, and it needs the fourth condition listed in M:clock (F:1033): a route MSD that varies
   regularly (smoothly) at long s. It also needs the breaks to add only a bounded displacement per break (their drift
   in the ground frame is not bounded; in the air frame it is). List the fourth condition in Sec. endless.

8. F:653-656, O:412 | "At first order: homing ... and the route ... At second order comes the clock, which leads in open
   lowland flights around 15 min. The motion inside breaks and the factorization error are third order" | IMPRECISE | The
   rank is a ranking of terms by size at a given lag, valid only beyond the break-led range (< 60 s, where breaks are
   first) and outside the lowland 2-20 min window, where the clock leads for all lowland flights (Table t:order, bold
   intermittency at 1000 s in "all" LL, and F:288-289), open flights and the rest alike. With no small parameter "order" means rank
   by size; say so and give the lag range.

9. O:198 | "The product rule behind it holds only for a self-similar clock" | IMPRECISE | It also holds exactly for a
   ballistic route with any clock (alpha_R = 1), and to second order the error is -2(1-alpha_R)(-ln alpha_C), small
   whenever the route is near ballistic or the clock near uniform. F:992 has the right wording (no "only"). | M:clock,
   Eq. clockcost.

10. F:286-288, O:211-215 | "It falls about tenfold while the lag grows ninefold, as the 1/tau fade of a renewal clock
    with finite variance predicts" | IMPRECISE (regime) | The 1/tau law is asymptotic, tau >> one cycle (8 min). At
    1000 s the lag is about two cycles. The ratios per terrain are 6.8 (HM), 8 (LL) and 13 (LM), with 0.003-0.006 known
    to one significant digit. Say "consistent with" the renewal prediction. The law also assumes a stationary clock;
    pieces start at departure.

11. F:1008-1010 | "When the cycle also has a finite variance, <Delta S_tau> = v tau and Var Delta S_tau ~ sigma^2 tau" |
    IMPRECISE | The mean v tau is exact for a stationary (equilibrium) clock, whatever the variance; from a renewal epoch
    it holds up to an O(1) term. Finite variance gives only Var ~ sigma^2 tau. (Was theory.md item 8 for the plan; it now
    appears in F.) | Cox 1962.

12. O:81-82 | "Persistent random walk: diffusive beyond its memory. Lévy walk: heavy-tailed steps, superdiffusive at all
    times" | MISSING CONDITION; fixes of theory.md items 13, 14, 17 not carried into O | PRW: diffusive for a memory with
    a finite positive integral, after many memory lengths (alpha* ~ 1/2 + l/2s). Lévy walk: superdiffusive only when the
    step-length tail has infinite variance (survival ~ x^-gamma, 0 < gamma < 2). F:78-83 is correct. | Zaburdaev et al.
    2015.

13. F:1414-1415 | "the lowland memory is closer to a power law ..., which an exponential walk underestimates, so the
    lowland walk is a lower bound" | IMPRECISE; theory.md item 19 not applied | Lower bound only where the fitted
    exponential lies below the real C at every u, which fails inside the fit window wherever the two cross.

14. F:729-730, F:813-814, F:1728-1730 | "independent reversals do not make [the negative lobe]" | MISSING CONDITION | For
    renewal turn-backs, C_pred = sum_n p_n m^n stays positive when the legs are as irregular as Poisson or more (CV >= 1;
    Poisson gives exp(-u(1-m)/lambda)). Legs more regular than exponential (CV < 1; returned HM CV = 0.90) give an
    oscillating C_pred with negative values near u ~ <L>, so independent reversals can make a lobe. The empirical
    statement holds for the measured p_n; state that it rests on the observed irregular legs. The factorization
    C_n = C_0 m^n also assumes bends with independent heading increments and symmetric reversal angles (mean sin = 0,
    measured 0.005-0.04).

15. T route_clock.tex:57 (not in the diff, same file) | "x(t) = R(S(t)): the flight with each break replaced by its
    chord, run with the clock" | WRONG (notation) | x(t) is the flight (panel a); R(S(t)) is the route + clock object
    (Eq. objects), and their difference is the breaks term. Write "R(S(t)): the flight with each break ...".

Correct as written: about 36 statements in scope, including Eq. alpha and its readings; the Lévy infinite-variance
criterion (F:82); the integral criterion and C ~ u^-beta -> MSD ~ u^(2-beta) (F:87-88, F:696-697); intermittent search
diffusive with finite-mean phases (F:91-93); the product rule for a self-similar clock and its moment condition (F:247,
F:992); the second-order clock cost (2alpha_R - 1)(-ln alpha_C), its bound and the error -2(1-alpha_R)(-ln alpha_C),
rederived (F:257-260, F:1016-1029); -ln alpha_C ~ sigma^2/(2v^2 tau); the renewal LLN and the Mittag-Leffler case;
heavy legs belonging to the route; the decreasing hazard from the short-leg excess; mixtures of exponentials looking
power-law; the MSD-weighted class decomposition (F:489-492); C_1 < 0 by construction above 90 deg (F:448-450); Taylor's
formula with its caveat (F:633-641); dMSD/ds = 2I, D = v I_inf/2 in 2D, alpha* -> 1 - beta/2, plateau ballistic, bounded
iff int I converges, alpha* ~ 1/2 + l/2s (F:694-700); I = 0 at the MSD maximum (F:711-712); Var(L)/(2<L>) for exact
reversals and the general I_inf formula with c (F:726, F:1575, matches the code); positive lag-one covariance lowering
I_inf and boundedness needing a tether (F:735-737); spacing is not the bend scale (F:647-649); the weak case of
Castiglione et al. (F:1681); random wind errors giving an upper bound and the noise control (F:401, F:405-406);
competing risks and the infinite mean first-passage time (F:1213-1215); the four verdicts of T endless_regimes.tex.
