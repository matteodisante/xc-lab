# Model paper, adversarial review v1 (attack)

Paper: "What slows a walk below diffusion: the way home of soaring flights" (PRR). Reviewed 2026-12-11 at HEAD b76822d.
Files: F = story/paper_model_full.tex, P = story/paper_model_prose.tex, O = story/paper_model_outline.tex,
S = meetings/2026-12/model_paper/model_paper_slides.tex. Numbers read from story/model_numbers_ground.tex,
story/motion_numbers.tex, analyses/motion/model/out/freeze/surrogate.json, analyses/motion/model/surrogate.py.

Counts: **High 6, Medium 10, Low 13.**

What holds (checked, no action): the rule itself (M'' = 2C, convexity, chord bound); Eq. (4) Poisson G; the Laplace form
Eq. (6) and its derivation (App. B); I_inf Eq. (7) (Var L/2<L> at f = -1); regular-leg G; out-and-back share u/(L-u)
and zero at L/(2-f); the window-slope weights (non-negative, sum 1); the chain-of-ratios bound; Ornstein-Fürth
asymptotics; telegraph Eq. (12) for the clock; D_S Eq. (13) (renewal-reward, exponential limit); tau_V and detour
times of about 2 min (127/118 s and 98/143/116 s); homing <r^2> = 6a^2; Lévy (3-mu)/2. Every macro value quoted in the
abstract and Sec. 3 matches surrogate.json and targets_ground.json.

---

## High

**H1. The surrogate is not a clean intervention; "removes only the geometry of the way home" is false.**
F:261-268, 277-280; P:96-105 ("Since only the way home was changed"); O:84-86 (Key: "It changes only the way home"),
O:210; S:232.
The operator has four built-in pushes towards faster spreading. None of them needs a goal:
1. The cut sits at the farthest point. That is a radial turning point that every finite track has, goal or not. After
   it, any track stays inside its maximum radius by definition.
2. The donor leaves along the arrival heading (surrogate.py:118-124, `theta0` = direction of the last 3 km before the
   farthest point). So the replacement continues outward, from the exact place where the real radial speed is zero.
3. The donors are 200 open flights per terrain with at least 20 km of outward route (`N_DONOR`, `MIN_DONOR_M`,
   surrogate.py:47-48, 70). Those are the straightest, longest routes. The paper does not say this. It also contradicts
   the paper's own argument (F:355-357) that open flights understate reversals.
4. The donor is the coarse (500 m) polyline, travelled on the fine arc-length clock of the real piece. The numbers show
   that more than the way home changes: in surrogate.json, HM alpha* at 10 s goes 0.896 -> 0.926 and at 1000 s
   0.809 -> 0.863; LM at 10 s 0.881 -> 0.903. At those lags the way home's large-scale geometry cannot matter.
So 0.335 -> 0.747 is an upper bound on the effect of removing the way home, not the effect itself.
Fix:
- Run the same operator on goal-free tracks (model g_loo_home or g2, flown on the same flights) and report the lift
  there. Only the lift beyond that null belongs to the way home.
- Use donors from the outward part of all flights, with no 20 km floor; start each donor along the real heading just
  after the farthest point, or at random; use the same resolution on both sides (check that alpha* below 1000 s is
  unchanged).
- Disclose the donor selection. Change "removes only" to "replaces the part after the farthest point".

**H2. "Way home" is used as if it meant "goal". The third source, a boundary, is missing from the headline.**
F:62-63 (abstract: "a rhythm ... or a goal"), F:94-96, F:258 ("the candidate the rule leaves in soaring is the goal");
O:93 and S:160, 348 ("In soaring flight the goal is the way home"); tikz/model_path.tex:12.
The surrogate replaces whatever follows the farthest point, whatever caused it:
- a dead-end valley or valley walls (a boundary; PLAN_ground.md itself says mountain reversals "come from terrain
  (dead-end valleys)");
- thermals ending late in the day;
- the homing decision.
A stationary walk confined to a domain must have a negative lobe (the integral of C vanishes), with no goal and no
rhythm. The full Discussion (F:677), P:213 ("a wall") and O:414 do name a boundary. The abstract, the intro, the
Answer boxes and the slides do not, so the four products disagree on the rule's own list.
Fix:
- Say "rhythm, goal or boundary" everywhere.
- Rephrase the claim: "the fall below 1/2 is carried by the part of the tracks after the farthest point". The goal
  reading comes from the model ablation (homing out: HM 0.554 -> 0.82) and is a hypothesis, since the model has no map
  to compete with it.
- State explicitly that g_loo_home is the in-model goal-free null on the same flight durations. It shows that finite
  flights alone do not push alpha* below 1/2 (0.82 in HM). That is the paper's best evidence against a pure
  non-stationarity artefact, and it is not used.

**H3. The theory is textbook, but it is presented as new ("we show", "we prove", "We show it can never do it").**
F:60-61, F:87, F:91 ("the local, model-free form of a familiar fact" is the only hedge); O:70-71; S:137.
- The rule is convexity of the MSD under a non-negative velocity autocorrelation. It is known that, with stationary
  increments, subdiffusion needs a negative velocity autocorrelation whose integral vanishes (Morgado et al., PRL 89,
  100601 (2002); Kneller, J. Chem. Phys. 141, 041105 (2014); fBm is already cited).
- The persistence length lambda/(1-f) is Lovely & Dahlquist, J. Theor. Biol. 50, 477 (1975).
- Run-reverse with non-exponential runs and a negative VACF: Taktikos, Stark & Zaburdaev, PLoS ONE 8, e81936 (2013);
  Großmann, Peruani & Bär, NJP 18, 043009 (2016).
- The general renewal formula of Eq. (6): Detcheverry, PRE 96, 012415 (2017).
- Transient subdiffusion of anti-persistent persistent random walks (the "rhythm" case in discrete steps): Sadjadi,
  Shaebani, Rieger & Santen, PRE 91, 062715 (2015).
(Check the reference details before citing.)
A PRR referee will know these. Uncited, they read as a rediscovery.
Fix: present Sec. 2 as a short lemma that gathers known results, with these citations. Put the novelty where it is:
- the diagnostic use of the rule on unselected populations, with an intervention on real tracks;
- the 126k-flight result;
- the model ablation.

**H4. "Reversals at independent random places never make it negative" is false as worded.**
F:62, 92-94, 121, 179-180, 245 ("random places in the sense of the rule"); P:41, 96; O:70-71, 92, 175, 414; S:120,
137, 159, 204, 347, 378; tikz/model_path.tex:12.
Three cases break it:
- i.i.d. legs with a peaked law (gamma of shape 2) are "independent random places", and the paper's own Eq. (6) gives
  G < 0 for them.
- Falling-hazard legs, which is what the data have (F:245), stay positive only "in the numerical inversions we made"
  (F:191-192). So mapping the data onto the rule rests on a conjecture.
- Chiral turns at Poisson places (<sin psi> != 0, always turning to the same side) give
  G = exp(-(1-f)u/lambda) cos(<sin psi> u/lambda), which is negative with no rhythm and no goal (circle swimmers, van
  Teeffelen & Löwen, PRE 78, 020101 (2008)). The intro (F:92-94) claims this for "active particles and correlated
  random walks", which can be chiral.
Fix: say "memoryless (Poisson) places with symmetric turn angles" in the abstract, the boxes and the slides. Say
"falling-hazard legs keep G > 0 in every case we computed (no proof)" wherever the data are mapped onto the rule.

**H5. The title promises a general answer that is wrong outside stationary increments.**
F:49 (and the same title in P, O, S).
"What slows a walk below diffusion" will be read without the stationarity condition. The standard mechanisms of
subdiffusion need no negative memory: CTRW trapping and ageing (metzler2000 is cited), a mover that slows down (the
paper's own App. A), confinement. For a physicist the general part is a known lemma (H3), while the new part is the
data. The message stays clear but promises more than it shows.
Two alternatives (no "A, not B" form):
1. "Coming home makes mountain soaring flights subdiffusive" (close to the existing alternative 2; the verb fits the
   counterfactual of the surrogate once H1 and H2 are fixed).
2. "Subdiffusion without traps: the way home of 126,000 soaring flights". This is the hook for physicists:
   subdiffusion usually means traps or crowding, and here the trap-like clock is shown to carry nothing while the
   return carries the fall.
PRR fit: acceptable as an interdisciplinary data paper, provided the abstract leads with the data result and the
intervention, and not with the lemma.

**H6. Stale methods in all four products: a "random quarter" and a two-factor bootstrap.**
F:261, 268, 292-293, 539, 718-719; P:97; O:184, 430-431; S:215, 352, 445, 448, 575.
surrogate.json now has `frac` 1.0 (all 126,229 flights) and factors pilot x day x site. The text says "on a random
quarter of the flights" and "pigeonhole bootstrap over pilots and days". The header of motion_numbers.tex also still
says "pilot x calendar day". Both are factual errors in the methods.
Fix: "all flights with a departure; three-factor bootstrap (pilot x day x take-off site)". Check which factors the
motion data bands use and say it once. Drop "surrogate on a quarter" from the Limits (F:718, O:431, S:352).

## Medium

**M1. The low-mountain surrogate sentence contradicts the band.** F:273-274; O:194-195; S:227, 462.
"Neither curve falls below one half within its band", but the real LM band at 9350 s is [0.455, 0.820], and it goes
lower at longer lags (lower ends 0.333 at 11450 s and 0.260 at 14030 s). Fix: "the real band reaches below 1/2 from
9350 s on; the surrogate band stays above".

**M2. The 2D telegraph closure fails for near-full reversals, which is the fitted case.** F:441-450; App. E F:822-829;
P:148-150.
"Q relaxes four times faster than J" holds only for course diffusion. Under reversals, harmonic m decays at
(1 - <cos m psi>)/lambda. At psi ≈ pi that is ≈ 0 for m = 2. With l_phi = inf (F:337-338), the axis never decorrelates.
The density is then a 1D telegraph along a random fixed axis, not the isotropic Eq. (14), and the Gaussian of
Eq. (16) beyond rho_eff is strongly anisotropic. Only the MSD, which depends on the first harmonic, survives:
Eqs. (15) and (17).
Fix: state the closure only for diffusive turning; for reversals, give the MSD only. Cite that the 2D telegraph is an
approximation even for isotropic tumbles (Boguñá, Porrà & Masoliver, PRE 58, 6992 (1998)). P:150 also says "bending
and reversals added as rates" in l_eff, but bending (the detours) does not enter l_eff and l_phi = inf.

**M3. The order of the ingredients contradicts itself.** F:336-337 (bending = the detours), F:490-492 ("route's memory
(bending ...) first order ... the detours ... third"), F:577-579 (bending moves the most pairs, 26).
Fix: the detours act at first order through A, the speed share along the course, and only their relaxation time is a
third-order effect. Say so.

**M4. "Outward routes of flights that come home turn back far more often" holds in LL and LM only.**
F:562-563, 698-700, 870-871 (the \todo); P:208; O:416 and 534 (AlsoFound); S:337.
MGOutwardRate open vs non-open: LL 0.078 vs 2.64, LM 0.683 vs 2.08, HM 1.69 vs 1.96. In HM the two are close. Yet the
HM open memory is still too low (0.064 vs 0.18), so mixing the two kinds of flights cannot be the HM explanation.
Fix: quote the three pairs, restrict the claim to LL and LM, and leave the HM open-memory miss unexplained.

**M5. An undisclosed fact: removing bending brings the headline tests closer to the data.** F:587-589; O:358-366.
- alpha* HM: 0.466 with bending removed, 0.554 for the full model, 0.335 in the data.
- ShareRet HM: 50.4% with bending removed, 32.3% full, 43% in the data.
The text reports the bending ablation only as "more flights land near take-off".
Fix: one sentence saying that removing bending improves alpha* and ShareRet in HM while breaking the memory
observables (CAllOpen +0.23, CMinRet -0.31). This is informative, not damaging.

**M6. The model draw bands miss their own point values.** Forest figure (F:643-647); O:394; model_numbers_ground.
Examples: CMinOpen LL 0.543 vs [0.631, 0.742]; CMinOpen LM 0.182 vs [0.351, 0.451]; ShareRet LL 2.58 vs [1.89, 2.49];
ShareBtw LM 34.9 vs [35.2, 36.7]; RateTbRet LL 3.29 vs [2.01, 3.23]; EndlessR* HM 10.9 vs [11.0, 11.3];
CrossTen LL -0.585 vs [-0.501, -0.179]. The 30 draws run on 10% subsamples, so their band carries the subsample bias.
Fix: centre the draw spread on the point (point + draw - median of the draws), or run the draws on the full sample.
State this in F:539-540.

**M7. The \todo macros are open, and the values now exist.** F:375, 377, 871; O:254, 256, 535.
- MGBreakSpeed: 4.16 / 2.56 / 1.96 m/s
- MGEtaMedian: 0.623 / 0.56 / 0.571
- MGOutwardRate{Open,Nonopen}: see M4
Their bands are still two-factor (RESUME.md); say so or drop the bands.

**M8. "As the rule says they must".** F:553-555; P:173-174; O:343 ("as the rule requires").
The g2 rung has renewal legs with the measured (falling, non-Poisson) hazard, on finite, non-stationary flights. The
rule guarantees neither. Fix: "consistent with the rule".

**M9. "Without the way home neither ... come out" implies they come out with it.** F:688-690.
With the way home, HM alpha* is 0.554 [0.534, 0.56] against data [0.259, 0.436], and ShareRet is 32 against 43. On the
other hand, LM alpha* 0.802 is inside the data band [0.457, 0.816], and F:556-557 does not say so.
Fix: "the way home is necessary in the model and not sufficient"; add "LM inside the wide data band".

**M10. The "input" group label hides a miss.** F:522-523; Table II rows 655-656.
RateTbOpen is not a calibration input of phase C (the calibration is on the all-flight outward survival), and it is
off by about x2 in LL and LM (0.269 vs 0.12; 1.49 vs 0.96). "Inputs check the simulation" makes it read as a passed
check. Fix: move it to consistency, or name it a check that fails, with the cause (M4).

## Low

- **L1.** F:272, O:192, S:462 say "fall below one half at 7630 and 9350 s". The real HM is below 1/2 at every lag from
  7630 s to 25810 s. And at 7630 s the band is [0.381, 0.514], which includes 1/2. Write "the point estimate from
  7630 s on; the band from 9350 s on". F:294 ("from 7630 s on") is right for the point estimate.
- **L2.** F:228: MSD'' = 2 C_V. The factor 2 is missing ("its second derivative is the velocity memory").
- **L3.** F:214-215: the toy uses 1-(1-f)u/L, whose zero is at L/2 for f = -1, while Eq. (8) gives L/3. Say that the
  figure's crossing is not the exact one.
- **L4.** F:428-430: D_S assumes T_f and T_s independent within a cycle. State it.
- **L5.** F:69: "each of 126,221 flights" vs 126,229 in surrogate.json. Check which number the model run used.
- **L6.** "The clock nothing / changes nothing" (S:349, tikz/model_path.tex:25, P:174) vs MGBreaksClock = 1 and
  "almost nothing" in F. Unify.
- **L7.** DECISION_message.md has stale numbers: 0.325 [0.291, 0.359], LM 0.671. Internal only, but it is the
  "binding message".
- **L8.** F:244: lag-one independence of legs is not renewal (it says nothing on higher lags or on angle-leg
  dependence). Also, the detected turn-backs are not independent of the bending (the detector fires on wobbles), so
  C = C0 G does not strictly hold for detected legs.
- **L9.** F:167: C0 >= 0 is assumed. In the model it holds because the von Mises detour diffusion is reversible, so its
  autocorrelations are completely monotone. Say so in one line.
- **L10.** F:67, O:217: "smallest model" cannot be shown; write "a minimal model".
- **L11.** F:236: "the wind cannot create a negative lobe" holds for a constant wind and a course independent of it.
  The upwind-first strategy correlates course and wind, and a valley breeze that reverses during the day could create
  one. One clause.
- **L12.** F:629-630, Table rows 661 and 668: model HM is compared with the data's Alps subset (RetraceOneDiff,
  CrossTen), and the "direction" claim at F:611 uses it. Label it, or compute the model on the Alps.
- **L13.** F:695 and P:194 say "two trends with the wrong sign", but HalfCross in the model is 54/36/50
  (non-monotone, contrast -0.09 vs +0.69) and RateTbRet is 3.3/5.2/4.7. "No trend / non-monotone" fits better; F:628
  ("in the model it does not") is the right wording.
