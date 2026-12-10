# Referee report (critic), motion outline v9, PRX Life framing, 2026-12-10

File: story/paper_motion_outline.tex; numbers from story/motion_numbers.tex.

## Verdict

**Major revision; as framed now, a likely desk reject at PRX Life.** The headline result (high-mountain flights fall below
diffusion) is the share of out-and-return flights, which follows the pilots' tasks, and ground-frame contrasts that are
mostly wind drift. The four "travelling" concepts are known tools. The paper does have a real physics result, and it is
buried: route heading memory matches the crest network. Together with air-frame rates and a homing collapse, it could be accepted.

## Points, most serious first

1. **Abstract l.56-59, s:pheno l.197, s:home l.369 | The headline phenomenon is a mixture of pilot tasks.** A flight that
   comes home has bounded displacement, so alpha* < 1/2 is guaranteed. The pooled HM value only counts how many flights are
   out-and-return. In the Alps that share is set by CFD triangle and out-and-return scoring and by retrieval logistics.
   That is not the physics of the landscape. An editor reads "people fly triangles in the Alps".
   | AlphaFlight9350 HM 0.335 [0.312,0.357], while open HM is 0.843 [0.827,0.856]; ShareComeHome 83 / 52 / 11 %; returned
   flights fall below 1/2 only on the way back (way out 0.82-0.87). | Remove "as a whole spread more slowly than diffusion"
   from the phenomenon bullet. Lead with within-class, frame-corrected observables (points 3, 8). Give the share of
   returned flights as a separate descriptive fact, with the scoring rule and retrieval named as possible drivers.

2. **s:turns l.277-279, abstract l.65, title comment l.47 | The "reverse order" in returned flights looks mechanical.**
   A returned flight (rho < 0.2) needs at least one reversal, so a rate per 100 km measures 1/(path length). Returned LL
   flights are short and HM ones are long. | Rough check, with path ≈ 2 × median D at 3 h: 100/14 km = 7.1 against
   RateTbRet LL 6.22; 100/25 = 3.9 against LM 3.68; 100/36 = 2.7 against HM 2.69. That is about one turn-back per returned
   flight on every terrain. The 1/2 crossings 46 / 62 / 92 min also scale with D 7.0 / 12.7 / 18.2 km. The proxy is crude
   (departure cut, D is a range), so this is a test to run. | Report returned turn-backs per flight, without the homing
   reversal. Plot returned alpha*(tau) against tau / t_turn (time of the homing turn-back). If the curves collapse, the
   reversal leaves the abstract and the title survives. A collapse would also be a clean result: terrain sets the scale of
   homing, not its shape.

3. **s:pheno, s:split, s:pilots, s:asym, s:endless | The terrain contrast lives in the air frame, but almost every
   measure is in the ground frame.** | Open turn-back rate, ground: 2.25 / 0.12 ≈ 19×. Air: WindAirRatioHM 1.96
   [1.47,2.79]. Ground on calm days: WindRatioCalmHM 2.7 [1.6,5.2]. The LL ground rate falls 17-fold with the wind.
   About three quarters of the log contrast over the ground is drift and day choice. The 837 km LL turn-back spacing is a
   ground number; in the air it is about 55 km. | Compute open-flight C(u) and alpha*(tau) in the air frame and make them
   the main terrain contrast; the ground versions go to SI. Or, at the least, state in the abstract that the ground
   contrast is about 19× and the air contrast about 2×.

4. **s:pilots l.344-353 | The same-pilot control is in the wrong frame and overclaims.** "So the contrast does not come
   from who flies where" is a causal null drawn from overlapping bands. It also does not touch day choice: the same pilot
   flies LL on windy days. | SameRatioSame LL-HM 21.6 [16.1,29.5] against SameRatioAll 18.8 [15.4,23.2]: wide bands, and
   only 162-256 selected experienced pilots per pair. | Redo it in the air frame. Phrase it as "pilot identity accounts for
   at most X% of the ratio" (X from the band ends).

5. **M:turns l.615-617, s:turns | The 120° threshold is exactly the corner of an equilateral FAI triangle**, which is a
   scored goal in HM. Some of the HM "terrain" turn-backs may be task corners. | The method itself says "a triangle corner
   turns by 120° and may count". Median angles 164-173° suggest the effect is small, but this is not shown. | Report the
   share of turn-backs between 120° and 150° per terrain and class, and the rates at a 150° threshold, in one SI line.

6. **M:boot l.674 | The bands ignore clustering by take-off site.** The Alps hold 84,675 of 126,221 flights, flown from a
   few dozen sites. A pilot × day pigeonhole does not resample sites, so terrain contrasts are partly site contrasts and
   the bands are too narrow. | CrestShareReal 58.3 [58.0,58.5]; GlidesPerHour bands of ±0.1; NFlightsAlps / NFlightsAll =
   67%. | Add the site (or a 25 km cell) as a third factor, at least for the crest share, the air ratio and the open rates.

7. **Discussion l.535-554 | None of the four "what travels" concepts is new, and the results under them are generic.**
   Route run by a clock is subordination, or operational time (Bochner; Fogedby 1994; CTRW). The frame of the medium is
   standard for movement in flows (Chapman et al. 2011; Safi et al. 2013; Treep 2016, already cited). Classes chosen by the
   outcome are collider or survivorship selection. "An extrapolation needs assumptions" is generic. With light tails a
   clock cost that fades as 1/tau is guaranteed. | Glide, climb and break tails are exponential, so the fade follows from
   renewal theory. | Cite the priors and demote these to method points. Present as the travelling insight a law that links
   the landscape to the mover (point 8).

8. **s:turns l.326-330 | The strongest result is underplayed: the routes inherit the landscape's geometry.** Open HM route
   heading memory matches that of crest paths. This is the only quantitative landscape-to-transport link in the paper, and
   it is the PRX Life hook ("a mover's correlation function is that of the landscape's linear features"). | CrestShare 58.3
   [58.0,58.5] against null 37.8; open C(3 km) 0.51 [0.50,0.52] against crest paths 0.54 [0.52,0.56]; C(10 km) 0.33
   [0.32,0.35] against 0.30 [0.26,0.34]. | Promote it to a body section: C_route(u) against C_crest(u) over the full u range
   for HM and LM, with a null of random walks on the crest network. Add sensitivity to the path rules (135° split, ≥2 km).
   If it holds, it is the title.

9. **s:split l.205-214, 257-258 | The factorization "holds exactly" only because it has a remainder.** Its content lies
   in the size of that remainder, which is not small next to the clock term. "Similar pace" also hides different time
   shares and speeds. | At 1000 s HM, breaks+error 0.024 against intermittency 0.041; inconclusive at 9350 s. Climb share
   38 / 34 / 27 %; time to 50 km 2.1 / 2.5 / 2.9 h. | Compress s:split to one paragraph and the table. Say "glide rate
   similar, time shares differ".

10. **s:split l.253-256, Table t:order | "The route makes the difference" mixes landscape and intent.** At 9350 s the
    all-flight topology term is driven by homing. | Topology HM 1.092 (all) against 0.154 (open). | State the terrain claim
    on open flights: 0.014 / 0.063 / 0.154.

11. **s:turns l.310, s:home l.370, l.533, l.546, S l.716 | The selection fraction is quoted three ways.** | "A fifth to a
    third", "at most a quarter", "a fifth to a quarter". | Use one number with its band, from S:selection.

12. **s:turns l.311-315 | The gap closures have no bands (TODO-MACRO), and they do not add up.** "Bending legs lose more
    than turn-backs" is not supported yet. | GapClosedByC 52%, GapClosedByP 32%; the remaining 16% is interaction. | Add
    bootstrap bands and state the interaction term; drop the claim if the bands overlap.

13. **s:turns l.305-306 | "If anything conservative" is unsupported.** Only the noise raise of the LL air rate is given.
    The ratio holds only if HM rises by a smaller share. The air-frame path length used for "per 100 km" is not stated. |
    WindNoiseRise LL 11-30%; no HM value. | Report the HM rise and the denominator; otherwise drop "conservative".

14. **s:back l.395-417 | The Take quotes raw shares that are mostly baseline.** | Within 3 km, 0.69 data against about
    0.64 null (excess +0.05 [0.04,0.06]); within 1 km, +0.15. "Two thirds within 3 km" mostly reflects valley width. |
    Quote the excesses only. Add a terrain-constrained null (random routes inside the valley mask; the crest machinery
    already does this), or move s:back to SI.

15. **s:asym l.467, s:endless l.507-513, abstract "Scales" | The LL "persistent superdiffusion" rests on selection and
    drift.** The chained LL alpha* rises from 1000 to 9350 s. That cannot happen in a stationary persistent walk with
    positive, decreasing C. Pieces at 9350 s need T ≥ 3.25 h, so these are long downwind flights. | AlphaFlight LL 0.943 →
    0.975; pooled 1.151 > 1; ground lambda 837 km against an air spacing of about 55 km. | Cut s:endless to one SI
    paragraph ("no asymptote from these data") and drop the "Scales" bullet from the abstract. That is the section to go.

16. **Abstract l.56-57, s:pheno | The ordering at 60 s is real but unimportant.** It is a within-glide scale, and the climb
    shares (LL circles most) would predict the opposite order. | 0.954 / 0.933 [0.931,0.935] / 0.928 [0.927,0.930]. | Drop
    it from the abstract and the Take.

17. **Abstract l.55, intro l.102 | "Natural experiment" overclaims.** Nothing is assigned as if at random: pilots choose
    the terrain, the day and the task. | Same-pilot sample of 162-256; days and tasks "stay mixed" (l.350). | Write "a
    large observational sample".

18. **Title l.36 and the four candidates (l.39-47).** The current title holds for all and open flights (rates 0.44 / 2.71
    / 3.10 and 0.12 / 0.96 / 2.25; alpha* 9350 s, all and open). It fails for returned flights on both counts: rates 6.22 /
    3.68 / 2.69, and alpha*(2760 s) 0.50 / 0.61 / 0.70, so returned HM flights spread more. If point 2 holds, both
    reversals are scale artefacts of a class defined by the outcome, and the title can stand for the population.
    Candidate 1: the jargon ("clock") is undefined, and it overstates, since the time shares and the time to 50 km differ.
    Candidate 2: near-tautological, since a returning flight must fall below 1/2. Candidate 3: makes no claim, and it puts
    forward intermittency, the part the paper shows drops out. Candidate 4: the only one true on every class, but it is
    sociology, and "come home" counts between flights (rho up to 0.8; only 30-36% land within 3 km). If kept, use returned
    flights only (43 / 27 / 8 %). | Fix: keep the current title if point 2 confirms; otherwise use the population form
    "Over mountains, more soaring flights turn back and more of them come home". If point 8 survives its tests, retitle on
    it ("Soaring routes inherit the heading memory of mountain crests").

19. **s:split title l.202 | "Where the terrain acts" is causal.** | Observational design. | "Route or clock".

20. **State box l.86-87; M:pops l.150 | Minor.** Numbers are at commit fad46f6 and figures at 99db58e: one stamp per
    release. "Lowland" is mostly hills (median hill share 0.94): say so where the class is named.

## Which result is strongest, which should go

- Strongest: the crest coupling (point 8), then the air-frame open ratio of about 2 in every wind class, then the
  same-pilot control once it is redone in the air frame.
- Should go to SI: s:endless; the 60 s ordering; most of s:split; s:back unless it gets a terrain null.
- To turn it into an accept: air-frame C(u) and alpha* for open flights; the C_route = C_crest law across terrains; a
  homing collapse (point 2); a minimal persistent walk with a landscape-set reversal rate plus a homing stage that
  reproduces the three alpha*(tau) curves.

## Round 2 (after reading storyteller.md and skeptic.md)

The skeptic confirms my point 2. At matched length (40-80 km) the returned rates are 4.42 [3.56,5.41], 4.01 [3.76,4.29]
and 4.01 [3.93,4.09], which cannot be told apart. The >=3 h cohort moves returned alpha*(2760 s) to 0.75 / 0.73 / 0.785.
So the "reverse order" of returned flights comes from length and duration, not from the terrain. Below, each point where
I disagree with the storyteller is either conceded or kept, with its evidence.

1. **Homing as the message and P1 as the title.** *Conceded in part.* The storyteller is right that homing carries the
   headline alpha* gap. The skeptic's #3 makes this stronger: 63% of the HM flights still present at 9350 s are returned,
   against 43% overall. P1 ("The higher the relief, the more soaring flights come home") is true by construction, monotone
   (8 / 27 / 43 % returned) and not causal. *Kept:* the share that comes home is a fact about what pilots do. CFD scoring
   of closed courses, retrieval and landing fields are all mixed with the relief, and the paper has no proxy for intent.
   On its own, P1 reads as sports logistics to a PRX Life editor. I accept it only if the abstract says the homing share
   is an association with tasks mixed in, and that it gives alpha* < 1/2 without any confinement.
2. **Order pheno -> home -> split -> turns -> asym -> endless.** *Conceded*, with two conditions. s:home quotes the >=3 h
   cohort beside the pooled returned values. The crossing times (46 / 62 / 92 min) and "latest in high mountains" are
   dropped, since they follow duration (skeptic #3).
3. **Abstract addition "they go farther before turning (18 vs 7 km)" and "reverse order of rates".** *Kept against.*
   At matched length the rates are equal, and in the 3 h cohort the alpha* order mostly goes away. "Returned HM flights
   go farther" can stay as a plain fact about lengths. The words "reverse order" leave the abstract and the Takes.
4. **P2 "One clock, many routes" and "C1 true on every class".** *Kept against.* The clock's small cost follows from light
   tails and renewal theory, so it is generic. The "many routes" evidence on returned flights (route term 0.299 / 0.179
   / 0.131) is the same length artefact as point 3. The skeptic's #2 also shows that the HM leg tails fit no law. So the
   split says nothing on the leg asymptote.
5. **s:endless kept as the last result.** *Kept against.* It ends on "undetermined". Its lowland hypothesis uses the
   ground lambda = 837 km, while the air spacing is about 55-65 km (skeptic #5). Reduce it to one Discussion paragraph,
   plus the I(u) criterion in SI.
6. **Intro hook "ordered from 60 s".** *Kept against.* LM against HM is 0.933 [0.931,0.935] against 0.928
   [0.927,0.930]; logger interval is not controlled for (skeptic #8); the scale is within one glide. Instead, hook on
   Vilpellet's single exponent against the gap at 2.6 h, stated as composition.
7. **s:turns title "Through the air ... twice as often, legs bend more".** *Conceded as a target*, kept only once two
   checks pass. The air ratio must hold with W scaled by 0.8 and 1.2 (skeptic #4) and on the W × threshold grid
   (skeptic #6). "Legs bend more" waits for bands on GapClosedByC/P. The f:rates figure goes to SI, as the storyteller says.
8. **Crests left out of the body.** *Kept against, with a concession.* The skeptic's #7 is right: the null moves routes
   anywhere in the mask, so 58.3 against 37.8% mixes "follows crests" with "flown where crests are dense". The crest
   result cannot carry the title until the test below passes. It stays a body result, as one bullet with its figure in
   s:turns.
9. **"What travels" led by the outcome-class recipe.** *Conceded.* It is the most usable item for other movers. Cite it
   as collider or survivorship selection, and keep the recipe "measure the way out".

### Message and title I would accept for PRX Life

Message: relief changes where a soaring flight goes and barely when it moves. Through the air, open mountain routes turn
back about twice as often in every wind class. At long times the pooled gap is the share of flights that come home
(8 -> 43%), a selection that gives alpha* < 1/2 without confinement.

- **Fallback title, accepted now:** P1, "The higher the relief, the more soaring flights come home". The abstract must
  carry the caveat of point 1 and the air-frame result.
- **Title if the crest test passes:** "The heading memory of mountain soaring routes matches that of the crest network".

### The crest test that must pass before it carries the title

- **(a) Coupling against a null that keeps the location.** For each HM open route with >=90% of it in the mask, draw 10
  copies rotated about the route's centroid. The angle is uniform, at least 20° away from the true orientation. A copy is
  kept only if >=90% of it lies in the mask. Statistic: Δ = real minus null share of route length within 250 m of a main
  crest. Bands: the pilot × day pigeonhole, plus take-off site (5 km clusters) as a third factor.
  - Pass: the lower band of Δ is > 0, and Δ >= 10 points (half of today's 20.5).
  - Partial pass, if Δ falls between 0 and 10 points: the claim becomes "along crests a little more than chance at the
    same place", and the crests do not carry the title.
- **(b) Memory match with leverage.** The 0.51 / 0.54 and 0.33 / 0.30 agreement is only a coincidence test, because a
  rotation does not change C_route. Compute C_crest(u) and C_route,open(u) at 3, 10 and 30 km separately for the Alps,
  the Pyrenees and LM.
  - The test has leverage only where C_crest differs between two regions by more than the band width.
  - Pass: in each region C_route lies within the bands of C_crest at 3 and 10 km, and C_route moves with C_crest across
    regions in the same direction.
- **(c) Construction.** C_crest(3 km) and C_crest(10 km) stay within the C_route bands for a path split at 120, 135 and
  150°, and for a minimum path length of 1, 2 and 4 km. If the match holds at only one setting, it has been tuned and is
  dropped.

All three must pass for the title. If (a) passes and (b) or (c) fails, the crests stay as one body bullet ("routes run
along crests more than at the same place by chance") under the P1 title.
