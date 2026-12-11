# Judge: reader (storytelling + skeptic + what was dropped), outline v3 of story/paper_motion_outline.tex

Ranked by how much each point changes what the paper claims. Each one gives where, the problem and the fix.

1. **Abstract, Sec. 2 (s:pheno), Sec. 3 (s:pilots), Table t:order: the headline is a composition effect, and rho comes too late.**
   Problem: the abstract and Sec. 2 lead with pooled alpha* (0.96/0.65/0.33). Sec. 6 then shows that the pooled HM value is mostly
   flights that come home, but by then Secs. 3-4 and the hierarchy table have used the pooled mixture (dC at 30 km, rate ratios,
   the 97-98% topology share). The returned share is 8% / 26% / 43% (LL/LM/HM) and the open share 89% / 47% / 17%, so the
   "relief order" of pooled alpha* is largely the class mix. This breaks Matteo's rule "open and returned always side by side":
   it is broken in Secs. 2, 3 and 4, in wind, in fpt (open only) and in Table t:order. The "between" class (39% of HM, the
   largest) is never shown, yet it is called "coming back part way".
   Fix: define rho in Sec. 2 (the "What a declared flight is" bullet is already there) and draw Fig. alpha with open / between /
   returned for each terrain. Add one panel with alpha*(9350 s) against rho bins per terrain: it makes "coming back" continuous
   and removes the question about the 0.2/0.8 cuts. Rerun the pilots, split and hierarchy numbers per rho class. Have the
   abstract lead with the open-flight contrast (0.97 / 0.91 / 0.82 at 2.6 h) and the returned shares.

2. **Sec. 6 (s:home): "alpha* < 1/2 means coming back" is partly true by construction, and the real question goes unasked.**
   Problem: selecting flights that land near take-off forces the displacement to shrink at lags near the flight duration. A
   skeptic will say the section restates the selection. The physics question is a different one: why do 43% (HM) against 8% (LL)
   of pilots come home? It could be the relief, the scoring (closed courses pay more, plan.md line 206), retrieval logistics or
   the pilot's task. Right now this appears only as "the score shapes the course" in Limits. Also, the -ln alpha* split cannot
   be computed where alpha* <= 0, but the section says "the route sets it in every class".
   Fix: give the crossing lags as a fraction of flight duration (tau/T). Say in one line that conditioning on landing makes the
   long-lag fall partly a selection effect. Add the returned share for the same pilots across terrains (the extra-analysis
   recipe exists) as the test of terrain against choice. Say in Methods (m:fact) that the split is shown only while alpha* > 0.05.

3. **Sec. 5 (s:turns) + Sec. 8 (s:wind): wind is an unmeasured confound of the title claim.**
   Problem: on calm days, lowland 40-80 km flights turn back 2.08 times per 100 km. That is close to the HM open rate (2.48).
   v2 said in the body that the lowland is windier (median 4.4 against 1.7 m/s), "a confound of every terrain contrast". v3
   keeps this only in Limits. So the claim "relief multiplies turn-backs" is never tested at equal wind.
   Fix: in Sec. 5, compare the three terrains at matched day wind (calm days, open flights, after departure, equal length
   cohort). Then move the wind section into Sec. 5 as the lowland half of "what turns a route back". This also removes the
   forced "Next" after s:back. If the contrast shrinks on calm days, the title and abstract must say "relief and wind".

4. **Abstract, Sec. 5: the headline turn-back rates include local soaring before departure.**
   Problem: 71% of lowland open turn-backs lie within 3 km of take-off. Without them the open rates fall from 0.46 / 1.90 / 2.70
   to 0.13 / 1.14 / 2.21 (plan.md). The abstract's 0.39 / 1.43 / 2.48 still contains them, M:dep is a todo, and the same-pilot
   rate ratios (6.1, 3.6) have the same issue. The HM/LL ratio moves from about 6 to about 17.
   Fix: put the post-departure rates in the abstract and body, with pre-departure turn-backs in one separate number. Recompute
   the same-pilot ratios with the cut. Close M:dep with the departure run (does alpha* or the split move beyond the bands?).

5. **Sec. 9 (s:asym) Take, abstract bullet 6, S:pooled: the long-scale conclusions contradict each other.**
   Problem: the Take says "mountain routes forget their heading within ten kilometres and diffuse". The body says HM open C is
   0.16 at 65 km, alpha* is 0.82-0.84 at 5.9 h, and diffusion is "not measurable". The 10 km comes from the pooled ell = 6.9 km,
   which Sec. 5 itself calls a mixture artefact. For the lowland, "a drift, ballistic" is an over-claim: S:pooled fits a power
   law with beta = 0.06, which gives alpha* -> 0.97, and the data cannot tell a plateau from beta = 0.06 (v2 said
   "undetermined").
   Fix: rewrite the Take. No open class reaches diffusion inside flights: LL 0.97 (plateau or beta ~0.06, limit undetermined),
   LM 0.91 on a plateau of 0.5, HM 0.82 with C still decaying. Returned flights are bounded. Drop ell from the crossover list,
   or use the open-class C.

6. **Sec. 2 Tools and M:alpha: the formula for alpha* is off by a factor of 2.**
   Problem: alpha* = d ln MSD / d ln tau gives 2 for ballistic motion and 1 for diffusion, while the text says 1 and 1/2.
   Sec. 9 (alpha* -> 1 - beta/2) and the intro (MSD ~ tau^(2-beta)) assume alpha* = (1/2) d ln MSD / d ln tau.
   Fix: write alpha*(tau) = (1/2) d ln MSD / d ln tau in both places. Add one line saying that at long lags alpha*(tau) is close
   to alpha*(s), because the clock term is about 0.01, so the C(u) formulas in s apply.

7. **Sec. 5 and Sec. 9: the C_n decomposition (the core of v2) has been dropped, and the route factor is not ranked inside.**
   Problem: v2's C(u) = sum_n p_n(u) C_n(u) was its main result. v3 rightly demotes C_1 to the detector, but loses the
   decomposition along with it. "Without turn-backs" survives only as a \rerun stub in s:asym. So the hierarchy's "first order:
   route (turn-backs, bending legs)" has no number saying which of the two leads.
   Fix: add one bullet + panel in Sec. 5 for HM and LM open. Split the decay of C at 15 km into leg bending (p_0 C_0) and the
   turn-back part (real minus detector null). Carry those two numbers into the hierarchy as separate rows.

8. **Sec. 9, Table t:order, Fig. R: the physics framing is incomplete.**
   Problem: the regime map is a todo. The table is pooled and has three columns that mix factors. The crossovers are named but
   not computed: "cycle ~8 min, ell/v, 1/r, flight duration". Coming home, the largest HM factor, is not in the order ranking.
   The group effect (about 2%) sits in Sec. 3 instead of the ranking. The intro never says that flights are transients and that
   the paper measures transients and infers limits only from C(u).
   Fix: build the table with rows = factor by order and columns = terrain x lag window, per rho class:
   - order 0: ballistic at mean speed;
   - order 1: coming home (share returned), turn-backs, leg bending;
   - order 2: clock (it leads only in LL, 150-1400 s);
   - order 3: inside breaks (below 60 s), factorization, group about 2%.
   Compute the crossovers and mark them on Fig. alpha:
   - inside-break motion below 60 s, and one clock cycle (about 8 min);
   - turn-back spacing 100/r: HM open 40 km (about 1.8 h at 6.3 m/s), LM about 70 km (about 3 h), LL beyond flights;
   - median flight duration.
   Add one intro sentence framing transient against asymptotic.

9. **Sec. 7 (s:back), "Known thermals": the reuse null is confounded by the retrace itself.**
   Problem: if the way back runs within 1 km of the way out (retrace index 0.50), climbs near outward climbs are expected
   without any memory, because the sources are fixed by the terrain. The rotated-route null does not keep that geometry, so
   "twice the null" may be geometry alone.
   Fix: use a null that keeps the corridor. Compare return climbs with random non-climb points of the way back lying within 1 km
   of the way out, or shuffle the climb/glide labels along the way back. Keep "pilots reuse thermals" only if the excess survives.

10. **Sec. 5 last bullet (crests) and dropped v2 items: the title mechanism is never shown locally.**
    Problem: the crest bullet is a hanging todo. Its hypothesis ("jumps between crest trees may set ell") ties to an ell that the
    paper itself calls a pooled-mixture artefact. v2's direct test of the title is gone: the turn-back rate per relief class of
    the cell under each point, mixed flights included (this removes the selection made by whole-flight purity), and "turn-backs
    come where high relief ends".
    Fix: replace the crest bullet with the per-point relief rate, open flights, after departure. Crest following goes to the
    Supplementary unless the jump result arrives. If it stays, phrase the hypothesis on the slow decay of HM open C, not on ell.

11. **Box 1, Sec. 5, Sec. 7: C_2, detour/return and Alps vs Pyrenees are defined but not used.**
    Problem: the glossary lists C_n, C_2, detour and return, but the body uses none of them except C_0 and C_1. s:back concludes
    "the route comes back along its axis", which is a statement about C_2, yet C_2 is never quoted. v2's "Pyrenees puzzle" (more
    turn-backs, higher alpha*, so what follows a turn-back matters more than how often) is now spread over s:back and S:pooled
    (ell 3.6 against 7.4) with no single statement.
    Fix: quote one C_2 number for HM open in s:back as the axis evidence. In s:turns, add the share of returns among turn-backs
    per terrain x rho: it is the bridge to s:home. Give Alps vs Pyrenees one bullet at equal length and rho class (rate, C at
    15 km, retrace excess), or drop C_2 and detour from Box 1.

12. **Sec. 5 (C(u) to 65 km) and Sec. 9 (fpt range slope): selection by flight length is not addressed in the body.**
    Problem: C at 65 km comes only from flights longer than 65 km, which are the straighter ones. v2 put the cohorts in the body
    ("memory length grows with flight length"); v3 mentions them only in M:memory, with no result. In fpt, a range slope of 1.05
    against path length is above 1, which is impossible for a single track. It is cross-sectional selection, the same thing the
    text blames for the time slopes.
    Fix: one line in Sec. 5 with the fixed-length cohort check for open C (does HM open still decay within the 40-80 km cohort?).
    In fpt, compute the range slope within length cohorts, or say that 1.05 is selection too.

13. **Sec. 2 last bullet: the zeta(q) sentence contradicts itself.**
    Problem: "zeta(q) nearly linear in q" points to self-similarity, while the same bullet claims "no single exponent" and
    a failed collapse. The motion README says the clock bends zeta(q).
    Fix: "the effective exponent drifts with the lag (flatness, failed collapse); at a fixed lag zeta(q) is close to q H(tau),
    slightly bent by the clock (S:zeta)". Keep only flatness in the body.

14. **Style (Secs. 3, 4, 6, 7): there are "A, not B" phrases and false oppositions.**
    Problem: "A corridor, not a line"; "along its axis, not point by point"; the Sec. 6 question "Is alpha* < 1/2 the mountains,
    or the flights that come back?" (the answer is both: mountains have more of those flights); "the waits or the way?"; "The
    clock is the same everywhere", while the climb share is 41% against 28% and the speed 7.3 against 6.3 m/s.
    Fix:
    - "The way back runs within a 1-3 km corridor of the way out";
    - "The heading stays reversed at every distance, with no mirror peak";
    - Q6: "Which flights fall below 1/2?";
    - "The clocks differ in pace and cost the same persistence".

15. **Order and abstract: attention drops at s:wind and s:fpt.**
    Problem: the wind section comes after "how a route comes back" and jumps back to the lowland through a forced Next. fpt
    opens no question that the next section answers. The abstract skips the newest result (retrace + corridor) and the wind, and
    its six bullets do not map one-to-one onto the sections.
    Fix: use the order pheno (with rho) -> pilots -> route/clock -> turn-backs (with wind and the per-point relief rate) -> home
    -> how a route comes back -> long scales. First passage goes into long scales as the flight-scale observable
    ("how far, how fast"). Rewrite the abstract as one bullet per section, adding "a mountain route comes back along its
    corridor". Discussion: the claim "beyond the leg scale a group cannot change how the spread grows" is not shown here;
    reduce it to the order-3 entry with a citation to the group paper.
