# Groups v2: decision (2026-12-11), binding for the writer

Evidence: attack_v2.md, recompute_v2.md, the outputs v7_clock, v8_lead, v8_thermal and v9_decisive (all frozen,
three-factor bootstrap, 1000 draws, 95%).

## Message
Company, as the tracks can show it, gives soaring flights no detectable advantage. What looked like a group benefit
comes from two other sources:
- **labels that read the future**, which manufacture the benefit (v1, near misses +0.030 vs real +0.012);
- **the place and the moment** pilots share:
  - **search:** a past-only group spends 2-3 s less per search in HM, and pilots who only passed the same place at
    another time (near misses) show the same gain: P−A −4.9 [−10.1, +0.2] s, G−P −0.7 [−4.3, +2.3] s;
  - **landing:** groups land less often after t (HM −4.5 to −6.8 pp), and near misses do too (−4.6 to −5.8 pp).

Within a pair, where place, moment and air are shared, nothing differs at all:
- the follower and the leader show 0/66 cells excluding zero in every set;
- on net speed, the follower minus the leader is +0.10 [−0.20, +0.41] km/h, against a relief contrast of −10.6;
- for landing, the role swap is −0.001 [−0.012, +0.010].

At thermals, arriving while another pilot climbs there gives no gain in finding the climb over a cold arrival:
- Mantel–Haenszel (MH) estimate −0.0005 [−0.017, +0.018];
- the result depends on the weighting and the set definition (equal-weight −0.032; hotspot×day×hour −0.11), so it is
  reported as not established in either direction.

The time to start climbing is ~3 s shorter, but it shrinks and crosses 0 once arrivals are restricted to those that
start a search in the disc or arrive below the set median altitude.

## Title and framing (Matteo, revised: the paper sells the counter-intuitive result; the slides tell the November story)
**Paper (full, prose, bullet).**
- Title (final, after the cold reader v2): "Flying together leaves no detectable mark on how soaring pilots fly". It
  states the same message, calibrated: the search bands are loose, so "does not change" overclaimed.
- Earlier title: "Flying together does not change how soaring pilots fly". It is broad because the tests are broad. On the
  route: persistence (α*), turn-backs and speed. On the clock: search time and success, climb rate, glide length,
  duration, speed and loss. The title "...faster" was rejected as too narrow (Matteo). Landing (staying up) is a
  separate outcome; its small residual is stated in the abstract as not attributable to company. Nobody outside the
  lab knows of an "apparent advantage", so the title states only the claim.
- Lead the intro with the common belief, then test it: pilots say that flying in company helps, and studies of soaring
  birds report gains from social information.
- The method (past-only labels; within-pair and within-place contrasts; known-null contacts) is how we test it. The
  look-ahead bias is a methods result inside the paper, with its own section and figure, and is not the headline.
- Discussion, as a hypothesis with a prediction: social information pays when private information is poor. In soaring
  flight, uplift is tied to the terrain (fixed sources, from the motion paper; the stork uplift maps of Scacco et al.
  2019), and pilots carry instruments and experience, so a companion tells little that is new.
  - Supported: the environment's effect is at least ~25× any group bound at the same lag (relief yardstick).
  - Prediction for animals and pilots: the gain from company should grow where uplift is unpredictable (flat land,
    sea crossings, inexperienced or juvenile flyers). Our lowland cells are too thin to test it: say so.
  - Never write "strong constraints make the group useless" as a finding: the group is null in all three terrains, so
    no contrast in constraint strength was measured.

**Slides (supervisors).** They open with the November strategy and why it misled: what we saw, where the falsity came
from, and what we can say now.

Old title, superseded: "Flying together does not make soaring flights faster: the apparent advantage is the label,
the place and the moment".

- It says "faster", because speed and spreading are where the bounds are tight (net speed within 0.4 km/h, under 4% of
  the relief contrast).
- It does not say "better": the landing residual G−P is −1.4 to −3.4 pp, and arranged teams are not isolated.
- The abstract states the negative first, then the bounds, then the limits in one sentence.

## Also found (secondary, stated as observations)
- **Roles alternate:** 69% of runs with the same leader last one 10-min window, and 22% of consecutive lead windows
  within 2000 s swap leader. Pilots who fly together take turns in front.
- **Thermals just left by others are found less often:** recent−cold found −0.061 [−0.076, −0.041] (MH), negative in
  every subset, with no weaker climb and no speed loss. Air (a dying thermal), need, and pilots reading others leave
  are not separated: give all three readings, pick none.
- **One residual remains:** groups land 1.4-3.4 pp less than near misses (G−P, HM, D = 10 min). Two pilots airborne at
  the same place and time also signal that the air holds now, so this is not attributed to company (the hypothesis is
  stated). It is not usable at τ* (cells under 100 flights).

## Claims and wording
- Use "no detectable", with bounds against the relief yardstick at the same lag. Never say "no effect" bare.
- Drop the "9/324 vs 16 expected" argument, because the cells are dependent. Instead report the counts and that 7/9 are
  one HM search effect, which the near miss explains.
- The leader/follower label marks who is ahead on a shared line (median C(0) 0.93; 75% of followers are behind). The
  design tests an asymmetric benefit of following.
- Survival: windows are kept only if the flight lasts to t+L. Landing is reported as its own outcome (above).
- The proximity grouping measures being near, not cooperating. Arranged teams are not isolated (state as a limit).
- The thermal estimator is MH within hotspot × day, with the arrival-weighted and equal-weight versions beside it. Each
  arrival goes to the nearest hotspot within 300 m. Hotspots are clusters of ≥ 10 climbs on ≥ 3 days.
- Clock weights: an independent recompute reproduced the unweighted values. The weighted ones were checked only in part
  (two of four factors).

## Structure of the products (the chain of questions)
1. **Do pilots in company fly better?** The November answer was yes.
2. **Was that answer real?** The November label read the future in three ways, and the near-miss test shows it
   fabricates the gain. This part keeps the v1 material.
3. **With labels from the past only, on route and clock:** almost nothing remains, only a 2-3 s search gain in HM and
   fewer landings.
4. **Is that remainder company or place?** Near misses show the same gain, so it is place.
5. **A grouping that can carry information,** compared within the same place and day:
   - the follower against the leader: nothing;
   - a marked thermal against a cold one: nothing established.
6. **Answer:** no detectable advantage of company. The apparent advantages are the future in the label, and the shared
   place and moment.
7. **Also found:** roles alternate; thermals just left are found less often.

The slides open with the November strategy and why it misled: the old procedure in one schematic, the three ways it
read the future, and the near-miss test. Then they give the new strategy (why it is better) and the results. The
bullet is the bullet version of this paper.
