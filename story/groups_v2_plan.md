# Groups v2: plan (2026-12-11, after groups-v1-final)

**Goal.** Study groups properly: does company change how a soaring flight goes, on its route and on its clock
(motion's framework)? groups-v1 stays tagged; v2 replaces it if the new design works.

## Why v1 cannot answer
- **The old grouping measures proximity.** A contact is two gliders within 500 m and 2 min with the same heading; a
  group is a contact that lasts τ* = 38 min. That mixes strangers sharing a thermal with pilots flying together.
- **The old label read the future**, in three ways: τ*, windows kept inside the group, and matching on position in
  the flight. On near misses it found +0.030 [+0.020, +0.041], against +0.012 for real groups.
- **With the past-only label** there is no detectable change in α*. But place and company stay unseparated, and the
  clock was never measured with this label (only glides per hour under design 2, in the SI).

## Step 1: a better grouping, from proximity to interaction
We keep the old contact detection, but only as a filter for candidate pairs. Company is then defined by something
that can carry information. Each label is past-only and is compared within the same place and day.

**A. Leader and follower (on the glide).**
- *Label:* on each contact, the delayed directional correlation of the headings (Nagy et al. 2010). The follower copies
  the leader's heading with a delay δ > 0. The role is read from the past window [t−D, t].
- *Contrast:* follower minus leader, in the same pair, at the same time, place and day. Place, day and weather cancel.
- *Prediction:* if company helps through information, the follower gains (fewer or shorter searches, less height lost
  per km, a faster or straighter route). If it does not, the contrast is zero.
- *Nulls:* time-shifted pairs and near misses.

**B. Occupied thermal (the climb; local enhancement).**
- *Label:* a thermal arrival is **occupied** if another glider climbed within R (≈300 m) in the past X min, otherwise
  **empty**.
- *Place control:* the same thermal hotspot (the fixed-source clusters of motion's thermal-reuse analysis), visited
  empty on the same day.
- *Outcomes:* search time before the climb, search outcome (climb found or search given up), climb rate, height gained.
- *Contrast:* occupied minus empty, at the same hotspot and on the same day.

**Why this is better.** Company now means following someone or finding a marked thermal, both of which can carry
information. The comparison is within the same place and day, which v1 could not do.

**1a. Feasibility gate (cheap, Sonnet, counts only, no outcomes looked at).** Per terrain, count:
- pairs with a clear delayed correlation;
- thermal arrivals at hotspots that have both occupied and empty visits on the same day.

Set before looking at the outcomes: the minimum counts, and the minimum detectable effect for each contrast.

## Step 2: what we measure (motion framework, the group_story variables)
- **Route:** α*(τ), heading memory C(u), turn-back rate.
- **Clock:**
  - share of time in each phase;
  - glides, searches and climbs per hour;
  - search outcome and duration;
  - climb rate;
  - height lost per km glided, and glide speed;
  - tails of the durations.

Estimators and the three-factor bootstrap are the same as in motion. The phase labels come from the HMM (Vilpellet),
refitted at 5 s.

## Fallback if the gate fails
Keep the proximity contacts with the past-only label G_D, add the clock measures above, and use near misses as the
placebo. The message stays the same: look-ahead labels fabricate effects, and past-only bounds hold on route and clock.

## Products
- **Slides:**
  - Open with a section "The November strategy and why it misled": the old procedure; a schematic of the three ways
    it read the future; the near-miss test; what is kept (contact detection) and what changes (the label and the
    comparison).
  - Then the new strategy.
- **Bullet:** the bullet version of the new paper. The old → new procedure is explicit in the paper, the bullet and
  the slides.
- **Limit, stated in every product:** proximity is not cooperation, and arranged teams are not isolated.

## Not now
Recurrent partners as a team proxy. For teams, company is decided before take-off, so they need a pilot-level design
(the same pilot with and without a partner on different days). That is another question, with few pairs, and it is
again mixed with the site.

## Literature to verify before citing
- Nagy et al. 2010, Nature: delayed directional correlation in pigeon flocks.
- Flack et al. 2018, Science: leaders and followers in white storks.
- Williams et al. 2018: social eavesdropping in thermal-soaring birds.
- Nagy et al. 2018, Phil. Trans. B: collective sensing in thermals.
