# Adversarial referee: groups v2 analyses (v7 clock, v8 lead, v8 thermal), 2026-12-11

Read: story/groups_v2_plan.md, analyses/motion/group/{v7_clock_past,v2_gate,v8_lead,v8_thermal}.py, out/v7_clock/clock_past.json,
out/v8_lead/lead.json, out/v8_thermal/thermal.json, out/v2_gate/v2_gate.json. No data were rerun.

Bottom line: headlines 2 and 3 have to be reworded, and headline 4 ("no detectable benefit in any design") is contradicted by the
project's own JSON. Two independent designs agree on a small, coherent search-time gain in HM.

## High

H1. **The 9 clock cells are not noise. They form one coherent signal, and the thermal design repeats it.**
- In clock_past.json, `[L][high][D].real.w`, 7 of the 9 weighted hits are HM search outcomes, all with the same sign:
  - `share_search` −0.0075 [−0.0135, −0.0023] (L1000 D600), −0.0070 (L1000 D1200), −0.0067 (L2000 D600), −0.0061 (L2000 D1200);
  - `mean_search` −2.9 s [−4.8, −0.9] (L1000 D600), −2.5 s (L1000 D1200), −2.1 s [−4.1, −0.1] (L2000 D600).
- thermal.json `HM.full.contrasts.oc.t_climb` gives −2.9 s [−6.1, −2.0]; `s200` gives −3.7 s [−7.7, −2.7]. Same mechanism, same size.
- "9/324 against ~16 expected" is not a valid global test. The 324 cells are strongly dependent: the shares sum to 1, the L and D values
  are nested, and the windows overlap. So a count of hits says nothing about absence.
- On scale: the HM−LL contrast for `share_search` is −0.0009 / +0.0001 (`2000.yardstick.HM-LL`). The G−A gap is therefore ~8× the relief
  contrast on that outcome. For `mean_search` it is 21% of it (`vs_relief.gap_over_contrast` −0.21, far end 0.41).
- Fix: drop the noise-count argument. Pre-declare one primary search outcome and pool the two designs. Report it as a small effect.
- Wording: "searches are 2-3 s shorter (≈3-4% of a 77 s mean search) in high mountains, in two designs".

H2. **"Found" mostly measures need, not availability of lift.**
- The base rate is 0.19 in HM (`oc.found.mean_1/mean_0`). 12.9 M HM arrivals at 27 k hotspots means most arrivals are pilots flying through.
- The `ab` contrast shows that need drives "found". When the occupant is above the arriving pilot:
  - found +0.10 [+0.08, +0.14];
  - dz +26 m;
  - net speed −1.4 km/h.
- Fly-throughs dilute any marker effect: an effect of 0.04 among searching arrivals becomes ≈0.01 overall, below the band.
- Fix: condition on intent. Keep only arrivals that start an HMM search inside the disc, or that arrive below the set's median z. The
  `z` column is already in the arrivals parquet.

H3. **"Abandoned thermals are dying" is one reading among several, and the JSON leans against it.**
- `HM.full.rc`: if the air were dying, recent arrivals should climb more weakly once they find lift, and should lose speed. Neither happens:
  - `rate3` +0.011 [−0.03, +0.04];
  - `speed` +0.14 [−0.08, +0.37];
  - `t_climb` +1.5 [−0.6, +4.5].
- Equally good readings:
  - (a) Need: recent arrivals come high, on the line of a group that has already climbed.
  - (b) Social information: pilots see others leave and glide on. That is a company effect, the opposite of the claim.
  - (c) Pilot order: recent arrivals are stragglers.
  - (d) Time of day: the sets are hotspot × day, not hour (v8_thermal.py:322).
- Wording: "arrivals after others have left start a climb less often, without losing speed; the data do not separate weaker air from
  less need".

H4. **Leader − follower measures who is ahead on a shared line, then compares two pilots who share their future.**
- The clear windows already copy each other at zero lag: median C(0) is 0.93 in HM (`v2_gate.json A.HM/all.clear_median_c0`).
- Median δ* is 40 s, about the along-track gap at glide speed, and 25% of "followers" are not even behind (`follower_behind_share` 0.75).
- Roles flip fast (69% of runs last one window). The role swap keeps only pair-days where roles flip, so it selects peers with no stable
  leader. Misclassification then pulls the contrast toward 0.
- Over 1000-2000 s the pair flies together, so follower − leader ≈ 0 even if both gain from company.
- The design tests whether the benefit is asymmetric. It does not test whether there is one.
- Wording: "the follower gains no more than the leader".

H5. **Survival drops the worst outcome.**
- v8_thermal.py:255 and :266 set found and speed to NaN when the flight ends. A landing after a failed search is the main cost that
  company could avoid, and it is removed.
- v8_lead keeps only pilots that fly to t+L. In `lead.json drops.2000`, followers are dropped more often: 8294 vs 7920 of 85905 (+0.44 pp).
  This is not tested.
- Fix: add "landed within 300/2000 s" as an outcome, with the same bootstrap.

## Medium

M1. **The bands look conservative or off-centre.**
- No lead set has a hit (`lead.json excluding_zero`, all 12 = 0/66; 3.3 expected each).
- The ESS of the reweighted A is 199,618 at the point but has a bootstrap median of 25,564, 8× lower
  (`clock 2000.high.600.real.ess_other_reweighted`). This is the 2³ weight variance of the product pigeonhole weights.
- Some point estimates sit at a band edge:
  - `oc.t_climb` −2.88 [−6.05, −1.97];
  - `or.speed` −0.26 [−0.56, −0.16].
- These bounds are safe as upper bounds, but weak as evidence of absence.
- Fix: report the bootstrap median and use basic or BCa bands; calibrate once with a placebo (labels permuted within set).

M2. **There was no pre-declared primary outcome or MDE.**
- The plan asks for one (groups_v2_plan.md, step 1a), but v2_gate.json has counts only.
- The thermal grid alone has 180 cells (4 contrasts × 5 outcomes × 3 terrains × 3 variants).
- The headline picked `found` (null). The two HM search hits, `t_climb` and `s200 oc.found` +0.019 [+0.001, +0.034], were not mentioned.
- The s200 variant (tighter marker) gives the larger effect. That is a dose-response hint against the null.
- Fix: name the primary outcome now, and report the rest as secondary.

M3. **The relief yardstick is not uniform across outcomes.**
- It is fair for speed: −10.6 km/h is large, so ±0.3 km/h reads as small.
- It is degenerate for `share_search` (relief contrast ≈0) and loose for `search_found` (−0.038; the far end is 70% of it).
- Add the % of the mean and a within-terrain yardstick, such as the between-pilot spread (top quartile − median).

M4. **The clock weights may over-adjust.**
- Past straightness (v6_past.py:15) is measured over the same [t−D, t] as the label, so it can be a mediator of company.
- The `nostr` spec exists (v6_past.py:56) but is not in the frozen JSON (`params.specs` = full only).
- Fix: run `nostr`. Also note that the raw G−A gives 72/324 hits.

M5. **The occupied class is diluted.**
- "Climbing within the past 5 min" means the marker may be gone at t (v8_thermal.py:188).
- Visits whose first point is already in a climb are dropped (v8_thermal.py:220). This likely removes the direct hits on a marker more
  often in the occupied class, because thermals drift off the disc centre.
- Fix: count the dropped visits per class, and add a variant with the marker climbing in [t−60 s, t).

M6. **The window scales do not match.**
- The label window is 10 min, the outcome window 1000-2000 s, and the median contact distance is 547 m in HM.
- An information effect lasts one glide plus one search (~2-5 min), so it is diluted.
- Fix: add L = 300 s for lead, or measure the time to the next climb.

## Low

L1. **Some cells are degenerate.**
- `GP` and `near` lowland D1200 cells have 3-6 windows and zero-width bands (e.g. `1000.lowland.1200.GP.w.share_climb` [0.241, 0.241]).
- They are counted as "excluding zero" (GP 35/252).
- Fix: exclude cells with fewer than about 30 windows from the tallies.

L2. **The near-miss placebo shows more hits than the real label.**
- Weighted counts: P−A 23/252, real G−A 9/324.
- GP `share_climb` is +0.012 to +0.024 in HM, at all L for D600.
- Place is not separated from company, so "near misses explain it" needs this caveat.

L3. **Hotspots are built from the same climbs that define "found".**
- v2_gate.py:13 builds them from all days, so there is a mild circularity at low-traffic hotspots.
- Fix: build hotspots leaving out the arrival's day.

L4. **The side-by-side random-role check is zero by construction** (the mean over 50 assignments).
- It tests code symmetry, not the lead label.
- A time-shifted label (roles read at t − 30 min) is the informative placebo.

## Claims the paper can make

1. "With labels that use only the past, company does not change net speed by more than 0.4 km/h over 2000 s in high mountains, under 4% of
   the high-mountain − lowland contrast (−10.6 km/h)."
2. "In pairs whose headings are correlated with a delay, the pilot behind gains no more than the pilot ahead (high mountains, net speed
   +0.10 km/h [−0.20, +0.41])."
3. "Pilots with company search slightly less in high mountains: the share of time searching is 0.6-0.7 points lower and searches are 2-3 s
   shorter (≈3-4%). At the same hotspot and day, an arrival while another pilot climbs starts its climb 3 s [2, 6] sooner, and starts one
   about as often as an arrival at an empty hotspot (+0.005 [−0.014, +0.021] on a base of 0.19)."
4. "Arrivals soon after others have left start a climb less often (−0.054 [−0.072, −0.038]) without losing speed; these data do not
   separate weaker air from less need to climb."
5. "Labels that read the future inflate group effects: on near misses they gave +0.030 [+0.020, +0.041], against +0.012 for real groups."

## Checks to run (cheapest first)

1. **Need versus air** (cheap: cached arrivals, minutes).
   - Within set, compare the mean arrival z by class.
   - Recompute oc, or and rc for `found` among arrivals that start a search in the disc, or that arrive below the set's median z.
   - Then use sets of hotspot × day × hour.
   - This single check decides H2 and H3, and so headline 3.
2. **Landing as an outcome** (cheap).
   - Thermal: P(flight ends within 300 / 2000 s) by class.
   - Lead: P(no flight to t+L) by role, from the counts in `drops`.
   - Use the same bootstrap.
3. **Primary search outcome with calibrated bands** (moderate).
   - Pool the HM clock `mean_search` with thermal `oc.t_climb`.
   - Use basic or BCa bands, calibrated by permuting the classes within set once.
