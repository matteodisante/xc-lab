# Groups

Paragliders and hang gliders alone and in a group, on the labels of
[`methods/group-identification`](../../methods/group-identification/). The scripts are one
pipeline on the labels and import each other; the questions are split by their documents:

| question | scripts | document |
|---|---|---|
| Does flying in a group change the flight? | tamsd, episodes, phase_msd, survival, budget, performance, redundancy, size, decompose, zones, route, isolated, prepost, mechanisms (leader and follower); on open flights raw, matched, decomposition, prepost `--open` | `vs-solo/general/group_vs_solo.pdf`; the four comparisons on open flights in `vs-solo/comparisons/group_vs_solo_comparisons.pdf` |
| What are the groups? | describe, mechanisms, cohesion, hierarchy, chains, partners, fission | `structure/group_structure.pdf` |
| Does it depend on the wing level? | `experienced/` | none |
| Where could company help a glider choose its route? (simulation sketch, no flight data) | `choice/` (sim, sweeps, figures) | `choice/README.md` |

`tamsd.py` (labels, pieces, bands) and `blocks.py` (dependency blocks) serve every question.
The documents hold the full results, as macros the scripts write; below, each script in a few
lines with its key result. `@ 6e45daf` names the commit of the documents these lines summarise.

**Data.** Run `d120_eh500_ez300_th45_g120_q0.1` of the method (δ = 2 min, q = 0.1, τ* = 38.1
min) and the cleaned tracks of soaring (tag `legacy-final`) on SSD_DISANTE; xc-dynamics at
`d72e1b9` (not used). `--run NAME` picks another run.

**Output.** Figures and JSON in `out/<run>/` (git-ignored), with the run's `PARAMETERS.md`. The
measured pieces (`pieces.npz`, `phase_pieces.npz`, `size_*`) stay on
`/Volumes/SSD_DISANTE/xc-lab/group-identification/runs/<run>/analyses/`.

**Populations**, after the departure, on loggers of at most 10 s:

- S, solo: flights never in a group;
- G, group time: the stretches in a group of the flights that have one;
- A, the same flights alone: their solo stretches, a control with the same pilots, days and
  loggers.

**Conventions.** TA-MSD on a 10-s grid, lags 10–1000 s, a stretch enters only if it lasts
1250 s in one segment; equal weight per flight. H: half the slope of log MSD over all lags;
H_loc: the same within ±0.25 decades. Bands: 5–95% of bootstrap draws of the dependency blocks
of the method (flights tied by episodes; a solo flight is a block alone), except in the comparisons
(`raw.py`, `matched.py`, `decomposition.py`, `prepost.py --open`, `longlags.py`), which use `twoway.py`.

## Does flying in a group change the flight?

Results in `vs-solo/general/group_vs_solo.pdf @ 6e45daf`.

- **`tamsd.py`**: TA-MSD, H and H_loc of S, G, A. Paragliders: H 0.899 (S), 0.916 (G), 0.914
  (A): the gap in H is the flights and days. H_loc(1000 s) 0.837, 0.893, 0.860: at long lags
  it is the group. Hang gliders alike, with wide bands (418 group flights).
- **`blocks.py`**: the bands with coarser blocks (takeoffs within 3 km on a day, or a whole
  day): no band widens by more than 0.002.
- **`episodes.py`**: the MSD of the five episodes with most flights, each over the group time
  of its members (not in the report):

  | episode | flights (largest group) | duration | paragliders in the MSD | H |
  |---|---|---|---|---|
  | 2013-04-24 | 53 (16) | 5.8 h | 49 | 0.926 [0.920, 0.931] |
  | 2015-04-11 | 52 (19) | 5.1 h | 52 | 0.912 [0.907, 0.917] |
  | 2016-03-19 | 49 (22) | 5.2 h | 49 | 0.879 [0.868, 0.888] |
  | 2022-03-26 | 47 (16) | 3.8 h | 47 | 0.883 [0.869, 0.896] |
  | 2018-04-21 | 47 (19) | 6.5 h | 47 | 0.923 [0.916, 0.929] |

  H varies from group to group well beyond the band of each; the three hang gliders of
  2013-04-24 give 0.861 [0.821, 0.890].
- **`phase_msd.py`**: MSD of transitions, searches and climbs by the method of
  [`analyses/motion/durations/msd.py`](../motion/durations/msd.py), a phase run cut to the stretches of its population;
  1 Hz flights only. Transitions slightly more ballistic in G and A (1.977) than in S (1.962);
  search slopes overlap.
- **`survival.py`**: phase durations by the method of
  [`analyses/motion/durations/durations.py`](../motion/durations/durations.py), a run whole in the population of its middle; μ
  above the x_min of S. Only the tail of transitions in G is heavier: μ 3.52 against 4.54 (S)
  and 4.37 (A).
- **`budget.py`**: shares of time in each phase. In G more time in climb (33.0% against 30.8% S,
  29.1% A) and fewer searches in vain; a search ends in a climb 49.5% of the time (43.3% S).
- **`performance.py`**: climb rate, glide speed, glide ratio, height per climb, cross-country
  speed over 30 min (one pass over the fixes). Pooled: glide ratio 12.9 (G), 11.3 (A), 10.4
  (S); within the flight or the site-day and hour (`decompose.py`) the climb rate and the
  cross-country speed are also higher in G: the pooled readings are composition.
- **`redundancy.py`**: keeps the statistics that the others do not explain (R² ≤ 0.5 by backward
  elimination over site-day units): time in climb, searches that end in a climb, climb rate,
  glide speed, glide ratio. Only these are drawn.
- **`size.py`**: everything by the number of pilots of the group (2, 3, 4, 5–6, 7+), pooled and
  on six site-days. Pooled, H_loc(1000 s) rises with the size (0.889 at 2, 0.944 at 7+) while A
  stays at 0.86–0.87; within a site-day there is no common order.
- **`decompose.py`**: G − S, A − S (selection) and G − A within the flight and within site-day
  and hour; the same by size. The long-lag effect survives both strata; the short-lag one
  vanishes at the same hour.
- **`zones.py`**: S reweighted to the 25-km cells (with month, hour, site-day and hour) of G. The
  long-lag gap (0.055) falls by 6–19%: not a zone effect.
- **`route.py`**: pieces of G against the same route flown on another day by flights with no
  contact (80% of the points within 500 m, same direction), 10 000 pieces sampled. ΔH_loc(1000 s)
  +0.018 against the route, +0.060 against S of the same site-day and hour: the route explains
  about 70%, on every radius (300–1000 m) and cover (70–90%) tried.
- **`isolated.py`**: the same with controls nobody came within 10 km of (same minute), on other
  days, same season, hour and wing level; all pieces (report `vs-solo/comparisons/group_vs_solo_comparisons.pdf`; plan in
  `isolated_plan.md`). ΔH_loc(1000 s) at the same site-day and hour, then against the isolated
  controls:

  | | pieces | against S | against isolated | explained |
  |---|---|---|---|---|
  | experienced | 10 824 | 0.051 | 0.016 | 69% |
  | beginners | 4 715 | 0.068 | 0.022 | 68% |
  | all | 15 539 | 0.058 | 0.017 | 70% |

  As with `route.py`: the route explains 70%, the rest stays with flying together. At short lags
  G is less ballistic than the controls (ΔH_loc ≈ −0.02 at 10 s).
- **`prepost.py`**: the same flight before, during and after a group (windows of 3000 s,
  `--window`), against two consecutive windows with no change. ΔH_loc(1000 s) +0.027 entering,
  +0.031 leaving, −0.003 after minus before: the effect follows the group in time.
- **`longlags.py`**: S, G and A over lags up to hours: a curve to the lag T is measured on the pieces of at
  least T/0.8 s, the curves of a panel share T (2760 s, and the longest with 100 flights in each
  population); the legend gives the fitted H. `curves.py` draws H_loc(tau) for any set of populations, with an inset of MSD if asked.
- **`phase_terms.py`, `phase_gaps.py`, `tail_ks.py`** (`--declared-open --dt5 --labels refit|vilpellet`): Ch. 7 of the story.
  The runs of our refit or of Vilpellet (viewer folder, same time base as the cache of `longlags.py`) with their terms
  (`phase_terms.py`, one pass over the fixes cached in `analyses_open_declared/phase_terms.parquet`); per ground class and
  population S, A, G the composition (shares of time, climbs per hour, the glide + climb cycle), the performance within the
  phase, the survival and the tail exponent of the durations above one Kolmogorov-Smirnov threshold chosen again in every
  draw (`tail_ks.py`), and the gaps G - A, A - S, G - S with the two-way bands: `phases_<labels>.json`, figures
  `phases_*.pdf`. `redundancy.py --phases` picks the statistics of the main figures. `--rule context` (default): searches classified by their neighbours (found, refound after a climb, failed, exit, unknown dropped); the found, refound and failed ones are the searches. `phase_gaps.py` also gives the number per hour and the mean and median duration of each phase; `--rule plain`: the runs as labelled, outputs suffixed `_plain`.
- **`heights.py`** (`--declared-open --dt5`): step 1 of `../motion/ceiling_plan.md`. Every run of the refit with z at its
  ends and top, their Lambert-93 positions and the ground under them (IGN 200 m, France only), in
  `analyses_open_declared/heights_refit.parquet`: 3.9 M runs of 63 898 flights, 97.6% measured (an end read on the
  nearest fix within one logger interval), 91.6% with the start on the DEM. Median height above ground: climbs
  325 m at the start, 549 m at the top; glides 502 m at the start, 299 m at the end. Cells 25 km x local day x 2 h
  with at least 4 flights: 14 135, holding 34% of the climbs of plains flights (74 k) and 44-45% of mountain ones.
- **`ceiling.py`** (`--declared-open --dt5`): step 2 of `../motion/ceiling_plan.md`, reviewed by two agents on
  2026-12-04 (numbers reproduced independently). Cell = 25 km square x local day x 2 h; its ground is the mean DEM of
  the square and its terrain class is read on that mean (the class belongs to the cell). A flight with at least 2
  climbs in the cell has a top, its highest z minus the cell ground; the ceiling seen by a flight is the median top of
  the other flights, kept with at least 3 others (`analyses_open_declared/ceiling_refit.parquet`,
  `out/<run>/open_declared_dt5/ceiling.json`): 69 803 flight-cells of 26 597 flights, 2039 plains cells. Median
  ceiling: plains 1244 m, hills 1381 m, low mountains 1368 m, high mountains 1053 m above the cell ground. Two random
  halves of a cell (cells with at least 6 flights) differ by a median 66 m (plains) to 104-118 m (other classes); a half
  of another day at the same square and slot by 194 m (plains) to 267-310 m: the ceiling tells days apart at a fixed
  place, 2.6-2.9 times the noise of the halves. The height above the ground under the top (h) does worse in high
  mountains (126 m halves, 240 m days): there it records whether the top sat over a crest or a valley. Cells with 4-5
  flights cannot be split: their agreement is not measured.
- **`phase_joins.py`** (`--declared-open --dt5`): the phase of a member at the instant it enters group time and leaves it, against the share of its time alone (A) in each phase (`phase_joins.json`).
- **`openflights.py`**: `--declared-open` keeps the paragliders declared open on the FFVL catalogue (free
  distance, distance with 1 to 3 turn points), `--open` only those with an opening (takeoff to landing over
  the path flown) above 0.1; results in `out/<run>/open_declared` and `out/<run>/open_min0.1`. `closure.py`
  checks the declared type against the track (91% agreement); `opening.py` gives the openings of the datasets
  of `longlags.py` (the long lags rest on folded flights: median 0.32 on every declared open flight, 0.23 up
  to 11 450 s) and by takeoff altitude (a threshold of 0.5 keeps 42% of the flights below 1000 m, 13% above;
  0.1 keeps 88% and 80%). On the open flights, to 2760 s, the fitted H is 0.924 in G, 0.915 in S, 0.920 in A.
- **`raw.py`** (`--open`): point 1 of `comparisons_plan.md`. S, A, G as they are: MSD and H_loc figures of the
  datasets `1000`, `2760` and `longest` (`raw_<dataset>_msd`, `raw_<dataset>_hloc`), the seven phase statistics
  by the estimator that averages first (`budget.unit_rates`, `budget.mean_ratios`; unit = the flight, its runs
  on its pieces of dataset `1000`) with the ratio of sums as a check, and the survival of climbs, searches that
  end in a climb and glides (`survival.survival_curve`, with optional weights); the gaps G - S, A - S and G - A
  with the band of their own draws, at every lag (`raw_<dataset>_delta`) and for the statistics; all in `raw.json`. The
  cross-country speed over 30 min (`xc`, `xc gaps`) is taken on the pieces of at least 2250 s, the same estimators.
- **`prepost.py --open`** (point 4): windows of 2400 s, MSD and H_loc figures of pre, start, end, post and of the
  two control pairs, the seven statistics by the estimator that averages first (unit = the window), D_in, D_out,
  post - pre and, on the events with the four windows, D_in, D_out, the drift-free g = (D_in + D_out) / 2 and
  d w = (D_in - D_out) / 2; H_loc(1000 s) with its window cut at 1000 s as in the other points; `prepost_2400_delta`
  draws them over the lags. `--redraw` draws the forest plot again from the JSON (`prepost_2400.json`). The
  cross-country speed (over 30 min) is measured on the windows themselves. Key `mock`: the placebo of g. A profile of H
  along the flight (inverted U) gives g > 0 with no group effect, so each real event with the four windows gets up to 5
  mock events in solo flights, the same four windows at the same flight-clock times, drawn under the caliper of
  `matched.py` (month, hour, wing class; `--caliper NAME` or the one in `matched_counts.json`), once for any site and
  once for the same takeoff site (1 km); D_in, D_out, g, d w of the mock events, of the real events that have one and
  their difference. Run `matched.py --open` first.
- **`matched.py`** (`--open`, point 2): one match table on the route only (rho 500 m, cover 0.8, same direction), calipers
  as filters (month, hour, wing class or level), counts of pieces per caliper (`matched_counts.json`), then `--stats`:
  G against S|G and A against S|A with the seven statistics, survival with weights and the robustness lines.
  The range over the years leaving one out (`matched.json`); `matched_<dataset>_delta` draws the Deltas over the lags.
  The cross-country speed over 30 min is on the pieces and controls of at least 2250 s (a subset of dataset `1000`).
- **`decomposition.py`** (`--open`, point 3): Delta(C) for the 8 subsets of {route, season and hour, wing} on the same
  pieces, controls without a route as windows of solo pieces, and the Shapley value of each factor
  (`decomposition.json`); the identity Delta(none) = Delta(F) + phi_R + phi_T + phi_W holds on every draw.
- **`twoway.py`**: the bands of the comparisons. Three one-way bootstraps of pilots, blocks (episodes and site-days)
  and cells (pilot x block), V = max(V_p + V_b - V_c, V_p, V_b) (Cameron, Gelbach and Miller 2011), band
  estimate -+ 1.645 sqrt(V).
- **`coverage.py`**: the check of those bands. Synthetic values with pilot, block, flight and unit effects and no
  group effect on the designs of points 1, 2 and 4: the two-way band holds 0 in 88–99% of the replicates, the
  bands used before in 59–100% (`coverage.json`).
- **`regions.py`**: S, G and A in the six cells of 50 km x 50 km with the most flights of group time
  (whichever the takeoff), named by their busiest takeoff; G above A above S at 1000 s in five of the six.
  **`maps.py`**: two maps of France, the density of the pieces of S and of G, with those cells.
- **`mechanisms.py`**: phase at entry and exit, leader minus follower in groups of two, habitual
  leaders, hours (the last three serve the structure note too).

**The four comparisons on open flights**, report `vs-solo/comparisons/group_vs_solo_comparisons.pdf @ 2c6db88`
(23 pages, 13 of them core). Bands of `twoway.py`, checked by `coverage.py`. Raw: H_loc(1000 s) G - S +0.018
[+0.015, +0.021], negative at the short lags (-0.006 at 10 s); the gaps of the seven statistics exclude 0. Same
route, season, hour and wing (caliper month ±2, hour ±2, same class, 2717 pieces of G on dataset 1000, 700 on
dataset 2760): Delta H_loc(1000 s) +0.010 [+0.004, +0.017], H_loc(1840 s) +0.021 [+0.008, +0.034], H_loc at 1000 s
on the pieces of dataset 2760 +0.024 [+0.014, +0.034]; more time in climb (+3.0), slower and steeper glides; the
selection term includes 0 for 5 of 9 quantities. Decomposition: the route carries most of Delta(none) for time in climb, glide speed, height lost
per km and H_loc(1840 s). Before and after: g = +0.026 [+0.020, +0.032] at H_loc(1000 s), above the band of the
same-route gap on dataset 1000 and close to it on dataset 2760; time in search, climb rate, glide speed and
height lost per km have opposite signs in the two comparisons.

## What are the groups?

Results in `structure/group_structure.pdf @ 6e45daf`; numbers as macros from
`vs-solo/code/structure_tables.py`, figures copied to `structure/figures/structure/`.

- **`describe.py`**: sizes, durations and how each group ends (join, leave, landing, split,
  merge). Pairs are 63% of the groups and 77% of the time; median group 30 min, episode 58 min.
- **`cohesion.py`**: the delay ℓ*(t) inside pair intervals against the surrogate contacts of the
  null model (per-date cache in `runs/<run>/analyses/cohesion/`). Groups keep the same pace (delay
  diffusivity half that of chance contacts as long) rather than pulling back.
- **`hierarchy.py`**: order in groups of 3+, switches of the pilot ahead, who leads in pairs. A
  line along the route; the lead changes 3.3 times per hour and goes more often to the more
  experienced pilot (58.5%) on the higher wing (64.3%).
- **`chains.py`**: shape of the configurations (complete, tree, between). Large groups are
  strings; the shape does not change H_loc.
- **`partners.py`**: pilots return to the same partners (37.6% of pair-days against 26.7% at
  random) and to club mates (32.1% against 24.2%).
- **`fission.py`**: the size distribution from a birth-death chain with the measured join and
  leave rates (within 4% from 2 to 8 pilots); the tail is heavy because members of larger groups
  leave less often (γ = 0.30).

## Does it depend on the wing level? `experienced/`

Experienced (C, D, CCC) against beginners (A, B), group flights against flights with no contact
of any length (`population.py`); not in a document yet.

| | group | no contact | group, with a route match | same route, no contact |
|---|---|---|---|---|
| experienced, H | 0.920 | 0.905 | 0.912 | 0.910 |
| beginners, H | 0.903 | 0.888 | 0.893 | 0.895 |
| experienced, glide ratio | 13.0 | 10.2 | | |
| beginners, glide ratio | 12.4 | 8.9 | | |

`count.py`, `glide.py`, `msd.py` (with `route_level.py` for the comparisons columns),
`phase_survival.py` (phase durations fitted by `common/laws.py`).

## To do

- Game theory, postponed: who pays for the search of thermals (producer-scrounger) and whether
  pilots take turns ahead (Voelkl et al. 2015), from the switches of `hierarchy.py`.
- Communities of the pilot network, against clubs (needs a graph library).

## Tests and rebuild

`test_groups.py` checks the methods on synthetic data (FFT against the direct average, the
1250-s rule, H on power laws, the bootstrap, phase cuts, budget and performance terms, the
elimination, sizes, events, the Ornstein-Uhlenbeck fit, shapes, order, route coverage) and the
numbers quoted here, except those of `isolated.py` and `experienced/`, which no test checks yet;
`experienced/test_*.py` checks the fits.

```
# open flights, after tamsd, longlags, performance with --open: raw, prepost, matched (--stats), decomposition
uv run python raw.py --open; uv run python matched.py --open; uv run python prepost.py --open --window 2400; uv run python matched.py --open --stats; uv run python decomposition.py --open
uv run python coverage.py --open        # after those; about 1 min, 1.4 GB
uv run python tamsd.py [--run NAME]      # from this folder, needs SSD_DISANTE; --recompute: about 5 min
uv run python episodes.py [--run NAME]   # after tamsd.py
uv run python phase_msd.py [--run NAME]  # --recompute: about 6 min; the bootstrap of the slopes about 45 min
uv run python blocks.py [--run NAME]     # after tamsd.py, about 30 s
uv run python survival.py [--run NAME]   # about 30 s
uv run python budget.py [--run NAME]     # about 20 s
uv run python performance.py [--run NAME]  # --recompute: about 12 min (one pass over the fixes)
uv run python redundancy.py [--run NAME] # after budget.py and performance.py, about 1 min
uv run python size.py [--run NAME]       # after the scripts above; first run: three passes over the fixes, about 8 min, then about 4 min
uv run python size.py --only slopes      # the slopes of the phase MSD by size, about an hour
uv run python size.py --recompute-pieces # TA-MSD pieces by size only, about 3 min
uv run python decompose.py [--run NAME]  # after size.py; about 40 min (by size included)
uv run python mechanisms.py [--run NAME] # after size.py, about 5 min
uv run python zones.py [--run NAME]      # after tamsd.py, about 3 min
uv run python route.py --sample 10000    # after tamsd.py; one pass over the fixes (about 4 min), then the
                                         # matching, about 45 min and 2.6 GB: run one at a time
uv run python route.py --sample 2000 [--rho M] [--cover SHARE]   # the variants, about 10 min each
uv run python isolated.py [--sample N]   # after route.py, performance.py and the archive index; about 25 min and 2 GB
uv run python longlags.py [--recompute]  # after tamsd.py; the pass over the fixes (about 4 min, 1.5 GB), then about 20 s
uv run python raw.py --open             # after tamsd.py, longlags.py and performance.py with --open; a few minutes
uv run python phase_terms.py --declared-open --dt5 [--recompute]   # the pass over the fixes, 4 min, 1.5 GB; --check: the time base
uv run python heights.py --declared-open --dt5 [--recompute]       # the pass over the fixes, 2.5 min, 1.7 GB, 8 workers
uv run python ceiling.py --declared-open --dt5     # after heights.py; seconds
uv run python phase_gaps.py --declared-open --dt5 --labels refit      # then --labels vilpellet, --labels refit --common; each 2.5 min, 1.8 GB; --draw, --compare
uv run python redundancy.py --phases --declared-open --dt5            # about 15 s
uv run python opening.py --declared-open # after closure.py and longlags.py --declared-open; about 1 min
uv run python regions.py; uv run python maps.py   # after tamsd.py; seconds
uv run python prepost.py [--run NAME] [--window SECONDS]  # after performance.py; first run per window: one pass over the fixes, about 6 min
uv run python describe.py [--run NAME]   # about 15 s
uv run python cohesion.py [--jobs J]     # one pass over the grid of every date, about 25 min with 6 jobs
uv run python chains.py [--run NAME]     # after size.py, about 40 s
uv run python hierarchy.py [--run NAME]  # after cohesion.py, about 25 s
uv run python partners.py [--run NAME]   # about 4 min
uv run python fission.py [--run NAME]    # about 10 s
uv run python vs-solo/code/facts.py; uv run python vs-solo/code/tables.py; uv run python vs-solo/code/figures.py
uv run python vs-solo/code/structure_tables.py
cd vs-solo/general && latexmk -pdf group_vs_solo.tex
cd vs-solo/comparisons && latexmk -pdf group_vs_solo_comparisons.tex
cd structure && latexmk -pdf group_structure.tex   # after the method note, for the gi- labels
uv run pytest analyses/groups   # from the root of xc-lab
```
