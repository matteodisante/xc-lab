# Lowland motion: plan

Status: agreed 2026-12-07; runs and comparison done, reports next.

Goal: two reports (expanded + synthetic), twins of `../mountain_motion`, for the plain, hill and coast flights of
`regions.py`. Comparisons between regions, between populations, and with the Alps and the Pyrenees.

## What is reused as it is

- The per-piece pipeline of Part I and III: objects, phases, sums, pilot x block bootstrap, duration laws, C(u), M_R,
  other clock, model, long lags, group S/A/G.
- Blocks of flights outside the grouping run: `decomposition/aggregate.py:fill_blocks` (site-day), so coast needs no new code.
- Preamble, macros and skeleton of `mountain_motion.tex` and `mountain_motion_synthetic.tex`.

## What changes

- `decomposition/selection.py` gets a `lowland` mode: a piece is kept when its flight has a label of `regions.assign`
  (not `none`); the `range` column holds the label (`plain/Normandy`, ...). One pass covers the three populations.
  Difference to state in the report: the lowland 90% rule is per flight, the mountain one per piece.
- Runner caches go to `/Volumes/SSD_DATA/xc-lab/motion/<part>/` (SSD_DISANTE is full); the base folder becomes a parameter.
- Aggregators get `--subset <label prefix>`; the mountain caches are re-aggregated with `alps` and `pyrenees` for the comparison.
- Other clock: donors from the same population.
- Per region: decomposition and durations only (regions of 865+ flights). Model, long lags, group: per population.
- Group: plain and hill only.
- Route memory (runs of 2026-12-07): in plain and hill C(u) stays high over the whole flights (plain ≥ 0.64 to 21 km) and
  a power law beats the exponential, so the exponential ell is an extrapolation (plain 92 km, hill 134 km [81, 187]; group
  S on hill meaningless). Decided: lowland memory is reported as C(u) at 3, 10, 20 km (as the mountain report quotes
  C at 3/10/21.5 km), per population and for S/A/G; no ell and no far-lag extrapolation for lowland ("the memory outlasts
  the flights"). Tail window rule since 2026-12-07: ends at the minimum of C (mountain full and Alps unchanged;
  Pyrenees subset ell 55 -> 32 km).
- Coast: the HMM labels have no meaning on ridge soaring, and the route is built from the glide labels
  (`decomposition/objects.py`). Coast keeps only the label-free object "flight": alpha*(tau), H, zeta(q).
- Plain sites with ridge soaring near takeoff: checked in step 2 (`label_check.py`, `out/label_check/`). Otan is already
  coast in `regions.assign` and labelled like it (0.2% climb). St Marc d'Ouilly, Douelle, Létanne and the winch sites have
  the state shares of the other plain flights (climb ~0.4 far from takeoff): nothing is cut.
- Differences between populations: joint bootstrap (many pilots fly in more than one population).
- Part II (crests) is replaced by the wind, plain and hill only:
  - two independent estimates within one flight: drift of the circle centres in climbs; ground speed of glides against
    heading, v_g(theta) = v_a + W cos(theta - theta_w). ERA5 (25 km cells) is not used;
  - if they agree: do routes go downwind, do ell and alpha* grow with the wind, and does the relief override it in the Alps
    (same estimate there). The method goes in an appendix of the expanded report, the synthetic gives only the result;
  - if they disagree: say so, and Part II shrinks to what holds.
  - Checked on a sample 2026-12-07 (`wind.py`, `run_wind.py`, `out/wind/wind.json`): plain and hill agree (median angle
    8 deg, component correlation ≥ 0.89, |ΔW| 1.3 m/s against |W| 3.3-3.8 m/s; null of other days 62-79 deg); Alps
    weaker (winds ~1.7 m/s, correlation 0.67). Glide fit airspeed 9.4 m/s. Part II uses the climb drift as the wind
    (estimate in 99% of flights); the glide circle is only its check (it needs varied headings, missing on straight downwind days).
  - The test is a hypothesis, not a claim to prove: alignment of the route with the wind against |W|, in plain, hill, Alps
    and Pyrenees, compared at the same |W| (the Alps have weaker winds). Prediction if the wind sets lowland routes: the
    alignment grows with |W| in lowland and stays weaker in the mountains at equal |W|. Caveat: in the mountains thermals
    are anchored to the slopes, so the climb drift may understate the wind there (glide circle as the check).
    Pyrenees to add to the wind sample.
  - Full run 2026-12-07 (`wind_alignment.py`, `out/wind/full/alignment.json`): the whole-window displacement is
    circular (it holds the drift in climbs: plain 0.66 at 1-2 m/s, air frame -0.03). The result rests on the glides in the
    air frame (`curves_glide_air`): plain 0.58 / 0.76 / 0.84 at 3-4 / 4-6 / 6+ m/s, hill 0.40 / 0.69 / 0.82, Pyrenees
    0.33 / 0.42, Alps 0.26 / 0.22 (flat); below 2 m/s ~0 everywhere. Lowland - mountain at equal |W|: +0.25 [0.22, 0.29]
    at 3-4, +0.42 [0.36, 0.47] at 4-6 m/s (`difference_glide_air`). Null not 0 at strong wind in lowland (0.16-0.26:
    prevailing winds and routes), still far below.
- Fixed cohorts of L (2026-12-07, `cohort_memory.py`): the slow decay survives within every plain and hill cohort
  (beta 0.03-0.09 plain, 0.08-0.19 hill), the level of C grows with L in all populations (selection), the plain exponential
  ell grows with L (no memory length). Lowland: alpha* -> 1 - beta/2 within the flights, no random-walk asymptote; the
  exponential `sim` of asymptotic.py is not used for lowland. Exponential and power tie on the short plain cohorts (rms
  0.015 against 0.02): the claim is "slow, scale-free over the flight", not a power law.
- Next: the two reports (skill lab-report), figures from `compare.py` and `cohort_memory.py`.

## Order of the runs (all through `common/memguard.sh`)

1. `lowland` mode of `selection.py`, cache base parameter, `--subset` in the aggregators, tests; one `--sample` measured
   with `/usr/bin/time -l`.
2. Label check on a sample of coast flights and of the ridge plain sites (share of time near takeoff in each state, a quick figure).
3. `run_objects` + `openings` on the ~15.7k flights; `aggregate` per population, per region, and for `alps`, `pyrenees`.
4. `durations/phases` + `fit`.
5. Side by side: model (`run_model`, `autocorr`, `asymptotic`, `run_other`, `aggregate_other`, `synthetic_zeta`) and group
   (plain, hill).
6. `model/turnback_facts.py` for sec:below.
7. Wind: estimator module + tests, agreement of the two estimates, then the Part II questions.
8. `lowland/compare.py` (overlays of alpha*(tau), H, duration laws, ell, crossover), then the two reports (skill lab-report).
