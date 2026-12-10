# Bootstrap audit: one uncertainty method for the three papers

Population relief80, departure cut dep3km, 200 draws per bootstrap, 90% bands. Code `bootstrap_audit.py`, tests `test_bootstrap_audit.py`,
numbers `out/bootstrap_audit.json`. Each cell is the width of the band the scheme quotes (percentile 5-95 for one-way and pigeonhole, normal for CGM).

| scheme | alpha* HM open 9350 s (0.842) | rate HM open (2.25) | rate LL open (0.119) | G-A peak HM 1230 s (0.026) |
|---|---|---|---|---|
| a flights | 0.0118 | 0.073 | 0.017 | 0.0031 |
| b pilots | 0.0133 | 0.115 | 0.030 | 0.0041 |
| c calendar days | 0.0192 | 0.110 | 0.023 | 0.0052 |
| d site-days | 0.0152 | 0.091 | 0.016 | 0.0042 |
| **e pilot x day, pigeonhole** | **0.0253** | 0.166 | 0.037 | **0.0069** |
| f pilot x site-day, pigeonhole | 0.0220 | **0.168** | **0.039** | 0.0066 |
| g CGM pilot x site-day | 0.0175 | 0.133 | 0.029 | 0.0043 |
| g0 CGM pilot x day | 0.0189 | 0.153 | 0.031 | 0.0049 |
| g2 CGM pilot x block (decomposition/twoway.py as run) | 0.0171 | 0.133 | 0.034 | 0.0053 |
| h pilot x day x site, product of three | 0.0406 | 0.414 | 0.071 | 0.0115 |

## Who uses what (inventory)
- **CGM pilot x block, normal band** (`decomposition/twoway.py`; block = group-run block joined with site-days, `aggregate.fill_blocks`; 1000 draws, 200 in group/ and paper/clock.py, departure.py): `decomposition/aggregate.py`
  (alpha*, topology/clock terms, H, zeta), `paper/opening_alpha.py`, `relief80dep_opening.py` stage alpha, `relief80dep_compare.py`, `clock.py`, `departure.py` (search fates, KM medians),
  all of `group/` (alpha, memory, durations, clock_sag, matched, equal_windows, model, summary_sag). Numbers: alpha* tables and 0.842 [0.834, 0.851], topology 90% of -ln alpha*, G-A peak, C(u) of S/A/G.
- **Pigeonhole pilot x calendar day, percentile band** (`unified/relief80_common.TwoWay`; a flight without date is its own day; copies in `relief80_outcome.two_way`, `relief80_legs.draw_weights`):
  turn-back rates (`opening.py`, `relief80dep_opening.py`, `departure.py`), come-back, thermals, same pilots, null, wind, first passage, legs/C(u), selection tests. Numbers: rate 2.25 [2.17, 2.34] HM, 0.119 LL, regime map inputs.
- **One-way** (pilots only: `unified/run_turnbacks.boot_band`; flights: `decomposition/flights.py`, `relief80_common.boot_rate_flights`, `paper/cohort.py`; walks: `selection_tests.boot_c`).
- Clusters: pilot, calendar day (pigeonhole) or block (CGM); nobody uses site-day alone. Blocks nest in days (group episodes and site-days are within one day).

## Findings
- Same data, same statistic: the CGM band is 0.62-0.80 of the pigeonhole band (g/e), 0.68-0.91 with the decomposition's own blocks (g2/e), 0.71-0.92 with calendar days (g0/e). The headline CGM width of alpha* (0.0170, 1000 draws) matches g2 (0.0171).
- Pigeonhole pilot x day (e) is the widest reasonable scheme (f is within 5% of it). Cluster definition matters less than the combination rule: CGM day vs site-day vs block changes widths by <= 25%, pigeonhole vs CGM by 8-60%.
- Scheme h is not a candidate: a site-day lies in both the day and the site draw, so the dependence is counted twice (2-4 times the others).
- Percentile and normal bands of e agree within 4% on all four numbers (ratio 0.96-1.04); the skew of the rates is small at these sizes.
- The pigeonhole bootstrap is known to be conservative (Owen 2007); not checked here against a simulation, so read e as an upper-side band.

## Recommendation
Use **pilot x calendar-day pigeonhole** (e) everywhere: weights a_pilot * b_day, one set of draws, 1000 draws in final runs, **percentile 5-95 band**. Reasons: it is the only candidate that is
never more than 20% narrower than the widest reasonable one (worst ratio 0.95; f 0.87; CGM 0.62-0.71; one-way 0.42-0.59); it needs only pilot and date (no catalogue sites, no group blocks), and one set of draws gives
the percentile band of any derived number (differences, ratios, peaks, curves), which the stacked CGM draws cannot (CGM is a variance, quoted only as a normal band). The group blocks are inside days.
Cost: alpha*, group and clock bands (now CGM) widen by 1.1-1.5x; G-A peak 0.0262 [0.0225, 0.0295] still excludes 0 by 7 half-widths. Alternative if calibrated rather than conservative bands are wanted: CGM pilot x day (g0, 0.71-0.95 of e).
