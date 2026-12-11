# Independent recomputation of new motion-paper headline numbers (2026-12-10)

Scripts: /private/tmp/claude-501/s/577265401111/scratchpad/recompute/ (t1.py thermal, t2a.py + t2b.py air ratio and calm ratio, t4.py alpha*). Point estimates only.
Own computation in every case; only data loaders / cached per-flight tables of the paper were used.

| # | Quantity | Mine | Paper | Rel. diff | Verdict |
|---|---|---|---|---|---|
| 1a | ThermalReuseDataHM (own500, matched, HM, dep3km) | 17.32% (80928 return climbs, 15669 turn-backs) | 17.3% | 0.1% | ok |
| 1b | ThermalReuseCorridorNullHM (shift 2-10 km, reflect, 20 shifts) | 10.75% | 10.8% (10.78) | 0.3% | ok (MC noise, own RNG) |
| 1c | LL (25 turn-backs, 151 climbs): data / null | 6.6% / 5.9% | 6.6% / 6.5% | 0% / 10% | n=25, MC noise only |
| 2 | AirCalRatioHM (HM/LL air-frame rate, calibrated k*) | 1.2346 (rates 3.105 / 2.515) | 1.23 | 0.4% | ok |
| 3 | Calm-day (0-2 m/s) ground rate ratio HM/LL, open 40-80 km | 2.654 (2.692 / 1.014 per 100 km) | 2.7 (JSON 2.6542) | 0.0% | ok |
| 4a | alpha*(9350 s), all flights, HM | 0.3349 | 0.335 | 0.0% | ok |
| 4b | alpha*(9350 s), all flights, LL | 0.9755 | 0.975 | 0.0% | ok |
| 4c | (extra) LM | 0.6556 | not compared | | |

## What was independent
1. Thermal reuse: from cached climb positions (arc, x, y) and the coarse routes of the dep3km chunks, I recomputed per turn-back the before/after climb sets (20 km spans), the share of return climbs within 500 m of an own outward climb, and the corridor-keeping null (every outward climb moved along the route by sign random x U[2,10] km, folded at the window ends, 20 draws). The per-turn-back n_before / n_after and the own500 hits match the cache row by row (0 mismatches over 15669 HM + 1245 LM + 25 LL rows). Not independent: the "matched" row mask (same-day and other-day corridor pools >= n_before) was taken from the cached columns, and the climb detection itself (phases) is taken as given.
2. Air ratio: I rewrote the whole air-frame pipeline (500 m Lagrangian coarse graining, 3 km chord / 120 deg detector with 3 km merge, wind subtraction with window = floor((t+shift)/3600), fallback = flight mean vector, wind scaled by k* of the terrain, count at or after t_dep, route length after t_dep) and ran it on the raw cleaned fixes of all 10808 cohort flights: n_after_c equal to the cache on 100% of flights, L_after_c identical. Rates 2.515 / 2.457 / 3.105 per 100 km (LL / LM / HM). Not independent: cohort membership (open, 40-80 km, wind estimate), t_dep, wind windows, shift and the k* values (taken from deciding_wind_calibration.json, 0.8991 etc.); k* itself was NOT reproduced.
3. Calm ratio: from the cached per-flight ground counts and lengths, classes from my own median |W| of the climb-wind windows (n_climbs >= 2): HM 2.692, LL 1.014 per 100 km, ratio 2.654. Only 85 LL flights in the calm class (band 1.24-8.5 in the paper).
4. alpha*: from the cached per-piece MSD sums (sum2 / n of the flight object, 635 chunks, 282650 pieces), I implemented the chain of the Methods (entry T >= tau/0.8, pieces with >= 1 glide, first-lag mean, step ratio on the pieces of the next lag, stop before the first lag with < 100 flights) and the half local slope on |log10 tau - log10 tau_k| <= 0.25 (3 nearest lags if fewer). Not independent: the per-piece MSD sums themselves (sums.py) were not recomputed from fixes.

## Observations
- No implementation error found in the four numbers.
- LL thermal null (6.5 vs my 5.9) differs by 10% but rests on 25 turn-backs; the paper's own band for it is 0.0-12.9%.
- The ground rate of open 40-80 km flights over all wind classes is very different between terrains (LL 0.15, LM 0.98, HM 2.46 per 100 km), i.e. the HM/LL ground ratio over all days is about 16, driven by LL falling with wind (calm 1.01 to >4 m/s 0.06); this is why the calm-day ratio (2.7) is the quoted one. The calibrated air-frame ratio (1.23) is also computed on the same flights, so it carries the same wind-class mix (HM 4916 flights vs LL 3393).
