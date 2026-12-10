# Independent recompute of three groups-paper numbers (point estimates)

Scripts: /private/tmp/claude-501/s/577265401111/scratchpad/recompute_groups/{lib,part1,part2,part3}.py. All runs through memguard 2 GB (peak RSS 0.5-0.9 GB). Frozen values read from analyses/motion/group/out/freeze/*.json (three-factor freeze).

## What is independent and what is shared
Own code: past-only label from the pair intervals (covered / touched, merge_asof + running max of interval ends; checked against a brute-force "any interval" test on 400 random windows per D: 0 mismatches), elapsed time, hour, distance from take-off, past straightness from the coarse route, joint bins and weights (n_G,k / n_A,k, support bins, bin edges at the paired G windows), pairing, the chained MSD (every window reaches every lag kept, so it reduces to the weighted mean MSD at each lag), alpha* as half the OLS slope on lags within +-0.25 decade (3 nearest if fewer), the gap at the key lag.
Shared with the pipeline (not tested here): the cached per-window sums (sum2_flight, per-window MSD = sum2 / (L+1-lag)), the window start points and old stretch label (cache column 0), flight table / terrain loaders, intervals_raw.parquet, the design-1 plan.npz (random window positions), and for part 3 the candidates.npz (start points with `remain`).

## (1) Past-only gap G_D - A_D, high mountains, L = 2000 s (key lag 1500 s), flight object, weighted
| D | mine | paper (JSON) | rel. diff |
|---|---|---|---|
| 20 min (the asked cell; macro 0.008) | 0.00846 | 0.008445 | +0.2% |
| 10 min | 0.00604 | 0.005999 | +0.7% |
| 38.1 min | 0.00722 | 0.007345 | -1.7% |
Counts (D = 20): paired flights 17,767 vs 17,777; paired G / A windows 174,096 / 217,723 vs 174,594 / 217,952; G / A windows before pairing 353,450 / 225,614 vs 354,893 / 225,455. The 0.1-0.4% count differences (windows with NaN hour/distance/straightness or a boundary in the contact test at integer seconds) do not move the gap. Unweighted gap (mine): 0.0135 vs the JSON's 0.0134 (flight/raw). Within 5%: no discrepancy.

## (2) Design 1 (windows kept inside their stretch, "1/6 of the relief contrast"), high mountains, L = 2000 s, paired, A weighted on position deciles of G
Mine 0.02218 (alpha_G 0.8729, alpha_A weighted 0.8507; unweighted gap 0.0331), paper 0.022178: relative difference 0.0%. Counts identical: 19,774 paired flights, 26,598 G and 30,235 A windows; position decile edges identical to the 5th decimal. 0.022 / 0.134 = 0.165, i.e. 1/6. Within 5%: no discrepancy.

## (3) Share of start points dropped by the survival rule (remain < L), high mountains, L = 2000 s
| label | mine | paper (S2 / dropped JSON) |
|---|---|---|
| alone, stretch label (design 2) | 23.13% (178,397 / 771,445) | 23.1% |
| alone, past 38.1 min | 32.44% (39,451 / 121,606) | 32.4% |
| alone, past 20 min | 31.04% (62,377 / 200,954) | 31.0% |
| alone, past 10 min | 29.97% (84,574 / 282,203) | 30.0% |
| group, past 38.1 / 20 / 10 min; stretch | 17.01 / 15.58 / 14.89; 14.54% | 17.0 / 15.6 / 14.9; 14.5% |
All within 0.1 percentage point (denominators differ by under 0.1% from the JSON: 121,512; 200,842; 282,028). Within 5%: no discrepancy. Caveat: the dropped / kept split comes from the cached `remain` of the candidates file, so it tests the label, the filters and the counting, not the candidate generation.

## Verdict
No implementation error found in the past-only label, the weights, the chained alpha* or the two cells' counts. The gap that the abstract calls "small and positive" is 0.006-0.008 at L = 2000 s in my recompute as in the paper.
