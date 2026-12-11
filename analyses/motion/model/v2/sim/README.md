Status: step 2a run on the full HM open population, 2026-12-11 (started 2026-12-11; xc-lab uncommitted; xc-dynamics 057283c, not used).

# Step 2a: does the measured local axis pull make walkers follow the axis lines?

Question: a heading walker with the measured pull toward the terrain axis, run on the real axis field of France (sigma_i 3 km) from the real starts of the 16,349 HM open flights, has what axis correlation
length l_n along its route? Data: 28.9 km [27.2, 31.1]; random straight lines from the same starts: 11.4 km (item 6 of `heading/inputs.py`).

Result (`out/step2a/axis_test.json`, 100 bootstrap draws over flights, 95% band):
- l_n of the walkers: A full 18.9 km [18.2, 19.6]; B no lock 18.5 [17.5, 19.2]; C lock x2 19.7 [18.9, 20.5]; D lock x4 20.4 [19.6, 21.1]; E streamlines 17.1 [16.8, 17.4]; straight null 11.5 [11.4, 11.6]; data 28.9 [27.2, 31.1].
- Order S = <cos 2 psi> by coherence bin (0-0.2, 0.2-0.4, 0.4-0.6, 0.6-1): A 0.11, 0.18, 0.28, 0.37 against data 0.15, 0.23, 0.40, 0.55 (B 0.03, 0.02, 0.04, 0.09; C 0.20, 0.32, 0.47, 0.59; D 0.34, 0.54, 0.72, 0.81; E 0.99-1.00).
- lambda = 0.0225 turn-backs per km (19,178 in 851,547 km); a_g per wind class 0-2, 2-4, 4-99 m/s = 0.062, 0.105, 0.167 per km.

## Step 2a-bis: tortuosity or guidance? (ground distance)
- Real routes of the 16,349 flights saved every 500 m of arc (`routes.npz` next to `starts.npz`); their l_n is 28.9 km [28.2, 29.9] (flight bootstrap), as inputs.json.
- C against the ground distance r (all LAGS6 pairs pooled, bins 0-1, 1-2, 2-3, 3-4, 4-6, 6-8, 8-12, 12-16, 16-24, 24-32, 32-48 km; the 3-4 bin is added to the list of the brief), 1/e crossing r_n: data 19.5 km [19.1, 19.9]; straight null 12.1 [11.9, 12.2]; A 12.4 [12.1, 12.8]; B 12.3 [11.9, 12.6]; E 16.3 [16.1, 16.6].
- R(u)/u (mean chord per arc) at u = 4, 12, 24 km: data 0.87, 0.80, 0.76; A 0.93, 0.83, 0.72; B 0.93, 0.83, 0.72; E 0.99, 0.95, 0.89; straight line 1. R(20 km)/20: data 0.769, A 0.744, B 0.743, E 0.904.
- Numbers in `out/step2a/axis_test.json` (key `ground`), figure `a2_ground_distance.png/.pdf`.

## Files
| File | What |
|---|---|
| `axis_test.py` | `--stage starts` (per flight start, L, theta0, wind, turn-backs; cache `/Volumes/SSD_DATA/xc-lab/model_v2/sim_starts_HM_open/`, with `PARAMETERS.md`); `--stage walk` (walkers A-E, null, measures, JSON); `--stage figure` |
| `test_axis_test.py` | goal-only and lock-only orders against I1/I0, streamline walker, 1/e crossing, jump kernel, pair sums against `inputs.axis_sums`, starts table |
| `out/step2a/` (git-ignored) | `axis_test.json`, `a1_axis_correlation.png/.pdf`, `axis_test_small.json` (500-flight pilot) |

## Model run
- Euler in arc length, 25 m: d theta = - a_g sin(theta - theta_g) dl - A_n(c(x)) sin 2(theta - phi(x)) dl + sqrt(2 D dl) xi, jumps at rate lambda per km of angle pi + U(-30, 30) deg.
- D = 0.0438 per km (item 1, open HM, all); A_n = 0.0258, 0.0435, 0.0696, 0.0805 per km for c in 0-0.2, 0.2-0.4, 0.4-0.6, 0.6-1 (item 2, `a_n_c`); A_n = 0 where the field is NaN.
- Goal: with climbs behind the wind and |w| >= 2 m/s, theta_g ~ von Mises(downwind direction, kappa_g of the class 2-4 or 4-99: 1.81, 2.68); otherwise uniform. Pull a_g = kappa' (D + lambda (1 - <cos>_K)) with
  I1/I0(kappa') = cos_goal of the class of |w| (flights without wind: class 0-2), <cos>_K = -0.955.
- theta(0) = chord heading of the first 500 m of the real route; a walker stops at floor(L/500 m) x 500 m of arc and is sampled every 500 m (as `axis_sums`).
- C(u) = <cos 2 (phi(s) - phi(s + u))> pooled over pairs at `LAGS6`, l_n = first 1/e crossing; the straight null is 4 random directions per flight, as in `axis_sums`.
- Extra, not asked for: straight lines along theta0 (the start direction alone) give l_n = 12.5 km [12.1, 12.8] (`null_theta0` in the JSON, not in the figure).

## Rebuild
    common/memguard.sh 5 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.axis_test --stage starts
    common/memguard.sh 10 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.axis_test --stage walk
    common/memguard.sh 3 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.axis_test --stage figure

## Step 2b: attraction in x toward guide lines (`guide.py`, `test_guide.py`, `out/step2b/`)
- Guide field: topographic position index psi_sigma = z - G_sigma * z of the 200 m DEM, sigma 1, 2, 4 km, with its gradient: `/Volumes/SSD_DATA/xc-lab/model_v2/tpi_dem200_s<sigma>/` (`PARAMETERS.md`).
- Which line: mean psi along the real routes against the straight null, excess in null standard deviations: sigma 1 km +0.687, 2 km +0.684, 4 km +0.623. Crests (+), sigma = 1 km (1 and 2 km are tied). Data mean 91.5 m [90.8, 92.3] (percentiles 10/50/90: -121, 89, 316 m), null 1.7 m (-147, -8, 175 m), null std 131 m. g_med = 0.106 m/m.
- Walker F = A + guide term (`heading_step`, public): d theta gets - b min(|g_perp| / g_med, 3) sin(theta - arg g_perp) dl; b = 0 is the 2a walker exactly (checked: r_n 12.4, l_n 18.9).
- Scan b over 0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2 (1.6 and 3.2 added: the data mean psi is not reached up to 0.8) with lock x1 and x2. Mean psi along the walks equals the data's at b = 1.27 (lock x1) and 1.17 (lock x2); r_n, l_n are the test (`out/step2b/guide.json`, figure `b1_guide.png/.pdf`).

## Step 2b-bis: tilted lock (`guide.py --stage guidance`, `out/step2b/guide2.json`, `b2_guidance.png/.pdf`)
- `heading_step` (form "tilt", default): the lock aims at the axis branch t (phi or phi + pi, nearer to theta) tilted toward the crest, theta* = arg(t + k min(|g_perp| / g_med, 3) u_perp), term - m A_n(c) sin(theta - theta*) dl; form "pull" is the step-2b walker. With k = 0 the term is - m A_n sin(theta - t), whose small-angle stiffness is half that of - A_n sin 2 (theta - phi).
- Grid m in 1, 1.5, 2, 3 by k in 0, 0.25, 0.5, 1, 2, 4; calibration: minimize sum over the 4 bins of (dS / 0.02)^2 + (dPsi / 5 m)^2, linear interpolation between grid points.
- Result: optimum m = 3 (edge of the grid), k = 1.23, misfit 234 (rerun 235), almost all of it in psi: mean psi 16.7 m against 91.5 m; S 0.164, 0.268, 0.394, 0.500 against 0.153, 0.228, 0.398, 0.551. r_n 12.9 km [12.6, 13.2], l_n 20.6, R(u)/u at 4, 12, 24 km 0.93, 0.82, 0.71 (data 19.5, 28.9, 0.87, 0.80, 0.76). The tilt does not make the walkers follow the crests: psi stays below 17 m on the whole grid.

## Step 2b-ter: drift of the position toward the crest (`guide.py --stage drift`, `out/step2b/guide3.json`, `b3_drift.png/.pdf`)
- Walker A heading (lock multiplier m, plain sin 2 form) plus a position drift: dx = dl [e(theta) + u0 min(|g_perp| / g_med, 3) u_perp]; arc length is the path length of the actual positions, phi sampled every 500 m of it (`position_step`, `walk_drift`, `heading_step` form "drift").
- Grid sigma 1, 2 km x m 1, 1.5, 2 x u0 0, 0.05, 0.1, 0.2, 0.4, 0.8; per sigma minimize sum_bins (dS / 0.02)^2 + (dPsi_sigma / 5 m)^2 (linear interpolation), rerun at the optimum.
- sigma 1 km: m 1.0, u0 0.30, misfit 50 (rerun); psi 69.9 m against 91.5; S 0.214, 0.307, 0.420, 0.509 against 0.153, 0.228, 0.398, 0.551; r_n 13.3 km [13.0, 13.6]; l_n 22.5; R(u)/u at 4, 12, 24 km 0.91, 0.79, 0.68.
- sigma 2 km: m 1.0, u0 0.345, misfit 63; psi 123.4 m against 146.4; S 0.226, 0.321, 0.447, 0.543; r_n 13.6 [13.2, 14.0]; l_n 23.8; R(u)/u 0.91, 0.79, 0.67.
- Neither optimum reaches the data mean psi within 10 m (short by 22 and 23 m). Matching psi alone needs u0 about 0.4 (psi 94-97 m at sigma 1 km), where r_n is 14.0-14.2 km and R(24)/24 0.65-0.67.

## Step 2b-quater: large-scale axis (`guide.py --stage axis12 / large / figure4`, `out/step2b/guide4.json`, `b4_large_axis.png/.pdf`)
- Axis field at sigma_i 12 km built (`/Volumes/SSD_DATA/xc-lab/model_v2/terrain_axis_dem200_sd400_si12`). Walkers steer on the 6 or 12 km field (E: streamlines; L: walker A, lock with phi, c of that field, A_n by its coherence bin, x1, x2, x4); every measure on the 3 km field and Psi_1km.
- r_n (km) of E6, E12: 12.7, 10.7; of L6 x1, x2, x4: 12.6, 13.1, 13.8; of L12 x1, x2, x4: 12.5, 13.0, 13.3 (data 19.5, straight null 12.1, A 12.4). Mean Psi 5-7 m in every run (data 91.5). Best by r_n: L6x4, with S top bin 0.76 against 0.55.

## Step 2d: the axis of real traffic (`traffic.py`, `test_traffic.py`, `out/step2d/traffic.json`, `d1_traffic.png/.pdf`)
- Split by the year of the flight date (`date` in `flights.parquet` of the relief80 cache): odd years build, even years test. Open HM flights: 16,349 (8,259 odd, 8,090 even); all HM flights with a year 94,855, of which 47,545 (odd, with a departure) build the field.
- Traffic axis field (build set, route after the departure, 6.19M steps, 3.14M km): 500 m grid over the DEM extent, sums of w e^(2 i theta) smoothed at sigma_t 2 and 4 km, NaN below 5 steps in the support; `/Volumes/SSD_DATA/xc-lab/model_v2/traffic_axis_HM_odd_s2` and `_s4` (`PARAMETERS.md`), class `TrafficField` (`at(x, y)`). `guide.heading_step` form "traffic" locks on it.
- Lock, measured on the test open HM glide steps far from turn-backs: kappa_T per c_T bin 0.28, 0.67, 1.18, 1.71 (sigma_t 2 km), 0.29, 0.75, 1.21, 1.66 (4 km); A_T = 2 D kappa_T = 0.024, 0.059, 0.103, 0.150 (2 km), 0.026, 0.066, 0.106, 0.145 (4 km).
- At multiplier 1 the walkers under-shoot S_T (as for the terrain): 0.11, 0.26, 0.43, 0.57 against 0.14, 0.33, 0.55, 0.76 in the test data (2 km); the multiplier matching S_T (calibrated on S_T only) is 1.52 (2 km) and 1.38 (4 km).
- Test routes (8,090), terrain 3 km field: data r_n 20.1 km [19.5, 20.8], l_n 30.8; straight null r_n 12.3; A 12.9; T x1 13.9 (2 km), 13.8 (4 km); T matched 14.3 (2 km), 14.2 (4 km). Parameters D, kappa_g, lambda are the all-years values of step 1b (not split).

### Step 2d-bis: corridor drift (`traffic.py --stage corridor`, `out/step2d/corridor.json`, `d2_corridor.png/.pdf`)
- Walker T matched (sigma_t 2 km, multiplier 1.52) plus the position drift of 2b-ter toward the traffic density: g = grad log(rho_T + 1) of the build-set field (`logrho.npy`, `lgx.npy`, `lgy.npy` added to the field folders; `TrafficField.lrho`, `.lgrad`), g_perp across phi_T, g_med = 1.13e-4 per m (median along the test routes); `guide.position_step` / `heading_step` form "corridor".
- u0 calibrated on the mean log(rho_T + 1) along the routes (test data 9.35; straight null 5.84; A 7.39; T 7.72): u0 = 1.31 (scan 0, 0.1, 0.2, 0.4, 0.8, 1.6 gives 7.72, 8.44, 8.94, 9.28, 9.33, 9.36).
- At u0 = 1.31: r_n 22.8 km [22.1, 23.7] against 20.1 [19.5, 20.8] (test data), l_n above 40 km (data 30.8), R(u)/u at 4, 12, 24 km 0.87, 0.75, 0.64 (data 0.87, 0.80, 0.76), mean Psi 69.5 m (data 92.4), S_T top bin 0.86 (0.76), farthest distance median / p90 21.3 / 51.2 km (22.3 / 67.6).

## Step 2d-ter: joint calibration of lock, drift and goal (`traffic.py --stage joint / figure3`, `out/step2d/joint.json`, `chosen_heading.json`, `d3_joint.png/.pdf`)

Three parameters, each matched to one statistic computed identically on walkers and on TEST routes (even years): lock multiplier m on 2Dκ_T to S_T per c_T bin, corridor drift u0 to mean log(ρ_T+1), goal multiplier g on a_g to the held-out goal cosine (routes >= 20 km, goal = chord of first half, length-weighted cos of second-half steps). Grid m {0.75, 1, 1.52} x u0 {0.2, 0.4, 0.8, 1.6} x g {1, 2, 4}; misfit = sum (dS_T/0.02)^2 + (dlog rho/0.05)^2 + (dcos_goal/0.02)^2.

Targets on test data: S_T = 0.14, 0.33, 0.55, 0.76; mean log(ρ_T+1) 9.35; goal cos 0.39 (0-2 m/s 0.34, 2-4 0.50, 4-99 0.72).

Result: grid optimum m 0.75, u0 0.4, g 4 (misfit 143, on the grid edge in m and g); interpolated m 0.75, u0 0.354, g 4 (rerun misfit 122). Chosen set in `chosen_heading.json` (form "corridor").

| | r_n km | R(4/12/24)/u | mean Psi m | far median/p90 km | goal cos |
|---|---|---|---|---|---|
| test data | 20.1 [19.5,20.8] | 0.87/0.80/0.76 | 92 | 22.3/67.6 | 0.39 |
| T (lock only) | 13.8 | 0.93/0.83/0.72 | 8 | 24.3/57.5 | 0.23 |
| corridor u0 1.31 | 22.1 | 0.87/0.76/0.64 | 70 | 21.5/51.4 | 0.13 |
| optimum | 17.5 [16.7,18.5] | 0.86/0.70/0.60 | 34 | 20.7/58.3 | 0.34 |

Not reached: S_T at the optimum 0.27/0.46/0.64/0.76 (low bins too high), goal cos 0.34 vs 0.39, and R(u)/u, r_n and far p90 stay below the data. The grid does not bracket the optimum (edge in m and g); not extended.
