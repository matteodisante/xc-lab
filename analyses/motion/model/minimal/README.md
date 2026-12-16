# Minimal walk for alpha*(tau)

Status: first run done 2026-12-16 (started 2026-12-16, last updated 2026-12-16). Lab code, not reviewed. xc-dynamics commit: not used (imports lab code only).

**Question.** What is the fewest set of ingredients (clock, geometry, way home, wind) that reproduces the measured alpha*(tau) of soaring flights in six cells: three reliefs
(lowland, low mountains, high mountains) x {all flights, open flights}? Scored on tau >= 300 s (intermediate and asymptotic regimes); 10 s - 300 s is secondary
(there is no circling in the model, so the short-lag bump is not expected).

**Answer.** See `out/minimal/minimal.json` (`rungs.<rung>.cells.<terrain>/<all|open>.vs_data`) and `out/minimal/minimal_alpha.{pdf,png}`. The numbers of the run are in the lab logbook.

## Model (1 s steps, per terrain)

1. Clock: glides and breaks alternate (start in a glide), durations by inverse cdf of the measured quantile tables.
2. Glide: speed v_g along theta, d theta = sqrt(2 D ds) xi (ds in km).
3. Break: a straight chord at the break net speed v_b along theta (no circling), theta unchanged.
4. Turn-backs: in glides, rate lambda per km, theta -> theta + pi.
5. Way home from t_turn: glides head to the take-off (bearing + the same noise), no turn-backs; the flight ends when its distance falls to rho * d_max, else at T. (t_turn / T, rho)
   drawn jointly from the terrain's real flights (M3d, main), or the flight's own (M3); a draw with rho >= 0.8 has no home phase.
6. Wind (W): constant drift = the flight's mean wind added to every second, with the AIR speeds. Bias (b): heading pulled toward downwind,
   d delta = -(sin delta / l_b) ds + sqrt(2 D ds) xi, theta = phi_W + delta, von Mises kappa = 1 / (D l_b) = kappa(m), m = measured glide mean cosine with the downwind.

Rungs: M0 clock + straight glides | M1 + D | M2 + lambda | M2+W | M2+W+b | M3d (M2 + home) | M3d+W+b | M3+W+b. Same flights, seeds (SeedSequence([20261211, flight id])) and random stream.

## Inputs

| input | per terrain | source |
|---|---|---|
| glide / break duration tables | quantiles (20001 points) | `../out/icrw_open` cache `clock_tables.npz` (`clock_fit.py`) |
| v_g, v_b (ground, air), m | measured on 500 real flights per terrain, 1 s pieces after the departure; v_b = sum chord / sum duration of interior breaks >= 60 s; air = ground minus the flight's mean wind | `minimal.py --stage measure` -> `measured.json` (v_b cross-check: `../out/freeze/break_speed.json`, `v_ground_mean`, `v_s_mean_air`) |
| m (glide mean cosine with downwind) | 0.685 / 0.415 / 0.166 (LL / LM / HM) | `../out/icrw_open/diag_air.json` `terrains.<code>.all.data.glide_cos_downwind_timeweighted` |
| t_turn, rho of every real flight | farthest point of the coarse route, chord / dmax | coarse-route cache (`rc.chunk_files()`), `route_table.npz` |
| mean wind per flight | `ladder.population()["wind"]` (fx, fy; donor wind for flights without one) | `ladder.py` |
| D, lambda (per family) | calibrated input to input on the open simulated flights: C(3 km) and detected turn-back rate per 100 km after the departure, ground frame | targets `../out/icrw_open/icrw_open.json` `C_u.<code>.data_g.at_km['3']`, `terrains.<code>.rates.ground.data.value`; result `calibration.json` |
| data alpha*(tau) and bands | six cells | `../../decomposition/out/relief80dep3km_freeze/{lowland,low,high}/decomposition.json` and `/Volumes/SSD_DATA/xc-lab/motion/relief80_extra/opening_decomposition_dep3km_freeze/<terrain>_open.json`, `chain.alpha.flight` |
| data way out / way back (HM falsifier) | alpha* at 9350 s, trimmed 10 km | `../../paper/out/freeze/relief80dep_out_back_turns.json` |

Calibration families: A no wind (M1, M2, M3d; calibrated on M3d), B wind (M2+W; on it), C wind + bias (M2+W+b, M3d+W+b, M3+W+b; on M3d+W+b). 4 x 4 grid (D, lambda) then least squares.
Nothing is fitted to alpha*.

## Rebuild

```
export MOTION_POPULATION=relief80 PYTHONPATH=.
common/memguard.sh 8 .venv/bin/python -m analyses.motion.model.minimal.minimal --stage measure --workers 5     # 1 min
common/memguard.sh 8 .venv/bin/python -m analyses.motion.model.minimal.minimal --stage calibrate --workers 7   # 8 min
common/memguard.sh 8 .venv/bin/python -m analyses.motion.model.minimal.minimal --stage sim --workers 7         # 5 min, 25,241 flights x 8 rungs
common/memguard.sh 4 .venv/bin/python -m analyses.motion.model.minimal.minimal --stage analysis
common/memguard.sh 3 .venv/bin/python -m analyses.motion.model.minimal.minimal --stage figure
common/memguard.sh 2 .venv/bin/python -m pytest analyses/motion/model/minimal/test_minimal.py
```

Cache (resumable chunks, `PARAMETERS.md`): `/Volumes/SSD_DATA/xc-lab/motion/model_minimal_dep3km_relief80_f20_seed20261216/` (SSD_DISANTE was full).

## Caveats

- Sim bands: none drawn (a 20% subsample of the real flights; the lag chain stops where fewer than 20 flights remain).
- No circling: the 10-300 s bump of the data (0.91 -> 0.95) is not reproduced; the model starts at 0.99.
- Wind: the downwind direction is the flight's mean wind, the measured m uses the window wind of each moment.

## Round 2 (`minimal_k.py`, `test_minimal_k.py`, 2026-12-16)

Heading = course + bounded wiggle (theta = phi + delta, von Mises kappa, relaxation length l_d); course constant except turn-backs (lambda per km); initial course = wind direction + beta
(pools of `icrw_open.py`, the flight itself excluded); wind drift with air speeds; way home (joint draw, rho < 0.8) ends in a loiter (position fixed until T). Rungs K0 (no home), K1 (main),
K1-W, K1-beta, K1-tb, K1-end, K1-hs (diagnostic: straight home). (kappa, l_d, lambda) per terrain calibrated on C(1 km), C(10 km) and the ground turn-back rate of the open flights, no home
(`calibration_k.json`; K1-W has its own set without wind, K1-tb its own with lambda = 0). Rebuild: `--stage calibrate`, `--stage sim`, `--stage analysis` (adds the K rungs to `minimal.json`),
`--stage figure --show K0,K1,K1-hs` -> `out/minimal/minimal_alpha_k.{pdf,png}`.

## Round 3 (`minimal_r3.py`, 2026-12-16)

From K1-hs: no t_turn draw. A flight draws only rho from its terrain; rho < 0.8 turns home at the first second with d (1 - rho) >= u_h (T - t), u_h = measured mean net speed of the real ways back
(`uh.json`: sum d_max (1 - rho) / sum (T - t_turn) over the real flights with rho < 0.8, coarse-route cache). K2 as above; K2-lam adds lambda_ret for the rho < 0.8 flights on the way out
(`calibration_r3.json`, target `relief80dep_out_back_turns.json` terrains.<name>.rates.way_out.excluded.per_100km). Stages: `--stage uh`, `calibrate`, `sim`, `analysis`, `figure` ->
`out/minimal/minimal_alpha_r3.{pdf,png}`; emergent t_turn / T and early arrival in `minimal.json` (`round3`, `early`).

## Round 4 (`minimal_r4.py`, 2026-12-16)

K3 = K2 without beta (phi0 uniform), with exponential glide / break durations (means of the measured tables) and one lambda; K3s = K3 calibrated on C(1 km), C(3 km), rate only (C(10), C(20) are
predictions); K3s-noW = K3s without drift (ground speeds). `--stage calibrate | sim | analysis | figure` -> `calibration_r4.json`, `out/minimal/minimal_alpha_r4.{pdf,png}`, `minimal.json` (`round4`).

## Previous model (K3, round 4)

K3 is the simplest rung that stays within 0.03 of K2 on alpha*(tau >= 300 s) in all six cells (`round4.k3_vs_k2`); K2 is slightly better only for HM all and LM all.
1 steps of 1 s; glide / break durations exponential (means mu_g, mu_b), start in a glide; glide speed v_g, break chord speed v_b along the heading; every second the position also moves by the flight's mean wind w.
2 heading theta = phi + delta; delta relaxes toward 0, d delta = -(sin delta / l_d) ds + sqrt(2 ds / (kappa l_d)) xi (ds in km, glides only, von Mises(kappa) at rest); phi uniform at the take-off.
3 turn-back: in glides, rate lambda per km, phi -> phi + pi.
4 each flight draws rho from its terrain's real flights; rho >= 0.8: open, never goes home.
5 rho < 0.8: turns home at the first second with d (1 - rho) >= u_h (T - t) (d distance to the take-off, T the flight's real duration); glides then aim straight at the take-off.
6 at d <= rho d_max (d_max so far) the walker loiters, position fixed, until T; every flight lasts T.

| per terrain (LL / LM / HM) | value | source |
|---|---|---|
| v_g air, median (m/s) | 10.11 / 10.10 / 10.07 | measured, 500 flights per terrain (`measured.json`, `--stage measure`) |
| v_b air, sum chord / sum duration of breaks >= 60 s (m/s) | 1.50 / 1.77 / 1.92 | same (cross-check `break_speed.json`: 1.72 / 1.82 / 1.85) |
| mean glide / break duration (s) | 265 / 303, 285 / 277, 307 / 229 | mean of the quantile tables (`clock_tables.npz`, `calibration_r4.json` `clock_means_s`) |
| u_h (m/s) | 2.53 / 2.71 / 3.24 | coarse-route cache, real flights with rho < 0.8 (`uh.json`) |
| rho, T, t_dep, mean wind, wind direction | the real flights' own distribution / values | `ladder.population`, `route_table.npz` |
| kappa (calibrated) | 11.78 / 2.56 / 1.53 | C(1 km), C(10 km), turn-back rate of the open flights, ground, no home (`calibration_r4.json`, family K3) |
| l_d km (calibrated) | 6.02 / 1.15 / 1.35 | same |
| lambda /km (calibrated) | 0.00118 / 0.00891 / 0.00900 | same |
| achieved C(1/3/10/20 km) | .878/.815/.809/.806, .825/.678/.593/.577, .760/.515/.387/.361 | data .911/.862/.826/.813, .831/.724/.615/.572, .758/.583/.386/.314 |
| achieved rate /100 km | 0.29 / 0.91 / 2.26 | data 0.12 / 0.96 / 2.25 |

Not reproduced:
- the 10-100 s bump of alpha* (model 0.99 at 10 s, data 0.91): there is no circling;
- LL turn-back rate (0.29 vs 0.12: with a uniform initial course the upwind flights zigzag in the ground track; K2 with beta reaches 0.12);
- HM open at 1e3-1e4 s is about 0.05 too high (0.89 vs 0.84 at 9350 s) and HM all at 14030 s is 0.13 against 0.02;
- the turn home comes too early: t_turn / T of the returned flights has median 0.33 / 0.37 / 0.47 (LL / LM / HM), data 0.59 / 0.51 / 0.53, and a narrower spread;
- the way out / way back falsifier of HM is within the band of the data only roughly (0.65 / 0.69 vs 0.67 / 0.63);
- no bands on the model curves (20% subsample, one run).

## Variant K4 (u_h home leg, not chosen)

K4 was within 0.02 of K3 on max |dalpha*| in every cell (largest difference LM open +0.0199) but it was not chosen as the final model: its home leg is a straight walk at u_h, which makes the way back too persistent in the HM falsifier (.772 vs .630 in the data) and leaves HM all at 14030 s at .231 (data .022). The final model is K4-loiter (next section). Equations of K4:
1 steps of 1 s; glide / break durations exponential (means mu_g, mu_b), start in a glide; glide speed v_g, break chord speed v_b along the heading; every second the position also moves by the flight's mean wind w (air speeds).
2 heading theta = phi + delta; d delta = -(sin delta / l_d) ds + sqrt(2 ds / (kappa l_d)) xi (ds in km, glides only), l_d = 1.25 km in every terrain; phi uniform at the take-off.
3 turn-back: in glides, rate lambda per km, phi -> phi + pi; lambda = 0 in LL.
4 each flight draws rho from its terrain's real flights; rho >= 0.8: open, never goes home.
5 rho < 0.8: at the first second with d (1 - rho) >= u_h (T - t) the walker leaves the clock and walks straight to the take-off, one step of exactly u_h per second (no drift, no clock).
6 the flight ends on arrival at d <= rho d_max, or at T; nothing is loitered.

| per terrain (LL / LM / HM) | value | source |
|---|---|---|
| v_g, v_b, mu_g, mu_b, u_h, rho, T, wind | as in the K3 table above | `measured.json`, `uh.json`, `route_table.npz` |
| kappa (calibrated) | 37.25 / 2.79 / 1.63 | C(1 km), C(10 km), turn-back rate of open flights, ground, no home (`calibration_r5.json`) |
| lambda /km (calibrated) | 0 (fixed) / 0.01158 / 0.01351 | same (LL: rate not fitted, kappa on C only) |
| achieved C(1/3/10/20 km) | .878/.823/.835/.845, .836/.694/.600/.574, .760/.523/.394/.353 | data .911/.862/.826/.813, .831/.724/.615/.572, .758/.583/.386/.314 |
| achieved rate /100 km | 0.25 / 0.95 / 2.27 | data 0.12 / 0.96 / 2.25 |

## Round 5 (`minimal_r5.py`, 2026-12-16)

Rungs: K4, K4-loiter (K3's home leg: normal speeds and drift, loiter at arrival), K4-noW (no drift, ground speeds, recalibrated: kappa 4.93 / 2.90 / 1.54, lambda 0 / 0.01722 / 0.00689), K4-nohome (every flight walks to T), K4-noflip (lambda = 0 everywhere, kappa recalibrated on C only: 37.25 / 2.37 / 1.45). Bands: 200 bootstrap resamples of the simulated flights within each terrain (open cell: the open flights of the resample), 5-95 percentile (`round5.band`, `band_half_width_9350`). Figures: `out/minimal/minimal_alpha_final.{pdf,png}` (data and K4 with bands), `out/minimal/minimal_ablation.{pdf,png}` (K4, no wind, no home).

max |dalpha*| / share of lags inside the data band / alpha*(9350 s), tau >= 300 s (data alpha*(9350): .975 / .656 / .335 all, .981 / .930 / .843 open):

| cell | K3 | K4 | K4-loiter | K4-noW | K4-nohome | K4-noflip |
|---|---|---|---|---|---|---|
| LL all | .016/.56/.981 | .021/.00/.994 | .019/.11/.993 | .015/.39/.987 | .022/.00/.998 | .021/.00/.994 |
| LL open | .015/.33/.986 | .017/.00/.998 | .016/.06/.997 | .010/.39/.991 | .017/.00/.998 | .017/.00/.998 |
| LM all | .038/.61/.685 | .047/.39/.683 | .023/.61/.648 | .089/.56/.567 | .202/.00/.858 | .175/.00/.830 |
| LM open | .009/1.00/.921 | .029/.56/.901 | .030/.72/.900 | .052/.89/.878 | .028/.56/.902 | .046/.39/.976 |
| HM all | .070/.56/.298 | .044/.56/.379 | .085/.56/.282 | .055/.56/.390 | .468/.17/.803 | .145/.33/.480 |
| HM open | .049/.39/.891 | .032/.28/.868 | .031/.28/.867 | .078/.33/.920 | .031/.33/.871 | .115/.28/.958 |

Findings:
- the home phase is the ingredient that matters: without it LM all and HM all fail (alpha*(9350) .86 and .80 against .66 and .34); open cells do not change;
- the flip (turn-backs) is needed in LM and HM: without it LM all .175, HM all .145, HM open .115; in LL it is not needed;
- the wind drift earns its place in LM all (.089 without) and HM open (.078), is neutral elsewhere; LL is insensitive to it;
- LL share inside the data band is 0 for K4 because the data band is very narrow there and K4 sits up to 0.021 above it; LM and HM bands are wider;
- K4 vs K4-loiter: same HM open and LL, K4-loiter better in LM all (.023 vs .047), worse in HM all (.085 vs .044); K4-loiter flights end early (share of flights whose walk ends before T: LL .05, LM .46, HM .80), K4 almost none (.00 / .03 / .13);
- HM all at 14030 s: K3 .127, K4 .231, K4-loiter .100, K4-noW .242 against data .022: the drop to zero beyond 3 h is not reproduced by any rung;
- HM falsifier (way out / way back alpha*(9350), data .674 / .630): K4 .626 / .772, K4-loiter .635 / .651, K3 .648 / .694, K4-noW .721 / .756; K4's way back is too persistent;
- emergent t_turn / T of the returned flights (median, quartiles; data .59 / .51 / .53): K4 .29 (.23-.36), .37 (.31-.45), .47 (.40-.58); too early in LL and LM;
- bootstrap band half-width at 9350 s (model): LL .003 / .003, LM .031 / .016, HM .014 / .010 (all / open).

Rebuild: `--stage calibrate`, `--stage sim`, `--stage analysis`, `--stage figure` of `python -m analyses.motion.model.minimal.minimal_r5` (about 4.5 min, 200 s on 7 workers, 30 s, 3 s).

## Model (final: K4-loiter)

K4-loiter is K4 (same calibration: l_d = 1.25 km, kappa and lambda below) with K3's home leg: after the turn, glides and breaks go straight toward the take-off at their normal speeds (v_g, v_b, plus the drift), and at d <= rho d_max the walker loiters, position fixed, until T. It has the same number of parameters as K4 and passes the two tests that K4 does not (HM way back .651 vs .630 in the data; HM all at 14030 s .100 vs .022).
1 steps of 1 s; glide / break durations exponential (means mu_g, mu_b), start in a glide; glide speed v_g, break chord speed v_b along the heading; every second the position also moves by the flight's mean wind w (air speeds).
2 heading theta = phi + delta; d delta = -(sin delta / l_d) ds + sqrt(2 ds / (kappa l_d)) xi (ds in km, glides only), l_d = 1.25 km; phi uniform at the take-off.
3 turn-back: in glides, rate lambda per km, phi -> phi + pi; lambda = 0 in LL.
4 each flight draws rho from its terrain's real flights; rho >= 0.8: open, never goes home.
5 rho < 0.8: at the first second with d (1 - rho) >= u_h (T - t) the heading becomes the bearing of the take-off (glides and breaks, same speeds and drift).
6 at d <= rho d_max the walker loiters until T; every flight lasts T.

Parameters (kappa, lambda, achieved C and rate as in the K4 table; v_g, v_b, mu_g, mu_b, u_h as in the K3 table): `out/minimal/minimal_final_numbers.json` holds them with the scores below.

Scores of K4-loiter and of its ablations with the same home leg (K4L-noW: no drift, ground speeds, recalibrated; K4L-noflip: lambda = 0 everywhere; K4-nohome unchanged), tau 300-9350 s: max |dalpha*| / share inside the data band / alpha*(9350):

| cell | data alpha*(9350) | K4-loiter | K4L-noW | K4L-noflip | K4-nohome |
|---|---|---|---|---|---|
| LL all | .975 | .019/.11/.993 | .013/.61/.985 | .019/.11/.993 | .022/.00/.998 |
| LL open | .981 | .016/.06/.997 | .010/.39/.991 | .016/.06/.997 | .017/.00/.998 |
| LM all | .656 | .023/.61/.648 | .120/.78/.536 | .140/.28/.796 | .202/.00/.858 |
| LM open | .930 | .030/.72/.900 | .053/.89/.878 | .045/.50/.975 | .028/.56/.902 |
| HM all | .335 | .085/.56/.282 | .089/.44/.276 | .034/.67/.369 | .468/.17/.803 |
| HM open | .843 | .031/.28/.867 | .077/.33/.919 | .114/.28/.957 | .031/.33/.871 |

- bootstrap 90% band half-width of the model at 9350 s (all / open): LL .003 / .003, LM .034 / .017, HM .015 / .011; data band half-width .008 / .005, .180 / .026, .088 / .035;
- HM all at 14030 s (data .022): K4-loiter .100, K4L-noW .095, K4L-noflip .263, K4-nohome .759;
- HM falsifier (way out / way back at 9350 s, data .674 / .630): K4-loiter .635 / .651, K4L-noW .723 / .659, K4L-noflip .926 / .985;
- the flip matters although K4L-noflip has the lowest HM all max |d| (.034): the way out and way back stay almost fully persistent (.93 / .98) and HM all at 14030 s is .263;
- the wind drift matters in LM all (.120 without) and HM open (.077 without); in HM all it changes nothing;
- the home phase matters in LM all and HM all (nohome .202 and .468);
- LL share inside the data band is low because the LL data band is narrow and the model sits up to 0.019 above it.

Figures: `out/minimal/minimal_alpha_final.{pdf,png}` (data band, final model with bootstrap band), `out/minimal/minimal_ablation.{pdf,png}` (final model, no wind, no home). Bootstrap bands: `round5.band_loiter`. Rebuild: `--stage sim` (254 new chunks, 216 s), `--stage analysis`, `--stage figure` of `minimal_r5`.

## Didactic figures (`didactic.py`, `test_didactic.py`, 2026-12-16)

Final model K4-loiter, same flights and seeds, no recalibration. Build-up ladder B0 clock only (ground speeds, fixed course) / B1 + wiggle / B2 + turn-backs / B3 + wind (= K4-nohome) / B4 + way home (= K4-loiter); classes open / between / returned against `opening_decomposition_dep3km_freeze/<terrain>_<class>.json`; heading memory C(u) of the open flights against the data band of `relief80dep_opening_legs.json` (the model curve has no band: flight vectors are summed). Outputs in `out/minimal/didactic/`: `step_B0..B4`, `target`, `classes`, `memory` (pdf, png) and `didactic.json`. Rebuild: `--stage sim` (rungs B0, B1, B2, 1 min), `--stage analysis`, `--stage figure` of `python -m analyses.motion.model.minimal.didactic`.
