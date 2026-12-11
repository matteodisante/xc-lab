# Model paper: freeze plan (phase A written 2026-12-10; phase B = simulations, not started)

Rule: the model sees real flights and the motion estimators see the model. Inputs come from frozen motion numbers or from `model/out/freeze/*.json` (pigeonhole pilot x day, 1000 draws, 95%, `fz.stamp`); targets T1-T14 are the motion macros of `story/motion/motion_numbers.tex`; no target sets an input.

## 1. Inputs (data source | estimator | script | state)
- Air legs S(l) per terrain, open and returned | Kaplan-Meier, events = departure + turn-backs, last leg censored, 33 log bins (`referee_tails.leg_histograms/km/window_fit`) on the air route (fixes minus window winds, `wind_air.air_positions`) | `model/air_legs.py` -> `air_legs.json` cells/<T>/<class>/all/a/legs | DONE. Sampler: KM curve below x_end; tail E = exp(-(x-x_end)/ell), P = (x/x_end)^-beta, ell/beta from the window fits, both anchored at S(x_end).
- Turn-back rate in air lambda_a (per 100 km, open) | count / km after departure, air frame | same script, cells/<T>/open/{all,40-80km}/a/rate_per_100km (40-80 km equals `WindAir*` cells of `relief80_wind_air.json`, tested) | DONE. Consistency: 1/mean(S) must reproduce it.
- Angle law psi of reversals | detected angle of the air turn-backs, histogram 120-180 deg in 10 deg bins + mean cos (`leg_correlation.Cell`) | same script, pairs/reversal | DONE (through the detector). Phase B: psi = pi - eps, eps exponential, scale set so the SIMULATED detector gives this histogram (input to input, no target).
- Leg independence (renewal assumption) | Spearman of legs k, k+1 (`leg_correlation`) | same script, pairs/complete/spearman | DONE (air next to ground).
- Wind w | window vectors of climb drift per real flight (`wind_terrain.read_windows/window_vectors`), flight mean vector where a window has none | motion cache | exists. Assumption test (air course independent of wind direction): `model/course_vs_wind.py`, phase B.
- Glide airspeed v_f | median air speed of glides, macro `WindAirspeed*` | `wind_terrain.py` | exists.
- Break (swim) speed v_s | chord of every break in the air frame over its duration, |dxy - w dt| / dt, median and mean per terrain (`objects.legs` on the refit labels, `air_positions`) | `model/break_speed.py` | TO DO phase B (~25 min wall, 3 workers, 1.2 GB each).
- Clock T_f, T_s, f_m | exponential durations, macros `DurEllExp{Glide,Break}*`, `ShareGlide*` | `durations/`, `referee_tails.py` | exists.
- Course memory l_d, kappa, l_phi | C_0(u) of the air route, pairs with no turn-back between (`relief80_legs.flight_vector`, `turn_decomp.decomp`) on the air polyline | `model/air_c0.py` | TO DO phase B (second pass over the air routes, ~25 min wall, 2 workers).
- Homing share q_T | 1 - open share, macros `ShareOpen*` | `opening.py` | exists (assumes every non-open flight homes).
- Homing time eta | time of the farthest point from take-off / flight duration, flights with rho <= 0.8, empirical law per terrain (`ct, cx, cy` of the relief80 chunk cache) | `model/eta.py` | TO DO phase B (~5 min, 1 GB).

## 2. Targets (macro | rung | estimator imported, applied to simulated tracks | pass)
Pass rule for all: the model value (one run of all real flights) lies inside the macro's 95% band `[Lo,Hi]`; where the macro has no band (T3, T4, T11) the band of the frozen JSON key, else the outline tolerance (alpha* max(0.01, half band), shares 0.05).
- T1 `AlphaFlightNineThreeFiveZero` | M5 (route-only alpha* from M2-M4, against the data's route alpha*) | `objects.piece_objects` -> `sums.piece_sums` -> `aggregate.chain/alpha_of`
- T2 `AlphaOpenNineThreeFiveZero` | M3 route, M5 flight | same, flights of rho class open
- T3 `HalfCrossMinRet` | M4 | `regime_map.half_edge` on alpha*(tau) of returned flights
- T4 `EndlessRStarKmRet` | M4 | `endless.lobe_block` on C(u) of returned
- T5 `CMinOpen`, `CMinRet` | open M2, returned M4 | `relief80_legs.flight_vector` -> `summarize_group` (decomp_flight min_C_all)
- T6 `CAllOpenTenKm`, T7 `PZeroOpenTenKm` | M2 (M3 with wind) | same, at 10 km
- T8 `RateTbOpen`, `RateTbRet` | open M2-M3, returned M4 | turn-backs per 100 km after departure, `opening.rate_by_class` on the simulated chunk cache
- T9 `WindGCalm`/`WindGFour` (open LL) | M3 | `wind_air.route_numbers` ground frame by wind class (class of the input wind; real classes use an estimated wind, noise of ~1 m/s declared)
- T10 `WindRetGroundCalm`/`Four` (returned HM) | M3 + M4 | same
- T11 `ShareRet`, `ShareBtw` | M4 | `opening.classify` on rho = chord / dmax of the simulated route
- T12 `CrossTenDataRet` | M4 | `comeback.chunk_rows` (C_10_10 on the way back)
- T13 `RetraceOneDiffAll` | M4 (no corridor; M6 only if missed) | `comeback.retrace_one`
- T14 `ReachShareFiveZeroKmOpen` | M3 / M5 | `first_passage_rho.route_times` on open flights

## 3. Simulation design (phase B)
- Unit: each real flight of the dep3km population (126,221) is simulated once from its departure with its own duration, terrain and window winds; take-off to departure is a straight 3 km stub in a uniform direction (rho and first passage are measured from take-off). The model never sees rho, only the terrain and q_T.
- Output in the format of the relief80 chunk cache (`i, L_c, chord, duration, cs, cx, cy, ct, tb_*`) built by `run_relief80.one_flight`, so the motion scripts run unchanged on it (cache path swapped by `model/sim_cache.py`); 1 s tracks + glide flags for `piece_objects`.
- Rungs: M0 ballistic, M1 + bending legs, M2 + reversals (E tail), M3 + wind, M4 + homing, M5 = M4 + clock (E), M5-P (power tail), leave-one-out of M5 for delta, reversals, wind, homing, clock.
- Seeds: `SeedSequence([20261211, rung_id, flight_id])` per flight; inputs point values for the ladder; for M5-E/P, 30 input draws (draw b of the 1000 pigeonhole draws of `air_legs_draws.npz`: S(l), rate, cos) give the model band.
- Every output JSON gets `fz.stamp` (git SHA, level, n_boot, seed, rung, inputs file hash); a test per quoted number.

## 4. Expected cost
- Phase A (measured): air-frame build of 82,835 flights 13 min wall, 3 workers, ~0.4 GB each; analysis with 1000 draws 3 min, 0.3 GB.
- Phase B per full-population run: ~0.15 CPU-s per flight (measured on a synthetic 2 h flight: piece sums 71 ms, flight_vector 9 ms, detector ~10 ms; comeback and first passage not measured) = ~5 CPU-h = ~1.3 h wall on 4 workers, ~0.5 GB each. Ladder (12 runs) on a 1/3 stratified subsample = ~20 CPU-h = ~5 h wall; M5-E and M5-P on all flights = ~2.6 h wall. Missing inputs (v_s, C_0 air, eta) ~1 h wall. First step of B: benchmark 500 flights per terrain and fix the subsample size.

## 5. Phase A results that change the outline (`air_legs.json`, 95% bands)
- Air legs prefer the exponential tail: share of draws preferring the power law, open LL / LM / HM, 9% / 10% / 0.1% in the air against 44% / 40% / 61% on the ground (same flights); S at the end of the window 0.33 / 0.21 / 0.07 (158, 126, 158 km).
- Consecutive air legs of open flights are NOT independent: lag-one Spearman -0.31 [-0.42,-0.18] / -0.13 [-0.25,-0.01] / -0.12 [-0.17,-0.07] (ground: 0.01 / 0.05 / -0.02, bands contain 0). The renewal G of the outline assumes i.i.d. legs: M2 is run twice, i.i.d. and with the measured lag-one pairing (resampling leg k+1 by the rank of leg k), before any claim.
- Air turn-back rate (open, per 100 km): 1.62 / 2.24 / 2.95 (ground 0.12 / 0.95 / 2.23); mean cos of the air reversal -0.85 / -0.84 / -0.85 (ground -0.86 / -0.89 / -0.90).
- Outline items that cannot be computed as written: (a) "inputs re-measured on each draw, one Monte Carlo per draw" = 1000 runs of 126k flights, replaced by 30 draws; (b) T3, T4, T11 macros have no band (point values), band taken from the JSON; (c) C_0 in the air and v_s do not exist yet; (d) T9/T10 wind classes of the data come from estimated climb winds, the model uses the true input wind.
