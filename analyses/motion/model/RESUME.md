# Model phase C: state (2026-12-11, ground-frame model, design in PLAN_ground.md + "Revision after the design critic")

Same worktree/branch/python rules as phase B below. Tests run from the repo root with `MOTION_POPULATION=relief80 XC_FREEZE=1` (test_outward, test_ground, test_surrogate, test_air_legs, test_ladder, test_simulate, test_report, test_model: 769 passed). Do not edit tracked code while a freeze job runs (the stamp refuses a dirty tree and the result is lost): commit first.

## Files
- `outward.py`: outward part (departure to farthest point) of all flights, KM censoring, true-hazard inputs; cache `/Volumes/SSD_DATA/xc-lab/motion/model/outward_dep3km`; frozen `outward_legs.json`, `outward_draws.npz`.
- `inputs_ground.py` (P has 17 entries: P[16] = kappa_h, detour stiffness while homing), `calibrate_ground.py` (course fit, hazard fit so that DETECTED simulated S(l) = data S(l), kappa_h by brentq on the way-home cosine), `ladder.py` rungs g0..g4, g_loo_bend/rev/home, g4_open; `ladder_ground.py` (run / draws), `run_ground.sh` (whole chain), `surrogate.py`, `report_ground.py` (groups input / consistency / test declared in code, `CALIBRATION_TARGETS`), `forest_ground.py`.
- Outputs in `out/freeze` (copy on `/Volumes/SSD_DATA/xc-lab/motion/model/freeze`): `calibration_ground(_open).json`, `g*_full.json`, `g4_draws.json`, `surrogate.json`, `targets_ground.json`, `forest_ground.png`; macros `story/model/model_numbers_ground.tex` (prefix MG). `out/stale_v1/` = discarded first version (MeanSpeed used as glide speed, routes 40% short).
- Speeds: V_S = break chord speed (break_speed.json), V_F from MeanSpeed and the glide fraction. No wind in the main model; the air frame of phase B is the variant that fails.

## Results (g4, point run; model | data, LL/LM/HM)
- Calibrated: kappa 4.95/3.28/3.12, l_d 837/999/764 m, eps 0.685/1.0/0.736, kappa_h 1.12/0.925/1.06; detected S(100 km) 0.905/0.629/0.448 vs 0.908/0.623/0.418; way-home cos reproduced.
- Test group: AlphaFlight 0.898/0.802/0.554 | 0.975/0.656/0.335 (order right, contrast LL-HM -0.34 vs -0.64); ShareRet 2.6/15/32 | 8/27/43; ShareBtw 11/35/46 | 3/26/39; RateTbRet 3.3/5.2/4.7 | 6.2/3.7/2.7; HalfCross 54/36/50 | 46/62/92; ReachShare 0.41/0.26/0.28 | 0.44/0.22/0.19. Only ReachShare LL (and LM by overlap) inside the data band; RetraceOneDiff LL inside.
- Open-flight turn-back rate (input group): g4 0.27/1.49/2.47 vs data 0.12/0.96/2.25; phase B M5 1.11/2.44/2.72. CMinOpen: g4 0.54/0.18/0.064 vs data 0.80/0.53/0.18; M5 0.60/0.25/0.04. Phase C is much closer on the rate (selection effect of the outward part is reproduced only partly), CMinOpen still too low in LM/HM.
- Leave-one-out (shifts beyond tolerance): bending out breaks CAllOpen (+0.17..0.24), CMinRet (-0.37..-0.43), CrossTenDataRet, ShareRet (+13/+18 pts), ShareBtw, RateTbRet, ReachShare (+6..12); reversals out breaks AlphaFlight (+0.06..0.16), ShareRetHM (-14), ReachShare (+7/+17), HalfCross LL; homing out breaks ShareRet (-14/-31), ShareBtw (-24/-27), AlphaFlight LM/HM (+0.11/+0.27), RateTbRet; clock out (g3) shifts nothing beyond tolerance.
- Open-only vs all-outward inputs (g4_open vs g4): open-only outward rate LL/LM 0.078/0.683 vs all 0.148/1.202 per 100 km (HM 1.69/1.90); open-only is closer on RateTbOpen (0.20/1.12/1.95 vs 0.27/1.49/2.47; data 0.12/0.96/2.25) but not on CMinOpen. Selection argument of the critic supported.
- Surrogate (2026-12-11, ALL flights, three-factor bootstrap pilot x day x site, 1000 draws, `surrogate.json`, 27 min, 4 workers, 1.4 GB): real alpha*(9350 s) LL 0.975 [0.964, 0.982], LM 0.656 [0.455, 0.820], HM 0.335 [0.251, 0.423] (motion macros: 0.975 [0.965, 0.982], 0.656 [0.457, 0.816], 0.335 [0.259, 0.436]); way home replaced by donor outward legs: 0.979, 0.884 [0.862, 0.917], 0.747 [0.732, 0.763]. HM real below 1/2 at lags 7630 and 9350 s, surrogate never; LL has no dip in either. (The first version, 25% sample and two-factor bootstrap, gave HM 0.325 [0.291, 0.359].)
- Data values and bands of `report_ground.py` are read from the current `story/motion/motion_numbers.tex` at run time; the sha256 of that file is stamped in `targets_ground.json` and `test_ground.py` fails when the frozen targets are older than the macros. After a motion refreeze rerun `XC_FREEZE=1 common/memguard.sh 2 python -m analyses.motion.model.report_ground` (needs g4_full_sums.npz and M5_full_sums.npz in the local out/freeze: they are not in the shared copy). New macros: MGBreakSpeed, MGEtaMedian, MGOutwardRate{Open,Nonopen,All}, MGFrame{Air,Ground}Tb{Count,Km,Rate(,Lo,Hi)} (open flights 40-80 km after the departure, same flights in the two frames). The bands of break_speed.json, eta.json and outward_legs.json are still the two-factor ones (pilot x day): no band macro is emitted for them.

## Known limits
- Test group mostly misses; terrain contrast of alpha* too weak (-0.34 vs -0.64); RateTbRet terrain order inverted (model grows, data falls LL->HM); ShareRet/HalfCross LM/HM too low/short; LM course objective worst (13.15).
- `forest_ground.py` writes to `out/runs` and `out/freeze`.

## Rerun
`common/memguard.sh 4 bash analyses/motion/model/run_ground.sh` (calibration if missing, all rungs, draws on 10%, open calibration, report); surrogate: `python -m analyses.motion.model.surrogate`; needs a clean tree with `XC_FREEZE=1`.

---

# Model phase B: state (2026-12-10, after the wind variant and the report)

Worktree `/Users/matteodisante/local_master_thesis/xc-lab/.claude/worktrees/agent-a4a78ec5216209742`, branch `worktree-agent-a4a78ec5216209742`. Python `/Users/matteodisante/local_master_thesis/xc-lab/.venv/bin/python` with `PYTHONPATH=.`, always through `common/memguard.sh <GB>`. A freeze run (`XC_FREEZE=1`) needs a clean tree for .py/.sh files.

## Done
- Ladder M0-M5, M5P, loo_bend/rev/wind/home, M5 and M5P input draws; wind variant: `air_legs_wcal.json` (winds x k* of the terrain, LL 1.099, LM 1.057, HM 0.899) and `M5_wcal.json`; report: `out/freeze/targets.json`, `story/model/model_numbers.tex` (714 macros; test_report passes with XC_FREEZE=1).
- Pass counts (model value inside the macro band or the declared tolerance; denominators differ because a rung without a finite value for a macro drops it): M0 1/47, M1 7/47, M2 10/51, M2p 10/51, M3 8/51, M4 10/51, M5 12/53, M5P 10/53, M5_wcal 13/51, loo_bend 9/53, loo_rev 14/53, loo_wind 13/53, loo_home 9/49.
- Known failing test: `test_air_legs.py::test_ground_numbers_of_this_cohort_are_motions` (values equal, band differs from motion's current `relief80_wind_air.json`, rewritten 2026-12-10 18:38 by another chat; not caused by this branch).

## Diagnosis of the open-flight turn-back rate (no tuning, no definition mismatch)
- Same pipeline as the data: `es.flight_stats` uses `turnbacks.coarse` (500 m), `turnbacks.turnbacks` (W 3 km, 120 deg), turn-backs at t >= t_dep over the route after s_dep, class by rho = chord / dmax of the coarse route and `opening.classify` (0.2 / 0.8). Nothing to fix.
- Source (diag_turnback_sources.py, 2500 flights per terrain, per 100 km, all flights / open class, LL): M1 bending only 0.74 / 0.74; M2 +reversals 1.66 / 1.47 (air input rate 1.62-1.73: the air frame is reproduced); M3 +wind 0.74 / 0.64; loo_rev 1.00 / 0.80; M5 1.30 / 1.09. Data, same flights, 40-80 km cohort: ground 0.15, air 1.73 (air route 111k km against 195k km on the ground, 1927 against 291 turn-backs).
- So in the model the ground rate is 1/2 of the air rate (wind drift hides half of the detections), in the data 1/12; and 3/4 of the M5 rate in LL open comes from the bending (course wobble), not from reversals. Under strong wind the data ground rate falls to 0.06 (WindGFourLL), the model stays at 1.2. The air frame and the wobble are measured on a route that includes the wind-estimate noise and the pilot's air course is not independent of the wind (the model assumes it is); that is a model failure, not a definition mismatch.
