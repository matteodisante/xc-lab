# Model phase B: state (2026-12-10, after the wind variant and the report)

Worktree `/Users/matteodisante/local_master_thesis/xc-lab/.claude/worktrees/agent-a4a78ec5216209742`, branch `worktree-agent-a4a78ec5216209742`. Python `/Users/matteodisante/local_master_thesis/xc-lab/.venv/bin/python` with `PYTHONPATH=.`, always through `common/memguard.sh <GB>`. A freeze run (`XC_FREEZE=1`) needs a clean tree for .py/.sh files.

## Done
- Ladder M0-M5, M5P, loo_bend/rev/wind/home, M5 and M5P input draws; wind variant: `air_legs_wcal.json` (winds x k* of the terrain, LL 1.099, LM 1.057, HM 0.899) and `M5_wcal.json`; report: `out/freeze/targets.json`, `story/model_numbers.tex` (714 macros; test_report passes with XC_FREEZE=1).
- Pass counts (model value inside the macro band or the declared tolerance; denominators differ because a rung without a finite value for a macro drops it): M0 1/47, M1 7/47, M2 10/51, M2p 10/51, M3 8/51, M4 10/51, M5 12/53, M5P 10/53, M5_wcal 13/51, loo_bend 9/53, loo_rev 14/53, loo_wind 13/53, loo_home 9/49.
- Known failing test: `test_air_legs.py::test_ground_numbers_of_this_cohort_are_motions` (values equal, band differs from motion's current `relief80_wind_air.json`, rewritten 2026-12-10 18:38 by another chat; not caused by this branch).

## Diagnosis of the open-flight turn-back rate (no tuning, no definition mismatch)
- Same pipeline as the data: `es.flight_stats` uses `turnbacks.coarse` (500 m), `turnbacks.turnbacks` (W 3 km, 120 deg), turn-backs at t >= t_dep over the route after s_dep, class by rho = chord / dmax of the coarse route and `opening.classify` (0.2 / 0.8). Nothing to fix.
- Source (diag_turnback_sources.py, 2500 flights per terrain, per 100 km, all flights / open class, LL): M1 bending only 0.74 / 0.74; M2 +reversals 1.66 / 1.47 (air input rate 1.62-1.73: the air frame is reproduced); M3 +wind 0.74 / 0.64; loo_rev 1.00 / 0.80; M5 1.30 / 1.09. Data, same flights, 40-80 km cohort: ground 0.15, air 1.73 (air route 111k km against 195k km on the ground, 1927 against 291 turn-backs).
- So in the model the ground rate is 1/2 of the air rate (wind drift hides half of the detections), in the data 1/12; and 3/4 of the M5 rate in LL open comes from the bending (course wobble), not from reversals. Under strong wind the data ground rate falls to 0.06 (WindGFourLL), the model stays at 1.2. The air frame and the wobble are measured on a route that includes the wind-estimate noise and the pilot's air course is not independent of the wind (the model assumes it is); that is a model failure, not a definition mismatch.
