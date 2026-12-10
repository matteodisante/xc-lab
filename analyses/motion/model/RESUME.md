# Model phase B: resume notes

Worktree `/Users/matteodisante/local_master_thesis/xc-lab/.claude/worktrees/agent-a4a78ec5216209742`, branch `worktree-agent-a4a78ec5216209742`. Python: `/Users/matteodisante/local_master_thesis/xc-lab/.venv/bin/python` with `PYTHONPATH=.`, every command through `common/memguard.sh <GB>`; at most 4 workers; one heavy run at a time; freeze runs need a clean code tree (`git status` shows no .py/.sh change) and `XC_FREEZE=1`.

## Done (frozen, copied to /Volumes/SSD_DATA/xc-lab/motion/model/freeze/)
- Phase A: air_legs.json, air_legs_draws.npz (merged in main).
- Phase B inputs: eta.json, air_c0.json (cache `/Volumes/SSD_DATA/xc-lab/motion/model/air_c0_dep3km/`, complete), break_speed.json, calibration.json (kappa, l_d, l_phi, eps per terrain; eps hit its bound 1.0 rad, l_phi ~ infinity).
- Benchmark (500 flights per terrain, M5, 4 workers): 0.016 CPU-s per flight, 0.31 GB per worker, full population 0.6 CPU-h = about 10 min wall (plan said 0.15 CPU-s). So the ladder runs on ALL flights, not a 1/3 subsample.
- Code committed: simulate.py, estimate.py, inputs.py, numbers.py, ladder.py (resumable), calibrate.py, report.py, run_all.sh, tests (test_simulate, test_estimate, test_ladder, test_report).

## Resume
`analyses/motion/model/run_all.sh` (from anywhere; run in background, log to a file): 12 full-population runs (M5 M0 M1 M2 M2p M3 M4 loo_bend loo_rev loo_wind loo_home M5P), then 30 input draws of M5 and M5P on a 10% subsample, then report.py (targets.json, story/model_numbers.tex). Finished runs (out/freeze/<rung>_full.json) are skipped, an interrupted run continues from out/freeze/partial/<name>.npz (checkpoint every 10 batches of 200 flights).
Then `analyses/motion/model/run_wind.sh` (coordinator's request, replaces x0.8/x1.2: winds scaled by k* of the terrain, LL 1.099, LM 1.057, HM 0.899: air_legs rebuilt with `XC_WIND_SCALE=cal`, cache `/Volumes/SSD_DATA/xc-lab/motion/model/air_legs_dep3km_wcal`, resumable per chunk; then M5_wcal on all flights), then once more `XC_FREEZE=1 common/memguard.sh 1 python -m analyses.motion.model.report`.
No code edit while a freeze run is going (the stamp refuses a dirty .py/.sh tree and the run is lost at its end).
After it: `pytest analyses/motion/model`, commit, final report (12 lines) to the coordinator.

## Complete outputs
`ls analyses/motion/model/out/freeze`: a run is complete when its json exists (and a copy in /Volumes/SSD_DATA/xc-lab/motion/model/freeze/); a file in partial/ means interrupted.
