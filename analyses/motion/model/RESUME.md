# Model phase B: resume notes

Worktree `/Users/matteodisante/local_master_thesis/xc-lab/.claude/worktrees/agent-a4a78ec5216209742`, branch `worktree-agent-a4a78ec5216209742`. Python: `/Users/matteodisante/local_master_thesis/xc-lab/.venv/bin/python` with `PYTHONPATH=.`, every command through `common/memguard.sh <GB>`; at most 4 workers; one heavy run at a time; freeze runs need a clean code tree (`git status` empty for .py files) and `XC_FREEZE=1`.

## Done (frozen, copied to /Volumes/SSD_DATA/xc-lab/motion/model/freeze/)
- Phase A: air_legs.json, air_legs_draws.npz (merged in main).
- Phase B inputs: eta.json, air_c0.json (cache `/Volumes/SSD_DATA/xc-lab/motion/model/air_c0_dep3km/`, complete), break_speed.json.
- Code committed: simulate.py, estimate.py, inputs.py, numbers.py, ladder.py (resumable), calibrate.py, report.py, tests (test_simulate, test_estimate, test_ladder, test_report).

## Running / next (update this list)
1. calibrate (started, ~15 min, NOT resumable, rerun from scratch; no SSD files kept open except reading the cache): `XC_FREEZE=1 common/memguard.sh 3 python -m analyses.motion.model.calibrate` -> out/freeze/calibration.json (+ shared copy). Complete when that file exists.
2. benchmark: `common/memguard.sh 3 python -m analyses.motion.model.ladder bench M5 --n 500` (not frozen; report cost if > 2x the plan's 0.15 CPU-s/flight).
3. ladder on the 1/3 subsample, one command per rung (resumable per 10 batches, finished runs are skipped): `XC_FREEZE=1 common/memguard.sh 3 python -m analyses.motion.model.ladder run <rung> --frac 0.333 --workers 4` for rung in M0 M1 M2 M2p M3 M4 M5 loo_bend loo_rev loo_wind loo_home. Output out/freeze/<rung>_f0.333.json. Partial state in out/freeze/partial/.
4. full population: `... ladder run M5 --frac 1 --name M5_full`, `... ladder run M5P --frac 1 --name M5P_full`.
5. input draws: `... ladder draws M5 --frac 0.04 --name M5_draws` and `... ladder draws M5P --frac 0.04 --name M5P_draws` (30 draws on a 4% stratified subsample).
6. `XC_FREEZE=1 common/memguard.sh 1 python -m analyses.motion.model.report` -> out/freeze/targets.json, story/model_numbers.tex; then `pytest analyses/motion/model`.
7. Commit, report to the coordinator (12 lines).

## Complete outputs
(see `ls analyses/motion/model/out/freeze` and `/Volumes/SSD_DATA/xc-lab/motion/model/freeze/`; a run is complete when its json exists, a `partial/` file means interrupted.)
