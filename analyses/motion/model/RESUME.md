# Model phase B: resume notes (paused 2026-12-10 18:35, SSDs detached; nothing running)

Worktree `/Users/matteodisante/local_master_thesis/xc-lab/.claude/worktrees/agent-a4a78ec5216209742`, branch `worktree-agent-a4a78ec5216209742`. Python `/Users/matteodisante/local_master_thesis/xc-lab/.venv/bin/python` with `PYTHONPATH=.`, always through `common/memguard.sh <GB>`; at most 4 workers; one heavy run at a time. A freeze run (`XC_FREEZE=1`) needs a clean tree for .py/.sh files (`git status`), and no code edit while one runs (the stamp at its end refuses and the run is lost).

## Complete (frozen JSON in out/freeze/ and a copy in /Volumes/SSD_DATA/xc-lab/motion/model/freeze/)
- Inputs: air_legs.json, air_legs_draws.npz (phase A), eta.json, air_c0.json, break_speed.json, calibration.json.
- Ladder on ALL flights with a departure (126,204): M0, M1, M2, M2p, M3, M4, M5, M5P (power-law tail), loo_bend, loo_rev, loo_wind, loo_home, files `<rung>_full.json` (+ `_sums.npz` locally).
- Input draws (30, on a 10% stratified subsample): `M5_draws_draws.json`, `M5P_draws_draws.json`.
- Benchmark: 0.016 CPU-s per flight (plan: 0.15), 0.31 GB per worker; a full run takes 5-15 min on 4 workers.

## Not done
1. Wind variant (coordinator): `analyses/motion/model/run_wind.sh` (air_legs rebuilt with winds x k* of the terrain, LL 1.099, LM 1.057, HM 0.899, `XC_WIND_SCALE=cal`; cache `/Volumes/SSD_DATA/xc-lab/motion/model/air_legs_dep3km_wcal`, not started; resumable per chunk, about 25 min build + 3 min analysis; then M5_wcal on all flights, 8 min). Needs both SSDs mounted.
2. Report: `XC_FREEZE=1 common/memguard.sh 1 python -m analyses.motion.model.report` (writes out/freeze/targets.json and story/model_numbers.tex; reads local out/freeze, else the shared copy). Run it after step 1 (it includes M5_wcal if present; works without).
3. `pytest analyses/motion/model` (test_report reads targets.json), commit, final 12-line report to the coordinator.

## Resume command
`cd <worktree> && analyses/motion/model/run_wind.sh > <log> 2>&1 && XC_FREEZE=1 PYTHONPATH=. common/memguard.sh 1 .venv/bin/python -m analyses.motion.model.report` (run in the background). Interrupted ladder runs would continue from out/freeze/partial/ (finished runs are skipped).
