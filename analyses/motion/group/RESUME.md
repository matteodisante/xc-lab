# Groups refreeze on motion's flight set: state and how to resume

Updated 2026-12-10 17:10. The freeze refuses a dirty code tree: commit (or wait for other agents' commits) before a step, never XC_ALLOW_DIRTY.

## Done
- Loader filtered by `departure.population()` (`load.in_population`); manifest `analyses/motion/paper/out/freeze/manifest_flights.txt` (126233 flights, sha256 d97117483e90060582628dc1ff4f7ed60feb784bffd824925f9aae7a3756f93e) stamped by `freeze.stamp` as `flights_manifest_sha256`; test `group/test_manifest.py`.
- Frozen on the new set (all in `analyses/motion/group/out/freeze/`): team, clock, summary, equal, v4, v5, v6_past, v6_near; `story/groups_numbers.tex` regenerated once (17:03).
- Figures from the new JSONs: design_ladder, bounds_forest, near_miss, itt_past, itt_windows, equal_windows, itt_by_class, memory_itt in `out/freeze/figures/`.

## Running / to do
- `teamitt` (team_proxy --itt with L = 4000 s; the first run lacked XC_ITT4000, so the TeamItt L=4000 macros were missing). Started 17:03, about 12 min. Then rerun `numbers`.
- Then: tests, compile of `story/paper_groups_outline.tex`, `common/check_layout.sh`, `common/release_gate.sh`, commit (code, `story/groups_numbers.tex`, figure sources; not out/).

## Commands (repo root; one heavy step at a time)
- Everything incomplete: `XC_ITT4000=1 analyses/motion/group/run_freeze.sh resume` (reruns v4 / v5 / past / near only where the frozen JSON lacks the last key; past and near also skip finished cells).
- `XC_ITT4000=1 analyses/motion/group/run_freeze.sh teamitt` then `... numbers`.
- Figures: `XC_FREEZE=1 XC_ITT4000=1 MOTION_POPULATION=relief80 common/memguard.sh 1.5 uv run python -m analyses.motion.group.<figures_outline|figures_v4|figures_v6|figures_near|figures_equal|figures_v5>`.
- Tests: `XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 6 uv run pytest analyses/motion/group -q`.

## SSDs
When `pgrep -f run_freeze` and `pgrep -f team_proxy` are empty nothing keeps a file open on the SSDs. Check both are mounted before resuming.
