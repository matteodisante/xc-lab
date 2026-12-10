# Deciding tests of the judges' panel v7: resume file

Worktree branch `worktree-agent-a61797519d284d4de`. All commands from the worktree root with
`PY=/Users/matteodisante/local_master_thesis/xc-lab/.venv/bin/python` and prefix
`PYTHONPATH=. common/memguard.sh 3 $PY -m ...` (the worktree has symlinks `analyses/motion/*/out` to the main checkout's out/ folders, git-ignored in effect: never `git add` them;
and `../xc-dynamics`, `../soaring-legacy` symlinks in `.claude/worktrees/`). Outputs: `analyses/motion/paper/out/freeze/deciding_*.json` (shared with the main checkout).

Every stage skips what exists, so a killed run is simply started again with the same command.

| Test | Stage | Command (module `analyses.motion.paper.<m>`) | Status |
|---|---|---|---|
| 1, 2, 4 (rate) | cache of route variants | `deciding_variants --stage build --workers 2` (cache SSD_DATA relief80_extra/deciding_variants) | DONE |
| 1, 2, 4 (rate) | JSONs wind_scale, detector_sens, takeoff_rate | `XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km ... deciding_variants --stage analysis` | DONE |
| 5 | rotated null cache (open pieces) | `deciding_crests build --workers 2` (SSD_DATA crests_relief80/..._rotnull_open) | DONE |
| 5 | crest paths of other cuts | `deciding_crests paths` (SSD_DATA crests_deciding) | DONE |
| 5 | JSON | `XC_FREEZE=1 ... deciding_crests json` -> deciding_crest_match.json | DONE (15:45) |
| 3, 4 (alpha) | aggregator runs, kept in out/freeze/deciding_alpha_parts.json | `deciding_alpha --part duration`, `--part treturn`, `--part takeoff` | see STATUS below |
| 3, 4 | final JSONs | `deciding_assemble` -> deciding_returned_duration.json, deciding_takeoff_cluster.json | after the alpha parts |
| all | tests | `common/memguard.sh 2 $PY -m pytest analyses/motion/paper/test_deciding.py` | after the JSONs |

Commit the code before any run that stamps (the stamp refuses a dirty code tree). Do not edit story/*.tex.

## STATUS
(updated at each pause; see the last commit)
- 2026-12-10 15:45: everything marked DONE is done (tests 1, 2, 5 finished; test 4 rate part finished). Running: `deciding_alpha` parts takeoff, duration, treturn in this order (script chain; each run is stored in deciding_alpha_parts.json and skipped when there). Then `deciding_assemble`, then pytest.
