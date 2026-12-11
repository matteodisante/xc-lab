# Groups refreeze with the three-factor bootstrap (pilot x day x take-off site): started 2026-12-10 17:42

Old two-factor JSONs, old numbers: /private/tmp/claude-501/s/577265401111/scratchpad/old_freeze/ and groups_numbers_old.tex. The JSONs in out/freeze were deleted before the run.
Code committed before the run: 7a776dd (figures2 step, factors test), 2a53db4 (v6 counters). The generator (numbers_tex.py cells/verdicts/counts) and itt_dropped.py + step `dropped` are being developed in a worktree
(/private/tmp/claude-501/s/577265401111/scratchpad/wt) and are committed to main AFTER the freeze steps (the freeze refuses a dirty tree).

Plan, in order (each step prints "== <step> <time>" in out/freeze/logs/refreeze3.log):
1. `analyses/motion/group/run_freeze.sh team clock summary equal v4 figures v5 past near teamitt figures2`  [RUNNING since 17:42]
2. commit the worktree code (numbers_tex.py, test_numbers_tex.py, itt_dropped.py, test_itt_dropped.py, run_freeze.sh)
3. `analyses/motion/group/run_freeze.sh dropped` (candidates ~15 min, 3 workers, 4 GB; then count, 6 GB)
4. `analyses/motion/group/run_freeze.sh numbers`, diff story/groups/groups_numbers.tex against groups_numbers_old.tex, tests, recompile story/groups/paper_groups_outline.tex, common/release_gate.sh, commit.

Resume after a PAUSE: check SSD_DATA and SSD_DISANTE are mounted; look at the last "== <step>" line of the log; delete the JSON of the interrupted step if partial
(v4: delete relief80_groups_v4.json; v5/past/near: keep it, finished cells are skipped; equal/summary/teamitt: delete their JSON), then run_freeze.sh with the interrupted step and all following ones of the list above.

## Status 18:29
Done (three-factor, factors recorded in params): team clock summary equal v4 figures v5. Running: past (started 18:22:53; v6_past skips finished cells if restarted), then near, teamitt, figures2.
Resume command if the run is interrupted in past or later: `analyses/motion/group/run_freeze.sh past near teamitt figures2` (past/near skip the cells already in their JSON; teamitt: delete relief80/team_proxy_itt.json first if partial).

## PAUSED 18:41 (SSDs detached)
Killed: run_freeze.sh and its v6_past step (inside L = 2000, D = 1200 cell of low; relief80_groups_v6_past.json holds every finished cell, the partial cell is recomputed). No process of ours holds a file on the SSDs.
Done and frozen with three factors (params/factors recorded): team clock summary equal v4 figures v5. NOT done: past (L=1000 complete, L=2000 partly), near, teamitt, figures2, dropped, numbers.
Worktree code ready, not yet committed to main: /private/tmp/claude-501/s/577265401111/scratchpad/wt (numbers_tex.py cells/verdicts/counts + tests, itt_dropped.py + test, run_freeze.sh `dropped` step). The scratchpad may be cleared by a reboot: if so rewrite from this description.
RESUME (after checking /Volumes/SSD_DATA and /Volumes/SSD_DISANTE are mounted):
 1. `analyses/motion/group/run_freeze.sh past near teamitt figures2 > analyses/motion/group/out/freeze/logs/refreeze3b.log 2>&1` in the background (past/near skip finished cells; the code tree must be clean).
 2. copy the worktree files into main, run `common/memguard.sh 2 uv run pytest -q analyses/motion/group/test_numbers_tex.py analyses/motion/group/test_itt_dropped.py`, commit.
 3. `analyses/motion/group/run_freeze.sh dropped`, then `numbers`; diff story/groups/groups_numbers.tex against scratchpad/groups_numbers_old.tex (scratchpad/diff_numbers.py old new; compare GrpCells* built from old_freeze vs new JSONs), tests, recompile story/groups/paper_groups_outline.tex, common/release_gate.sh, commit.

## Pause 2026-12-10 18:41 — durable copies
- The scratchpad worktree code is saved on branch `wip/groups-pause-1210` (cce8886): numbers_tex.py cell-count macros, itt_dropped.py + test, run_freeze.sh `dropped` step. Step 2: `git checkout wip/groups-pause-1210 -- analyses/motion/group/` (or cherry-pick) instead of copying from the scratchpad.
- Old two-factor JSONs + groups_numbers_old.tex for the diff: `analyses/motion/group/out/old_freeze_2factor/`.

## DONE 2026-12-10 22:55
Three-factor freeze complete: past, near, teamitt, figures2, dropped, numbers (log out/freeze/logs/refreeze3c.log). Every JSON has factors [pilot, day, site], git_dirty false. WIP code landed (dcc8a4a) plus a fix (numbers_tex.put skips non-finite band ends; v5 team test accepts a NaN upper end). Macro diff against the two-factor run: story/groups/judges/judges_groups_v4/macro_diff_threefactor.md. Tests: XC_FREEZE=1 pytest analyses/motion/group passes except test_matched (two tests need the non-freeze mode and pass without XC_FREEZE=1). Outline recompiled, layout clean.

## Decisive tests 2026-12-11 (answer to story/groups/judges/judges_groups_v5/attack.md)
`analyses/motion/group/decisive.py` (baa9414): past-only without pairing / after first contact / label 240 s earlier (t1), designs 1 (contained bridge) and 2 on placebo and near-miss contacts (t2), look-ahead minus past-only on the same draws (t3), near-miss label from the past only (t4), relief contrast at the reading lags and ratios (t5). Run (15 min, 1.8 GB): `XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 4.5 uv run python -m analyses.motion.group.decisive` (resumable: finished cells are skipped; delete out/freeze/relief80_groups_decisive*.json/npz to redo). Results and verdicts: story/groups/judges/judges_groups_v5/decisive.md. Macros GrpDec*, GrpReliefContrast* in story/groups/groups_numbers.tex (regenerate with numbers_tex).
