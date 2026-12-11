# Motion release freeze: resume file

Started 2026-12-10 17:39 with code commit 509ba83 (default factors pilot,day,site, 1000 draws, 95% bands). Stale two-factor caches and per-subset outputs were first moved to
/Volumes/SSD_DATA/xc-lab/motion/_freeze_backup_pre_threefactor_2026-12-10/ (relief80_extra caches, local/{decomposition,model}_relief80dep3km_freeze, paper_freeze_json = copy of paper/out/freeze); old JSONs and the old
story/motion/motion_numbers.tex are also in /private/tmp/claude-501/s/577265401111/scratchpad/{freeze_old,motion_numbers_old.tex}. Steps skip outputs that exist: never restore anything from the backup.

Log: out/freeze/logs/run_freeze_main.log. Finished steps: out/freeze/logs/steps_done.txt ("<sha> <step>"; the sha is HEAD at the script start, other chats commit meanwhile, so resume by step names, below).
Steps in order: prune agg autocorr clock cohort durations asymptotic summary opening extra selection rest wind misc regime endless radius crests figures referee si main deciding.

STATUS: PAUSED 18:4x at Matteo's request (SSDs detached). Done (steps_done.txt): prune agg autocorr clock cohort durations asymptotic summary opening extra selection rest wind (wind incl. wind_air --stage calibrated: relief80_wind_air.json has the calibrated key). Interrupted and killed: misc (restarts from its start; first scripts of misc may already have rewritten their JSON). Not started: regime endless radius crests figures referee si main deciding. Code commit 509ba83; HEAD has moved (other chats), so resume by step names.

Resume (repo root; SSD_DATA and SSD_DISANTE mounted; no other run_freeze of paper running; code tree clean):

    cd /Users/matteodisante/local_master_thesis/xc-lab
    REM=$(for s in prune agg autocorr clock cohort durations asymptotic summary opening extra selection rest wind misc regime endless radius crests figures referee si main deciding; do grep -q " $s\$" analyses/motion/paper/out/freeze/logs/steps_done.txt || echo $s; done)
    analyses/motion/paper/run_freeze.sh $REM > analyses/motion/paper/out/freeze/logs/run_freeze_resume.log 2>&1

The interrupted step restarts from its start (its caches skip finished work). Never XC_ALLOW_DIRTY / MEMGUARD_OFF.

After the run: every out/freeze JSON newer than the start and with params factors [pilot, day, site], git_sha, git_dirty false, flights_manifest_sha256; numbers_tex
(common/memguard.sh 1 uv run python -m analyses.motion.paper.numbers_tex); diff against the old macros; tests (XC_FREEZE=1 pytest analyses/motion/paper through memguard); compile paper_motion_{full,outline,prose}.tex + deck; common/release_gate.sh; commit.

UPDATE 2026-12-10 22:20: freeze finished (all 23 steps; deciding rerun after fixing deciding_crests.py `site`; between_check and leg_correlation were stale and are now steps of `misc`). story/motion/motion_numbers.tex regenerated (845de72); macro diff in story/motion/judges/judges_motion_v7/macro_diff_threefactor.md. Thermal corridor-keeping null added (thermal_reuse.py `shifted_one`, rows shift_*.npz, relief80dep_rest stage thermal; macros ThermalReuse*). Tests: paper all pass with XC_FREEZE=1 after updating five claim/stamp tests. Remaining from the original list: compile paper_motion_{full,outline,prose}.tex + deck, common/release_gate.sh, text edits (Matteo). JSONs without fz.stamp (writers do not call it, bands are the freeze default): cohort_dep3km, relief80dep_{outcome,range_growth,null_curves,rho_by_label,crests,opening_alpha,opening_legs,opening_rates}, main_figures, gallery_v2, clock_dep3km/*, deciding_alpha_parts, relief80_departure_turnbacks; deciding_takeoff_* keep their two-factor scheme comparison on purpose.
