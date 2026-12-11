# Provenance audit of the groups paper: verifying side (2026-12-10, read-only)

Paper `story/paper_groups_outline.tex`; macros `story/groups_numbers.tex` (17:09:30); frozen JSON `analyses/motion/group/out/freeze/`.
Scripts: `/private/tmp/claude-501/s/577265401111/scratchpad/` (t1.py, t1b.py, t1c.py, t2.py, recomp.py, recomp_L.py, recomp_near.py, share.py).

## Task 1. Macro value = JSON key

Method: parsed every `\newcommand{\Grp...}{value} % file:path [band lo|hi]` line (5970 macros), resolved the path in the JSON
(keys that contain "/" such as `G/A` handled by backtracking), compared with the rounding of the printed value (decimals of the
macro, scale 1 or 100). The 63 macros with a derived key (hours shares, share over one hour, clock bands under `population_band`,
1 - share contained) were recomputed by hand from the JSON (t1b.py).
Used-macro list: `\nm` instrumented in a scratch copy of the outline and compiled (292 distinct names reached), plus the 34
direct `\Grp...` names, plus the 42 names inside `\BEnd/\BAbs/\BPct/\BRel/\ShareFl` (314 distinct in all; all exist in the macro file).

| Set | Macros | Value = JSON key | Mismatches |
|---|---|---|---|
| all of groups_numbers.tex | 5970 | 5970 (5907 direct, 63 derived or via population_band) | 0 |
| used by the outline | 314 | 314 | 0 |

Used macros by source: v6_past 169, v6_near 54, v4 42, summary 18, equal 17, v5_class 11, relief80/team_proxy_itt 3.
Not covered (other file, `motion_numbers.tex`): `\AlphaFlight{OneZeroZeroZero}{LL,LM,HM}` and `\NFlightsAll` (used for the relief contrast and the dropped-flights count).
Caveat: the 100x scale was tried as an alternative, so a pure scale error would pass only if the value also matched at x100 (none seen).
Verdict: PASS.

## Task 2. Params of every JSON the outline depends on

Reference hash `d97117483e90060582628dc1ff4f7ed60feb784bffd824925f9aae7a3756f93e` (`manifest_flights.txt.sha256`).

| JSON | manifest = ref | git_dirty | level | n_boot | git_sha |
|---|---|---|---|---|---|
| relief80_groups_v4.json | yes | false | 0.95 | 1000 | 99c5c12 |
| relief80_groups_v5_class.json | yes | false | 0.95 | 1000 | 99c5c12 |
| relief80_groups_v6_past.json | yes | false | 0.95 | 1000 | 99c5c12 |
| relief80_groups_v6_near.json | yes | false | 0.95 | 1000 | 8d83a0c |
| relief80_groups_equal.json | yes | false | 0.95 | 1000 | 99c5c12 |
| relief80_groups_summary.json | yes | false | 0.95 | 1000 | 99c5c12 |
| relief80/team_proxy_itt.json | yes | false | 0.95 | 1000 | 1876a9d |
| relief80/team_proxy.json (not read by any macro) | yes | false | 0.95 | 1000 | 7eca1e0 |

No exception to the four requested conditions. Findings that the stamp does not show:
- The stamp does not record the bootstrap factors (pilot x day or pilot x day x take-off site). `freeze.py` made three-factor the
  default at ce166b7 (16:46). v6_near is stamped 8d83a0c (a later commit) and v6_past was written at 16:52, yet the reproduction below
  shows both were drawn with two factors (pilot x day), so the code state in the stamp does not tell the method. `story/plan.md` l.802
  says the release freeze uses three factors (bands 1.2-3.5x wider); the groups numbers are the two-factor ones.
- `freeze` is absent in params of summary, equal and team_proxy.json (their level and n_boot are there).
- git_sha differs across the JSONs (4 commits, all exist, tree clean at each): the set was not produced at one commit. Harmless if no code change in between touched a number; not checked.
Verdict: PASS on the requested conditions; the missing factor stamp is a provenance gap (see Task 3).

## Task 3. Spot recomputation (repo functions rerun on the SSD_DATA caches; peak RSS 1.1 GB, about 1 min each; one job at a time)

Cell rerun: `v6_past.prepare` + `real.covered/touched` + `v4.paired_idx` + `v4.compare_alpha` (spec `full`), `XC_FREEZE=1`, 1000 draws.

| Number | Recomputed | JSON / macro | Bootstrap |
|---|---|---|---|
| Past-only gap, HM, L = 2000 s, D = 38.1 min (flight, w, lag 1500 s) | 0.0073454 [0.000490, 0.015162] | identical to all digits | pilot x day |
| Windows G / A / paired flights, same cell | 46340 / 71477 / 6562 | identical | |
| Same cell, ESS of A (flights) | 2113.08 | in JSON | |
| Band end used as the bound: L = 4000 s, HM, D = 38.1 (the largest of the six band ends) | 0.0080077 [-0.004564, 0.020768] | identical; bound `\BAbs{ThreeEight}{HM}` = max abs band end = 0.0208 (from JSON, t1) | pilot x day |
| Near-miss GA gap, HM, L = 2000 s, D = 38.1 | 0.006829 [-0.004558, 0.019969] | identical | pilot x day |
| Same near-miss cell with the three-factor default | 0.006829 [-0.009650, 0.027308] | differs (band 1.6x wider) | pilot x day x site |
| Share of flight time in groups, HM | 14.34% (raw `fl_seconds` of the group cache, motion's flights, S/A/G hours 174348 / 64311 / 39942) | 14.5% (`GrpShareHoursGHM`, stretch hours 173121 / 63454 / 40235) | none |

Notes:
- The recomputation of the gap uses the repo's own code on the same cache, so it confirms determinism and that the JSON is the output of the committed code (and the inputs named in params), not that the estimator is right. The window counts and the share of time were formed from the raw cache independently of the stretch tables.
- The share differs by 0.2 points: raw seconds of the kept pieces against stretch hours (each phase takes the state of its first second; Methods M4). Same flights (HM 94543 with a departure; 25020 with G time against 25001 in the JSON). The paper's "14.5%" follows the stretch definition. The LL (14.3 vs 14.4) and LM (10.1 vs 10.3) shares agree in the same way.
- Both the two-factor and the three-factor run of the near-miss cell were done: only the two-factor one reproduces the JSON, so the frozen groups bands are two-factor, which is what Methods M12 says ("every pilot and every calendar day a random count") but not what `plan.md` requires for a release.
Verdict: PASS (exact reproduction); open point for the release: rerun with three factors if the release rule applies to groups; the HM bound of 0.0208 would grow.

## Task 4. Figures

All included through `\IncFig` from `\FreezeFig` = `analyses/motion/group/out/freeze/figures`; no fallback to the lab folder is used.

| Figure | File exists (pdf) | Made at | Source JSON (frozen) | JSON written |
|---|---|---|---|---|
| design_ladder | yes | 16:52:30 | equal, v4, v6_past (figures_outline.py, default `out/freeze`) | 15:36, 15:46, 16:52:07 |
| bounds_forest | yes | 16:52:31 | v6_past (figures_outline.py) | 16:52:07 |
| near_miss | yes | 17:03:43 | v6_near (figures_near.py) | 17:03:27 |
| itt_past | yes | 16:52:14 | v6_past (figures_v6.py) | 16:52:07 |
| itt_windows | yes | 16:52:39 | v4 (figures_v4.py) | 15:46 |
| equal_windows | yes | 16:52:50 | equal (figures_equal.py) | 15:36 |
| itt_by_class | yes | 16:53:04 | v5_class (figures_v5.py) | 16:02 |
| tikz/pigeonhole_bootstrap (schematic, no data) | yes | | | |

Every figure is newer than its JSON, and the JSONs are the frozen ones (the scripts read `OUT` under `XC_FREEZE=1`, i.e. `out/freeze`). `memory_itt.pdf` is in the folder but not included. I did not compare plotted values with the JSON.
Verdict: PASS.
