# Same flights in groups and motion? (checked 2026-12-10, read-only)

## What was compared
- Motion set: `departure_3km.parquet` rows with `t_dep` (= `departure.population()`, the set `prune_no_departure.py` keeps): 126233 flights (HM 94547, LM 19142, LL 12544). `NFlightsAll` 126221 (HM 94539, LM 19140, LL 12542) is the same set after a few further cuts (12 flights, not traced here).
- Groups set: flight IDs `fl_flight_id` / `fl_t_dep` / `fl_label` of the group cache `.../relief80/group/refit_..._legstate_dep3km` (run_group.py; departure = raw-fix first exit beyond 3 km only, `dp.cut_piece`, no coarse-route condition). 126438 flights read (HM 94681, LM 19192, LL 12565), 126429 with a departure (summary.json: `no_departure` 9). Frozen ITT results (v4, v5, v6) use the subset in `flights_in_table` = 43429 flights.
- Nothing in the frozen groups JSONs or `groups_numbers.tex` stores a flight-ID list or a motion hash; the only trace is the count `flights_in_table` and the cache path in `params`. Motion JSONs carry the population in `params` (`flights`, `flights_with_departure`), not an ID list either. IDs were compared through the two caches on SSD_DATA.

## Numbers
- Groups with departure (126429) vs motion set (126233): intersection 126223; in groups only 206; in motion only 10.
- The 206: 171 are among the 279 dropped by motion (raw-fix departure, no coarse-route departure); 35 are not in the departure table at all. The other 108 of the 279 are not in the groups cache.
- Per terrain, groups with departure vs motion set: HM 94676 vs 94547, LM 19190 vs 19142, LL 12563 vs 12544.
- Frozen ITT table (43429 flights, the flights that have a group): only 3 lie outside motion's set; 2 produce windows at L = 1000, 2000 s, 0 at L = 4000 s. Windows from the 171: 2 flights.
- Summary counts (`relief80_groups_summary.json`: stretches, flights, hours of S, A, G; `no_departure`) are on all 126438 flights, so they include the 206 extra flights (about 0.16%), mostly in S.

## Verdict
Not strictly the same flights: groups keeps 206 flights that motion no longer has, and misses 10 that motion has. For the ITT estimates, bands and verdicts (v4, v5, v6) the difference is 3 flights of 43429, so the numbers cannot change beyond noise. Only the S/A/G composition counts in the summary and the quoted "126 4xx flights" differ visibly from motion's `NFlightsAll` 126221.

## Manifest
`story/plan.md` line 652 ("Cross-paper manifest": flight-ID list with hash, shared-numbers file, count test) is a plan only. No code builds or checks it (grep `manifest` in `*.py`: only an unrelated mention in `methods/phase-labelling/label.py`). The plan's own line quotes 126,224 vs 126,512, now outdated (126438 / 126221).

## What a rerun would need
- Cheap and sufficient for the paper text: a filter by `dp.population()` in the group loader plus the summary count (`summary_sag`, `team_proxy`), 4 GB, minutes; or just state "3 of 43429 flights differ" in the paper. 
- Full alignment: the ITT cache and the v3 / equal-window caches do not need a rebuild (flights are independent; drop the flights in the loader). Rerun of v4 (about 1 min per test, 2 GB peak in the trial), v5_class, v6_past, v6_near, figures and `numbers_tex`: about 1 to 2 h in total on 4-6 GB, mostly bootstrap draws. Placebo and near-miss contacts do not need rerunning.
- The manifest itself (ID list + hash written once, read by both) is a small script (under an hour) but must be written.
