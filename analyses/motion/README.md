# Motion

Status: done 2026-11-29. The note is [`story/motion_story.pdf`](story/motion_story.pdf) (48 pages, 18 of story and the rest appendices); plan and the ten questions:
[`plan.md`](plan.md).

Question: how much of the motion of a mountain flight comes from the shape of its path, and how much from the way it is
flown in time?

| question | section of the note | part (scripts below) |
|---|---|---|
| Q1-Q3: topology or dynamics; one $H$?; which breaks it | Decomposition | `decomposition/` |
| Q4: laws of the durations | Durations | `durations/` |
| Q5: do routes and crests have the same geometry | Crests; Flights against crests: geometry | `crests/`, then `against/` (geometry) |
| Q6, Q7: do flights follow the crests; crest + clock | Flights against crests: following and the clock | `against/` (pairing, clock) |
| Q8: intermittent correlated random walk | An intermittent correlated random walk | `model/` (other clock, zeta, figures) |
| Q9: where does $H$ go at long lags | Memory and long lags | `model/` (memory, asymptotic) |
| Q10: does the group change only the parameters | The group | `group/` |

Every part reads the caches of the parts above it; the scripts of each section run in the order of its table.

## Layout

The code is split by part, one subfolder each (`decomposition`, `durations`, `crests`, `against`, `model`, `group`,
`story`). An exception to the flat rule of the lab, chosen 2026-11-28: the crest pipeline alone is about 30 files.
Imports are absolute (`from analyses.motion.<part> import x`), and scripts run from the root of xc-lab:

```
uv run python -m analyses.motion.<part>.<script>
uv run pytest analyses/motion/<part>
```

`out/` (git-ignored) is one per part. The caches on the disks are listed under Caches. `figstyle.py` is shared by the parts.
Every long run goes through `common/memguard.sh <GB>`, which stops the job above that memory:
`common/memguard.sh 3 uv run python -m analyses.motion.<part>.<script>`; `--sample N` makes a trial.

| Part | Files | Old place |
|---|---|---|
| `crests` | geo, mountains, ridges, curves, joined, tiled, hgeo, tamsd, boxdim, dem_resolution, compare_dem, compare_masks, build, check_tiled, check_window, export_paths, fig_joins, run_massif, run_tiled, report_figures; divides, divides_osm, run_divides, crest_paths, run_paths, crest_geometry, crest_figures (step 3); their tests, `README.md`, `report/` (LaTeX report), `paper/` | `ridges/`, `ridges/crests/` |
| `decomposition` | selection, pieces, objects, sums, twoway, run_objects, openings, aggregate, figures, macros (step 1); flights, run_flights, cleaned, raw_igc, check_raw, check_objects, report; their tests | `ridges/` |
| `durations` | phases, fit, figures, macros (step 2), pauses, glide_speed, durations, msd, glide, their tests, `README_vilpellet.md` | `ridges/`, `phases/` |
| `against` | route_cache, run_against, run_pairing, run_clock, aggregate_pairing, aggregate_clock, against_figures, pairing_figures; modules cells, geometry, gyration, dimension, pairing, crest_set, crest_clock; `run_dimension` (box counts of the crest report) | `ridges/` |
| `model` | run_model, corr, autocorr, asymptotic, run_other, other_clock, aggregate_other, synthetic_zeta, model_results, model_figures, model_macros, macros (memory); model, decompose, `intermittency/` (frozen report) | `ridges/`, `ridges/intermittency/` |
| `group` | populations, phase_states, run_group, alpha, memory, durations, model, load, figures, macros | |
| `story` | `motion_story.tex`, `sections/`, `figures/` and `generated/` (written by the scripts, never by hand) | |

## Decomposition (step 1, Q1–Q3)

Run from the root, in this order:

| script | does | writes |
|---|---|---|
| `decomposition/run_objects.py --workers 5` | the five objects per piece (flight, route + clock, route, clock, stasis + jump), lag sums and moments; resumable by chunk, 14 min | `SSD_DISANTE/xc-lab/motion/decomposition/refit_declared_dt5_mask90_q05-4/chunk_*.npz` + `PARAMETERS.md` |
| `decomposition/openings.py` | opening of each piece | `openings.parquet` in the same folder |
| `decomposition/aggregate.py` | chained alpha*, H, bands, zeta(q), collapse, opening check (20 s) | `decomposition/out/full/decomposition.json` |
| `decomposition/figures.py`, `decomposition/macros.py` | figures, macros and table of the note | `story/figures/decomposition_*.pdf`, `story/generated/decomposition_*.tex` |

Run every one through `common/memguard.sh <GB>`. Answer: Q1 mostly topology; Q2 no single H; Q3 topology makes alpha* fall
with the lag, the clock bends zeta(q). Note: `story/motion_story.tex`, section "Decomposition".

## Durations (step 2, Q4)

Run from the root, in this order, every one through `common/memguard.sh 3`:

| script | does | writes |
|---|---|---|
| `durations/phases.py` | the glides, found searches, climbs and breaks of the pieces of step 1, with duration and censoring (a phase cut by a gap; take-off and landing are not gaps); 8 s | `SSD_DISANTE/xc-lab/motion/durations/refit_declared_dt5_mask90_glide1/phases.parquet` + `PARAMETERS.md` |
| `durations/fit.py` | Kaplan-Meier, five laws by censored maximum likelihood above x0 = 15 s and 30 s, AIC, tail score, 90% bands (200 draws of each one-way bootstrap); 50 s on 4 workers | `durations/out/full/durations.json` |
| `durations/figures.py`, `durations/macros.py` | figures, macros and table of the note | `story/figures/durations_{survival,hazard}.pdf`, `story/generated/durations_*.tex` |

Laws: `common/laws.py` (`logpdf`, `logsf`, `loglik`, `fit_law`, `fit_all` with `laws=FIVE`), tests in `common/test_laws.py`. Duration of a phase
as in `groups/phase_terms.py`: end minus start plus the logger interval. Tests: `uv run pytest analyses/motion/durations common/test_laws.py`.
Note: `story/motion_story.tex`, section "Durations".

## Crests (step 3, Q5 first half)

Run from the root, in this order, every python command through `common/memguard.sh 3` (one whole-range job at a time):

| script | does | writes |
|---|---|---|
| `crests/divides_osm.py <window>`, then `--table` | test of the divide network against the OSM crests on the four windows of `dem_resolution.py`, at each constant x0.5 and x2, with the old crest curves as the reference (13 s each) | `crests/out/test/divides_<window>.json` |
| `crests/run_divides.py <alps\|pyrenees>` | whole DEM of the range at 25 m: mountain area, divide network (Scherler and Schwanghart 2020), d_d and HR of every segment, flags at the data edge; Alps 85 s, Pyrenees 50 s, peak 2 GB | `SSD_DATA/xc-lab/motion/crests/bdalti25_stream0.5/` + `PARAMETERS.md` |
| `crests/divides_osm.py --fetch` | OSM crests (natural=ridge, natural=arete) of both ranges, by tiles of 1 degree (the public server refuses a big box), raw responses and README with query and date | `SSD_DATA/xc-lab/motion/crests/osm/` |
| `crests/run_paths.py paths <region>` | segments with d_d >= 3 km and HR >= 100 m, main-branch paths (longest path of each tree, then every hanging branch along its heaviest child), split at turns of more than 135 deg over 500 m, spline, resampling every 10 m, paths of at least 2 km kept; the OSM score; 35 s, 1 GB | `<network folder>_dd3000_hr100_mainbranch_turn135-500_min2000_smooth100_step10/paths_<region>.npz` + `.json` + `PARAMETERS.md` |
| `crests/run_paths.py whole <region>` | the same decomposition of every segment, no selection (diagnostic); 95 s and 30 s, 1.7 GB | `whole_<region>.json` of the same folder |
| `crests/crest_geometry.py` | chained alpha*(s), C(u), box dimension D(r) of the paths of the longest class with 50 paths, bands over paths (200 draws); 2 s | `crests/out/geometry.json` |
| `crests/crest_figures.py` | figures, macros and tables of the note (reads also the strokes caches `..._defl60_...`, `..._defl75_...`, written by the code that was dropped) | `story/figures/crests_{map,lengths,geometry}.pdf`, `story/generated/crests_*.tex` |

Tests: `uv run pytest analyses/motion/crests`. Note: `story/motion_story.tex`, section "Crests" and appendix "The crest method".

## Against the crests (Q5 second half, Q6, Q7)

Run from the root, in this order, every python command through `common/memguard.sh <GB>`. `<paths>` is
`bdalti25_stream0.5_dd3000_hr100_mainbranch_turn135-500_min2000_smooth100_step10`, the crest paths of `crests/run_paths.py paths`.

| script | does | writes |
|---|---|---|
| `against/route_cache.py --workers 5` (3) | the route $R(s)$ of every kept piece, resampled every 10 m; resumable by chunk | `SSD_DATA/xc-lab/motion/against/refit_declared_dt5_mask90_glide1_step10m/` |
| `against/run_against.py` (3) | $\alpha^*(s)$, $C(u)$, share of the bend explained, $D(r)$, gyration tensor, routes against crest paths | `against/out/against.json` |
| `against/run_pairing.py --workers 4` (3) | per piece: distance to the nearest crest path, holds, pull, heading $\cos\varphi$, null routes | `SSD_DATA/xc-lab/motion/against/<paths>_pairing_hold200_pull1000_null2_cos20/` |
| `against/aggregate_pairing.py` (2) | distribution of $|d|$, holds, pull, heading, bands | `against/out/pairing.json` |
| `against/run_clock.py --workers 4` (3) | crest + clock of each piece, 20 draws | `SSD_DATA/xc-lab/motion/against/<paths>_clock20/` |
| `against/aggregate_clock.py` (2) | $\alpha^*(\tau)$, $H$, $\zeta(q)$ and errors of flight, route + clock, crest + clock | `against/out/clock.json` |
| `against/against_figures.py`, `against/pairing_figures.py` | figures and macros | `story/figures/against_{geometry,dimension,gyration,pairing,clock}.pdf`, `story/generated/against_{,pairing_}macros.tex` |

Tests: `uv run pytest analyses/motion/against`. Note: sections "Flights against crests". `run_dimension.py` is the box count of the
crest report, not used by the note.

## Model and memory (Q8, Q9)

Run from the root, in this order, through `common/memguard.sh <GB>`:

| script | does | writes |
|---|---|---|
| `model/run_model.py --workers 5` (3) | per piece: sums of $C(u)$ of the route and of the flight path, MSD of the route in arc length, velocity autocorrelations, 1 s clock speeds | `SSD_DISANTE/xc-lab/motion/model/refit_declared_dt5_mask90_glide1_h10m_u15_v1-300s_clock3600/` |
| `model/autocorr.py` (3; `--plot` redraws) | $C(u)$, $C_v(\tau)$, fits of the tail, check of $M_R$ | `model/out/full/autocorr.json`, `story/figures/memory_{route,velocity,msdcheck}.pdf` |
| `model/asymptotic.py --part semi`, `--part sim`, `--part plot` (1.5) | $\alpha^*$ far beyond the flights from $C(u)$ and the real clocks: formula, Gaussian simulation, figure | `model/out/full/asymptotic.json`, `story/figures/memory_asymptotic.pdf` |
| `model/run_other.py --stage pool`, then `--stage sums` (3; `--workers 4`) | route + other clock of each piece | `SSD_DISANTE/xc-lab/motion/model/refit_declared_dt5_mask90_glide1_otherclock_c4_min100/` |
| `model/aggregate_other.py` (1.5) | route + other clock against route + clock | `model/out/full/other_clock.json` |
| `model/synthetic_zeta.py` (3) | $\zeta(q)$ of the model, after `asymptotic.py` | `model/out/full/synthetic_zeta.json` |
| `model/run_synclock.py --stage real --workers 3`, then `--stage syn --workers 3` (3) | second round, step 2: legs and real clock sums of each piece (moments 1 to 2 in steps of 1/4), then the model of `synclock.py` (laws above x0, empirical below, speed by duration bin) and one synthetic clock per piece | `SSD_DISANTE/xc-lab/motion/model/refit_declared_dt5_mask90_glide1_synclock_x15_bins10_seed20261201/` (`legs_*.npz`, `chunk_*.npz`, `model.json`, `PARAMETERS.md`) |
| `model/aggregate_synclock.py` (1.5; `--plot` redraws) | real against synthetic clock: $\alpha^*_\mathrm{clock}(\tau)$, dip, $\zeta_S(q)$ with bands; checks the real clock against `decomposition.json`. Not in the note yet | `model/out/full/synclock.json`, `model/out/full/synclock.pdf` |
| `model/run_turnback.py --workers 4` (3), then `model/turnback.py` (3; `--plot` redraws) | diagnosis of the turn back: $C(u)$ of the early and late half of the route on fixed cohorts, heading towards the take-off by position, heading against the edge of the mask | `SSD_DISANTE/xc-lab/motion/model/turnback_declared_dt5_mask90_glide1_h10m_split50km_home10_far5km_edge1km/`, `model/out/full/turnback.{json,pdf}` |
| `model/route_memory.py` (3; `--plot` redraws) | $C(u\mid L)$ by class of route length on fixed populations, two-exponential fits and the law of $\ell_2(L)$, check of $\alpha^*(s)$, pooled $C(u)$ against the mixture | `model/out/full/route_memory.{json,pdf}` |
| `model/fit_synclock.py` (3), then `model/run_synclock.py --stage par1 --workers 3`, `--stage par2 --workers 3`, `--stage par3 --workers 3` (variant (iii): simple regressions; `par3v`, `par3u` for one at a time) (3), then `model/aggregate_synclock_param.py` (1.5; `--plot` redraws) | second round, step 3 (parametric clock): the laws of the pieces (T mixture, log v on log T), of the phases (truncated at x0) and of the speeds (glide: one law; break: log-regression on the duration), each fitted on its data with its check (`synfit.py`); the parametric clock on the real (T, v) (i) and with (T, v) drawn from the laws (ii), against the real and the empirical synthetic clock: $\alpha^*_\mathrm{clock}$, dip, $\zeta_S(q)$. Not in the note yet | `model/out/full/synclock_laws.json`, `par1_*.npz`, `par2_*.npz` in the synclock cache, `model/out/full/synclock_param.{json,pdf}` |
| `model/run_legs.py --workers 4` (3), then `model/route_types.py --part types`, `--part legs`, `--part sim` (3) | declared course of each flight: $C(u\mid L)$ by FFVL type, turn points (`course.py`: dynamic programme on the route at 500 m), turn angle and leg laws, $C(u\mid L)$ within legs with one joint law, simulation of the routes as legs joined by turns | `SSD_DISANTE/xc-lab/motion/model/legs_declared_dt5_mask90_glide1_h10m_dp500m_window2km_seg1km/`, `model/out/full/route_types.{json,pdf}` |
| `model/model_figures.py`, `model/model_macros.py`, `model/macros.py` | figures and macros of the two sections | `story/figures/model_{alpha,zeta}.pdf`, `story/generated/{model,memory}_macros.tex` |

Tests: `uv run pytest analyses/motion/model`. Note: sections "An intermittent correlated random walk" and "Memory and long lags".

## The group (Q10)

Run from the root, in this order, through `common/memguard.sh <GB>`; needs the cache of the decomposition and the grouping run of
`methods/group-identification`:

| script | does | writes |
|---|---|---|
| `group/run_group.py --workers 6` (3) | the pieces cut into S, A, G; sums of route + clock, $C(u)$, clock speeds | `SSD_DISANTE/xc-lab/motion/group/refit_declared_dt5_mask90_glide1_d120_eh500_ez300_th45_g120_q0.1_legstate/` |
| `group/phase_states.py` (3) | the phases with the population of each | `phase_states.parquet` in that folder |
| `group/alpha.py`, `group/memory.py`, `group/durations.py` (2) | $\alpha^*$ and the gaps; $C(u)$ and $\ell$; duration laws of S, A, G | `group/out/full/{alpha,memory,durations}.json` |
| `group/crest_memory.py` (2) | $C(u)$ and $\ell$ of the crest paths, the reference of the memory, after `crests/run_paths.py` | `group/out/full/crest_memory.json` |
| `group/model.py --part semi`, `--part far` (2) | model by population, swaps; far beyond the flights | `group/out/full/{model,far}.json` |
| `group/figures.py`, `group/macros.py` | figures, macros and tables | `story/figures/group_{alpha,params,asymptotic}.pdf`, `story/generated/group_*.tex` |

Tests: `uv run pytest analyses/motion/group`. Note: section "The group"; the appendix "Dynamics and geometry of group time" is
moved from `analyses/groups/story` and uses its figures.

## The note

`story/motion_story.tex` and `story/sections/*.tex` read the macros and tables of `story/generated/` (never edited by hand) and the figures
of `story/figures/`. Build: `cd story && latexmk -pdf motion_story.tex`.

## Caches

| disk | folder under `xc-lab/motion/` | written by |
|---|---|---|
| SSD_DISANTE | `decomposition/refit_declared_dt5_mask90_q05-4/` (chunks, `openings.parquet`, `PARAMETERS.md`), `decomposition/logs/` | `decomposition/run_objects.py`, `openings.py` |
| SSD_DISANTE | `durations/refit_declared_dt5_mask90_glide1/` (`phases.parquet`) | `durations/phases.py` |
| SSD_DISANTE | `model/refit_declared_dt5_mask90_glide1_h10m_u15_v1-300s_clock3600/`, `model/refit_declared_dt5_mask90_glide1_otherclock_c4_min100/`, `model/refit_declared_dt5_mask90_glide1_synclock_x15_bins10_seed20261201/` | `model/run_model.py`, `model/run_other.py`, `model/run_synclock.py` |
| SSD_DISANTE | `group/refit_declared_dt5_mask90_glide1_d120_eh500_ez300_th45_g120_q0.1_legstate/` | `group/run_group.py`, `group/phase_states.py` |
| SSD_DATA | `crests/bdalti25_stream0.5/` (divide network), `crests/..._dd3000_hr100/` (selected segments), `crests/..._mainbranch_turn135-500_min2000_smooth100_step10/` (the crest paths of the note; the same without `min2000` before the length cut), `crests/..._defl60_...` and `..._defl75_...` (strokes, dropped), `crests/osm/` | `crests/run_divides.py`, `run_paths.py`, `divides_osm.py --fetch` |
| SSD_DATA | `against/refit_declared_dt5_mask90_glide1_step10m/` (routes), `against/<paths>_pairing_hold200_pull1000_null2_cos20/`, `against/<paths>_clock20/` | `against/route_cache.py`, `run_pairing.py`, `run_clock.py` |

The masks of the decomposition are read from `SSD_DATA/xc-lab/ridges/` (the old crest pipeline); each cache folder has a `PARAMETERS.md`.
