# Motion

Status: started 2026-11-28. Plan and the ten questions: [`plan.md`](plan.md).

Question: how much of the motion of a mountain flight comes from the shape of its path, and how much from the way it is
flown in time?

## Layout

The code is split by part, one subfolder each (`decomposition`, `durations`, `crests`, `against`, `model`, `group`,
`story`). An exception to the flat rule of the lab, chosen 2026-11-28: the crest pipeline alone is about 30 files.
Imports are absolute (`from analyses.motion.<part> import x`), and scripts run from the root of xc-lab:

```
uv run python -m analyses.motion.<part>.<script>
uv run pytest analyses/motion/<part>
```

`out/` (git-ignored) is one per part. The caches on the disks keep their folder names, for example
`/Volumes/SSD_DATA/xc-lab/ridges/`. `figstyle.py` is shared by the parts.

| Part | Files | Old place |
|---|---|---|
| `crests` | geo, mountains, ridges, curves, joined, tiled, hgeo, tamsd, boxdim, dem_resolution, compare_dem, compare_masks, build, check_tiled, check_window, export_paths, fig_joins, run_massif, run_tiled, report_figures; divides, divides_osm, run_divides, crest_paths, run_paths, crest_geometry, crest_figures (step 3); their tests, `README.md`, `report/` (LaTeX report), `paper/` | `ridges/`, `ridges/crests/` |
| `decomposition` | flights, run_flights, cleaned, raw_igc, check_raw, report, their tests | `ridges/` |
| `against` | run_dimension | `ridges/` |
| `durations` | phases, fit, figures, macros (step 2), pauses, glide_speed, durations, msd, glide, their tests, `README_vilpellet.md` | `ridges/`, `phases/` |
| `model` | model, decompose, their tests, `intermittency/` (frozen report) | `ridges/`, `ridges/intermittency/` |
| `group`, `story` | not started | |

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
