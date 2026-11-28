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
| `crests` | geo, mountains, ridges, curves, joined, tiled, hgeo, tamsd, boxdim, dem_resolution, compare_dem, compare_masks, build, check_tiled, check_window, export_paths, fig_joins, run_massif, run_tiled, report_figures, their tests, `README.md`, `report/` (LaTeX report), `paper/` | `ridges/`, `ridges/crests/` |
| `decomposition` | flights, run_flights, cleaned, raw_igc, check_raw, report, their tests | `ridges/` |
| `against` | run_dimension | `ridges/` |
| `durations` | pauses, glide_speed, durations, msd, glide, their tests, `README_vilpellet.md` | `ridges/`, `phases/` |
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
