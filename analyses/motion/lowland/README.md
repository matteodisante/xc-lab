# Lowland: plain, hill and coast flights

Status: reports written 2026-12-07 (started 2026-12-07): `report/lowland_motion.tex` (full) and `report/lowland_motion_synthetic.tex`, with their PDFs. Plan and open steps: [`plan.md`](plan.md).

Question: does the motion of flights over plains, hills and the coast behave like that of mountain flights
(`../mountain_motion`), and do lowland regions differ from each other?

Selection (this folder so far): which candidate flights of the mountain run (`decomposition/selection.py:candidates`,
76 780 flights) are plain, hill or coast, and in which region.

- Plain: at least 90% of the route length over ground < 300 m; hill: at least 90% over [300, 800) m (BD ALTI 25 m
  averaged to 100 m). Same 90% rule as the mountain masks.
- Coast (first, disjoint): more than half of the route within 3 km of the sea, takeoff in a coastal department. Mostly
  ridge soaring on the Normandy cliffs (Commes, Le Havre-Octeville, Fécamp), kept as its own population, not in plain.
- Hill flights with more than 10% of the route in the Alps or Pyrenees masks are dropped (they belong to the mountains).
- Regions by takeoff department (`regions.py`): plain Normandy, Centre-West, Champagne-Yonne, South-West, Paris basin;
  hill East, Massif Central; coast one region.

Answer: plain 11 643 flights (1 154 pilots), hill 2 849 (779), coast 1 210 (296); regions from 865 to 4 539 flights.
Coast flights are almost all outside the grouping run (40 blocks): their blocks must come from site-day
(`selection.sites`), and coast has no group analysis.

Route memory in fixed cohorts (`cohort_memory.py`, `out/cohort_memory/`): C(u) of the pieces with route length in
[20, 40), [40, 80), [80, 160), [160, 320) km, at u below the lower edge only. In the plain the slow decay survives in every
cohort (C 0.74 / 0.71 / 0.67 at 3 / 10 / 20 km for 40-80 km; power exponent beta 0.03-0.09, band < 0.1), but its level grows
with L in every population (plain C at 10 km 0.62 to 0.83, Alps 0.20 to 0.55): the pooled C mixes lengths, and its rise in the
plain beyond 25 km is selection of long straight flights. No memory length: the exponential ell of the plain grows with the
class (64 to 1049 km). Within the flights the lowland route does not reach a random walk (alpha* = 1 - beta/2 ~ 0.97); the
exponential model asymptote of `model/out/lowland/*/asymptotic.json` (`sim`, alpha* -> 0.5) does not apply. Alps: the
exponential fits better in every cohort, ell 9-28 km, also growing with L.

Comparison (`compare.py`, `out/compare/`, numbers in `compare.json`): alpha*(tau) of flight and route per population and of the
flight per region; survival of the four phases; route C(u) of the 40-80 km cohort, group gap G - A, glide alignment with the wind.

Reports (`report/`): twins of `../mountain_motion`, same layout (`report/preamble.tex`); figures in `report/figures/` (written by
`compare.py`, which also copies `cohort_memory.pdf`, `agreement.pdf`, `alignment.pdf`, `map_regions.pdf`), numbers in
`report/generated/lowland_macros.tex` from `report_macros.py` (reads `compare.json`, `cohort_memory.json` and the wind, terrain and
label-check JSONs; `test_report_macros.py`). Compile in `report/` with `latexmk -pdf`.

Files: `terrain.py` (100 m DEM grid, route shares), `run_terrain.py` (per flight run), `regions.py` (populations and
regions), `counts.py` (tables and maps), `label_check.py` (refit state shares near/far from takeoff: coast labels have no
meaning, plain ridge and winch sites are like the other plain flights), `wind.py` + `run_wind.py` (wind from climb drift and
from the glide circle), `wind_alignment.py` (route against wind, ground and air frame); a test beside each.

Motion runs: the parts of `../` with `MOTION_POPULATION=lowland` (`decomposition/selection.py`: every piece of a flight with a
label of `regions.assign`, label in the `range` column) and `--subset <label prefix>` in the aggregators; outputs in
`../<part>/out/lowland/<subset>/`, Alps and Pyrenees in `../<part>/out/mountain/{alps,pyrenees}/`. Coast: only the label-free
flight object; group: plain and hill.

Data and code: cache `/Volumes/SSD_DATA/xc-lab/motion/lowland/terrain_dem100_dt5/flights.parquet` (+ `PARAMETERS.md`),
DEM grid `/Volumes/SSD_DATA/xc-lab/motion/lowland/dem100/`; xc-dynamics `057283c`.

Rebuild, from the root of xc-lab:

```
common/memguard.sh 4 uv run python -m analyses.motion.lowland.run_terrain   # 9 min on 8 workers
common/memguard.sh 3 uv run python -m analyses.motion.lowland.counts        # out/terrain/counts.{json,md}, map_*.pdf
common/memguard.sh 6 uv run python -m analyses.motion.lowland.run_wind --full --workers 8   # 10-16 min
common/memguard.sh 3 uv run python -m analyses.motion.lowland.wind_alignment         # out/wind/full/alignment.{json,pdf}
common/memguard.sh 3 uv run python -m analyses.motion.lowland.cohort_memory          # out/cohort_memory/ (6 s)
common/memguard.sh 2 uv run python -m analyses.motion.lowland.compare                # out/compare/ (reads the JSONs only)
common/memguard.sh 1 uv run python -m analyses.motion.lowland.report_macros          # report/generated/lowland_macros.tex
uv run pytest analyses/motion/lowland
```

Wind cache: `/Volumes/SSD_DATA/xc-lab/motion/lowland/wind_climb60_win60/` (+ `PARAMETERS.md`). Motion caches:
`/Volumes/SSD_DATA/xc-lab/motion/lowland/{decomposition,durations,model,group}/`; order of the runs as in `../README.md`, each
command prefixed by `MOTION_POPULATION=lowland`.
