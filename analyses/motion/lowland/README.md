# Lowland: plain, hill and coast flights

Status: selection done 2026-12-07 (started 2026-12-07). Motion analyses (Part I of `mountain_motion`) not run yet.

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

Files: `terrain.py` (100 m DEM grid, route shares), `run_terrain.py` (per flight run), `regions.py` (populations and
regions), `counts.py` (tables and maps), tests `test_terrain.py`, `test_regions.py`.

Data and code: cache `/Volumes/SSD_DATA/xc-lab/motion/lowland/terrain_dem100_dt5/flights.parquet` (+ `PARAMETERS.md`),
DEM grid `/Volumes/SSD_DATA/xc-lab/motion/lowland/dem100/`; xc-dynamics `057283c`.

Rebuild, from the root of xc-lab:

```
common/memguard.sh 4 uv run python -m analyses.motion.lowland.run_terrain   # 9 min on 8 workers
common/memguard.sh 3 uv run python -m analyses.motion.lowland.counts        # out/terrain/counts.{json,md}, map_*.pdf
uv run pytest analyses/motion/lowland
```
