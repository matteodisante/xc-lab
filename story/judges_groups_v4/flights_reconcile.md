# Reconciliation of the three flight counts (126226 / 126221 / 126233), 2026-12-10

For Methods (3 lines):
1. The manifest (126233 ids, sha d9711748) is the set of flights with a departure in both senses (raw-fix exit beyond 3 km and coarse-route exit); the 279 flights with only the raw-fix departure are out, and the groups numbers mask the 212 extra flights of the group cache with `load.in_population`.
2. The companion paper counts 126221 = the 12 manifest flights fewer that have no kept piece with a glide (4 with no kept piece, 8 with pieces but no glide); the groups pipeline counts 126226 = the 7 manifest flights fewer that have no UTC start time (`start_utc` NULL in the viewer index), so the identification run never saw them and they cannot be in a contact.
3. None of these 19 flights is in the 43426 flights of the frozen intent-to-treat tables (all in the manifest), so no windowed number depends on them; only the flight counts of the S/A/G description (126226) differ from the companion's.

## Per-set differences (computed from the caches, read-only)
- Manifest 126233 = group cache flights inside the manifest (126226) + 7 manifest flights missing from the group cache.
- The 7 (ids 20040703, 20150770, 20229869, 20229968, 20229981, 20230078, 20241329): `start_utc` NULL in `thermal-cells.sqlite3`, so `grid.archive()` of the identification drops them. They have 1-2 pieces and 4300-11500 s of flight in motion's decomposition. Not in the group cache, hence in no S/A/G stretch and no ITT window.
- Motion `NFlightsAll` 126221 = flights with at least one decomposition piece with n_glides >= 1 (`aggregate.MIN_GLIDES`) among the 126233; 126229 flights have a piece, 126221 have a piece with a glide. The 12 excluded are all in the group cache (so they count in 126226) but none is in the ITT table.
- Group cache 126438 flights (126429 with a raw-fix departure) = 126226 in the manifest + 212 outside it (177 have no coarse-route departure, 35 are not in the departure table; 206 of the 212 have a raw-fix departure). These 212 are masked from every groups number since the manifest change (`v4.py` line 185, `summary_sag.py`, `matched.py`, `load.read_meta`); the v4/v5/v6 JSONs carry the manifest hash and `flights_in_table` = 43426.
- Can a difference change a number? The 12 and the 7 are in no group window; the only indirect effect would be a missing partner for a flight of the table, which needs a UTC clock the 7 do not have. 7 of 126233 flights (0.006%).
