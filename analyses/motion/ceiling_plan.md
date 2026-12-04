# Plan: what sets the step between two climbs, the air or the relief? (draft 2026-12-04, after review)

**Status (paused 2026-12-04):** steps 1-2 done and reviewed (`0850009`: `groups/heights.py`, `groups/ceiling.py`, numbers
in `groups/README.md` and the logbook of 2026-12-04). Next: step 3 (T1) with `ceil_c` of `ceiling_refit.parquet`, by
cell class, robust to >= 5 other flights, glides right after takeoff dropped. Then T2, step 5, the report (about three
sessions). Caches on SSD_DISANTE, nothing to recompute.

## Question

The flight is a chain of glides between climbs. The length of a glide is the step of the motion: it feeds the clock (glide
durations) and the route at 1–5 km, where the crests act (`against/`). Two physical scales could set it:

- **the air**: in a convective boundary layer thermals are spaced by about 1–1.5 z_i (Lenschow & Stephens 1980), and a
  pilot can reach about (L/D)·h from a height h above ground;
- **the relief**: in the mountains thermals are triggered on slopes and crests, so the spacing would follow the terrain,
  not z_i.

So: does the glide length scale with the ceiling of the day in the plains (convection-locked) and not in the mountains
(terrain-locked)? And how do pilots spend their height: a fixed fraction of it, or down to a fixed floor above ground?
The group story leaves "a more certain next climb" as a hypothesis; spending more height per glide is its direct sign.

## Why not the first draft (route memory ℓ against the ceiling)

Review of 2026-12-04 (two agents): the tail of C(u) at 3–46 km is set by the declared task (legs chosen before take-off,
turn-backs), and binning by ceiling changes the mix of flight lengths, which moves ℓ by itself. The ceiling of a site-day
is mostly one pilot's climbs (1.7 flights per motion block), so it is circular with the flight. "High base, fly the line"
is pilot lore. A − S at fixed day is already done better within site-day (`groups/decompose.py`).

## Not new

- Ceiling (max climb top above ground per cell-hour) from French paraglider climbs against ERA5: Hernández-Aguayo et al.,
  arXiv:2608.00241, Sec. III.1. Our step 1 is their tool. Their Sec. V lists inter-thermal spacing from the transitions as
  future work, and Vilpellet et al. (arXiv:2601.01293, Sec. VII) list meteorological regimes and solo vs collective
  flights: the same group is heading here.
- Glide length by population S, A, G already exists (`groups/glide_length.py`), not against height.

## Steps

1. **One pass over the fixes**, extending `groups/phase_terms.py` (grouping-run flights, France, plains included; ~10 min,
   one process). Per climb: z_top (max GNSS z in the run; z is absolute, no alt0) and its position. Per glide: chord,
   z at start and end. Ground from `universality/terrain.py` `ground()` (IGN 200 m, France only; NaN outside). So per glide:
   h_start = z_top(previous climb) − ground, h_end = z(next climb start) − ground, height lost, length.
2. **Ceiling of the air**, not of the pilot: per 25 km zone (`groups/zones.py`) × day × 2 h, a high quantile of h_top over
   the climbs of the OTHER flights (leave one flight out); cells with at least 3 other flights. Test: two halves of the
   pilots of a cell give the same ceiling.
3. **T1, spacing against ceiling.** Glide length against the ceiling, log–log, plains against mountains (terrain class of
   `universality/terrain.py`), with pilot fixed effects, month and hour. Prediction: slope near 1 and length ~ 1–1.5 ×
   ceiling in the plains; flatter in the mountains, with lengths near the crest spacing. Glide level, so the flight length
   does not enter.
4. **T2, how height is spent.** Per glide f = height lost / h_start and the floor h_end. Is f or h_end the constant? Then
   G − A of f and h_end within the same flights (same day and air): a more certain next climb means larger f, lower h_end.
5. **Side, cheap: who is closer to the crests** (Matteo's question). Distance to crests of S against flights with a group,
   a join of `against/` pairing rows on (flight_id, piece). A against G needs pairing per stretch: later.

## Later, only if needed

- ERA5 boundary-layer height as an external z_i (the preprint shows it leads the ceiling).
- The peak of the G − A gap of α* at 1230 s (fall significant: 1230 − 2760 s = +0.012 [+0.006, +0.020]).
- MacCready exit test; wind component along the glide; plains route memory (`groups/legs.py`: C above 1/e up to 22.5 km).

## Risks

- Glides between used climbs overestimate the thermal spacing (pilots skip thermals): T1 reads an upper envelope.
- GNSS vertical datum not harmonised across loggers (~50 m), small against a ceiling of 1–2 km.
- Cells with 3+ other flights may be few in the plains; count them first, before any figure.
- Implementation notes from the review: `model/autocorr.py` `stream` does not drop −1 cells (filter rows first, as
  `group/memory.py` does); `decomposition/pieces.read_fixes` drops altitude.
