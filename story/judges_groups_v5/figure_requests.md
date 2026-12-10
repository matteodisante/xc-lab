# Figure requests after the decisive tests (2026-12-11)

The texts already quote the decisive numbers through macros and tables (t:null, t:bounds, t:diff,
t:nearpast). The three figures below still draw the old paired numbers; their captions say so and
point to the tables. Source: the decisive-tests JSON written by `analyses/motion/group/decisive.py`
(keys below are its paths; the macros in `story/groups_numbers.tex` are `GrpDec*`).
Common rules: one scale (fraction of the relief contrast LL - HM at the same reading lag,
`t5/contrast/{710,1500,2760}/LLminusHM`), one lag per L (the reading lag), L given in minutes
(17/33/67 min), at most 3-4 series per panel, palette from `common/palette.py`.

## F1 `design_ladder` (paper Fig. ladder, deck step 4)

- Panel a, "label from the future, company impossible": known-null rows, HM, L = 1000 and 2000 s,
  design 1 (contained) and design 2, frames real / near miss / time-shifted placebo, at tau* and
  20 min: `t2/{1000,2000}/high/{d1c,d2}/{real,near,plc}_{tstar,t20}/gap`.
  Points with 90% bands; x = gain as % of the same-lag contrast.
- Panel b, "label from the past": headline unpaired past-only, D = 10/20/38.1 min, HM,
  L = 1000/2000/4000 s: `t1/{L}/high/nopair/{D}/gap`, same x scale.
- Optional panel c: same-draw differences design - past-only (unpaired),
  `t3/{L}/high/{d1,d2}_minus_past_nopair/{D}`, with the zero line.
- Drop the current lag axis in hours (it mixed 1000 s with 2.6 h).

## F2 `bounds_forest` (paper Fig. bounds, deck step 5)

- Headline unpaired estimator, `t1/{L}/{terr}/nopair/{D}/gap`, rows terrain (LL, LM, HM) x L
  (17/33/67 min), markers D = 10/20/38.1 min (three shades).
- x = estimate and band as % of the LL - HM contrast at the same reading lag; shaded strip at
  +-10% and +-17% (the "tenth" and "sixth" quoted in the text).
- Mark the one cell whose band excludes zero (HM, L = 1000 s, D = 10 min).
- The paired variant moves to an SI figure with the same layout, or stays as table t:pastpaired.

## F3 `near_miss` (paper Fig. near miss, deck step 6)

- Forest of the three contrasts GA (group - alone), PA (near miss - alone), GP (group - near miss)
  at the reading lag, HM, L = 2000 s, for D = 10 and 20 min, two label versions:
  all passers `t4/2000/high/near/{600,1200}/{GA,PA,GP}` and earlier passers only
  `t4/2000/high/near_past/{600,1200}/{GA,PA,GP}`. Six cells, at most 3 series per panel
  (one panel per label version).
- Same x scale as F1/F2. Title: "Near misses and groups are not distinguishable".

## Deck versions

F1-F3 at 16:9 slide size, one panel per slide if needed, fonts >= 9 pt after scaling,
legend inside the free corner. Files under `meetings/2026-12/groups_paper/` keep the current names
with a `_slide` suffix.
