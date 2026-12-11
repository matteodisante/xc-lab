# Independent recompute of v8_thermal, v8_lead, v7_clock_past (2026-12-11)

Own code (not the estimators of the scripts), from their cached inputs. Scripts: /private/tmp/claude-501/s/577265401111/scratchpad/recompute_v2/ (thermal_rc.py, thermal_band2.py, lead_rc.py, clock_rc.py, sanity.py, sanity2.py).
Bands: mine are pilot-only cluster bootstraps, 200 draws, 95% percentile (the published ones are 1000 draws, pilot x day x site), so they are NOT comparable; only point values are checked.
Match = within 5%, or inside the published band for values near 0.

## 1. Thermal, HM, variant full (R 300 m, PRE 5 min, PAST 20 min)

| quantity | published | recomputed | match |
|---|---|---|---|
| arrivals, all (json sums) | 12 896 142 | 12 896 142 | Y |
| occupied / recent / cold / mixed (all) | 719 933 / 457 416 / 9 625 742 / 2 093 051 | same | Y |
| arrivals in sets with 2 classes | 2 556 955 | 2 556 955 (occ 689 268, rec 430 745, cold 1 436 942) | Y |
| sets (hotspot x day) kept, any two classes | not quoted | 450 343 | - |
| sets in contrast oc / rc (found) | 282 225 / 286 233 | 282 225 / 286 233 | Y |
| occupied - cold, found (set-weighted) | +0.00464 | +0.00464 | Y |
| recent - cold, found (set-weighted) | -0.0540 | -0.0540 | Y |
| occupied - recent, found | +0.0394 | +0.0394 | Y |
| occupied - cold, speed | -0.0185 | -0.0185 | Y |
| recent - cold, speed | +0.1363 | +0.1363 | Y |

Found base rates, HM (arrivals in kept sets, found defined):

| class | pooled over arrivals | set-weighted, sets of the contrast (published mean_1/mean_0) | unweighted mean of set means |
|---|---|---|---|
| occupied | 0.2222 | 0.1926 (oc), 0.2168 (or) | 0.2047 (oc) |
| recent | 0.1461 | 0.1195 (rc), 0.1774 (or) | 0.1310 (rc) |
| cold | 0.1677 | 0.1880 (oc), 0.1734 (rc) | 0.2364 (oc), 0.2140 (rc) |

Set weighting matters. With each set counting once (no weight by its arrivals) the contrasts are: occupied - cold found -0.032 (weighted +0.005), recent - cold found -0.083 (weighted -0.054), occupied - cold speed +0.10 (weighted -0.02), recent - cold speed +0.23 (weighted +0.14). Pilot-only bands of the unweighted values: oc found [-0.0144, -0.0095], rc found [-0.068, -0.0635]. So "occupied - cold = 0 on found" holds for the arrival-weighted estimator and not for the equal-set one; the sign flip comes from small sets (few arrivals) behaving differently from big ones.

Band caveat: in the pilot-only bootstrap the percentile band excludes its own point (oc found point +0.0046, band [+0.0098, +0.0138]; the draws are centred near +0.012). Cause: when pilots are dropped, small sets lose a side and leave the estimator, so the mix shifts toward big sets. The published three-factor band [-0.014, +0.021] contains the point, but the same selection effect acts there; the width hides it. Not a bug in the point values.

## 2. Lead, HM, L = 2000 s (lead windows 75 143, side-by-side 260 404)

| quantity | published | recomputed | match |
|---|---|---|---|
| role-swap pilot-pair-days (lead) | 14 219 | 14 219 | Y |
| role-swap windows follower / leader | 26 840 / 26 828 | 26 840 / 26 828 | Y |
| role swap, net speed (km/h) | +0.0957 [-0.198, +0.412] | +0.0957 (pilot-only band [-0.027, +0.212]) | Y |
| role swap, climb rate (m/s) | +0.00872 [-0.0103, +0.0289] | +0.00872 (pilot-only band [+0.002, +0.015]) | Y |
| side-by-side, random roles, net speed | +0.0047 [-0.086, +0.108] | -0.0022 (sd over 50 assignments 0.013; pilot-only band [-0.039, +0.043]) | Y (near 0, inside the band) |
| side-by-side pilot-pair-days (assignment 1) | 64 373 | 64 487 (differs by assignment) | Y (0.2%) |

L = 1000 s: pilot-pair-days 15 121 (same), windows 28 898 / 28 891 (same), net speed +0.1290 (published +0.1290), climb rate +0.0114 (published +0.0114); side-by-side net -0.0039 (published near 0).
Note: my pilot-only band for the climb-rate role swap at L = 2000 excludes zero ([+0.002, +0.015]); the published three-factor band includes it. The claim "no leader/follower effect" rests on the wide three-factor band.

## 3. Clock, HM, L = 2000 s, D = tau* (2285 s), G_past - A_past

Own recompute from the ITT cache (windows of HM pieces, elapsed >= D, one real pair interval over the past for G, no contact touching the past and stretch label not G for A, flights with both sets). Not rebuilt: the availability filter on distance-from-take-off and past straightness (needs the coarse routes).

| quantity | published raw (unweighted) | recomputed unweighted | match | published weighted (headline) | recomputed, partial weights |
|---|---|---|---|---|---|
| G windows / A windows | 46 340 / 71 477 | 46 365 / 71 493 | Y (0.05%) | | |
| flights with both | 6 562 | 6 565 | Y | | |
| glide speed, G - A (km/h) | +0.0906 | +0.0909 | Y | +0.1709 [-0.464, +0.818] | +0.366 (elapsed decile x hour tercile only) |
| climb rate, G - A (m/s) | -0.03265 | -0.03265 | Y | -0.0224 [-0.0715, +0.0403] | -0.0094 (same partial weights) |

The unweighted values reproduce. The weighted headline values are not reproduced: the weights have four factors (elapsed decile x hour tercile x distance quintile x past-straightness quintile) and I rebuilt only the first two. With these two the point values move (glide +0.37, climb -0.009) but stay inside the published weighted bands, so the weighted numbers are plausible, not verified. Pilot-only band of the unweighted climb-rate difference: [-0.052, -0.014] (excludes zero); the published three-factor raw band is [-0.097, +0.028].

## 4. Sanity check of "found" and the classes (HM, 3 occupied + 3 cold arrivals, random_state 11 / 12)

Each timeline printed from the pass-1 tracks (others inside the disc in the last 20 min with their climb flag, the arriving pilot's next climb starts with distance to the hotspot centre).
- Occupied #0 (hot 5909, 12:15:23): occupant climbs 1000 s before the arrival, found 0, next climb start +550 s at 785 m. Class and found right.
- Occupied #1 (hot 5630, 12:42:08): occupant climbs at -964 ... -300 s ; next climb starts +695 s at 6.0 km. found 0 right.
- Occupied #2 (hot 5768, 11:41:37): occupant climbing -298 s, arriving pilot starts a climb at +5 s, 192 m from the centre. found 1 right.
- Cold #3 (hot 7120): nobody inside in 20 min; next climb +375 s at 4.3 km. found 0 right.
- Cold #4 (hot 11919): nobody inside; no climb start in 900 s. found 0 right.
- Cold #5 (hot 6049, 11:38:42): a plain 300 m disc says occupied (another pilot's climb point at -230 s, 298 m from the centre). The pipeline says cold because that point lies 158 m from hotspot 6796, and each track point is assigned to its NEAREST hotspot within 300 m (hotspots 6049 and 6796 are 350 m apart, so the 300 m discs overlap). Not an error, but the docstring says "disc of 300 m"; the real rule is nearest hotspot within 300 m. Worth one sentence in the methods. found 0 right.
Result: 6 of 6 consistent with the implemented rule; 5 of 6 also with the plain-disc rule.
