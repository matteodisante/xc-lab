# What shapes C(u) of the mountain routes: turns, legs, ridges, closed flights

Status: 2026-12-08, data done (four scripts, not committed); next: adversarial check, then rewrite of mountain_motion
(extended + synthetic). Nothing in the reports is changed yet.

## Questions (Matteo, 2026-12-08)

1. What causes the shape of the measured route C(u), given that at 3-10 km it equals the C of the main ridge lines?
2. What shape would C(u) have without the turns, and what asymptotic motion (the clock is a mean speed at long lags)?
3. What role do the turns play, at which scale?
4. Can the closed flights (triangles) be used, and for what?

## Findings (mountain = Alps + Pyrenees; turn-back = reversal >= 120 deg between the 3 km chords before/after a point)

- **Figure asked by Matteo:** `model/autocorr.py:semilog_figure` -> `story/figures/memory_route_semilog.pdf` (a: linear C with
  the negative lobe; b: semilog). Exponential fitted from 3.4 km (C < 1/2) to the regime break `regime_break` (last lag where
  the exponential stays within 5% of C) = 34.1 km: l = 14.1 km, rms log C 0.022; power law beta = 0.89, rms 0.18. C <= 0 from
  54 km. The note's tail fit (to 39.8 km, l = 13.6) differs slightly: the rewrite must pick one.
- **Turns act from ~3 km** (`model/turn_decomp.py` -> `model/out/full/turn_decomp.json`): pairs with no turn-back in between
  p0 = 0.75 at 8.1 km, 0.5 at 26.5 km; the across-turn part of C already -0.055 at 3 km, -0.09 at 10 km. Turn-backs 2.6 per
  100 km, 79% of open flights have one, mean cos of the angle -0.91.
- **Independent reversals explain C up to ~35 km, not the lobe.** Parameter-free C_pred = sum_n p_n(u) C_0(u) m^n (C_0 = pairs
  with no turn-back between, m = <cos psi>) against the same-weighted sum_n p_n C_n: 0.332 vs 0.355 at 10 km, 0.111 vs 0.105
  at 31 km, 0.068 vs 0.030 at 45 km, +0.03 vs -0.07 at 65 km, +0.02 vs -0.12 at 96 km. The lobe needs correlated returns
  (coming back along the way out: the course), not independent reversals. The break (31-45 km) matches the 34 km bar.
  Note: C(all) (one weight per flight) differs from sum p_n C_n (pair-pooled) by up to 0.05: compare like with like.
- **Without turns: slow decay, no scale within flights.** Cut at turn-backs (`model/noturn_memory.py`, `noturn_memory.json`):
  C = 0.57 at 10 km, 0.44 at 31 km, 0.23 at 96 km, never <= 0; Dist libre (115 flights, up to 10 km): 0.63 at 10 km.
  But: (a) the level rises with the stretch length (cohorts, C at 10 km 0.48 / 0.55 / 0.63 / 0.69 for 10-20 / 20-40 /
  40-80 / 80-160 km): part selection or heterogeneity; (b) it depends on the threshold: l = 286 / 96 / 66 km at 90 / 120 /
  150 deg. Robust statement: without reversals the memory decays slowly, l >~ 50 km, beyond the scale of a flight.
- **Same leg memory in closed flights** (`model/run_closed.py`, cache `/Volumes/SSD_DATA/xc-lab/motion/closed_turnbacks_d0-500_W3000_thr120/`,
  `closed.json`): 68 877 closed mountain flights (41 453 triangles, 26 214 FAI, 585 A/R, 625 quad), twice the open ones.
  C noturn closed - open = -0.017 / -0.008 / -0.037 / -0.066 at 5/10/20/30 km. By type it varies (FAI below, A/R above): the
  120 deg threshold cuts triangle corners unevenly. Whole routes: closed C crosses 0 at ~12 km (open ~45 km); triangle cohorts
  have their minimum at u/L ~ 0.45, down to -0.51 at L = 150-200 km (ideal triangle: -0.5 between L/3 and 2L/3). The
  course geometry sets the lobe.
- **Ridges** (`against/ridge_turns.py`, `against/out/ridge_turns.json`): main-branch ridge paths C = 0.58 at 3 km, 0.32 at
  10 km, close to the routes as a whole (0.30) but far below the route legs (C_0 = 0.62 at 10 km; even the shortest cohort
  0.48). Turn-backs sit only mildly closer to ridge ends than random route points (within 500 m of a stroke end 0.505 vs
  0.443; of a main-path end 0.38 vs 0.31). Ridge orientation field G(r) = <cos 2 dphi>: 1/e at 2.5 km, ~0.01 at 10 km,
  globally isotropic (axial order 0.0006); route legs: 1/e at 27 km, 0.12 at 50 km, global axis 0.059 (pilots' preferred
  directions).

## Interpretation (to be checked adversarially before writing)

- C(u) = legs with long memory, renewed by reversals. The reversals make the 14 km exponential; the course (coming back)
  makes the negative lobe from ~35-45 km. In closed flights the course is imposed and the lobe comes at ~12 km.
- The route = ridge-line match at 3-10 km is a numerical coincidence of two different mechanisms: the ridges bend; the routes
  are straighter than the ridges (legs) and lose their heading by reversing. This corrects the reading of Sec. "Do the routes
  have the geometry of the crests?" (take-home "the routes bend like the main ridge lines"): the numbers stay, the
  mechanism changes. The follows/jumps section (place, not shape) is untouched.
- Turns are not mainly caused by ridge ends (weak enrichment).
- Asymptote without turns: the ridges cannot carry a memory beyond ~3 km (no orientation order); the long leg memory is the
  pilot's (preferred regional direction, the chain axis or the goal). C of the legs decays (l >~ 50 km), so in a massif with
  the same statistics and no borders the motion would end diffusive (alpha* -> 1/2), but only at scales >> 100 km, beyond any
  flight; within flights the legs are nearly ballistic. A real massif confines the motion in the end. Not "random walk
  because of the ridges".
- Model consequence (Sec. "Where does H go"): the exponential tail with l = 13.6 km is the reversal scale; the model's RW
  limit is the limit of independent reversals at that rate; it misses the lobe because returns are correlated (already said
  in Sec. "Why below 1/2", now with a measured mechanism).

## Next

1. Adversarial check (2 strong agents, opposite mandates: "find what is wrong or unsupported" vs "reproduce and verify"),
   on the five interpretation points above, with the JSONs and scripts listed. Points to press: the selection in C_0 and
   in the cohorts; the threshold dependence; G(r) of all strokes is dominated by side crests (the main paths alone may
   have order: compute G on the main-branch paths if it decides a claim); the weighting gap C(all) vs sum p_n C_n; same-flight
   pairs in the route G.
2. Rewrite mountain_motion (extended + synthetic, `\changed{}`), skill lab-report: geometry section (mechanism), long-lag
   section (figure memory_route_semilog with C_0 and C_pred added, bar = where independent reversals stop working), "why below
   1/2" (lobe = correlated returns; closed flights as the test with their geometry), takeaways and abstract. Macros from the
   JSONs, tests for every quoted number (the four scripts already have tests for their estimators).
3. Commit: the four new scripts + tests, autocorr.py (regime_break, semilog_figure) + test, this file.

## Later, only if needed

- G(r) on the main-branch paths and on valley axes (the chain axis is in where the massifs lie, not in crest orientations).
- Leg memory by population (plain/hill) with the same cut: is the long leg memory universal?
