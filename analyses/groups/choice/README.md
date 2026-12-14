Status: sketch, frozen run · started 2026-12-14 · updated 2026-12-14

# Choice: where does company help a glider?

Simulation sketch (not fitted to flights, no flight data). xc-dynamics at `057283c`; the sketch does not use it.

## Question

Does social information (seeing gliders climb nearby) help a glider only where alternative routes are reachable and the good one is unknown?

## Answer

- Company gains distance only where the glider can choose between routes. In a corridor no wider than the glider's own sight (W/r = 0.5, 1) the gain is 0; it reaches Δlog = 0.124 at W/r = 8 (thermal supply matched). Thermals everywhere (λ/r = 1.5) leave nothing to learn (Δlog = 0.003).
- Streets parallel to the wind give a large gain when they are unknown (Δlog = 0.60 at S = 6 r, perfect streets); it falls as the streets blur (0.07 at σ/S = 0.4) to the Poisson value (0.10).
- The gain switches on when the glider ahead comes into social sight: zero for R ≤ 2r on every layout, on between 2r and 4.5r (V·stagger = 3r), saturated beyond about 6r (streets S = 6 r: 0.12 at R = 3r, 0.48 at 4.5r).
- A street that is known (start on it, or visible from afar) removes the gain at matched difficulty (S = 6 r: ≤ 0.02; S = 3 r: 0.12). Wind at the same thermal density lowers the gain (0.091 at u = 0, 0.005 at u/V = 0.8) because solo gliders arrive more often; with the density retuned to keep solo arrival at 0.38 it stays near 0.10.

## Model

A strip x in [0, L], y in [-W/2, W/2], goal at x = L, wind u along +x. Thermals fixed to the ground, climb rate c: Poisson, or on streets parallel to the wind (spacing S, lateral jitter σ, same total density). N gliders start one after the other. Rule: leaving a thermal, or when a new one becomes known, fly to the known thermal that maximises forward ground progress per height spent; if none, glide downwind. Own sensing within r; social sensing: thermals under gliders climbing within R. Outcome: Δlog = mean over gliders of log(x_final / L), social ON minus OFF on the same fields and starts (clipped to x_final ≥ 0.5).

| parameter | value |
|---|---|
| L, r, R | 60, 1, 6 (sweeps; `P0` default R = 4) |
| airspeed V, sink s, hmax, c | 1, 1/8, 1.25, 1 (glide range 10 r) |
| N gliders, stagger, dt, margin | 8, 3, 0.25, 0.02 |
| wide strip W; baseline spacing λ = ρ^-1/2 | 40 r; 2.5 r |
| seeds B | 400 (corridor, wind, density), 300 (rest), 900 (big control runs) |
| options of `run_point` | `street = (S, σ)`; `snap` (start on a street); `vis` (glide toward the nearest street when no thermal is known) |

Route freedom F = mean |y(x*) - y_start| / r at x* = 20 r, measured on the solo (OFF) runs, is reported next to Δlog.

Paired outcomes (keys of every sweep point, added 2026-12-14; same glider with and without company, so no selection of arrivers):

- `dspeed_paired` = [mean, SE] over seeds of the per-seed mean, over gliders arriving in both runs, of 100 (v_on - v_off) / v_off, with v = L / (t_arr - t0); seeds without such a glider are dropped.
- `n_pairs` = number of such gliders, summed over seeds.
- `route_changed` = share of gliders whose lateral position at x* = 20 r differs between the runs (|Δy| > 1e-9).
- `land_changed` = share of gliders whose final x differs between the runs (|Δx| > 1e-9).

Streets are taken as known input from the boundary-layer literature: Etling & Brown 1993 (Boundary-Layer Meteorol 65:215, doi 10.1007/BF00705527); Weckwerth et al. 1997 (Mon Weather Rev 125:505). The spacing and the jitter are free parameters here.

## Map

| question | sweep (`sweeps.py`) | JSON | figure (`figures.py`) |
|---|---|---|---|
| Gain against corridor width, wind, thermal density | corridor, wind, density | `results.json` (frozen) = corridor + wind + density | `summary.png`, `summary_Fang.png` |
| Where in (W, λ) does company matter? | phase | `phase.json` | `phase.png` |
| Gain against street sharpness, with and without wind | streets | `streets.json` | `streets.png`, `tracks.png` |
| Does a known street remove the gain? (start on street, visible streets) | streets_test | `streets_test.json` | `streets_test.png` |
| Same, at equal solo difficulty (λ tuned for solo arrival 0.40) | streets_matched | `streets_matched.json` | `streets_matched.png` |
| Where does the gain switch on with social sight R? (start spread fixed at 6 r) | threshold | `threshold.json` | `paper/choice_threshold.pdf` |

`sim.py` is the model; `test_choice.py` covers every number quoted here. Documents: `story/choice/paper_choice_{outline,prose}.tex` and `meetings/2026-12/choice_sketch/choice_sketch_slides.tex`; their figures come from `paper_figures.py` (→ `out/paper/`), their numbers from `numbers_tex.py` (→ `story/choice/choice_numbers.tex`, checked by `test_numbers.py`).

## Data and code version

The frozen run in use is `out/frozen_v2/` (git-ignored, nine JSON files): the six of `out/frozen/` (kept unchanged) with the paired keys added (`dspeed_paired`, `route_changed`, `land_changed`; old keys identical), plus `threshold_tau.json` (does the R threshold move with τ and start spread?), `phase_sparse.json` and `corridor_wide.json`. Code, tests and documents read `frozen_v2`. Wall time of the full set of sweeps is about 40 min on 7 cores. Matched thermal spacings (wind, streets_matched) are constants in `sweeps.py` taken from the frozen run, not re-tuned; (ref, S = 6, σ = 0) never reaches the target 0.40 (solo arrival plateaus at 0.30-0.35), so λ = 2.5 is the closest of a scan.

Two extensions in `out/frozen_v2/` (supervisors' question: sparser thermals, wider corridors; both in `paper_figures.py` and `numbers_tex.py`):

- `phase_sparse.json`: same W as `phase.json`, λ/r = 6-15, B = 300. The gain returns toward zero at rare thermals: W/r = 40, λ/r = 15 gives Δlog ≈ 0.03 while the solo shortfall is 1.77 (limit ln(L/ℓ) = 1.79). The map merges both runs (λ/r 1.5-15).
- `corridor_wide.json`: raw corridor points at W/r = 24, 48, 64, 128 (λ = 2.5, B = 400). The gain is flat beyond W/r ≈ 8, at the plateau value 0.104 ± 0.006 (inverse-variance mean of the seven raw points with W/r ≥ 8; macros `ChCorrPlateau`, `ChCorrPlateauSE`).

## Rebuild

From this folder, every python command through memguard:

```
M=/Users/matteodisante/local_master_thesis/xc-lab/common/memguard.sh
$M 3 uv run --with numpy --with matplotlib python sweeps.py corridor    # also: wind density phase streets streets_test streets_matched all
$M 3 uv run --with numpy --with matplotlib python figures.py all        # from out/frozen; --run . for fresh sweeps
$M 3 uv run --with numpy --with matplotlib --with pytest python -m pytest -q test_choice.py
CHOICE_SLOW=1 ...pytest...   # rebuilds one point per sweep family and compares with out/frozen exactly
```

Sweeps write `out/<name>.json` (corridor, wind and density separately, not as one `results.json`).
Workers: 7 at about 100 MB each.
