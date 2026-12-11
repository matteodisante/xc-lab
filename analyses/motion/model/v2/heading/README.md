Status: step 0 run on the full relief80 population, 2026-12-11 (xc-lab uncommitted, xc-dynamics not used).

# Heading persistence: wind, terrain axis or noise?

Question: what keeps the heading of a soaring flight correlated over tens of km? Three candidates, each one coefficient of
`dθ = −a_w sin(θ−θ_wind) ds − a_n c(x) sin 2(θ−φ_n(x)) ds + √(2 D_θ) dW` (+ turn-backs, measured elsewhere):
A1 wind (flight-wide direction), A2 terrain axis φ_n(x) (valley / ridge direction), A3 turning noise only.

Populations per terrain (LL / LM / HM): `open` = open-class flights, route after the departure; `outward` = departure to farthest point of every flight.

| Script | What it does | Output (`out/step0/`) |
|---|---|---|
| `axis_field.py` | structure tensor of the 200 m DEM (σ_d 400 m, σ_i 1.5 / 3 / 6 km, normalized convolution for NaN): axis φ_n, coherence c, energy | maps in `/Volumes/SSD_DATA/xc-lab/model_v2/terrain_axis_dem200_sd400_si*` (SSD_DISANTE has 1.8 GB free) |
| `heading.py --stage build` | per flight sums for M1-M4, one file per chunk (resumable) | `/Volumes/SSD_DISANTE/xc-lab/model_v2/heading_flights_dep3km_h250_sig1.5-3-6_null4` |
| `heading.py --stage summary` | weighted sums, pigeonhole bootstrap pilots × days (200 draws, 95%), every number | `step0_heading.json` |
| `heading.py --stage figures` | the four figures | `m1_heading_memory`, `m2_wind`, `m3_terrain_alignment`, `m4_drifts` (.pdf, .png) |
| `test_heading.py` | synthetic axis field, angle wrap, glide labels, regression recovering known a_n, a_w, D from a simulated walk, JSON keys and ranges | |

Measurements: M1 C(u) and R² (heading memory, plateau or decay); M2 angle β between mean heading (or chord) and downwind direction; M3 order S = mean cos 2ψ against a null
(whole route rotated about the take-off, 4 draws), ΔS = S − S_null per coherence bin; M4 least-squares drift coefficients between consecutive glide steps far (1.5 km) from any turn-back,
data against the rotated null, plus a lag-2 control (predictor two steps before the response) because independent errors in the coarse headings can fake a restoring drift in the adjacent regression.
The lag-2 estimate is itself attenuated (the heading decorrelates over 1.5 km; on a noise-free simulation with a_n = 0.3 it returns 0.13), so adjacent and lag-2 bracket the coefficient.

Run (repo root, `PYTHONPATH=.`, every command through `common/memguard.sh`): `axis_field` (15 s per σ_i, 1.3 GB), `heading --stage build --workers 4` (106 s wall, memguard 5.5 GB), `--stage summary` (5 s), `--stage figures`; `--sample 0.02` for a debug run.
Frame Lambert-93 throughout (DEM, wind, `lx`, `ly`); `z["i"]` of the turn-back cache indexes populations.parquet, the flights row is chunk offset + position.

## Step 1b (inputs of the process, `inputs.py`, 2026-12-11)
`inputs.py --stage build|summary|figures` (same populations and bootstrap as step 0; per-flight sums on `/Volumes/SSD_DISANTE/xc-lab/model_v2/inputs_flights_dep3km_si3`, 99 s build with 6 workers, 23 s summary) writes
`out/step1b/inputs.json` and one figure per item: i1 heading noise G(u) = σ_η² + D u, i2 κ_n from I1/I0 = ΔS, i3 goal direction held out and κ_g(|w|), i4 relaxation of cos 2ψ fluctuations against the
heading SDE, i5 reset at stops, i6 axis correlation length against random straight lines. Tests in `test_inputs.py`. Stops use the coarse (500 m) polyline of the cache, not the raw fixes.
