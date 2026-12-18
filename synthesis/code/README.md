# synthesis

Status: working, 2026-12-17 (started 2026-12-17). xc-dynamics commit 057283c. Flights logged at 1 Hz only.

Question: from the cleaned fixes of the flights logged every second (1 Hz) and their phase labels, what are the chained MSD*(tau), alpha*(tau) and the diffusivity K(tau) of the open flights of lowland (LL), low mountains (LM) and high mountains (HM), and why must the MSD be chained?

Answer:
- Flights used (open, 1 Hz, with pieces): LL 10,686, LM 7,806, HM 12,683. The frozen paper run (logger up to 5 s) had LL 11,218, LM 9,107, HM 16,344.
- Fitted constant alpha (mean of alpha*(tau) from 500 s on, 95% band over flights): LL 0.968 [0.967, 0.969], LM 0.921 [0.919, 0.923], HM 0.852 [0.848, 0.855].
- Without the chain the curve explodes. All 31,175 flights pooled (LL + LM + HM, one population): the naive MSD(tau), each lag on its own, gives alpha 1.43 at the last lag (21060 s), the chained one 0.93. At 1000 s the two still agree (chained / naive 0.91 / 0.89). The bands of the two alphas never overlap again from 710 s, and the naive alpha is above the chained one from 2760 s on. The naive alpha goes above 1 (faster than ballistic), which a bounded speed cannot do: the long lags see only the long pieces, so the curve mixes a change of lag with a change of pieces. The chain removes the second.
- Against the frozen paper curves, alpha*(tau) differs by at most 0.069 (LL), 0.060 (LM), 0.046 (HM), always at 10 s. The frozen run used flights logged up to 5 s, so these differences include the change of cadence as well as the new terrain labels. At 1000 s and 9350 s (new / frozen): LL 0.95 / 0.95 and 0.98 / 0.98, LM 0.91 / 0.91 and 0.93 / 0.93, HM 0.85 / 0.85 and 0.84 / 0.84.
- Phase labels cover every selected flight (31,175 of 31,175). Flight time in climb / search / transition (whole flight): LL 43 / 16 / 41 %, LM 41 / 13 / 45 %, HM 30 / 17 / 53 %. The funnel counts are in `report.txt`.

Terrain labels are now computed here (`terrain.py`), not read from `populations.parquet`. Where the old table had a track (148,382 flights) the new label is the same for 99.86%. The old table had no track for 26,121 flights (label unknown), and they are labelled now: that is why the flight counts differ from the frozen run. Flights per label (new / old): lowland 18,178 / 12,632, low mountains 23,442 / 19,328, high mountains 109,075 / 94,894, mixed 14,773 / 12,486, unknown 10,443 / 36,566. The 5 x 5 table is in `RESULTS/terrain_check.json`.

Bands resample flights only, so they are 3 to 7 times narrower than the frozen pigeonhole bands (pilots x days x sites).

## Order

Run from `xc-lab/`, each file reads what the one before wrote. The top level of `synthesis/` holds only the figures and `report.txt`; code, tests and this README are in `synthesis/code/`.

1. `pieces.py` (with `terrain.py`): cleaned fixes -> terrain label -> opening -> departure cut -> pieces -> per-piece sums, for every flight up to 5 s (cache, 20 min with 8 workers, 260 MB each; the pieces of a 1 Hz flight do not depend on the gate): `common/memguard.sh 5 uv run python -m synthesis.code.pieces --workers 8`
2. `msd.py`: keeps the flights with sampling_s == 1; chained MSD*(tau) per relief and pooled, naive MSD(tau) of the pooled population, alpha of both, flight bootstrap, check against the frozen run: `common/memguard.sh 2 uv run python -m synthesis.code.msd`
3. `alpha_tau.py`: `alpha_tau.png` (alpha*(tau) and the fitted constant alpha from 500 s): `common/memguard.sh 1 uv run python -m synthesis.code.alpha_tau`
4. `diffusivity.py`: `diffusivity.png`, K(tau) = MSD* / tau^(2 alpha_fit): `common/memguard.sh 1 uv run python -m synthesis.code.diffusivity`
5. `compare.py`: `chained_vs_naive.png` (MSD and alpha, naive in red against chained in blue, all three reliefs pooled in one population) and `msd_tau.png` (MSD*(tau) of the three reliefs): `common/memguard.sh 1 uv run python -m synthesis.code.compare`
6. `summary.py`: funnel counts and phase labels of the selected flights, written to `RESULTS/summary_1hz.json` and `report.txt`: `common/memguard.sh 3 uv run python -m synthesis.code.summary`
7. `departure_sketch.py`: `departure_sketch.png`, a sketch on one real high-mountains track (`FLIGHT_ID`) of the fixes removed by the cleaning (ground before take-off and after landing), those before the 3 km departure and those used (three panels: whole track, take-off area, ground fixes); reads the IGC file directly, needs no cache: `common/memguard.sh 2 uv run python -m synthesis.code.departure_sketch`

8. `phase_tails.py`: `phase_tails.png`, survival of the durations of glide / search / climb runs (refit labels; runs cut by a gap, the take-off or the landing are dropped) and the Hill exponent mu against the cutoff, per relief, flight bootstrap; mu over the longest 10% and 1% in `RESULTS/phase_tails.json`: `common/memguard.sh 3 uv run python -m synthesis.code.phase_tails`. Last column: theory from the formulas (no data), an exponential with lambda = 1 and a power law tail with mu = 4 that leaves it at x = 5, without units
9. `survival_km.py`: `survival_km.png`, the survivals of step 8 (complete runs only) beside the Kaplan-Meier ones, which also use the runs cut at their end (by a gap or the landing). Kaplan-Meier / complete only at 1000 s: climb 1.06-1.09, glide LL 1.89, LM 1.44, HM 1.23, search 1.65-2.30. Results in `/Volumes/SSD_DATA/xc-lab/synthesis/results/survival_km.json`: `common/memguard.sh 4 uv run python -m synthesis.code.survival_km`
10. `phase_tail_kaplan_meier.py`: `phase_tail_kaplan_meier.png`, the figure of step 8 with survival, Hill mu and mean excess all computed from the Kaplan-Meier survival (after step 9, results beside its file). Above the cutoff of the longest 1%: climb ell 124-142 s as in step 8; glide ell LL 484, LM 381, HM 441 s (step 8: 238, 286, 371) and mu 3.34, 3.97, 4.13 (4.83, 4.51, 4.44); search ell 146-185 s, mu 3.45-3.62. The glide numbers suppose that a landing cuts a glide at random, which is doubtful: `common/memguard.sh 4 uv run python -m synthesis.code.phase_tail_kaplan_meier`

Phase tails (step 8), mu (Hill) over the longest 10% / 1% of the runs: glide LL 3.42 / 4.83, LM 3.15 / 4.51, HM 2.78 / 4.44; search LL 2.49 / 3.54, LM 2.56 / 3.64, HM 2.40 / 3.66; climb LL 3.54 / 6.84, LM 3.62 / 6.50, HM 3.44 / 5.88 (bands about ±0.05 and ±0.3). mu rises with the cutoff in every case, so no tail is a clean power law. The mean excess ell(x_min) (flat for an exponential) sorts them: climbs are exponential (ell about 125-140 s in the tail, all reliefs; LL/LM fall from 190 s at short cutoffs); glides are exponential up to about 1000 s (ell LL 190, LM 220, HM 300 s) with a heavier tail beyond, where Hill levels off near 4.5-5 (the last 1% of the runs); searches are neither (ell grows steadily from 70 to about 270 s while Hill keeps rising). Same order of the reliefs in every phase.

`terrain.py` (label of a flight: Hammond class every 10 s, purity 0.8) is also run on its own to compare the labels with the old table: `common/memguard.sh 2 uv run python -m synthesis.code.terrain`.

`terrain_altitude.py`: the same labels from the mean altitude of 10 km cells (plains < 300 m, hills < 800, low mountains < 1500, high mountains) against Hammond, 5 x 5 tables in `RESULTS/terrain_altitude.json`, files on `/Volumes/SSD_DATA/xc-lab/` (SSD_DISANTE was full): `common/memguard.sh 5 uv run python -m synthesis.code.terrain_altitude --workers 8`.

Tests: `common/memguard.sh 2 uv run pytest synthesis`.

## Files

Cache and results are on `/Volumes/SSD_DISANTE/xc-lab/synthesis/` (`pieces_dep3km_hammond200_p80/` cache, with the terrain of every flight; the old `alpha_open_dep3km/` is kept, `results/` the json and draws); figures and `report.txt` are in `synthesis/`.

Differences from the paper pipeline, on purpose: no filter on the phase labels (the paper dropped pieces with unlabelled seconds; the labels are used here only for the time shares in `report.txt`); rho is measured on the same cleaned fixes as the pieces; flights without a coarse-route departure are kept; bands from resampling flights.
