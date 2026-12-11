# Model v2: status (2026-12-11, after step 2)

Read this first when resuming the model. It says what works, what does not, what was tried and failed (do not redo it),
and what is next. The process is in `process.md` (rev. 1); the history is in `logbook/2026-12.md` (11 Dec entries).
Nothing here is frozen: every band is a bootstrap (pilot × day for the data, flights or trips for the simulations).

## The model in one paragraph
A walker on the ground with heading θ, motion states glide / climb / search / break (semi-Markov, empirical dwells), a solar
clock, landing at rate k_L(hour), and a switch out → home at rate k_h(hour). In glides θ obeys a Langevin equation in arc
length: a goal pull toward θ_g (≈ downwind, κ_g rising with |w|), an axial lock to the terrain axis φ_n(x) with strength
a_n c(x) = 2 D κ_n, true diffusion D, turn-back jumps (λ per km, kernel π ± 30°). Stops drift with the wind and reset θ
with a measured kernel. Parameters are measured on the tracks, never fitted to the step-4 targets.

## Status by piece

| piece | status | key numbers | where |
|---|---|---|---|
| heading noise D | works | D = 0.026 (LL), 0.044 (HM) per km from G(u) slope; one-step D is 2× too large (sub-step wiggle) | `heading/out/step1b/inputs.json` item1 |
| goal pull | works, but a_g is a lower bound | κ_g LL 2.2 / 8.5 / 23.5 by wind class; held-out goal cos HM 0.39 | item3 |
| axial lock (local order) | works for the order | κ_n HM 0.27-1.12 by coherence bin; Langevin relaxation OK at c 0.4-0.6, 1.4-1.9× too slow above 0.6 | item2, item4 |
| stop resets | works | HM search cos 0.63 → 0.28 with duration; climbs keep heading when short | item5 |
| **route geometry in HM** | **fails** | see below | `sim/out/step2a`, `step2b`, `step2d` |
| home switch k_h | works (pure clock) | see below | `sim/out/step2c/trips.json` |
| trip length / return share | fails (time side) | d_max p90 sim 28 km vs data 51; returned 0.24 vs 0.43 | `trips.json` sanity |

### Route geometry in HM: the local model does not follow the corridors
Test statistic: correlation of the 3 km terrain axis along the route, as a function of GROUND distance r; r_n = 1/e
crossing. Data (HM open) r_n = 19.5 km [19.1, 19.9]; random straight lines 12.1. In arc length the data give ℓ_n = 28.9 km,
but arc length is inflated by tortuosity (a walker with no lock already gets 18.5), so always use r_n.

Tried, all on the real axis field from the real starts (do not redo):
- measured lock (walker A): r_n 12.4; lock ×2, ×4: ≤ 13.8;
- streamlines of the axis field (upper bound of any heading pull): σ_i 3 / 6 / 12 km → 16.3 / 12.7 / 10.7;
- heading pull toward crests (TPI Ψ, σ 1 km; data routes sit at Ψ = +92 m vs null +2): zig-zags across the crest, R(24)/24 0.45 vs 0.76, S < 0;
- tilted lock (axis tilted toward the crest): S fits, Ψ saturates at 17 m, r_n 12.9;
- position drift toward the crest: Ψ fits at u0 ≈ 0.4, r_n only 14.0;
- lock on the axis of real traffic (odd years build, even years test): aligns like the data (S_T 0.70 vs 0.76), r_n 14.3 vs 20.1;
- traffic lock + position drift toward traffic density (`form="corridor"`): r_n 20.6 at u0 0.4 (Ψ 51 m without using it),
  but too tortuous (R(24)/24 0.67 vs 0.76) and far p90 53 vs 68 km;
- joint calibration (lock, drift, goal) on three input statistics: no point fits all; best R(24)/24 0.70.

Reading: in HM pilots pick routes at the scale of corridors (chains of crests and valleys), not by a local rule. The coarse
level should be the guided regime of process.md §5.3 (1D motion along a guide network, flips and transfers), with the
network as a measured input. This reading has NOT been checked by an adversarial agent yet.

### Home switch: the clock alone is enough
- The step-0 hazard is of reaching the farthest point, not a stopping time. Simulated trips answer what it means.
- No-homing null (landing clock-driven, no switch): hour drop-one share 0.26 (data 0.65), hazard shape similar to the data up to 16 h, rate 10× lower.
- A pure-hour k_h fed in is NOT returned by the estimator: spurious tau and d shares, flattened late hours.
- Indirect inference of k_h (update k_h ← k_h (HR_data/HR_sim)^0.7, events rescaled to 78,195): with a pure-hour k_h the
  estimator gives hour 0.69, tau 0.09, d 0.21 against the data 0.65 / 0.055 / 0.30. So τ and d in the data are what the
  definition produces; the switch itself is clock-driven.
- Inferred k_h is much steeper than the step-0 hazard: ≈ 0.02 per h at 10-11 h, 0.4 at 12-13, 1.1 at 14-15, ≈ 4-5 per h after 17 h.
- Robust to the heading model: with the corridor walker k_h changes ≤ 10% up to 17 h, +22-28% in the last two bins.
- Not converged: max log HR misfit 0.077-0.084 against the 0.05 tolerance; it oscillates, more rounds do not help.

### Trip time side: trips are too short
Same with and without corridors, so it is not the heading. Simulated duration p10 0.46 h vs real 0.93; landing hour
median 14.6 vs 15.1; d_max median 13 vs 16.5 km, p90 28 vs 51 km; class open/between/returned 0.17/0.58/0.24 vs
0.17/0.39/0.43. Suspects: k_L(hour) applied from the departure (early landings too frequent: k_L likely depends on τ too),
the homing leg (a_h = 1 per km, landing allowed while going home), glide speed v = 8.75 m/s from coarse arc.

## Code (`sim/`, committed 32fc6fa)
- `axis_test.py`: arc-length walker on the real axis field, measures ℓ_n, r_n, R(u)/u, S (step 2a). Starts and real routes cached on SSD_DATA `model_v2/sim_starts_HM_open/`.
- `guide.py`: `heading_step(theta, x, y, dl_km, P, rng)` and `position_step` with forms `pull`, `tilt`, `drift`, `streamline`, `traffic`, `corridor`; TPI maps `model_v2/tpi_dem200_s{1,2,4}`, axis at σ_i 12 km.
  Bug: form `corridor` uses the tilt branch, −A sin(θ − t̂), half the stiffness of −A sin 2(θ − φ); its docstring says otherwise. The ×1.52 multiplier of step 2d-bis ≈ ×0.76 in the sin 2 form. Fix before reuse.
- `traffic.py`: traffic axis field from odd-year HM routes (`model_v2/traffic_axis_HM_odd_s{2,4}`, with log density), κ_T, corridor and joint calibrations (`out/step2d/`).
- `trips.py`: whole HM trips in time (94,543 real starts, states M/C/Q/B, landing, homing), the step-0 estimator wrapped, inference of k_h (`--corridor` for the corridor walker). Caches `model_v2/sim_trips_HM/`.
- Tests: `test_*.py` beside each (38 pass for the sim folder).
- `sim/README.md` lacks a section for 2c (trips); this file covers it.

## Rules kept so far
- Parameters come from inputs; a parameter calibrated by simulation is matched to an INPUT statistic computed identically on data and walkers (S per bin, mean log ρ_T, held-out goal cosine). The step-4 targets (C(u), MSD, α*) are never used.
- Held-out years for anything built from routes (traffic field).
- Stop adding terms when a fit needs more parameters than statistics it explains (step 2d-ter was that point).

## Next
1. Adversarial check (Fable, 2 agents opposed) of the reading "HM guidance is non-local → guided regime §5.3 with the network as input", before writing it into process.md.
2. Time side of the trips: measure k_L(hour, τ) of open flights and the duration of the home leg; rerun 2c; close the k_h inference.
3. Then step 3 (reductions: telegraph, goal pull, guided regime, return), each checked against the simulator.
4. LL and LM are not simulated yet (no axial lock in LL; the goal term dominates there).
