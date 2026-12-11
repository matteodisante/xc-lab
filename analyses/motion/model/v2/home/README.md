Status: step 0 of model v2, run 2026-12-11 (started 2026-12-11, last updated 2026-12-11). xc-lab uncommitted; xc-dynamics not used.

# Turn-home hazard: solar hour, time since departure or distance?

Question: what sets the moment a flight turns back toward its take-off (the out -> home switch of model v2): the time of day, the time since the departure (tau), or the distance reached (d)?

Question -> script -> outputs
- `home.py --stage build` (cache on `/Volumes/SSD_DISANTE/xc-lab/model_v2/home/<full|sampleX>/`, `PARAMETERS.md` inside): per flight of the relief80 cache, the person-period intervals (10 min from the departure to the farthest point, or to landing for open-class flights), summed over fine cells hour (1 h) x tau (30 min) x d (5 km up to 60, then 60-100, >100).
- `home.py --stage summary`: 1D hazards, joint Poisson model (log rate = f_hour + f_tau + f_d, offset log exposure, one fit per terrain), drop-one deviance shares, correlations, declared closed vs open (HM, LL), competing risk (landing of open-class flights). Bands: pilot x day bootstrap, 200 draws, 95%.
- Outputs in `out/step0/` (git-ignored): `step0_home.json` (every number with bands) and `fig1_hazard_1d.png`, `fig2_hazard_ratio_joint.png`, `fig3_hist_turn_hour.png`, `fig4_declared_closed_vs_open.png`, `fig5_competing_landing.png`. `--sample 0.02` runs on every 50th chunk into `out/step0_sample0.02/`.
- `test_home.py`: person-period sums, solar hour, bins, the GLM on synthetic data with correlated covariates, JSON keys.

Rebuild (about 10 s build with 3 workers, 20 s summary, peak 0.4 GB):

    PYTHONPATH=. common/memguard.sh 3 .venv/bin/python -m analyses.motion.model.v2.home.home --stage build --workers 3
    PYTHONPATH=. common/memguard.sh 3 .venv/bin/python -m analyses.motion.model.v2.home.home --stage summary

Definitions
- Population: the relief80 flights with a 3 km departure (same departure and opening class as `analyses/motion/model/outward.py`). Event at the farthest point for class between / returned (rho <= 0.8); open (rho > 0.8) censored at landing (end of the coarse route).
- Clock: `utc0` of the group-identification run (UTC of the first cleaned fix) + lon0/15 h = solar hour; the equation of time (+-16 min) is ignored. The first cleaned fix is at t = 0 in 98.6% of the flights; offsets above 5 min are 0.3% of the relief80 flights and are not included.
- hour, tau and d are taken at the start of each 10 min interval; tau counts from the departure.
- Reference bin of the hazard ratios: hour 13-14, tau 1-1.5 h, d 10-15 km. End bins with fewer than 30 events are merged inward (per terrain and subset).
- Drop-one share = (loglik full - loglik without the factor) / (loglik full - loglik null). One-factor share = the same for the model with that factor alone.
- For a declared-closed flight (a triangle) the farthest point is not always the pilot's decision to go home; the event is "reaches the farthest point".
