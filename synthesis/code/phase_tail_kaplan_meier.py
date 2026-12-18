"""The figure of phase_tails.py (survival, Hill mu, mean excess) with every curve computed from the Kaplan-Meier survival, per relief.

Reads  the runs of survival_km.py: those whose start is seen, complete or cut at their end by a gap or the landing.
Writes RESULTS_KM (on SSD_DATA: SSD_DISANTE is full since 2026-12-18) and ../phase_tail_kaplan_meier.pdf / .png.
Run    common/memguard.sh 4 uv run python -m synthesis.code.phase_tail_kaplan_meier

S(x): Kaplan-Meier (see survival_km.py). A run of duration t has weight w(t) = S(t - 1) - S(t), the drop of S at t.
Mean excess ell(x_min) = E[x - x_min | x >= x_min] and Hill 1 / mu(x_min) = E[ln(x / x_min) | x >= x_min], both means with the weights w.
With no cut runs the three are exactly those of phase_tails.py.
If the longest run is cut, S never reaches 0: what is left of S is put on that run (Efron), so ell there is a lower bound.
Bands: 2.5 and 97.5 percentiles over N_DRAWS bootstrap draws of the flights, at fixed x (S) or x_min (mu, ell).
S is drawn while MIN_LEFT runs are in progress, mu and ell while MIN_TAIL are.
"""

import json

import numpy as np

from synthesis.code import phase_tails
from synthesis.code.msd import RELIEFS
from synthesis.code.phase_tails import MIN_TAIL, N_DRAWS, PHASES, SEED, TOPS, selected_flights
from synthesis.code.survival_km import KM_FILE, MIN_LEFT, kaplan_meier, read_runs

RESULTS_KM = KM_FILE.parent / "phase_tail_kaplan_meier.json"


def tails(duration, finished, weight, x_mins):
    """(S at every whole second, mu at x_mins, ell at x_mins). x_mins in whole seconds."""
    S, in_progress = kaplan_meier(duration, finished, weight)
    w = -np.diff(S, prepend=1.0)  # weight of each duration
    longest = np.flatnonzero(in_progress > 0)[-1]
    w[longest] += S[longest]  # not zero only if the longest run is cut
    t = np.arange(len(S))
    mu, ell = np.zeros(len(x_mins)), np.zeros(len(x_mins))
    for j, m in enumerate(x_mins):
        share = w[m:].sum()
        ell[j] = (w[m:] * (t[m:] - m)).sum() / share
        mu[j] = share / (w[m:] * np.log(t[m:] / m)).sum()
    return S, mu, ell


def relief_curves(duration, finished, flight, rng):
    """Curves with bands of one phase in one relief, and (mu, ell) above the cutoffs of the longest 10% and 1%."""
    S, in_progress = kaplan_meier(duration, finished, np.ones(len(duration)))
    grid = np.arange(1, np.flatnonzero(in_progress >= MIN_LEFT)[-1] + 1)  # every second: S is a step function
    x_mins = np.unique(np.round(np.geomspace(30, np.flatnonzero(in_progress >= MIN_TAIL)[-1], 30)).astype(int))
    tops = [int(np.flatnonzero(S <= top)[0]) for top in TOPS]  # first second with at most 10% (1%) of the runs longer
    cuts, k = np.r_[x_mins, tops], len(x_mins)
    S, mu, ell = tails(duration, finished, np.ones(len(duration)), cuts)
    codes, f = np.unique(flight, return_inverse=True)
    S_d, mu_d, ell_d = np.zeros((N_DRAWS, len(grid))), np.zeros((N_DRAWS, len(cuts))), np.zeros((N_DRAWS, len(cuts)))
    for d in range(N_DRAWS):
        times = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))  # how often each flight is drawn
        s, mu_d[d], ell_d[d] = tails(duration, finished, times[f], cuts)
        S_d[d] = s[grid]
    S_b, mu_b, ell_b = (np.percentile(a, (2.5, 97.5), axis=0) for a in (S_d, mu_d, ell_d))
    curves = {"x": grid.tolist(), "S": S[grid].tolist(), "S_lo": S_b[0].tolist(), "S_hi": S_b[1].tolist(), "x_min": x_mins.tolist(),
              "mu": mu[:k].tolist(), "mu_lo": mu_b[0, :k].tolist(), "mu_hi": mu_b[1, :k].tolist(),
              "ell": ell[:k].tolist(), "ell_lo": ell_b[0, :k].tolist(), "ell_hi": ell_b[1, :k].tolist()}
    quoted = {f"top{round(top * 100)}": {"x_min_s": tops[i], "mu": mu[k + i], "band": mu_b[:, k + i].tolist(), "ell_s": ell[k + i], "ell_band": ell_b[:, k + i].tolist()}
              for i, top in enumerate(TOPS)}
    return curves, quoted


def main():
    runs = read_runs(selected_flights())
    rng = np.random.default_rng(SEED)
    res = {"curves": {}, "mu": {}}
    for phase in PHASES.values():
        for key, short in RELIEFS.items():
            r = runs[(runs["phase"] == phase) & (runs["relief"] == key)]
            name = f"{phase}/{short}"
            res["curves"][name], q = relief_curves(r["duration"].to_numpy(), r["finished"].to_numpy(), r["flight_id"].to_numpy(), rng)
            res["mu"][name] = {"runs": len(r), "cut": int((~r["finished"]).sum()), **q}
            print(name + ": " + "; ".join(f"{t}: x_min {v['x_min_s']} s, mu {v['mu']:.2f} [{v['band'][0]:.2f}, {v['band'][1]:.2f}],"
                                          f" ell {v['ell_s']:.0f} s [{v['ell_band'][0]:.0f}, {v['ell_band'][1]:.0f}]" for t, v in q.items()))
    RESULTS_KM.write_text(json.dumps(res))
    phase_tails.plot(res, "phase_tail_kaplan_meier", "all curves from the Kaplan-Meier survival S(x): a run cut at its end counts as in progress until the cut\n", steps=True)


if __name__ == "__main__":
    main()
