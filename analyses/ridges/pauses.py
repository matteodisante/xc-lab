"""Glides and pauses of the selected flights, and their durations fitted by four laws.

Runs come from Vilpellet's segmenter (analyses/phases/durations.py): a glide is a transition run; a pause is a
climb run (consecutive runs of the pause phases joined). Search runs are in neither. Only whole phases count: a
phase touching the start or the end of a segment is left out. A duration is the number of 1 Hz fixes of the phase.

The laws are fitted by maximum likelihood on the durations above X0 = the shortest duration minus half a second,
conditional on being above it (durations are integers; X0 is the continuity correction):
  lomax        S(t | t > X0) = ((tau0 + t) / (tau0 + X0))^-mu               mu, tau0
  exponential  S(t | t > X0) = exp(-(t - X0) / theta)                       theta
  weibull      S(t) = exp(-(t / lam)^k), conditioned on t > X0                k, lam
  gamma        S(t) = Q(a, t / theta), conditioned on t > X0                  a, theta
The law of a group is the one with the lowest AIC. Confidence intervals: bootstrap over whole flights.
"""

import numpy as np
import pandas as pd

from common.laws import LAWS, N_PARAMS, Law, fit_all, histogram

RUNS = "derived/segmentation/vilpellet/phase_segments.parquet"
DISK = "/Volumes/SSD_DISANTE"
FOLDERS = {"para": "paragliders/ffvl_cfd_igc", "hang": "hang_gliders/delta_cfd_igc"}
GLIDE, PAUSE = "glide", "pause"
PAUSE_PHASES = ("climb",)  # the phases that make a pause
N_BOOT = 1000


def blocks(runs, pause_phases=PAUSE_PHASES):
    """Whole phases of a table of runs: one row per glide or pause with flight_id, segment_id, kind, t_start and
    duration_s (fixes); consecutive runs of the pause phases are one pause."""
    kinds = {"transition": GLIDE, **{p: PAUSE for p in pause_phases}}
    r = runs[runs["phase"].isin(kinds)].sort_values(["flight_id", "segment_id", "t_start"], kind="stable")
    kind = r["phase"].map(kinds).to_numpy()
    key = r["flight_id"].astype(str).to_numpy() + "/" + r["segment_id"].astype(str).to_numpy()
    head = np.r_[True, (kind[1:] != kind[:-1]) | (key[1:] != key[:-1])]
    # a run after an unlabelled one is not contiguous with it: break on any start not at the previous end + 1
    t0, t1 = r["t_start"].to_numpy(float), r["t_end"].to_numpy(float)
    head |= np.r_[True, t0[1:] != t1[:-1] + 1]
    b = np.cumsum(head) - 1
    df = pd.DataFrame({"b": b, "flight_id": r["flight_id"].astype(str).to_numpy(), "segment_id": r["segment_id"].to_numpy(int),
                       "kind": kind, "t_start": t0, "n": r["n_fixes"].to_numpy(float),
                       "cens": (r["left_censored"] | r["right_censored"]).to_numpy(bool)})
    out = df.groupby("b").agg(flight_id=("flight_id", "first"), segment_id=("segment_id", "first"), kind=("kind", "first"),
                              t_start=("t_start", "first"), duration_s=("n", "sum"), cens=("cens", "any"))
    return out[~out["cens"]].drop(columns="cens").reset_index(drop=True)


def fit_phase(x, flight, n_boot=N_BOOT, seed=0):
    """Fits of the durations x (flight: the flight of each value) by the four laws; the law of the lowest AIC is `best`.

    Returns a dict: n, n_flights, x0, mean, fits {name: {params, aic, daic}}, best, mean_fit, and, with n_boot > 0, the
    2.5 and 97.5 percentiles of the parameters of the best law (`params_ci`), of its mean (`mean_fit_ci`), the fraction
    of resamples where each law is the best (`wins`) and the percentiles of the AIC of each law minus the best.
    """
    x = np.asarray(x, float)
    x0 = x.min() - 0.5
    _, f = np.unique(flight, return_inverse=True)
    nf = f.max() + 1
    u, c = histogram(x)
    fits = fit_all(u, c, x0)
    best = min(fits, key=lambda k: fits[k][1])
    law = Law(best, fits[best][0], x0)
    out = {"n": len(x), "n_flights": nf, "x0": x0, "mean": x.mean(), "best": best, "mean_fit": law.mean(),
           "fits": {k: {"params": list(p), "aic": a, "daic": a - fits[best][1]} for k, (p, a) in fits.items()}}
    if n_boot == 0:
        return out
    rng = np.random.default_rng(seed)
    start = {k: p for k, (p, _) in fits.items() if k != "exponential"}
    pars, means, daic = [], [], []
    wins = dict.fromkeys(LAWS, 0)
    for _ in range(n_boot):
        w = rng.multinomial(nf, np.full(nf, 1 / nf))[f]
        ub, cb = histogram(x[w > 0], w[w > 0].astype(float))
        fb = fit_all(ub, cb, x0, start)
        win = min(fb, key=lambda k: fb[k][1])
        wins[win] += 1
        pars.append(fb[best][0])
        means.append(Law(best, fb[best][0], x0).mean())
        daic.append([fb[k][1] - fb[win][1] for k in LAWS])
    out["params_ci"] = [list(np.percentile(np.array(pars)[:, i], [2.5, 97.5])) for i in range(N_PARAMS[best])]
    out["mean_fit_ci"] = list(np.percentile(means, [2.5, 97.5]))
    out["wins"] = {k: v / n_boot for k, v in wins.items()}
    out["daic_ci"] = {k: list(np.percentile(np.array(daic)[:, i], [2.5, 97.5])) for i, k in enumerate(LAWS)}
    return out


def survival(x):
    """Empirical survival P(X >= t) at the distinct values."""
    u, c = histogram(x)
    return u, 1 - np.r_[0, np.cumsum(c)[:-1]] / c.sum()
