"""Survival of the durations of glides, searches and climbs, and their tail exponent mu by the Hill estimator, per relief.

Reads  the cache of pieces.py (which flights are selected) and the phase labels of the refit
       (/Volumes/SSD_DATA/xc-viewer-data/paragliders/derived/segmentation/refit/phase_segments.parquet).
Writes RESULTS/phase_durations.parquet (one row per complete run: flight_id, relief, phase, duration),
       RESULTS/phase_tails.json and ../phase_tails.pdf / .png.
Run    common/memguard.sh 3 uv run python -m synthesis.code.phase_tails

Flights: the selected flights of summary.py (open, 1 Hz, with at least one piece), LL / LM / HM.
Runs: a glide is a `transition` run, a search a `search` run (all of them, whatever comes before or after), a climb a `climb` run.
Duration of a run = t_end - t_start + 1 s (the logger interval). The labels cover the whole flight.
A run cut by a gap, the take-off or the landing (left_censored or right_censored) is dropped: its duration is only a lower bound.
Survival S(x) = share of the complete runs longer than x.
Hill estimator: if S(x) ~ x^-mu above x_min, then mu = n / sum ln(x_i / x_min) over the n runs with x_i >= x_min.
mu is quoted above two cutoffs, the longest 10% and the longest 1% of the runs: a power law gives the same mu at both.
The Hill plot draws mu against x_min. Bands: 2.5 and 97.5 percentiles over N_DRAWS bootstrap draws of the flights, at fixed x (S) or x_min (mu, ell).
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import exp1

from common import palette
from synthesis.code.msd import NAMES, RELIEFS, load_cache
from synthesis.code.pieces import OUT, RESULTS, cache_folder
from synthesis.code.summary import LABEL_FOLDER

PHASES = {"transition": "glide", "search": "search", "climb": "climb"}  # label of the refit -> our name
STEP_S = 1.0  # logger interval of the selected flights
TOPS = (0.10, 0.01)  # mu over the longest 10% and the longest 1% of the runs
MIN_TAIL = 50  # the Hill plot ends where fewer runs are above x_min
N_DRAWS, SEED = 200, 20261217
EXP_COLOR, POWER_COLOR = "#1f8a99", "#b0307a"  # theory column: teal and magenta, away from the relief colours
X0_THEORY, MU_THEORY = 5.0, 4.0  # theory column, no units: where the power law leaves the exponential of lambda = 1, and its exponent


def selected_flights():
    """{relief key: array of flight ids}: open flights of the relief logged at 1 Hz with at least one piece."""
    flights, p_id, *_ = load_cache(cache_folder())
    read = flights[flights["status"] == 1]
    out = {}
    for key in RELIEFS:
        ids = read.loc[read["terrain"] == NAMES[key], "flight_id"].to_numpy()
        out[key] = np.unique(p_id[np.isin(p_id, ids)])
    return out


def read_runs(selected):
    """Complete runs of the selected flights: flight_id, relief, phase, duration; and the count of censored runs dropped."""
    relief_of = {int(f): key for key, ids in selected.items() for f in ids}
    file = pq.ParquetFile(LABEL_FOLDER + "phase_segments.parquet")
    parts, dropped = [], 0
    for g in range(file.num_row_groups):
        rows = file.read_row_group(g, columns=["flight_id", "phase", "t_start", "t_end", "left_censored", "right_censored"]).to_pandas()
        rows["flight_id"] = rows["flight_id"].astype(np.int64)
        rows = rows[rows["flight_id"].isin(relief_of.keys())]
        cut = rows["left_censored"] | rows["right_censored"]
        dropped += int(cut.sum())
        rows = rows[~cut]
        parts.append(pd.DataFrame({"flight_id": rows["flight_id"].to_numpy(),
                                   "relief": rows["flight_id"].map(relief_of).to_numpy(),
                                   "phase": rows["phase"].map(PHASES).to_numpy(),
                                   "duration": (rows["t_end"] - rows["t_start"]).to_numpy() + STEP_S}))
    return pd.concat(parts, ignore_index=True), dropped


def hill(x, x_min):
    """mu of the runs x above x_min (maximum likelihood of a power law S(x) = (x / x_min)^-mu)."""
    tail = x[x >= x_min]
    return len(tail) / np.log(tail / x_min).sum()


def survival(x, grid):
    """Share of x longer than each value of grid."""
    s = np.sort(x)
    return 1.0 - np.searchsorted(s, grid, side="right") / len(s)


def mean_excess(x, x_min):
    """ell of the runs x above x_min: mean of x - x_min. Flat in x_min for an exponential tail S ~ exp(-x / ell),
    growing as x_min / (mu - 1) for a power law, falling for a tail lighter than exponential."""
    tail = x[x >= x_min]
    return (tail - x_min).mean()


def hill_draws(x, flight, x_mins, rng):
    """(mu, ell) of bootstrap draws of the flights, each (N_DRAWS, len(x_mins)): each flight drawn with replacement carries all its runs."""
    codes, f = np.unique(flight, return_inverse=True)
    n_f = np.zeros((len(codes), len(x_mins)))  # runs of each flight above each x_min
    log_f = np.zeros((len(codes), len(x_mins)))  # sum of ln(x / x_min) of those runs
    exc_f = np.zeros((len(codes), len(x_mins)))  # sum of x - x_min of those runs
    for j, x_min in enumerate(x_mins):
        above = x >= x_min
        n_f[:, j] = np.bincount(f[above], minlength=len(codes))
        log_f[:, j] = np.bincount(f[above], weights=np.log(x[above] / x_min), minlength=len(codes))
        exc_f[:, j] = np.bincount(f[above], weights=x[above] - x_min, minlength=len(codes))
    mu = np.zeros((N_DRAWS, len(x_mins)))
    ell = np.zeros((N_DRAWS, len(x_mins)))
    for d in range(N_DRAWS):
        times = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))  # how often each flight is drawn
        mu[d] = (times @ n_f) / (times @ log_f)
        ell[d] = (times @ exc_f) / (times @ n_f)
    return mu, ell


def survival_draws(x, flight, grid, rng):
    """S on grid in bootstrap draws of the flights, (N_DRAWS, len(grid)), drawn as in hill_draws."""
    codes, f = np.unique(flight, return_inverse=True)
    longer = np.zeros((len(codes), len(grid)))  # runs of each flight longer than each value of grid
    for j, g in enumerate(grid):
        longer[:, j] = np.bincount(f[x > g], minlength=len(codes))
    n_runs = np.bincount(f, minlength=len(codes))  # runs of each flight
    S = np.zeros((N_DRAWS, len(grid)))
    for d in range(N_DRAWS):
        times = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))  # how often each flight is drawn
        S[d] = (times @ longer) / (times @ n_runs)
    return S


def main():
    selected = selected_flights()
    runs, dropped = read_runs(selected)
    runs.to_parquet(RESULTS / "phase_durations.parquet")
    rng, rng_S = np.random.default_rng(SEED), np.random.default_rng(SEED + 1)
    res = {"flights": {RELIEFS[k]: len(v) for k, v in selected.items()}, "censored_runs_dropped": dropped, "n_draws": N_DRAWS, "tops": list(TOPS),
           "curves": {}, "mu": {}}
    for phase in PHASES.values():
        for key, short in RELIEFS.items():
            r = runs[(runs["phase"] == phase) & (runs["relief"] == key)]
            x, flight = r["duration"].to_numpy(), r["flight_id"].to_numpy()
            s = np.sort(x)
            grid = np.unique(np.round(np.geomspace(s[0], s[-1], 60)))
            last = s[-MIN_TAIL]  # the largest x_min with MIN_TAIL runs above it
            x_mins = np.unique(np.round(np.geomspace(max(30.0, s[0]), last, 30)))
            quant = np.quantile(x, [1 - t for t in TOPS])
            mu_draws, ell_draws = hill_draws(x, flight, np.r_[x_mins, quant], rng)
            band = np.percentile(mu_draws, (2.5, 97.5), axis=0)
            ell_band = np.percentile(ell_draws, (2.5, 97.5), axis=0)
            S_band = np.percentile(survival_draws(x, flight, grid, rng_S), (2.5, 97.5), axis=0)
            k = len(x_mins)
            res["curves"][f"{phase}/{short}"] = {"x": grid.tolist(), "S": survival(x, grid).tolist(),
                                                 "S_lo": S_band[0].tolist(), "S_hi": S_band[1].tolist(), "x_min": x_mins.tolist(),
                                                 "mu": [hill(x, m) for m in x_mins], "mu_lo": band[0, :k].tolist(), "mu_hi": band[1, :k].tolist(),
                                                 "ell": [mean_excess(x, m) for m in x_mins], "ell_lo": ell_band[0, :k].tolist(), "ell_hi": ell_band[1, :k].tolist()}
            res["mu"][f"{phase}/{short}"] = {
                "runs": len(x), "median_s": float(np.median(x)), "mean_s": float(x.mean()),
                **{f"top{round(t * 100)}": {"x_min_s": float(q), "n_tail": int((x >= q).sum()), "mu": float(hill(x, q)),
                                            "band": [float(band[0, k + i]), float(band[1, k + i])],
                                            "ell_s": float(mean_excess(x, q)), "ell_band": [float(ell_band[0, k + i]), float(ell_band[1, k + i])]}
                   for i, (t, q) in enumerate(zip(TOPS, quant))}}
    (RESULTS / "phase_tails.json").write_text(json.dumps(res, indent=1))
    plot(res)
    for k, v in res["mu"].items():
        print(f"{k}: runs {v['runs']:,}, median {v['median_s']:.0f} s; "
              + "; ".join(f"{t}: x_min {v[t]['x_min_s']:.0f} s, mu {v[t]['mu']:.2f} [{v[t]['band'][0]:.2f}, {v[t]['band'][1]:.2f}],"
                          f" ell {v[t]['ell_s']:.0f} s [{v[t]['ell_band'][0]:.0f}, {v[t]['ell_band'][1]:.0f}]" for t in ("top10", "top1")))
    print(f"censored runs dropped: {dropped:,}; flights {res['flights']}")


def exponential_law(x_min, ell):
    """(Hill mu, mean excess) against the cutoff if S(x) ~ exp(-x / ell) above the cutoff: mu rises, the mean excess is flat at ell."""
    a = x_min / ell
    return 1 / (np.exp(a) * exp1(a)), np.full(len(x_min), ell)


def power_law(x_min, mu):
    """(Hill mu, mean excess) against the cutoff if S(x) ~ x^-mu above the cutoff: mu is flat, the mean excess rises as x_min / (mu - 1)."""
    return np.full(len(x_min), mu), x_min / (mu - 1)


def draw_theory(axes):
    """Fill a column of four panels with two laws from their formulas (no data): an exponential with lambda = 1
    and a power law tail with mu = MU_THEORY that leaves the exponential at X0_THEORY
    (S is continuous there). x has no units. Hill mu and mean excess above X0_THEORY depend on the tail only, not on its height."""
    x_exp, x_pow = np.geomspace(0.01, 20, 300), np.geomspace(X0_THEORY, 20, 300)
    s0 = np.exp(-X0_THEORY)  # S where the power law starts
    cut_exp = np.linspace(0.3, 20, 300)
    for ax in axes[:2]:
        ax.plot(x_exp, np.exp(-x_exp), color=EXP_COLOR, ls="--", lw=1.2, label="exponential, $\\lambda$ = 1")
        ax.plot(x_pow, s0 * (x_pow / X0_THEORY) ** -MU_THEORY, color=POWER_COLOR, ls=":", lw=1.4, label=f"power law, $\\mu$ = {MU_THEORY:.0f}")
    for i, ax in enumerate(axes[2:]):  # Hill mu, then mean excess
        ax.plot(cut_exp, exponential_law(cut_exp, 1.0)[i], color=EXP_COLOR, ls="--", lw=1.2)
        ax.plot(x_pow, power_law(x_pow, MU_THEORY)[i], color=POWER_COLOR, ls=":", lw=1.4)
    axes[0].set(xscale="log", yscale="log", title="theory (no units)", xlabel="x", ylim=(1e-5, 1.2))
    axes[1].set(yscale="log", xlabel="x", ylim=(1e-5, 1.2))
    axes[2].set(xscale="log", xlabel="cutoff $x_{min}$", ylim=(0, 12))
    axes[3].set(xlabel="cutoff $x_{min}$", ylim=(0, None))
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")


def plot(res, name="phase_tails", note="", steps=False):
    """Four rows, one column per phase and one of theory, one curve per relief: survival S(x) in log-log (a power law is a line) and in semilog-y
    (an exponential is a line), Hill mu(x_min) (flat for a power law) and mean excess ell(x_min) (flat for an exponential), all with bands.
    steps: draw S as a step function (needs S at every second)."""
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular"})
    fig, axes = plt.subplots(4, 4, figsize=(9.2, 8.8), constrained_layout=True)
    draw_theory(axes[:, 3])
    for j, phase in enumerate(PHASES.values()):
        loglog, semilog, mu_ax, ell_ax = axes[:, j]
        for key, short in RELIEFS.items():
            c = res["curves"][f"{phase}/{short}"]
            color = palette.TERRAIN[key]
            S = np.array(c["S"])
            m = S > 0
            for ax in (loglog, semilog):
                ax.fill_between(np.array(c["x"])[m], np.maximum(c["S_lo"], 1e-9)[m], np.array(c["S_hi"])[m], color=color, alpha=0.3, lw=0,
                                step="post" if steps else None)
                ax.plot(np.array(c["x"])[m], S[m], color=color, lw=1.2, label=short, drawstyle="steps-post" if steps else "default")
            for ax, q in ((mu_ax, "mu"), (ell_ax, "ell")):
                ax.fill_between(c["x_min"], c[q + "_lo"], c[q + "_hi"], color=color, alpha=0.3, lw=0)
                ax.plot(c["x_min"], c[q], color=color, lw=1.2)
        loglog.set(xscale="log", yscale="log", title=phase, xlabel="duration x (s)", ylim=(1e-5, 1.2))
        semilog.set(yscale="log", xlabel="duration x (s)", ylim=(1e-5, 1.2))
        mu_ax.set(xscale="log", xlabel="cutoff $x_{min}$ (s)")
        ell_ax.set(xlabel="cutoff $x_{min}$ (s)", ylim=(0, None))
        if j == 0:
            loglog.set_ylabel("S(x), log-log")
            semilog.set_ylabel("S(x), semilog-y")
            mu_ax.set_ylabel("Hill $\\mu$ above $x_{min}$")
            ell_ax.set_ylabel("mean excess $\\ell(x_{min})$, in s")
            loglog.legend(frameon=False)
    fig.supxlabel(note + "mean excess:  $\\ell(x_{min}) = E[\\,x - x_{min} \\mid x \\geq x_{min}\\,]$\n"
                  "theory:  exponential $S = e^{-\\lambda x}$, $\\lambda = 1$;   "
                  f"power law tail $S = S(x_0)\\,(x/x_0)^{{-\\mu}}$ for $x \\geq x_0$ = {X0_THEORY:.0f}, $\\mu$ = {MU_THEORY:.0f}", fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)


if __name__ == "__main__":
    main()
