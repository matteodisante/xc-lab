"""zeta(q) of the model: the synthetic paths of asymptotic.py (Gaussian tangent angle with the measured C(u) and the exponential tail,
real clocks concatenated), cut into pieces of the durations of the cohort of aggregate.py (T >= COHORT_S).

A cut piece has L = S(end) - S(start) and v = L / T. Its structure function at each lag of the window of zeta (H_START_S to COHORT_S, the
lags of step 1) is the mean over its origins of |d / v|^q; S_q(tau) is the mean over the cut pieces, zeta(q) the slope of log S_q against
log tau on the window, as aggregate.structure; H_object = zeta(2) / 2 and zeta(q) - q H_object as there. Bands: 90% from the standard
deviation of the bootstrap over the paths (the uncertainty of C and of the fits is not in it).

    common/memguard.sh 3 uv run python -m analyses.motion.model.synthetic_zeta --paths 20 --out /tmp/x
    common/memguard.sh 3 uv run python -m analyses.motion.model.synthetic_zeta
    common/memguard.sh 3 uv run python -m analyses.motion.model.synthetic_zeta --subset plain

`--subset <prefix>`: the clocks of the pieces whose `range` label is the prefix or under it, the route of the autocorr.json of the same subset
(selection.out_dir), written to out/<mode>/<subset>/.
"""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from scipy.fft import next_fast_len

from analyses.motion.decomposition import aggregate, selection, sums
from analyses.motion.model import asymptotic as asy
from analyses.motion.model import autocorr, corr
from analyses.motion.model.run_model import CACHE, NAME

OUT = Path(__file__).parent / "out" / "full"
H = corr.H_M
T_PATH_S = 600_000  # s; why: about 70 pieces of the cohort per path, and a route of 3,900 km keeps the FFT small
N_PATHS = 400  # why: about 28,000 cut pieces, as many as the 34,037 of the cohort
LAGS = sums.LAGS[(sums.LAGS >= aggregate.H_START_S) & (sums.LAGS <= aggregate.COHORT_S)]
SEED = 20261201


def model_paths(clocks, c0, tail, rng, n_paths):
    """n_paths synthetic motions (x (2, N), s (N,)): positions and arc length every second, N <= T_PATH_S + 1."""
    n = next_fast_len(int(1.2 * T_PATH_S * asy.mean_speed_of(clocks) / H))
    gamma = asy.gamma_of_c(c0, tail["exp"]["ell_m"]["value"], int(round(tail["last_lag_m"] / H)), n + 1)
    lam, _ = asy.increment_spectrum(gamma)
    n_steps, grid, spare = len(lam) // 2, np.arange(len(lam) // 2 + 1) * H, []
    for _ in range(n_paths):
        spare = spare or asy.angle_paths(lam, rng, n_steps)
        s = asy.clock_path(clocks, rng, T_PATH_S)
        s = s[s <= (n_steps - 1) * H]
        rx, ry = asy.route_points(spare.pop())
        yield np.array([np.interp(s, grid, rx), np.interp(s, grid, ry)]), s


def path_sums(x, s, durations, rng):
    """The sum over the pieces cut one after the other from the path of their mean |d / v|^q: (q, lags), and the number of pieces."""
    total, count, t = np.zeros((len(sums.Q), len(LAGS))), 0, 0
    while True:
        T = int(rng.choice(durations))
        if t + T > len(s) - 1:
            return total, count
        L = s[t + T] - s[t]
        if L > 0:
            xy = x[:, t:t + T + 1].T
            for j, tau in enumerate(LAGS):
                d = sums.increments(xy, int(tau)) / (L / T)
                total[:, j] += sums.moments(d) / len(d)
            count += 1
        t += T


def zeta_rows(total, count, idx):
    """zeta(q), H_object and zeta(q) - q H_object: row 0 of every path, then one row per bootstrap draw (`idx`: paths of each draw)."""
    weights = np.vstack([np.ones(len(count)), [np.bincount(i, minlength=len(count)) for i in idx]])
    with np.errstate(divide="ignore", invalid="ignore"):
        s_q = np.log10((weights @ total.reshape(len(count), -1)).reshape(len(weights), len(sums.Q), len(LAGS)) / (weights @ count)[:, None, None])
    zeta = np.einsum("l,rql->rq", aggregate.fit_weights(LAGS, np.ones(len(LAGS), bool)), s_q)
    h = zeta[:, list(sums.Q).index(2.0)] / 2
    return zeta, h, zeta - np.array(sums.Q) * h[:, None]


def run(files, out, n_paths, seed=SEED, subset=None):
    """`out`: the folder of the autocorr.json to read; `subset`: the clocks of the pieces whose `range` label is this prefix or under it."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    c0, tail, _ = asy.load_route(out)
    clocks = asy.load_clocks(files, subset=subset)
    durations = np.array([len(c) for c in clocks])
    print(f"{len(clocks)} clocks of {durations.min()} to {durations.max()} s", flush=True)
    total, count = [], []
    for p, (x, s) in enumerate(model_paths(clocks, c0, tail, rng, n_paths)):
        a, b = path_sums(x, s, durations, rng)
        total.append(a)
        count.append(b)
        if p % 50 == 49:
            print(f"  path {p + 1}/{n_paths}, {(time.time() - t0) / 60:.1f} min", flush=True)
    total, count = np.array(total), np.array(count)
    idx = rng.integers(0, n_paths, (autocorr.N_BOOT, n_paths))
    zeta, h, dev = zeta_rows(total, count, idx)
    return {"q": list(sums.Q), "lags": LAGS.tolist(),
            "params": {"n_paths": n_paths, "path_s": T_PATH_S, "pieces": int(count.sum()), "clocks": len(clocks), "seed": seed, "n_boot": autocorr.N_BOOT,
                       "duration_median": float(np.median(durations)), "cohort_s": aggregate.COHORT_S},
            "zeta": asy.quote_paths(zeta), "H_object": asy.quote_paths(h[:, None]), "dev": asy.quote_paths(dev),
            "seconds": time.time() - t0, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, default=CACHE / NAME)
    p.add_argument("--out", type=Path, help="output folder; default selection.out_dir (out/full for the mountain without subset)")
    p.add_argument("--subset", help="the pieces whose range label is this prefix or under it (alps, plain, plain/Normandy, ...)")
    p.add_argument("--paths", type=int, default=N_PATHS)
    args = p.parse_args()
    routes = selection.out_dir(OUT.parent, args.subset)  # where the autocorr.json of the subset is
    args.out = args.out or routes
    res = run(sorted(args.cache.glob("chunk_*.npz")), routes, args.paths, subset=args.subset)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "synthetic_zeta.json").write_text(json.dumps(res))
    print(f"{res['params']['pieces']} pieces, H_object {res['H_object']['value'][0]:.3f}, {res['seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
