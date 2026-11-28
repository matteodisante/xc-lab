"""Power-law tails of durations, as in Vilpellet's paper: his trim, the powerlaw fit, the Hill estimate."""

import numpy as np
import powerlaw


def trim(x):
    """His cut before every fit: strictly inside the 0.0001 and 99.9999 percentiles."""
    lo, hi = np.percentile(x, [0.0001, 99.9999])
    return x[(x > lo) & (x < hi)]


def fit(x):
    f = powerlaw.Fit(x, verbose=0)
    return {"mu": f.power_law.alpha - 1, "xmin": float(f.xmin), "n_tail": int((x >= f.xmin).sum()),
            "n": len(x)}


def hill(x, xmin):
    """Continuous maximum-likelihood mu above xmin: the estimate powerlaw.Fit makes once xmin is set."""
    tail = x[x >= xmin]
    return len(tail) / np.log(tail / xmin).sum()


def ccdf(x):
    d = np.sort(x)
    return d, 1 - np.arange(1, len(d) + 1) / len(d)


def log_resample(x, y, n=30):
    """His plotted points: n log-spaced abscissas, log y interpolated linearly in log x."""
    m = y > 0
    lx, ly = np.log10(x[m]), np.log10(y[m])
    grid = np.linspace(lx.min(), lx.max(), n)
    return 10**grid, 10 ** np.interp(grid, lx, ly)
