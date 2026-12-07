"""The pilot x block two-way bands of groups/twoway.py, copied (Cameron, Gelbach and Miller 2011, J. Bus. Econ.
Stat. 29, 238).

Three one-way bootstraps of N_BOOT draws each resample with replacement the pilots, the blocks and the cells
(pilot x block); a cell weighs the count of its pilot, of its block or of its own draw. With V_p, V_b, V_c the
variances of an estimate over the draws of each:

    V = max(V_p + V_b - V_c, V_p, V_b),    band = estimate -+ Z sqrt(V),    Z = 1.645 (a 90% band).

The draws are stacked in this order (pilots, blocks, cells), N_BOOT rows each; the point estimate goes in row 0,
before them.
"""

import numpy as np

N_BOOT, SEED = 1000, 20261020  # as groups/tamsd.py
Z = 1.6448536269514722  # the 95% quantile of the standard normal
CHUNK = 50  # draws made together


def cell_codes(pilot, block):
    """The cell code of units with pilot and block codes, and the pilot and block code of each cell."""
    pairs, cell = np.unique(np.column_stack([pilot, block]), axis=0, return_inverse=True)
    return cell.ravel(), pairs[:, 0], pairs[:, 1]


def draw(n, rng, size=N_BOOT):
    """`size` draws of n items with replacement: how many times each is drawn, (size, n) uint8."""
    return np.vstack([rng.multinomial(n, np.full(n, 1 / n), size=min(CHUNK, size - a)).astype(np.uint8)
                      for a in range(0, size, CHUNK)])


def counts(pilot, block, rng, size=N_BOOT):
    """The stacked draws as counts per cell (`pilot`, `block`: the dense codes of each cell): (3 size, cells)."""
    return np.vstack([draw(pilot.max() + 1, rng, size)[:, pilot], draw(block.max() + 1, rng, size)[:, block],
                      draw(len(pilot), rng, size)])


def variance(draws):
    """V of the stacked draws (rows), per column; NaN draws left out."""
    p, b, c = (np.nanvar(x, axis=0) for x in np.split(np.asarray(draws, float), 3))
    return np.maximum(p + b - c, np.maximum(p, b))


def parts(draws):
    """V_p, V_b, V_c of the stacked draws, per column: which grouping widens the band."""
    p, b, c = (np.nanvar(x, axis=0) for x in np.split(np.asarray(draws, float), 3))
    return {"pilot": p.tolist(), "block": b.tolist(), "cell": c.tolist()}


def band(value, draws):
    """The band of `value` from its stacked draws: [value - Z sd, value + Z sd]."""
    sd = np.sqrt(variance(draws))
    return [(value - Z * sd).tolist(), (value + Z * sd).tolist()]


def quote(boot):
    """The point estimate (row 0 of `boot`) and its band from the other rows."""
    boot = np.asarray(boot, float)
    return {"value": boot[0].tolist(), "band": band(boot[0], boot[1:])}
