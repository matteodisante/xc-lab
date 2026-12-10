"""The pilot x block two-way bands of groups/twoway.py, copied (Cameron, Gelbach and Miller 2011, J. Bus. Econ.
Stat. 29, 238).

Three one-way bootstraps of N_BOOT draws each resample with replacement the pilots, the blocks and the cells
(pilot x block); a cell weighs the count of its pilot, of its block or of its own draw. With V_p, V_b, V_c the
variances of an estimate over the draws of each:

    V = max(V_p + V_b - V_c, V_p, V_b),    band = estimate -+ Z sqrt(V),    Z = 1.645 (a 90% band).

The draws are stacked in this order (pilots, blocks, cells), N_BOOT rows each; the point estimate goes in row 0,
before them.

Number freeze (XC_FREEZE=1, analyses/motion/freeze.py): the pigeonhole bootstrap of relief80_common.TwoWay instead: pilots and calendar days
drawn independently with replacement (multinomial counts), a cell weighs a_pilot * b_day, ONE set of `size` draws (not three stacked), and the
band of any quote is the percentile band PCT of its draws (2.5-97.5), so differences and ratios take the same draws. A cell must lie in one
day (blocks nest in days); `counts` then needs the day code of every cell (`day`). Without the variable nothing here changes.
"""

import warnings

import numpy as np

from analyses.motion import freeze as fz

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


def day_codes(date, flight_id):
    """Dense calendar-day code of each unit: the date, or a day of its own for a unit without one (as relief80_common.TwoWay)."""
    d = np.asarray(date).astype(str).astype(object)
    d = np.where((d == "") | (d == "None") | (d == "nan") | (d == "NaT"), ["flight %s" % f for f in np.asarray(flight_id)], d)
    return np.unique(d, return_inverse=True)[1].ravel()


def cell_first(cell, values):
    """The value of the first unit of every cell (cells coded 0..n-1; units with cell -1 are left out)."""
    cell, values = np.asarray(cell), np.asarray(values)
    keep = cell >= 0
    return values[keep][np.unique(cell[keep], return_index=True)[1]]


def pigeonhole(pilot, day, rng, size):
    """Number freeze: the weights a_pilot * b_day of `size` pigeonhole draws over cells with dense pilot and day codes: (size, cells), uint16."""
    a = rng.multinomial(pilot.max() + 1, np.full(pilot.max() + 1, 1 / (pilot.max() + 1)), size=size)
    b = rng.multinomial(day.max() + 1, np.full(day.max() + 1, 1 / (day.max() + 1)), size=size)
    return (a[:, pilot].astype(np.uint16) * b[:, day].astype(np.uint16))


def counts(pilot, block, rng, size=N_BOOT, day=None):
    """The stacked draws as counts per cell (`pilot`, `block`: the dense codes of each cell): (3 size, cells). Under XC_FREEZE: `size` pigeonhole
    draws pilot x day (`day`: the dense day code of each cell, required), (size, cells)."""
    if fz.FREEZE:
        assert day is not None, "the number freeze draws pilots and days: pass the day code of every cell"
        return pigeonhole(np.asarray(pilot), np.asarray(day), rng, size)
    return np.vstack([draw(pilot.max() + 1, rng, size)[:, pilot], draw(block.max() + 1, rng, size)[:, block],
                      draw(len(pilot), rng, size)])


def variance(draws):
    """V of the stacked draws (rows), per column; NaN draws left out. Not defined under XC_FREEZE (one set of draws)."""
    p, b, c = (np.nanvar(x, axis=0) for x in np.split(np.asarray(draws, float), 3))
    return np.maximum(p + b - c, np.maximum(p, b))


def parts(draws):
    """V_p, V_b, V_c of the stacked draws, per column: which grouping widens the band ({} under XC_FREEZE)."""
    if fz.FREEZE:
        return {}
    p, b, c = (np.nanvar(x, axis=0) for x in np.split(np.asarray(draws, float), 3))
    return {"pilot": p.tolist(), "block": b.tolist(), "cell": c.tolist()}


def band(value, draws):
    """The band of `value` from its stacked draws: [value - Z sd, value + Z sd]; under XC_FREEZE the percentiles PCT of the draws (NaN draws left out)."""
    if fz.FREEZE:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanpercentile(np.asarray(draws, float), fz.PCT, axis=0)
        return [np.asarray(lo).tolist(), np.asarray(hi).tolist()]
    sd = np.sqrt(variance(draws))
    return [(value - Z * sd).tolist(), (value + Z * sd).tolist()]


def quote(boot):
    """The point estimate (row 0 of `boot`) and its band from the other rows."""
    boot = np.asarray(boot, float)
    return {"value": boot[0].tolist(), "band": band(boot[0], boot[1:])}
