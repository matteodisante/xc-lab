"""One switch for the number freeze of a paper: XC_FREEZE=1.

Lab (default): 200 draws where a script says so, 90% bands (percentiles 5-95), outputs in paper/out/.
Freeze (XC_FREEZE=1): every bootstrap is the pigeonhole pilot x calendar-day one (relief80_common.TwoWay and, for the CGM users,
decomposition/twoway.py), 1000 draws, 95% percentile bands (2.5-97.5), outputs in paper/out/freeze/ (same file names) and
out/<part>/relief80dep3km_freeze/ for the per-subset aggregators. Without the variable nothing changes.

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh <GB> uv run python -m analyses.motion.paper.<script>
"""

import os
from pathlib import Path

import numpy as np

FREEZE = os.environ.get("XC_FREEZE") == "1"
N_FREEZE = 1000
LEVEL = 95 if FREEZE else 90  # percent of the band
PCT = (2.5, 97.5) if FREEZE else (5, 95)
PAPER_OUT = Path(__file__).parent / "paper" / "out"
FIGURES = (PAPER_OUT / "freeze" / "figures") if FREEZE else (Path(__file__).parent / "paper" / "figures")  # the paper figures are not overwritten by a freeze run


def nboot(default):
    """The number of bootstrap draws: N_FREEZE under the switch, else the script's own default."""
    return N_FREEZE if FREEZE else default


def band(x, axis=0):
    """(lo, hi): the percentiles PCT of x along `axis`, NaN draws left out."""
    lo, hi = np.nanpercentile(x, PCT, axis=axis)
    return lo, hi


def lo_hi(x, axis=None):
    """[lo, hi] of the percentiles PCT of x along `axis`, as floats (flat x) or lists."""
    lo, hi = np.nanpercentile(x, PCT, axis=axis)
    return [np.asarray(lo).tolist(), np.asarray(hi).tolist()] if axis is not None else [float(lo), float(hi)]


def out(name):
    """Path of a paper output: paper/out/<name>, or paper/out/freeze/<name> under the switch (the folder is made)."""
    p = PAPER_OUT / "freeze" / name if FREEZE else PAPER_OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def label(text):
    """`text` with '90%' replaced by the band level of the run (docstrings of params say 90%)."""
    return text.replace("90%", f"{LEVEL}%")
