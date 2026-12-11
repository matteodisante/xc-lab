"""Quotes of the decisive-tests JSON (out/freeze/relief80_groups_decisive.json, written by decisive.py) on the common scale of the groups figures.

Every gap alpha*_G - alpha*_A is shown as a percentage of the relief contrast LL - HM of alpha* at the same reading lag (t5/contrast/<lag>/LLminusHM, point value;
its own band is not propagated, as in the text's ratios). One window length L = 1000, 2000, 4000 s is read at the lag READ_LAG[L] = 710, 1500, 2760 s; a cell whose
stored lag is another one raises. L is given to the reader in minutes (17, 33, 67).

    quotes = Quotes()            # SRC = FIG_SRC or the main checkout's analyses/motion/group/out/freeze
    quotes.t1(1000, "high", "600")        # past-only, unpaired headline estimator: dict(value, lo, hi) in %
    quotes.t2(1000, "d2", "near", "t20")  # known-null frames: real / near / plc, lasting tstar / t20
    quotes.t4("near_past", "600", "GA")   # near-miss contrasts at L = 2000 s
"""

import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
READ_LAG = {1000: 710, 2000: 1500, 4000: 2760}
L_MIN = {1000: 17, 2000: 33, 4000: 67}
D_MIN = {"600": "10", "1200": "20", "2285": "38.1"}
FILE = "relief80_groups_decisive.json"


def default_src():
    """The freeze folder of this repository, or of the main checkout when run from a git worktree."""
    if (HERE / "out" / "freeze" / FILE).exists():
        return HERE / "out" / "freeze"
    common = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--git-common-dir"], capture_output=True, text=True, check=True).stdout.strip()
    return (HERE / common).resolve().parent / "analyses/motion/group/out/freeze"


SRC = Path(os.environ.get("FIG_SRC", default_src()))


class Quotes:
    def __init__(self, src=None):
        self.d = json.loads((Path(src or SRC) / FILE).read_text())

    def contrast(self, L):
        return self.d["t5"]["contrast"][str(READ_LAG[L])]["LLminusHM"]["value"]

    def pct(self, q, L):
        """{value, lo, hi} of a quote {value, band} in % of the contrast at the reading lag of L."""
        c = self.contrast(L)
        return {"value": 100 * q["value"] / c, "lo": 100 * q["band"][0] / c, "hi": 100 * q["band"][1] / c}

    def cell(self, cell, L, key="gap"):
        """A cell of the JSON as a % quote, after checking that it was read at the reading lag of L; None when the cell has no estimate."""
        if not cell or not cell.get(key):
            return None
        assert cell["lag"] == READ_LAG[L], (cell["lag"], L)
        return self.pct(cell[key], L)

    def t1(self, L, terrain, D):
        return self.cell(self.d["t1"][str(L)][terrain]["nopair"][D], L)

    def t2(self, L, design, frame, tau, terrain="high"):
        return self.cell(self.d["t2"][str(L)][terrain][design].get(f"{frame}_{tau}"), L)

    def t3(self, L, design, D, terrain="high"):
        """Look-ahead estimate minus the unpaired past-only one on the same bootstrap draws (design d1 or d2), in %; adds excludes_zero."""
        q = self.d["t3"][str(L)][terrain].get(f"{design}_minus_past_nopair", {}).get(D)
        return None if not q else self.pct(q, L) | {"excludes_zero": q["excludes_zero"]}

    def t4(self, label, D, contrast, L=2000, terrain="high"):
        """Near-miss contrasts GA, PA, GP of label 'near_all' (all passers) or 'near_past' (earlier passers only)."""
        return self.cell(self.d["t4"][str(L)][terrain][label][D][contrast], L)


def excludes_zero(q):
    return q is not None and (q["lo"] > 0 or q["hi"] < 0)
