"""Reader of the frozen motion macros (story/motion/motion_numbers.tex) and of the frozen model inputs, for the simulator and the targets table.

`macros()` -> {name: float} of every numeric \\newcommand{\\Name}{value} (values wrapped in \\ensuremath{...} are unwrapped; a Name ending in Lo / Hi is the band of Name).
`band(name)` -> (value, lo, hi) or (value, None, None) when the macro has no band.
"""

import json
import os
import re
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TEX = REPO / "story" / "motion" / "motion_numbers.tex"
SHARED = Path("/Volumes/SSD_DATA/xc-lab/motion/model/freeze")
LOCAL = Path(__file__).parent / "out" / "freeze"
LAB = Path(__file__).parent / "out"
_DEF = re.compile(r"\\newcommand\{\\(\w+)\}\{(.*?)\}\s*(?:%|$)")


@lru_cache(maxsize=1)
def macros():
    out = {}
    for line in TEX.read_text().splitlines():
        m = _DEF.match(line.strip())
        if not m:
            continue
        v = m.group(2).strip()
        v = re.sub(r"^\\ensuremath\{(.*)\}$", r"\1", v).replace("$", "")
        try:
            out[m.group(1)] = float(v)
        except ValueError:
            continue
    return out


def band(name):
    M = macros()
    return M[name], M.get(name + "Lo"), M.get(name + "Hi")


def frozen(name):
    """JSON of the frozen model inputs `name` (air_legs.json ...): the local out/freeze/ of this checkout, else the shared copy on the disk."""
    for d in (LOCAL, SHARED) + ((LAB,) if os.environ.get("XC_LAB_INPUTS") == "1" else ()):  # LAB: the unfrozen files of out/, for benchmarks only
        if (d / name).exists():
            return json.loads((d / name).read_text())
    raise FileNotFoundError(name)
