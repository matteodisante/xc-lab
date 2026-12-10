"""One switch for the number freeze of a paper: XC_FREEZE=1.

Lab (default): 200 draws where a script says so, 90% bands (percentiles 5-95), outputs in paper/out/.
Freeze (XC_FREEZE=1): every bootstrap is the pigeonhole pilot x calendar-day one (relief80_common.TwoWay and, for the CGM users,
decomposition/twoway.py), 1000 draws, 95% percentile bands (2.5-97.5), outputs in paper/out/freeze/ (same file names) and
out/<part>/relief80dep3km_freeze/ for the per-subset aggregators. Without the variable nothing changes.

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh <GB> uv run python -m analyses.motion.paper.<script>
"""

import os
import subprocess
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


REPO = Path(__file__).resolve().parents[2]
CODE_DIRS = ("analyses/", "common/")  # a change here can change a number; story/, logbook/, meetings/ cannot
CODE_SUFFIXES = (".py", ".sh", ".yaml", ".yml", ".toml")


def _git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout


def code_changes(porcelain):
    """The paths in `git status --porcelain` text that are code: under analyses/ or common/, a code file, not in an out/ or __pycache__ folder."""
    paths = []
    for line in porcelain.splitlines():
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        parts = path.split("/")
        if path.startswith(CODE_DIRS) and path.endswith(CODE_SUFFIXES) and "out" not in parts and "__pycache__" not in parts:
            paths.append(path)
    return paths


def git_state():
    """(short SHA of HEAD, list of changed code paths). The dirty flag looks at code paths only."""
    return _git("rev-parse", "--short", "HEAD").strip(), code_changes(_git("status", "--porcelain", "--untracked-files=all"))


def provenance():
    """{"git_sha", "git_dirty"} of the code tree. Under XC_FREEZE=1 a dirty code tree raises, unless XC_ALLOW_DIRTY=1."""
    sha, dirty = git_state()
    if FREEZE and dirty and os.environ.get("XC_ALLOW_DIRTY") != "1":
        raise RuntimeError(f"freeze refused: uncommitted code changes ({', '.join(dirty[:5])}{' ...' if len(dirty) > 5 else ''}); commit them, or set XC_ALLOW_DIRTY=1 to freeze anyway")
    return {"git_sha": sha, "git_dirty": bool(dirty)}


def manifest_sha256():
    """sha256 of the flight manifest (analyses/motion/manifest.py), None if it is not written."""
    f = PAPER_OUT / "freeze" / "manifest_flights.txt.sha256"
    return f.read_text().split()[0] if f.exists() else None


def stamp(res, population, n_boot=None, departure="env", **extra):
    """Put the provenance record into `res["params"]` (made if missing; a key already there stays): level (0.95 under the freeze, 0.9 in the lab), n_boot (N_FREEZE under the freeze,
    else `n_boot`, omitted if None), population (text) and departure ("dep3km" from MOTION_DEPARTURE, None for the uncut runs: pass departure=None). `extra` keys (e.g. bootstrap="none") are added the same way. Also git_sha and git_dirty of the code tree (see `provenance`; a dirty tree refuses under the freeze). Returns `res`."""
    p = res.setdefault("params", {})
    p.setdefault("level", LEVEL / 100)
    n = N_FREEZE if FREEZE else n_boot
    if n is not None:
        p.setdefault("n_boot", n)
    p.setdefault("population", population)
    p.setdefault("departure", (os.environ.get("MOTION_DEPARTURE") or None) if departure == "env" else departure)
    for k, v in {**provenance(), **extra}.items():
        p.setdefault(k, v)
    sha = manifest_sha256()
    if sha is None and FREEZE:
        raise RuntimeError("freeze refused: no flight manifest (python -m analyses.motion.manifest writes paper/out/freeze/manifest_flights.txt)")
    if sha is not None:
        p.setdefault("flights_manifest_sha256", sha)  # sha256 of the sorted flight ids of motion's population: motion and groups ran on the same flights
    return res
