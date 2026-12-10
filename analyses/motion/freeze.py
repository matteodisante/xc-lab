"""One switch for the number freeze of a paper: XC_FREEZE=1.

Lab (default): 200 draws where a script says so, 90% bands (percentiles 5-95), outputs in paper/out/.
Freeze (XC_FREEZE=1): every bootstrap is the three-factor pigeonhole one, pilot x calendar day x take-off site (relief80_common.TwoWay and, for the CGM users,
decomposition/twoway.py), 1000 draws, 95% percentile bands (2.5-97.5), outputs in paper/out/freeze/ (same file names) and
out/<part>/relief80dep3km_freeze/ for the per-subset aggregators. Without the variable nothing changes.

Factors: XC_FREEZE_FACTORS=pilot,day,site (default under the freeze) or pilot,day (the two-factor freeze of 2026-12-10; the draws of pilots and days are the same
in both, the site counts are drawn after them). A take-off site is a single-linkage cluster of take-off positions (lat0, lon0 of flights_meta.parquet, snapped to a
250 m grid) closer than 2 km: take-off sites are not nested in pilots or days, so a flight's bootstrap weight is a_pilot * b_day * c_site. The cluster table is built
once for all flights of flights_meta.parquet and cached on SSD_DISANTE (`site_table`); every caller gets the site of its flights from `site_codes(flight_id)`.

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh <GB> uv run python -m analyses.motion.paper.<script>
"""

import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

FREEZE = os.environ.get("XC_FREEZE") == "1"


def parse_factors(text, freeze):
    """The resampling factors of the pigeonhole bootstrap: `text` (XC_FREEZE_FACTORS, comma list) under the freeze, default pilot,day,site; ("pilot", "day") outside it."""
    if not freeze:
        return ("pilot", "day")
    f = tuple(x.strip() for x in (text or "pilot,day,site").split(",") if x.strip())
    if f not in (("pilot", "day"), ("pilot", "day", "site")):
        raise ValueError(f"XC_FREEZE_FACTORS must be 'pilot,day' or 'pilot,day,site', got {text!r}")
    return f


FACTORS = parse_factors(os.environ.get("XC_FREEZE_FACTORS"), FREEZE)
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


SITE_TAIL = " x take-off sites"
_TWO_WAY_PILOTS = re.compile(r"two-way(?: pigeonhole| bootstrap)*,?\s*(?=\(?pilots? x)", re.I)
_TWO_WAY_BARE = re.compile(r"two-way(?: pigeonhole)?(?: bootstrap)?", re.I)
_PILOTS_DAYS = re.compile(r"\b(pilots? x (?:calendar )?days?\b)(?! x (?:take-off|site))", re.I)
STALE = re.compile(r"two-way|\bpilots? x (?:calendar )?days?\b(?! x (?:take-off|site))", re.I)  # a two-factor description of the bootstrap (stale in a three-factor run)


def relabel_text(text):
    """A bootstrap description that names two factors (`two-way`, `pilots x days`, `pilots x calendar days`, `pilot x day`) rewritten for the three-factor freeze (pilots x days x take-off
    sites); the text is returned unchanged outside the freeze or when the site factor is off."""
    if not (FREEZE and "site" in FACTORS):
        return text
    s = _TWO_WAY_PILOTS.sub("pigeonhole bootstrap, ", text)
    s = _TWO_WAY_BARE.sub("pigeonhole bootstrap over pilots x days" + SITE_TAIL, s)
    return _PILOTS_DAYS.sub(lambda m: m.group(1) + SITE_TAIL, s)


def relabel(obj):
    """`relabel_text` on every string of a JSON-like object (dict keys are left alone); returns a new object."""
    if isinstance(obj, str):
        return relabel_text(obj)
    if isinstance(obj, dict):
        return {k: relabel(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [relabel(v) for v in obj]
    return obj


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


# ------------------------------------------------------------------------------------------------------------ take-off sites (the third factor)
SITE_KM = 2.0  # take-offs closer than this are one site (single linkage)
SNAP_M = 250.0  # take-off positions are first snapped to this grid (thousands of flights start at the same take-off)
R_EARTH = 6371008.8
SITES_DIR = Path("/Volumes/SSD_DISANTE/xc-lab/motion/takeoff_sites_2km_snap250")  # parameter-named cache folder (PARAMETERS.md inside)
SITES_FILE = SITES_DIR / "takeoff_sites.parquet"
SITE_FLAG, SITE_SHIFT = 1 << 40, 20  # a day code carrying its site: SITE_FLAG | site << SITE_SHIFT | day (day and site < 2**20)
_SITE_SERIES = None  # memo of site_table() as a Series flight_id -> site


def cluster_points(lat, lon, km=SITE_KM, snap_m=SNAP_M):
    """Single-linkage clusters of points (degrees) closer than `km` km (equirectangular distances at the mean latitude): dense integer code per point. The points are first snapped to a
    grid of `snap_m` m (thousands of flights start at the same take-off: the pairs of identical points would be millions); the snap moves a point by at most snap_m / sqrt 2."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    x = np.deg2rad(lon) * np.cos(np.deg2rad(np.nanmean(lat))) * R_EARTH
    y = np.deg2rad(lat) * R_EARTH
    cell = np.column_stack([np.round(x / snap_m), np.round(y / snap_m)]).astype(np.int64)
    uniq, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.ravel()
    pairs = cKDTree(uniq * snap_m).query_pairs(km * 1e3, output_type="ndarray")
    n = len(uniq)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1][inv]


def build_site_table():
    """DataFrame flight_id, lat0, lon0, site (cluster code) of every flight of flights_meta.parquet with a take-off position (the table does not depend on the study population)."""
    import pandas as pd
    from analyses.motion.decomposition import cleaned as cl

    m = pd.read_parquet(cl.derived("paragliders") / "flights_meta.parquet", columns=["flight_id", "lat0", "lon0"])
    m = m.dropna(subset=["lat0", "lon0"]).drop_duplicates("flight_id").reset_index(drop=True)
    m["flight_id"] = m["flight_id"].astype(np.int64)
    m["site"] = cluster_points(m["lat0"], m["lon0"]).astype(np.int64)
    return m


def site_table(rebuild=False):
    """The take-off site table (see build_site_table), read from the SSD_DISANTE cache SITES_FILE; built and cached there once (kept in memory only if the disk is not mounted)."""
    import pandas as pd

    if not rebuild and SITES_FILE.exists():
        return pd.read_parquet(SITES_FILE)
    m = build_site_table()
    if SITES_DIR.parent.exists():
        SITES_DIR.mkdir(parents=True, exist_ok=True)
        m.to_parquet(SITES_FILE)
        (SITES_DIR / "PARAMETERS.md").write_text(
            "# takeoff_sites.parquet\n\nTake-off sites, the third factor of the number-freeze bootstrap (analyses/motion/freeze.py, `build_site_table`).\n\n"
            "- source: flights_meta.parquet (cleaned.derived('paragliders')), columns flight_id, lat0, lon0 (first cleaned fix); a flight without a position has no row\n"
            f"- positions snapped to a {SNAP_M:g} m grid (equirectangular at the mean latitude); single-linkage clusters of the snapped points closer than {SITE_KM:g} km\n"
            f"- rows: {len(m)} flights, {m['site'].nunique()} sites; columns: flight_id, lat0, lon0, site\n"
            f"- built {time.strftime('%Y-%m-%d')}, code at git {git_state()[0]}; rebuild: `fz.site_table(rebuild=True)`\n")
    return m


def site_codes(flight_id):
    """Site code (int64) of every flight id. A flight without a take-off position, or not in the table, is a site of its own (one code per flight id, whatever the number of its rows)."""
    global _SITE_SERIES
    import pandas as pd

    if _SITE_SERIES is None:
        t = site_table()
        _SITE_SERIES = pd.Series(t["site"].to_numpy(), index=t["flight_id"].to_numpy())
    ids = np.asarray(flight_id).astype(np.int64)
    s = _SITE_SERIES.reindex(ids).fillna(-1).to_numpy().astype(np.int64)
    miss = s < 0
    if miss.any():
        s[miss] = int(_SITE_SERIES.max()) + 1 + np.unique(ids[miss], return_inverse=True)[1].ravel()
    return s


def with_site(day, flight_id):
    """`day` (dense calendar-day code per unit) as it is, or, when the freeze draws take-off sites, with the site of each unit packed in: the code that `split_day_site` reads back.
    decomposition/twoway.day_codes returns it, so every caller that passes its day codes on to twoway.counts / pigeonhole draws the third factor with no other change."""
    day = np.asarray(day).astype(np.int64)
    if "site" not in FACTORS:
        return day
    site = site_codes(flight_id)
    assert day.max(initial=0) < (1 << SITE_SHIFT) and site.max(initial=0) < (1 << SITE_SHIFT)
    return SITE_FLAG | (site << SITE_SHIFT) | day


def split_day_site(code):
    """(day, site) codes of units from the packed `with_site` codes; a code without the flag (a day code not made by twoway.day_codes) raises."""
    code = np.asarray(code).astype(np.int64)
    if not (code & SITE_FLAG).all():
        raise ValueError("the freeze draws take-off sites: the day codes must come from decomposition/twoway.day_codes(date, flight_id) (or set XC_FREEZE_FACTORS=pilot,day)")
    mask = (1 << SITE_SHIFT) - 1
    return code & mask, (code >> SITE_SHIFT) & mask


def dense(x):
    """Dense integer codes 0..k-1 of the values of x."""
    return np.unique(np.asarray(x).astype(str), return_inverse=True)[1].ravel()


class Pigeon3:
    """Pigeonhole bootstrap over three factors (codes a, b, c per flight, e.g. pilot, day, take-off site): w(i) = A[i][a] * B[i][b] * C[i][c], the multinomial counts drawn in the order a, b, c
    (the first two are those of relief80_common.TwoWay with the same seed)."""

    def __init__(self, a, b, c, n_boot, seed):
        rng = np.random.default_rng(seed)
        self.codes = [dense(x) for x in (a, b, c)]
        self.n_boot = n_boot
        self.sizes = tuple(int(x.max() + 1) for x in self.codes)
        self.M = [rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(np.float32) for n in self.sizes]

    def w(self, i):
        return (self.M[0][i][self.codes[0]] * self.M[1][i][self.codes[1]] * self.M[2][i][self.codes[2]]).astype(np.float64)


def stamp(res, population, n_boot=None, departure="env", rewrite=True, **extra):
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
    if FREEZE:
        p.setdefault("factors", list(FACTORS))  # the resampling factors of the pigeonhole bootstrap
        if "site" in FACTORS:
            p.setdefault("site_km", SITE_KM)
            p.setdefault("site_snap_m", SNAP_M)
    sha = manifest_sha256()
    if sha is None and FREEZE:
        raise RuntimeError("freeze refused: no flight manifest (python -m analyses.motion.manifest writes paper/out/freeze/manifest_flights.txt)")
    if sha is not None:
        p.setdefault("flights_manifest_sha256", sha)  # sha256 of the sorted flight ids of motion's population: motion and groups ran on the same flights
    if rewrite:  # two-factor descriptions of the bootstrap in the texts of a three-factor run (`rewrite=False` for a file that compares schemes on purpose); in place
        new = relabel(res)
        res.clear()
        res.update(new)
    return res
