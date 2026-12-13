"""The clock of the past-only label: phases of the windows of G_past and A_past (and of the near-miss P_past), per terrain, L and D (groups paper, follow-up of v6_past.py and v6_near.py).

The windows, the label, the weights of A (elapsed time x hour x distance from the take-off x past straightness, all fixed at t), the pairing of flights and the three-factor bootstrap (pilot x day x take-off site;
XC_FREEZE=1: 1000 draws, 95% band, lab: 200 draws, 90%) are those of v6_past.py: the masks use `v6_past.Contacts` on the raw pair intervals of the identification (G_past: one contact over the whole
past [t - D, t]; A_past: no contact over it and the stretch label at t not G), v6_near.py for P_past (the near-miss contacts, A clean of them). Nothing of the label is recomputed here.

Outcomes of a window [t, t + L] (viewer clock, from `phase_states.parquet`, the HMM phases of the refit; a window of the ITT cache starts at least D after the departure):
  share_<kind>       share of the labelled time (glide + search + climb, each phase clipped to the window) spent in glides, searches, climbs
  rate_<kind>        phases that START in the window, per labelled hour (the convention of v4.test5)
  search_found       searches that start in the window and are entered from a glide: share that end in a climb (class found) against given up into a glide (class failed); the searches inside a thermal
                     (refound, exit), the cut and the unknown ones are left out
  search_end_climb   the same over every search of known outcome (found + refound against failed + exit)
  mean_search        mean duration (s) of the searches that start in the window (observed, a search cut by a gap counts with its cut length, as clock_sag.py)
  climb_rate         m/s: height gained / time of the climbs that start in the window (from the first to the last fix of each climb)
  glide_loss         m/km: height lost / ground path length of the glides that start in the window
  glide_speed        km/h: ground path length / time of the glides that start in the window
  glide_length       km: mean ground path length per glide, over the glides that start in the window and have a geometry (the hypothesis: with company a pilot dares longer glides)
  glide_duration     s: mean duration per glide, over all the glides that start in the window
  glide_tail_q75, _q90, _q975   share of the glides (with a geometry, starting in the window) longer than the 75th, 90th, 97.5th percentile of the ground path length of single glides of the terrain and L
                     (taken over every glide with a geometry that starts in an ITT window of that terrain, no label; stored in km as `tail_thresholds_km[terrain]`): the tail of the length, which the mean can miss.
                     Each terrain has its own thresholds, so the yardstick contrast HM - LL means nothing for them: `vs_relief` and the HM-LL / LM-LL quotes are null, the gaps are read in raw units (share points).
Altitude and path come from the cleaned fixes (`derived/fixes.parquet`: z, E, N), one pass over the 43 GB file for the phases of the flights of the ITT table (`phase_geom.parquet`, built once by --geometry).
Every quantity is a ratio of sums over the windows of a group, weighted by the draws of the bootstrap (and, for A, by the bin weights), as in v4.compare_clock; reference minus other, with the same draws.

Comparisons per cell (terrain, L, D): `real` = G_past - A_past (the A of v6_past.py), `near` = P_past - A_past (the A of v6_near.py: clean of near misses; place, corridor and day without company),
`GP` = G_past - P_past (company beyond the place). `yardstick`: per L and terrain the value of every quantity over ALL windows of the ITT cache (hour, distance and elapsed time defined, no label), and the
contrast high mountains - lowland (and low - lowland) with its band, from the same draws: a group effect is read as a fraction of it (`ratio`: the gap over the contrast, and the larger distance of a
band end from zero over the contrast). Output out/v7_clock/clock_past.json (V7_OUT overrides the folder).

    common/memguard.sh 4 uv run python -m analyses.motion.group.v7_clock_past --geometry          # once: altitude and path of the glides and climbs
    XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 6 uv run python -m analyses.motion.group.v7_clock_past
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("XC_ITT4000", "1")

import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from analyses.motion import freeze as fz
from analyses.motion.decomposition import selection
from analyses.motion.group import near_miss_contacts as nm
from analyses.motion.group import v4
from analyses.motion.group import v5_class as v5
from analyses.motion.group import v6_past as v6
from analyses.motion.group.phase_states import PATH as PHASES

HERE = Path(__file__).parent
OUT_DIR = Path(os.environ.get("V7_OUT", HERE / "out" / "v7_clock"))
OUT = OUT_DIR / ("clock_past.json" if fz.FREEZE else "clock_past_lab.json")
FIXES = selection.VIEWER / "fixes.parquet"
GEOM = PHASES.with_name("phase_geom.parquet")
BIG_T = 1e7  # s, key = code * BIG_T + t (the clock of a flight stays within +-1e5 s)
STEP_MAX_S = 5.0  # s, a step between two fixes further apart is not part of the path
KINDS = ("glide", "search", "climb")
GEOM_KINDS = ("glide", "climb")
VARIANT = "full"
KEY6 = 1e6  # s, key = cell * KEY6 + t of the phase index (as v4.PhaseIndex)
TAIL_PCT = {"q75": 75.0, "q90": 90.0, "q975": 97.5}  # percentiles of the ground path length of single glides, per terrain and L
TAIL_QUANTITIES = [f"glide_tail_{q}" for q in TAIL_PCT]
QUANTITIES = ([f"share_{k}" for k in KINDS] + [f"rate_{k}" for k in KINDS]
              + ["search_found", "search_end_climb", "mean_search", "climb_rate", "glide_loss", "glide_speed", "glide_length", "glide_duration"] + TAIL_QUANTITIES)
UNITS = {**{f"share_{k}": "share" for k in KINDS}, **{f"rate_{k}": "per hour" for k in KINDS}, "search_found": "share", "search_end_climb": "share", "mean_search": "s",
         "climb_rate": "m/s", "glide_loss": "m/km", "glide_speed": "km/h", "glide_length": "km", "glide_duration": "s", **{q: "share" for q in TAIL_QUANTITIES}}
COMPARISONS = {"real": "G_past - A_past", "near": "P_past - A_past (near miss, A clean of near misses)", "GP": "G_past - P_past"}
# the columns of the window feature matrix A
COLS = ["o_glide", "o_search", "o_climb", "n_glide", "n_search", "n_climb", "d_search", "n_s_climb", "n_s_glide", "n_found", "n_failed",
        "dz_climb", "span_climb", "dz_glide", "dist_glide", "span_glide", "n_glide_geo", "d_glide"] + [f"n_glide_gt_{q}" for q in TAIL_PCT]
COL = {c: i for i, c in enumerate(COLS)}


# --- altitude and path of the phases (one pass over fixes.parquet) -----------------------------------------------------------------------------

def phase_geometry(code, t, z, E, N, ph_code, ph_start, ph_end):
    """(dz, dist, span, ok) of the phases (ph_code, ph_start, ph_end = start + duration, s) over the fixes (code, t, z, E, N), one row each, sorted by (code, t): z of the last fix inside the phase minus
    z of the first (m), the length (m) of the steps between consecutive fixes of the phase not more than STEP_MAX_S apart, and the time (s) from the first to the last fix; ok = False where the phase
    holds no fix of its flight or its first fix is more than STEP_MAX_S after its start. The last fix inside is the last one before `ph_end` (the end of the run plus the logger interval)."""
    key = code.astype(float) * BIG_T + t.astype(float)
    n = len(key)
    step = np.hypot(np.diff(E.astype(float), prepend=E[0]), np.diff(N.astype(float), prepend=N[0]))
    dt = np.diff(key, prepend=key[0] - 1.0)
    step = np.where((dt > 0) & (dt <= STEP_MAX_S) & (np.diff(code, prepend=code[0]) == 0), step, 0.0)
    cum = np.cumsum(step)
    q0, q1 = ph_code.astype(float) * BIG_T + ph_start, ph_code.astype(float) * BIG_T + ph_end
    i0 = np.searchsorted(key, q0 - 1e-3, side="left")
    i1 = np.searchsorted(key, q1 - 1e-3, side="left") - 1
    i0c, i1c = np.minimum(i0, n - 1), np.clip(i1, 0, n - 1)
    ok = (i0 < n) & (i1 >= 0) & (i0 <= i1) & (code[i0c] == ph_code) & (code[i1c] == ph_code) & (key[i0c] - q0 <= STEP_MAX_S)
    z = z.astype(float)
    return np.where(ok, z[i1c] - z[i0c], 0.0), np.where(ok, cum[i1c] - cum[i0c], 0.0), np.where(ok, key[i1c] - key[i0c], 0.0), ok


_PH = None  # the phases of the worker: DataFrame flight_id, t_start, end, kind


def _init_worker(ph):
    global _PH
    _PH = ph


def geometry_group(i, ph=None):
    """Worker: the geometry of the glides and climbs of the flights in row group `i` of fixes.parquet (the phases `ph`, default those of the worker)."""
    ph = _PH if ph is None else ph
    pf = pq.ParquetFile(FIXES)
    tbl = pf.read_row_group(i, columns=["flight_id", "t", "E", "N", "z"], use_threads=False)
    fid_all = tbl["flight_id"].combine_chunks().dictionary_encode()
    names = np.array([int(s) for s in fid_all.dictionary.to_pylist()], np.int64)
    fid = names[fid_all.indices.to_numpy()]
    want = np.isin(ph["flight_id"].to_numpy(), np.unique(fid))
    if not want.any():
        return None
    mine = ph[want]
    keep = np.isin(fid, mine["flight_id"].to_numpy())
    fid = fid[keep]
    t, E, N, z = (tbl[c].to_numpy()[keep] for c in ("t", "E", "N", "z"))
    code = np.unique(fid, return_inverse=True)[1].ravel().astype(np.int64)
    key = code * BIG_T + t.astype(float)
    if np.any(np.diff(key) < 0):
        o = np.argsort(key, kind="stable")
        code, t, E, N, z = code[o], t[o], E[o], N[o], z[o]
    ids = np.unique(fid)
    ph_code = np.searchsorted(ids, mine["flight_id"].to_numpy())
    dz, dist, span, ok = phase_geometry(code, t, z, E, N, ph_code, mine["t_start"].to_numpy(float), mine["end"].to_numpy(float))
    return pd.DataFrame({"flight_id": mine["flight_id"].to_numpy(), "t_start": mine["t_start"].to_numpy(float), "kind": mine["kind"].to_numpy(),
                         "dz": dz.astype(np.float32), "dist": dist.astype(np.float32), "span": span.astype(np.float32), "ok": ok})


def build_geometry(workers=3, limit=None):
    """Write GEOM: one row per glide and climb of the flights of the ITT table (flight_id, t_start, kind, dz, dist, span, ok)."""
    t0 = time.time()
    ft = v4.flight_table()
    ph = pd.read_parquet(PHASES, columns=["flight_id", "kind", "t_start", "duration"])
    ph = ph[ph["flight_id"].isin(ft.index) & ph["kind"].isin(GEOM_KINDS)].astype({"kind": str})
    ph = ph.assign(end=ph["t_start"] + ph["duration"].astype(float)).drop(columns="duration").sort_values("flight_id", kind="stable", ignore_index=True)
    n_rg = pq.ParquetFile(FIXES).metadata.num_row_groups
    todo = range(n_rg if limit is None else min(limit, n_rg))
    print(f"{len(ph)} glides and climbs of {ph['flight_id'].nunique()} flights, {len(todo)} of {n_rg} row groups, {workers} workers", flush=True)
    parts = []
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(ph,)) as ex:
        for k, r in enumerate(ex.map(geometry_group, todo, chunksize=4)):
            if r is not None:
                parts.append(r)
            if k % 100 == 0:
                print(f"  row group {k} of {len(todo)}, {time.time() - t0:.0f} s", flush=True)
    g = pd.concat(parts, ignore_index=True)
    dup = int(g.duplicated(["flight_id", "t_start", "kind"]).sum())
    print(f"{len(g)} phases with geometry rows, {dup} duplicated keys, {(~g['ok']).mean():.4f} without fixes", flush=True)
    if limit is None:
        g = g.drop_duplicates(["flight_id", "t_start", "kind"])
        tmp = GEOM.with_name(GEOM.name + ".tmp")
        g.to_parquet(tmp)
        tmp.replace(GEOM)
        note = GEOM.with_name("PARAMETERS.md")
        if note.exists() and "phase_geom.parquet" not in note.read_text():
            with open(note, "a") as f:
                f.write(f"- **Phase geometry.** `phase_geom.parquet` (`v7_clock_past.py --geometry`, {time.strftime('%Y-%m-%d')}): for the glides and climbs of the flights of the ITT table, from `{FIXES}` "
                        "(z, E, N, viewer clock): dz = z of the last fix of the phase minus z of the first (m), dist = path length of the steps of at most 5 s (m), span = time first to last fix (s), ok = fixes found.\n")
    return g


# --- the phases of a window ---------------------------------------------------------------------------------------------------------------------

class PhaseWindows:
    """The glides, searches and climbs of the flights of the flight table `ft`, sorted by (flight cell, start): cumulative sums per feature, to read the outcomes of a window [a, a + L] (viewer clock).

    `table` = DataFrame flight_id, kind, cls, duration, t_start (viewer clock), dz, dist, span (glides and climbs; missing = no geometry)."""

    def __init__(self, table, cell_of):
        t = table[table["kind"].isin(KINDS)]
        cell = pd.Series(cell_of).reindex(t["flight_id"].to_numpy()).to_numpy()
        t = t[~np.isnan(cell)]
        cell = cell[~np.isnan(cell)].astype(np.int64)
        o = np.lexsort((t["t_start"].to_numpy(float), cell))
        t, cell = t.iloc[o], cell[o]
        self.cell = cell
        self.start = t["t_start"].to_numpy(float)
        self.dur = t["duration"].to_numpy(float)
        self.end = self.start + self.dur
        kind = t["kind"].astype(str).to_numpy()
        cls = t["cls"].astype(str).to_numpy()
        self.kind = np.select([kind == "glide", kind == "search", kind == "climb"], [0, 1, 2], -1)
        self.key = cell * KEY6 + self.start
        self.key_end = np.maximum.accumulate(cell * KEY6 + self.end)
        geo = {c: np.nan_to_num(t[c].to_numpy(float)) if c in t else np.zeros(len(t)) for c in ("dz", "dist", "span")}
        is_g, is_s, is_c = self.kind == 0, self.kind == 1, self.kind == 2
        feats = {"n_glide": is_g, "n_search": is_s, "n_climb": is_c, "d_search": self.dur * is_s,
                 "n_s_climb": is_s & np.isin(cls, ["found", "refound"]), "n_s_glide": is_s & np.isin(cls, ["failed", "exit"]),
                 "n_found": is_s & (cls == "found"), "n_failed": is_s & (cls == "failed"),
                 "dz_climb": geo["dz"] * is_c, "span_climb": geo["span"] * is_c, "dz_glide": geo["dz"] * is_g, "dist_glide": geo["dist"] * is_g, "span_glide": geo["span"] * is_g,
                 "n_glide_geo": is_g & (t["dist"].notna().to_numpy() if "dist" in t else np.zeros(len(t), bool)), "d_glide": self.dur * is_g}
        self.gdist = np.where(is_g & (t["dist"].notna().to_numpy() if "dist" in t else np.zeros(len(t), bool)), np.nan_to_num(geo["dist"]), np.nan)  # m, NaN: not a glide or no geometry
        self.cum = {k: np.r_[0.0, np.cumsum(np.asarray(v, float))] for k, v in feats.items()}
        self.cum_dur = [np.r_[0.0, np.cumsum(self.dur * (self.kind == j))] for j in range(3)]
        self.geometry_missing = float(np.mean((t["dist"].isna() | (t["dist"] == 0)).to_numpy()[is_g | is_c])) if "dist" in t and (is_g | is_c).any() else float("nan")

    def ranges(self, cell, a, L):
        """(lo, hi, s_lo): the phases that overlap [a, a + L) are [lo, hi), those that start in it [s_lo, hi) (positions in the sorted phases)."""
        cell = np.asarray(cell, np.int64)
        a = np.asarray(a, float)
        b = a + L
        lo = np.searchsorted(self.key_end, cell * KEY6 + a, side="right")  # first phase that ends after a
        hi = np.searchsorted(self.key, cell * KEY6 + b, side="left")  # phases that start before b
        s_lo = np.searchsorted(self.key, cell * KEY6 + a, side="left")  # phases that start in the window: [s_lo, hi)
        hi = np.maximum(hi, lo)
        s_lo = np.minimum(s_lo, hi)
        return lo, hi, s_lo

    def glide_lengths(self, cell, a, L):
        """Ground path lengths (m) of the distinct glides with a geometry that start in at least one of the windows [a, a + L) of the flights `cell` (a glide in two overlapping windows counts once)."""
        _, hi, s_lo = self.ranges(cell, a, L)
        d = np.zeros(len(self.start) + 1)
        np.add.at(d, s_lo, 1.0)
        np.add.at(d, hi, -1.0)
        seen = np.cumsum(d)[:-1] > 0.5
        return self.gdist[seen & ~np.isnan(self.gdist)]

    def features(self, cell, a, L, terrain=None, thresholds=None):
        """(windows, len(COLS)): the window features of [a, a + L) of the flights `cell` (arrays over windows; a in viewer-clock seconds). `thresholds` = {terrain: (m75, m90, m975) in m} with `terrain` (the
        terrain of each window) fill the columns n_glide_gt_q*: the glides with a geometry, starting in the window, longer than the threshold of the window's terrain (strictly); zero without them."""
        cell = np.asarray(cell, np.int64)
        a = np.asarray(a, float)
        b = a + L
        lo, hi, s_lo = self.ranges(cell, a, L)
        X = np.zeros((len(a), len(COLS)))
        first, last = np.minimum(lo, len(self.start) - 1), np.clip(hi - 1, 0, len(self.start) - 1)
        has = hi > lo
        cut_l = np.where(has, np.maximum(0.0, a - self.start[first]), 0.0)
        cut_r = np.where(has, np.maximum(0.0, self.end[last] - b), 0.0)
        for j, k in enumerate(KINDS):
            ov = self.cum_dur[j][hi] - self.cum_dur[j][lo] - cut_l * (self.kind[first] == j) - cut_r * (self.kind[last] == j)
            X[:, COL["o_" + k]] = np.where(has, np.maximum(ov, 0.0), 0.0)
        for c, cs in self.cum.items():
            X[:, COL[c]] = cs[hi] - cs[s_lo]
        if thresholds is not None:
            terrain = np.asarray(terrain)
            for t, thr in thresholds.items():
                m = terrain == t
                for j, q in enumerate(TAIL_PCT):
                    cs = np.r_[0.0, np.cumsum(self.gdist > thr[j])]  # NaN > x is False
                    X[m, COL[f"n_glide_gt_{q}"]] = cs[hi[m]] - cs[s_lo[m]]
        return X


def tail_thresholds(pw, cell, a, L, terrain, ok):
    """{terrain: (m75, m90, m975)} in m: the percentiles TAIL_PCT of the ground path length of the single glides (with a geometry) that start in the windows of that terrain with `ok` (no label)."""
    out = {}
    for t in v4.TERRAINS:
        sel = ok & (np.asarray(terrain) == t)
        d = pw.glide_lengths(np.asarray(cell)[sel], np.asarray(a)[sel], L)
        out[t] = tuple(float(x) for x in np.percentile(d, list(TAIL_PCT.values()))) if len(d) else (np.nan,) * len(TAIL_PCT)
    return out


def quantities(R):
    """{quantity: rows} from the weighted sums R (rows, len(COLS)) of PhaseWindows.features."""
    c = lambda name: R[:, COL[name]]
    total = c("o_glide") + c("o_search") + c("o_climb")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {f"share_{k}": c("o_" + k) / total for k in KINDS}
        out.update({f"rate_{k}": c("n_" + k) / (total / 3600) for k in KINDS})
        out["search_found"] = c("n_found") / (c("n_found") + c("n_failed"))
        out["search_end_climb"] = c("n_s_climb") / (c("n_s_climb") + c("n_s_glide"))
        out["mean_search"] = c("d_search") / c("n_search")
        out["climb_rate"] = c("dz_climb") / c("span_climb")
        out["glide_loss"] = -c("dz_glide") / (c("dist_glide") / 1000)
        out["glide_speed"] = c("dist_glide") / c("span_glide") * 3.6
        out["glide_length"] = c("dist_glide") / 1000 / c("n_glide_geo")
        out["glide_duration"] = c("d_glide") / c("n_glide")
        out.update({f"glide_tail_{q}": c(f"n_glide_gt_{q}") / c("n_glide_geo") for q in TAIL_PCT})
    return out


# --- the label (v6_past.py) and the comparisons --------------------------------------------------------------------------------------------------

def labels(real, near, cell, utc, old, D):
    """(t_real, g, a, p, a_clean): the masks over the windows of the past-only states, exactly as v6_past.main and v6_near.main build them (`real`, `near` = v6.Contacts; `old` = the stretch label at t,
    2 = G): G_past (one real contact over [t - D, t]), A_past (no real contact touching it, old label not G; v6_past), P_past (a near-miss contact over it, no real contact touching it, old label not G;
    v6_near) and the A of v6_near.py (A_past with no near-miss contact touching the past either)."""
    t_real = real.touched(cell, utc, D)
    g = real.covered(cell, utc, D)
    a = ~t_real & (old != 2)
    p = near.covered(cell, utc, D) & ~t_real & (old != 2)
    a_clean = a & ~near.touched(cell, utc, D)
    return t_real, g, a, p, a_clean


def compare(U, A, ref_idx, oth_idx, D, spec):
    """Quantities of the windows `ref_idx` and `oth_idx` of U (feature matrix A, windows x COLS): value of each, difference ref - oth and ratio ref / oth, raw and with the other set reweighted to the reference
    on the bins `spec` (v4.make_bins), the same draws. None where a set is empty."""
    if not len(ref_idx) or not len(oth_idx):
        return None
    cell_r, cell_o = U.cell[ref_idx], U.cell[oth_idx]
    br, bo, nbins, edges = v4.make_bins({k: getattr(U, k)[ref_idx] for k, _ in spec}, {k: getattr(U, k)[oth_idx] for k, _ in spec}, spec)
    w_oth, w_ref, ess, _, _ = v4.bin_weights(D, cell_r, br, cell_o, bo, nbins)
    X = lambda idx: A[idx]
    Rr_raw, Rr_w = v4.weighted_sums(X, ref_idx, cell_r, br, D, (None, w_ref))
    Ra_raw, Ra_w = v4.weighted_sums(X, oth_idx, cell_o, bo, D, (None, w_oth))
    out = {"counts": {"flights": int(len(np.intersect1d(U.flight[ref_idx], U.flight[oth_idx]))), "ref_windows": int(len(ref_idx)), "oth_windows": int(len(oth_idx)),
                      "ref_hours": float(A[ref_idx][:, :3].sum() / 3600), "oth_hours": float(A[oth_idx][:, :3].sum() / 3600)}, "ess_other_reweighted": v4.ess_numbers(ess)}
    for name, (Rg, Ra) in (("raw", (Rr_raw, Ra_raw)), ("w", (Rr_w, Ra_w))):
        qg, qa = quantities(Rg), quantities(Ra)
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a quantity undefined in a draw (no search, no climb) is NaN and left out of the band
            out[name] = {k: {"ref": v4.q1(qg[k]), "oth": v4.q1(qa[k]), "diff": v4.q1(qg[k] - qa[k]), "ratio": v4.q1(qg[k] / qa[k])} for k in QUANTITIES}
    return out


def yardstick(U, A, Dm, ok):
    """Per terrain the value of every quantity over all windows with `ok`, and the contrasts high - lowland and low - lowland (same draws): {terrain: {q: quote}, 'HM-LL': {q: quote}, 'LM-LL': ...}."""
    X = lambda idx: A[idx]
    res, q = {}, {}
    for t in v4.TERRAINS:
        idx = np.flatnonzero(ok & (U.terrain == t))
        (R,) = v4.weighted_sums(X, idx, U.cell[idx], np.zeros(len(idx), np.int64), Dm, (None,))
        q[t] = quantities(R)
        res[t] = {k: v4.q1(q[t][k]) for k in QUANTITIES}
        res[t]["windows"] = int(len(idx))
    for name, a, b in (("HM-LL", "high", "lowland"), ("LM-LL", "low", "lowland")):
        res[name] = {k: (None if k in TAIL_QUANTITIES else v4.q1(q[a][k] - q[b][k])) for k in QUANTITIES}  # the thresholds differ per terrain: no contrast
    return res


def read_ratios(gap, contrast):
    """The gap quote read against the relief contrast quote (both {"value", "band"}): gap / contrast, the larger distance of a band end from zero over |contrast|, and whether the contrast excludes zero."""
    c = contrast["value"]
    far = max(abs(gap["band"][0]), abs(gap["band"][1]))
    return {"gap_over_contrast": gap["value"] / c if c else None, "far_end_over_contrast": far / abs(c) if c else None, "contrast_excludes_zero": bool(contrast["band"][0] > 0 or contrast["band"][1] < 0)}


def excludes_zero(q):
    return bool(np.isfinite(q["band"]).all() and (q["band"][0] > 0 or q["band"][1] < 0))


def add_ratios(res):
    """Fill `res[L][terrain][D][kind]["w"][q]["vs_relief"]` from the yardstick HM - LL of the same L (a terrain's gap over the contrast high - lowland), and `excludes_zero`."""
    for L, rl in res.items():
        if L == "params" or "yardstick" not in rl:
            continue
        yard = rl["yardstick"]["HM-LL"]
        for t in v4.TERRAINS:
            for D, cell in rl.get(t, {}).items():
                for kind in COMPARISONS:
                    c = cell.get(kind)
                    if not c:
                        continue
                    for k in QUANTITIES:
                        node = c["w"][k]
                        node["excludes_zero"] = excludes_zero(node["diff"])
                        node["vs_relief"] = None if k in TAIL_QUANTITIES else read_ratios(node["diff"], yard[k])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geometry", action="store_true", help="build phase_geom.parquet and stop")
    ap.add_argument("--limit", type=int, help="with --geometry: only the first row groups (a trial, nothing written)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--L", type=int, nargs="+", default=list(v4.LS_ITT))
    ap.add_argument("--D", type=int, nargs="+", default=list(v6.D_S), help="past in s")
    ap.add_argument("--redo", action="store_true", help="recompute the cells already in the JSON")
    args = ap.parse_args()
    if args.geometry:
        build_geometry(args.workers, args.limit)
        return
    ft = v4.flight_table()
    Dm = v4.draw_matrix(ft["pilot"].to_numpy(), ft["date"].to_numpy(), flight_id=ft.index.to_numpy())
    terr = v4.piece_terrain()
    dep = v5.departure_table()
    rows = dep.loc[dep["flight_id"].isin(ft.index), "row"].to_numpy()
    route = v5.coarse_routes(rows, len(dep))
    tracks = v6.coarse_tracks(rows, len(dep))
    fl_id, fl_t = v5.itt_departures()
    frame = v6.real_frame()
    real, near = v6.contacts_of(frame, ft), v6.contacts_of(nm.read_all(), ft)
    ph = pd.read_parquet(PHASES, columns=["flight_id", "kind", "cls", "duration", "t_start"])
    ph = ph[ph["flight_id"].isin(ft.index) & ph["kind"].isin(KINDS)].astype({"kind": str, "cls": str})
    geom = pd.read_parquet(GEOM)
    geom = geom[geom["ok"]].drop(columns="ok")
    ph = ph.merge(geom, on=["flight_id", "t_start", "kind"], how="left")
    pw = PhaseWindows(ph, ft["cell"])
    del ph, geom
    print(f"{len(real.on)} real pair intervals, {len(near.on)} near-miss ones, {len(pw.start)} phases, geometry missing for {pw.geometry_missing:.4f} of glides and climbs", flush=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["params"] = {"n_boot": v4.N_BOOT, "band": f"{fz.LEVEL}% percentile band of the v4 pigeonhole bootstrap ({'x'.join(fz.FACTORS)})", "freeze": fz.FREEZE, "factors": list(fz.FACTORS), "D_s": list(args.D),
                     "tau_star_s": v6.TAU_STAR_S, "Ls": args.L, "specs": {VARIANT: [[n, c] for n, c in v6.SPECS[VARIANT]]}, "flights_in_table": len(ft), "quantities": QUANTITIES, "units": UNITS,
                     "comparisons": COMPARISONS, "columns": COLS, "real_contacts": str(v6.pc.IDENT / "intervals_raw.parquet"), "near_contacts": str(nm.NEAR), "phases": str(PHASES), "geometry": str(GEOM),
                     "geometry_missing_share": pw.geometry_missing, "min_path_m": v6.MIN_PATH_M}
    fz.stamp(res, "relief80, group contact windows, clock of the past-only label (v7)", departure=None)
    for L in args.L:
        U = v6.prepare(v4.read_itt(ft, terr, L), ft, dep, route, tracks, fl_id, fl_t)
        old = U.label[:, 0]
        a_win = U.start - ft["shift"].reindex(U.flight).to_numpy()
        base_ok = ~np.isnan(U.hour) & ~np.isnan(U.dist) & ~np.isnan(U.elapsed)
        thr = tail_thresholds(pw, U.cell, a_win, L, U.terrain, base_ok)
        A = pw.features(U.cell, a_win, L, U.terrain, thr)
        res.setdefault(str(L), {})["tail_thresholds_km"] = {t: {q: v / 1000 for q, v in zip(TAIL_PCT, thr[t])} for t in thr}
        print("tail thresholds (km)", res[str(L)]["tail_thresholds_km"], flush=True)
        print("ITT", L, U.n, "windows", flush=True)
        rl = res.setdefault(str(L), {})
        if "yardstick" not in rl or args.redo:
            rl["yardstick"] = yardstick(U, A, Dm, base_ok)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(res))
        for D in args.D:
            U.sstr = v6.past_straightness(tracks, U.row, U.clock, D)
            t_real, g, a, p, a_clean = labels(real, near, U.cell, U.utc, old, D)
            ok = base_ok & (U.elapsed >= D) & ~np.isnan(U.sstr)
            print(f"  D = {D} s: windows ok {ok.sum()}, G_past {(g & ok).sum()}, A_past {(a & ok).sum()}, P_past {(p & ok).sum()}, A clean {(a_clean & ok).sum()}", flush=True)
            for t in v4.TERRAINS:
                cell = rl.setdefault(t, {}).setdefault(str(D), {})
                if all(k in cell for k in COMPARISONS) and not args.redo:
                    continue
                t0 = time.time()
                inside = ok & (U.terrain == t)
                spec = v6.SPECS[VARIANT]
                for kind, (ref, oth) in {"real": (g, a), "near": (p, a_clean), "GP": (g, p)}.items():
                    ri, oi = v4.paired_idx(U, ref & inside, oth & inside)
                    cell[kind] = compare(U, A, ri, oi, Dm, spec)
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                OUT.write_text(json.dumps(res))
                n = {k: (cell[k] or {"counts": {"flights": 0}})["counts"]["flights"] for k in COMPARISONS}
                print(f"  {L} {t} D={D}: flights {n}, {time.time() - t0:.0f} s", flush=True)
        del U, A
    add_ratios(res)
    OUT.write_text(json.dumps(res))
    print("written", OUT, flush=True)


if __name__ == "__main__":
    main()
