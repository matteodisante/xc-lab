"""Decisive tests of the high-mountain search gain (groups v2, answer to story/groups/judges/judges_groups_v6/attack_v2.md and recompute_v2.md).

The candidate: with company the search is 2-3 s shorter in high mountains (v7 clock: mean_search, share_search under the past-only label; v8 thermal: t_climb occupied - cold). Three questions,
each with the estimators, draws and bands of the existing scripts (imported, not rewritten): v8_thermal (arrivals, classes, units), v8_lead (windows, role swap), v7_clock_past and v6_past (windows, labels,
weights, v7.compare), v4 (bins, weights, three-factor draws, quotes). Bands: three-factor pigeonhole (pilot x day x take-off site), XC_FREEZE=1: 1000 draws, 95% percentile band.

T1  thermal: need and air. Each arrival is assigned to the NEAREST hotspot within 300 m (v8_thermal: the discs overlap).
    (a) arrival altitude z by class within the set (contrast of z, occupied - cold, occupied - recent, recent - cold);
    (b) the contrasts of found, t_climb (and the other outcomes) restricted to (i) arrivals that start an HMM search phase inside the disc within FOUND_S of the arrival (the first search start after the
        arrival, its nearest 5 s track point within the disc), (ii) arrivals below their set's median z (median over all classes of the set);
    (c) the contrasts with sets of hotspot x day x UTC hour;
    (d) three weightings of the sets, in every one of the above: `mh` Mantel-Haenszel (w = n1 n0 / (n1 + n0), n = the weighted arrivals of the two classes in the set; the primary one), `arrival` (w = n1 + n0, the
        estimator of v8_thermal.set_estimates), `equal` (one weight per set). Every band is checked to contain its own point (`band_has_point`).
    The arrivals are those of the cache of v8_thermal; the new columns (search start inside the disc, landing within 30 min, UTC hour) are written to CACHE/aug_<variant>_<T>.parquet (step augment).
T2  landing as an outcome. P(landing within L after t): clock (G_past - A_past, windows of the ITT cache plus the tail start points whose window would end after the flight), lead (follower - leader, role swap
    and raw), thermal (occupied, recent, cold; landing within 30 min of the arrival).
T3  company, place or noise: G_past - A_past of mean_search, share_search, rate_search in high mountains by year half, without the straightness weight (`nostr`), and the near-miss placebo P_past - A_past,
    G_past - P_past (flights counts; cells under MIN_FLIGHTS flights are flagged, not used). Tallies of the v7 (and v8 lead) cells recounted without the degenerate ones.

    common/memguard.sh 3 uv run python -m analyses.motion.group.v9_decisive augment
    XC_FREEZE=1 common/memguard.sh 3 uv run python -m analyses.motion.group.v9_decisive thermal
    XC_FREEZE=1 common/memguard.sh 2 uv run python -m analyses.motion.group.v9_decisive lead
    XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 6 uv run python -m analyses.motion.group.v9_decisive clock
    common/memguard.sh 1 uv run python -m analyses.motion.group.v9_decisive tally
    common/memguard.sh 1 uv run python -m analyses.motion.group.v9_decisive merge
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("XC_ITT4000", "1")

import argparse
import contextlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.group import v2_gate as v2
from analyses.motion.group import v4
from analyses.motion.group import v6_past as v6
from analyses.motion.group import v7_clock_past as v7
from analyses.motion.group import v8_lead as lead
from analyses.motion.group import v8_thermal as v8

MAIN = Path("/Users/matteodisante/local_master_thesis/xc-lab")
OUT_DIR = Path(os.environ.get("V9_OUT", MAIN / "analyses/motion/group/out/v9_decisive"))
CACHE = Path(os.environ.get("V9_CACHE", "/Volumes/SSD_DATA/xc-lab/groups_v9_decisive"))
V7_JSON = Path(os.environ.get("V9_V7", MAIN / "analyses/motion/group/out/v7_clock/clock_past.json"))
LEAD_JSON = Path(os.environ.get("V9_LEAD", MAIN / "analyses/motion/group/out/v8_lead/lead.json"))
MIN_FLIGHTS = 100  # cells with fewer flights (or windows, pilot-pair-days) are flagged and not used
LAND_S = 1800.0  # s, thermal: the flight ends within this after the arrival
HOUR_S = 3600.0
SCHEMES = ("mh", "arrival", "equal")  # weights of the sets in a contrast; mh is the primary one
TERR_T = ("HM", "LM")
CONTRASTS = {k: v8.CONTRASTS[k] for k in ("oc", "or", "rc")}
# outcomes of the arrivals per subset (columns of the augmented table)
SUBSET_OUT = {"all": ["found", "t_climb", "rate3", "dz", "speed", "z", "land30", "srch"], "search_start": ["found", "t_climb", "z", "land30"],
              "below_median": ["found", "t_climb", "z", "land30"], "hour_sets": ["found", "t_climb", "rate3", "dz", "speed", "z", "land30"]}
SEARCH_Q = ("mean_search", "share_search", "rate_search")
T3_L = (1000, 2000)
T3_D = v6.D_S


def band_has_point(est, band):
    """True where the band [lo, hi] contains the point estimate (a NaN or a missing band gives None)."""
    if est is None or not np.isfinite(est) or not np.all(np.isfinite(band)):
        return None
    return bool(band[0] <= est <= band[1])


def quote_rows(rows):
    """{"est", "band", "band_has_point", "median"} of rows (row 0 the point, then the draws) of one number."""
    rows = np.asarray(rows, float)
    if not np.isfinite(rows[0]) or np.isfinite(rows[1:]).sum() < 5:
        return {"est": None, "band": [None, None], "band_has_point": None, "median": None}
    lo, hi = np.nanpercentile(rows[1:], fz.PCT)
    return {"est": float(rows[0]), "band": [float(lo), float(hi)], "band_has_point": band_has_point(rows[0], (lo, hi)), "median": float(np.nanmedian(rows[1:]))}


@contextlib.contextmanager
def patched(module, **kw):
    """Set attributes of `module` for the block and restore them (the existing estimators read module globals)."""
    old = {k: getattr(module, k) for k in kw}
    for k, v in kw.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


# =====================================================================================================================================================
# T1, T2 thermal: the augmented arrivals
# =====================================================================================================================================================

def search_start_in_disc(a_f, a_tf, s_key, p_key, p_x, p_y, hx, hy, radius, within=v8.FOUND_S):
    """Arrivals (flight id, flight-clock time) that start a search phase inside the disc: the first search start (keys flight * BIGF + t_start, sorted `s_key`) in [a_tf - 0.5, a_tf + within] whose nearest 5 s track
    point (keys li * BIGF + tf of the batch tracks, sorted `p_key`, with x, y; here li = flight id as the key's code) lies within `radius` of the hotspot centre (hx, hy) and at most NEXT_GAP_S away. Returns bool."""
    n = len(a_f)
    out = np.zeros(n, bool)
    if not len(s_key) or not len(p_key):
        return out
    q = a_f * v8.BIGF + a_tf - 0.5
    j = np.searchsorted(s_key, q, side="left")
    jc = np.minimum(j, len(s_key) - 1)
    ts = s_key[jc] - a_f * v8.BIGF
    has = (j < len(s_key)) & (ts >= a_tf - 0.5) & (ts <= a_tf + within)
    pq = a_f * v8.BIGF + ts
    i = np.searchsorted(p_key, pq, side="left")
    c1, c2 = np.clip(i - 1, 0, len(p_key) - 1), np.clip(i, 0, len(p_key) - 1)
    c = np.where(np.abs(p_key[c1] - pq) <= np.abs(p_key[c2] - pq), c1, c2)
    near = np.abs(p_key[c] - pq) <= v8.NEXT_GAP_S
    d = np.hypot(p_x[c] - hx, p_y[c] - hy)
    return has & near & (d <= radius)


def augment_variant(terrain, variant):
    """The arrivals of the cache of v8_thermal for (terrain, variant) with the columns srch (search start inside the disc within FOUND_S, 0/1), land30 (the flight ends within LAND_S after the arrival, 0/1)
    and hour (UTC hour of the arrival), written to CACHE/aug_<variant>_<T>.parquet."""
    radius = v8.VARIANTS[variant][0]
    fl = pd.read_parquet(v2.CACHE / "flights.parquet").set_index("flight_id")
    h = pd.read_parquet(v2.OUT / "hotspots.parquet")
    z = np.load(v2.CACHE / "prep.npz")
    span_f, span_t1 = z["span_f"], z["span_t1"]
    from analyses.motion.group.phase_states import PATH

    ph = pd.read_parquet(PATH, columns=["flight_id", "kind", "t_start"])
    ph = ph[ph["kind"] == "search"]
    s_key = np.sort(ph["flight_id"].to_numpy(np.int64) * v8.BIGF + ph["t_start"].to_numpy(float))
    del ph
    parts = sorted((v8.CACHE / "arrivals").glob(f"{variant}_{terrain}_*.parquet"))
    out = []
    t0 = time.time()
    for k, p in enumerate(parts):
        df = pd.read_parquet(p)
        f = df["flight"].to_numpy(np.int64)
        tf = df["t"].to_numpy(float) - fl["utc0"].reindex(f).to_numpy()
        P = v8.read_tracks(np.unique(f))
        pkey = P["flight"].astype(np.int64) * v8.BIGF + P["tf"].astype(float)
        o = np.argsort(pkey, kind="stable")
        pkey, px, py = pkey[o], P["x"].astype(float)[o], P["y"].astype(float)[o]
        hx, hy = h["x"].reindex(df["hot"]).to_numpy(float), h["y"].reindex(df["hot"]).to_numpy(float)
        df["srch"] = search_start_in_disc(f, tf, s_key, pkey, px, py, hx, hy, radius).astype(np.float32)
        end = span_t1[np.clip(np.searchsorted(span_f, f), 0, len(span_f) - 1)]
        df["land30"] = ((end - tf) <= LAND_S).astype(np.float32)
        df["hour"] = ((df["t"].to_numpy(float) % 86400) // HOUR_S).astype(np.int8)
        out.append(df)
        print(f"  {variant} {terrain} batch {k + 1}/{len(parts)}: {len(df)} arrivals, search start in the disc {df['srch'].mean():.3f}, {time.time() - t0:.0f} s", flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.concat(out, ignore_index=True).to_parquet(CACHE / f"aug_{variant}_{terrain}.parquet")


# =====================================================================================================================================================
# T1d: three weightings of the sets
# =====================================================================================================================================================

def units_of(df, side, frow, outcomes):
    """As v8_thermal.units_of with the outcomes `outcomes` (columns of df): units = (set, side, flight) with n and sum of each outcome; only the sets that hold both sides."""
    m = side >= 0
    d = pd.DataFrame({"set": df["set"].to_numpy()[m], "side": side[m], "frow": frow[m]})
    for k in outcomes:
        v = df[k].to_numpy(float)[m]
        d["n_" + k] = np.isfinite(v).astype(float)
        d["s_" + k] = np.where(np.isfinite(v), v, 0.0)
    u = d.groupby(["set", "side", "frow"], sort=True).sum().reset_index()
    both = u.groupby("set")["side"].agg(["min", "max"])
    u = u[u["set"].isin(both.index[(both["min"] == 0) & (both["max"] == 1)])]
    dense = np.unique(u["set"].to_numpy(), return_inverse=True)[1].ravel()
    return {"set": dense, "side": u["side"].to_numpy().astype(np.int64), "frow": u["frow"].to_numpy(), "n": np.array([u["n_" + k].to_numpy() for k in outcomes]),
            "sy": np.array([u["s_" + k].to_numpy() for k in outcomes]), "sets": int(dense.max(initial=-1)) + 1}


def set_weights(sn, scheme):
    """Weights of the sets from sn (sets, 2) = the weighted valid arrivals of side 0 and side 1: mh = n1 n0 / (n1 + n0), arrival = n1 + n0, equal = 1."""
    if scheme == "mh":
        return sn[:, 0] * sn[:, 1] / (sn[:, 0] + sn[:, 1])
    if scheme == "arrival":
        return sn.sum(1)
    if scheme == "equal":
        return np.ones(len(sn))
    raise ValueError(scheme)


def set_estimates(U, w, n_out, schemes=SCHEMES):
    """Per scheme and outcome: the weighted mean over the sets of the difference of the side means (side 1 - side 0); the sets are those with a valid arrival on both sides for the outcome. `w` = weight of each
    unit's flight. Returns ({scheme: (n_out,)}, the two side means over the same sets under the arrival weights (n_out, 2), the number of sets (n_out,))."""
    ns = U["sets"]
    idx = U["set"] * 2 + U["side"]
    est = {s: np.full(n_out, np.nan) for s in schemes}
    m10 = np.full((n_out, 2), np.nan)
    nset = np.zeros(n_out, int)
    for k in range(n_out):
        sn = np.bincount(idx, U["n"][k] * w, minlength=2 * ns).reshape(ns, 2)
        sy = np.bincount(idx, U["sy"][k] * w, minlength=2 * ns).reshape(ns, 2)
        ok = (sn > 0).all(1)
        if not ok.any():
            continue
        sn, sy = sn[ok], sy[ok]
        mean = sy / sn
        diff = mean[:, 1] - mean[:, 0]
        for s in schemes:
            ws = set_weights(sn, s)
            est[s][k] = (ws * diff).sum() / ws.sum()
        wa = sn.sum(1)
        m10[k] = [(wa * mean[:, 1]).sum() / wa.sum(), (wa * mean[:, 0]).sum() / wa.sum()]
        nset[k] = int(ok.sum())
    return est, m10, nset


def contrast_table(df, tw_w, n_boot, frow, outcomes, contrasts=CONTRASTS, schemes=SCHEMES):
    """{contrast: {outcome: {scheme: quote, mean_1, mean_0, sets, n_1, n_0}}} for the arrivals `df`, the three weightings of the sets and the same draws (`tw_w(b)` = flight weights of draw b)."""
    out = {}
    for key, (label, kind, a, b) in contrasts.items():
        U = units_of(df, v8.side_of(df, kind, a, b), frow, outcomes)
        if U["sets"] == 0:
            out[key] = {"label": label, "sets": 0}
            continue
        est, m10, nset = set_estimates(U, np.ones(len(U["set"])), len(outcomes), schemes)
        draws = {s: np.empty((n_boot + 1, len(outcomes))) for s in schemes}
        for s in schemes:
            draws[s][0] = est[s]
        for i in range(n_boot):
            e, _, _ = set_estimates(U, tw_w(i)[U["frow"]], len(outcomes), schemes)
            for s in schemes:
                draws[s][i + 1] = e[s]
        node = {"label": label, "sets": U["sets"]}
        for j, k in enumerate(outcomes):
            node[k] = {s: quote_rows(draws[s][:, j]) for s in schemes}
            node[k].update({"mean_1": float(m10[j, 0]), "mean_0": float(m10[j, 1]), "sets": int(nset[j]), "n_1": int((U["n"][j] * (U["side"] == 1)).sum()), "n_0": int((U["n"][j] * (U["side"] == 0)).sum())})
        out[key] = node
    return out


def below_median_z(df):
    """Mask of the arrivals whose altitude z is below the median z of their set (the median over all classes of the set; NaN z is False)."""
    med = df.groupby("set")["z"].transform("median")
    return (df["z"] < med).to_numpy()


def hour_sets(df):
    """A copy of df whose set is the hotspot x day x UTC hour (set * 24 + hour)."""
    d = df.copy()
    d["set"] = d["set"].to_numpy(np.int64) * 24 + d["hour"].to_numpy(np.int64)
    return d


def class_summary(df):
    """Arrivals and mean z by class (all sets pooled, descriptive) and the share of arrivals that start a search in the disc and land within 30 min, per class."""
    out = {}
    for name, code in (("occupied", v8.OCC), ("recent", v8.REC), ("cold", v8.COLD)):
        d = df[df["cls"] == code]
        out[name] = {"arrivals": int(len(d)), "z_mean": float(d["z"].mean()), "z_median": float(d["z"].median()), "srch": float(d["srch"].mean()), "land30": float(d["land30"].mean()),
                     "found": float(d["found"].mean())}
    return out


def thermal_step(terrains=TERR_T, variants=("full",), n_boot=None):
    from analyses.motion.unified import relief80_common as rc

    n_boot = n_boot or fz.nboot(200)
    fl = pd.read_parquet(v2.CACHE / "flights.parquet").sort_values("flight_id").reset_index(drop=True)
    tw = rc.TwoWay(pd.DataFrame({"pilot": fl["pilot"].to_numpy(), "date": fl["date"].to_numpy(), "flight_id": fl["flight_id"].to_numpy()}), n_boot=n_boot)
    ids = fl["flight_id"].to_numpy()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / ("decisive_thermal.json" if fz.FREEZE else "decisive_thermal_lab.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    res["params"] = {"band": f"{fz.LEVEL}% percentile band of the pigeonhole bootstrap ({'x'.join(fz.FACTORS)})", "n_boot": n_boot, "freeze": fz.FREEZE, "schemes": list(SCHEMES), "primary": "mh",
                     "subsets": {k: list(v) for k, v in SUBSET_OUT.items()}, "land_s": LAND_S, "search_start_within_s": v8.FOUND_S, "cache": str(CACHE)}
    fz.stamp(res, "relief80 paragliders, hotspot arrivals (groups v2, decisive tests)", departure=None)
    for terrain in terrains:
        for variant in variants:
            t0 = time.time()
            df = pd.read_parquet(CACHE / f"aug_{variant}_{terrain}.parquet")
            node = res.setdefault(terrain, {}).setdefault(variant, {})
            node["classes"] = class_summary(df)
            subsets = {"all": df, "search_start": df[df["srch"] == 1], "below_median": df[below_median_z(df)], "hour_sets": hour_sets(df)}
            for name, d in subsets.items():
                if name in node.get("subsets", {}) and not os.environ.get("V9_REDO"):
                    continue
                d = d.reset_index(drop=True)
                frow = np.searchsorted(ids, d["flight"].to_numpy())
                node.setdefault("subsets", {})[name] = {"arrivals": int(len(d)), "per_class": {n: int((d["cls"] == c).sum()) for n, c in (("occupied", v8.OCC), ("recent", v8.REC), ("cold", v8.COLD))},
                                                         "contrasts": contrast_table(d, tw.w, n_boot, frow, SUBSET_OUT[name])}
                path.write_text(json.dumps(res))
                print(f"{terrain} {variant} {name}: {len(d)} arrivals, {time.time() - t0:.0f} s", flush=True)
    print("written", path, flush=True)


# =====================================================================================================================================================
# T2 lead: landing of the follower and the leader
# =====================================================================================================================================================

def landed_in(a, L, last, first=None):
    """(landed, valid): the pilot's last labelled second is before a + L (landed within L), the window start a is inside the flight [first, last]."""
    valid = (a <= last) if first is None else (a >= first) & (a <= last)
    return (a + L > last).astype(float), valid


def land_features(landed):
    """Feature rows [landed, 1] of the windows: sums give the share that landed."""
    return np.column_stack([landed, np.ones(len(landed))])


def q_land(R):
    """(rows, 1) share landed from the sums R (rows, 2) of land_features."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (R[:, 0] / R[:, 1])[:, None]


def raw_gap(cell_f, cell_l, X_f, X_l, ok_f, ok_l, D):
    """Rows (point, draws) of share_follower - share_leader over all lead windows (no pairing of pilots): sums weighted by the draw weight of each row's own flight."""
    out = []
    for cell, X, ok in ((cell_f, X_f, ok_f), (cell_l, X_l, ok_l)):
        cell, X = cell[ok], X[ok]
        if not len(cell):
            return np.full(D.shape[0], np.nan)
        uc, inv = np.unique(cell, return_inverse=True)
        S = lead.group_sum(inv.ravel(), X, len(uc))
        out.append(q_land(D[:, uc] @ S)[:, 0])
    return out[0] - out[1]


def lead_step(Ls=(1000, 2000)):
    t0 = time.time()
    w_all = pd.read_parquet(lead.CACHE / "windows.parquet")
    ft = v4.flight_table()
    D = v4.draw_matrix(ft["pilot"].to_numpy(), ft["date"].to_numpy(), flight_id=ft.index.to_numpy())
    ph = pd.read_parquet(v7.PHASES, columns=["flight_id", "kind", "duration", "t_start"])
    ph = ph[ph["flight_id"].isin(ft.index) & ph["kind"].isin(v7.KINDS)]
    span = ph.assign(end=ph["t_start"] + ph["duration"].astype(float)).groupby("flight_id").agg(s0=("t_start", "min"), s1=("end", "max"))
    first, last = np.full(len(ft), np.inf), np.full(len(ft), -np.inf)
    cell_of = ft["cell"].reindex(span.index).to_numpy()
    first[cell_of], last[cell_of] = span["s0"].to_numpy(), span["s1"].to_numpy()
    del ph
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / ("decisive_lead.json" if fz.FREEZE else "decisive_lead_lab.json")
    res = {"params": {"band": f"{fz.LEVEL}% percentile band of the pigeonhole bootstrap ({'x'.join(fz.FACTORS)})", "n_boot": D.shape[0] - 1, "Ls": list(Ls), "windows": str(lead.CACHE / "windows.parquet"),
                      "outcome": "share of the pilots that land within L after t (the last labelled second of the flight is before t + L)"}}
    fz.stamp(res, "relief80, leader and follower of the contact pairs, landing (v9)", departure=None)
    lead_w = w_all[w_all["lead"]].reset_index(drop=True)
    for L in Ls:
        flights, starts = lead.interval_starts(lead_w, L)
        a_f = lead_w["a_leads"].to_numpy()  # a leads: the follower is b
        fol_cell = np.where(a_f, lead_w["cell_b"], lead_w["cell_a"]).astype(np.int64)
        led_cell = np.where(a_f, lead_w["cell_a"], lead_w["cell_b"]).astype(np.int64)
        fol_start = np.where(a_f, starts[:, 2], starts[:, 0])
        led_start = np.where(a_f, starts[:, 0], starts[:, 2])
        lf, okf = landed_in(fol_start, L, last[fol_cell], first[fol_cell])
        ll, okl = landed_in(led_start, L, last[led_cell], first[led_cell])
        s = {"pil_f": np.where(a_f, lead_w["pil_b"], lead_w["pil_a"]).astype(np.int64), "pil_l": np.where(a_f, lead_w["pil_a"], lead_w["pil_b"]).astype(np.int64),
             "day": lead_w["day"].to_numpy(), "cell_f": fol_cell, "cell_l": led_cell}
        Xf, Xl = land_features(lf), land_features(ll)
        for tname, code in lead.TERR.items():
            m = (lead_w["terr"] == code).to_numpy()
            sel = lambda x: x[m]
            with patched(lead, OUTCOMES=["land"], q_matrix=q_land):
                delta, cell_e, n = lead.role_swap(sel(s["pil_f"]), sel(s["pil_l"]), sel(s["day"]), sel(s["cell_f"]), sel(s["cell_l"]), sel(Xf), sel(Xl), sel(okf), sel(okl))
                swap = lead.weighted_mean(delta, cell_e, D)[:, 0] if len(delta) else np.full(D.shape[0], np.nan)
            raw = raw_gap(sel(fol_cell), sel(led_cell), sel(Xf), sel(Xl), sel(okf), sel(okl), D)
            both = sel(okf) & sel(okl)
            node = {"windows": int(m.sum()), "valid_both": int(both.sum()), "pilot_pair_days": int(len(delta)), "landed_follower": float(sel(lf)[sel(okf)].mean()), "landed_leader": float(sel(ll)[sel(okl)].mean()),
                    "role_swap": quote_rows(swap), "raw": quote_rows(raw)}
            node["flag_small"] = bool(node["pilot_pair_days"] < MIN_FLIGHTS)
            res.setdefault(str(L), {})[tname] = node
            print(f"lead L={L} {tname}: windows {m.sum()}, swap elements {len(delta)}, {time.time() - t0:.0f} s", flush=True)
            path.write_text(json.dumps(res))
    print("written", path, flush=True)


# =====================================================================================================================================================
# T2 clock and T3: windows of the ITT cache, the tail start points, the labels
# =====================================================================================================================================================

def light_itt(ft, terr, L):
    """The windows of the ITT cache of length L as a Universe without the sums (v4.read_itt without sum2): flight, cell, terrain, hour, start, label, L. Windows of flights outside the flight table are dropped."""
    parts = {k: [] for k in ("flight_id", "piece", "start", "label")}
    for f in sorted(v4.ITT_OF[L].glob("chunk_*.npz")):
        z = np.load(f)
        s = z["L"] == L
        for k in parts:
            parts[k].append(z[k][s])
    d = {k: np.concatenate(v) for k, v in parts.items()}
    cell = ft["cell"].reindex(d["flight_id"]).to_numpy()
    good = ~np.isnan(cell)
    key = d["flight_id"].astype(np.int64) * v4.load.PIECE_KEY + d["piece"].astype(np.int64)
    U = v4.Universe(L=L, flight=d["flight_id"], cell=np.where(good, cell, 0).astype(np.int64), terrain=terr.reindex(key).to_numpy(), hour=v4.hour_of_day(ft, d["flight_id"], d["start"], L), start=d["start"],
                    label=d["label"], dropped=int((~good).sum()))
    return U.take(good) if not good.all() else U


def flight_spans(L):
    """DataFrame by flight id of the ITT cache of L: a, b (file clock, first and last kept second), shift, t_dep."""
    cols = {k: [] for k in ("fl_id", "fl_a", "fl_b", "fl_shift", "fl_t_dep")}
    for f in sorted(v4.ITT_OF[L].glob("chunk_*.npz")):
        z = np.load(f)
        for k in cols:
            cols[k].append(z[k])
    d = {k: np.concatenate(v) for k, v in cols.items()}
    return pd.DataFrame({"a": d["fl_a"], "b": d["fl_b"], "shift": d["fl_shift"], "t_dep": d["fl_t_dep"]}, index=pd.Index(d["fl_id"].astype(np.int64), name="flight_id"))


def tail_starts(a, b, L, step=300):
    """Start points (file clock) of the 5-min grid a + step k that are later than b - L and not later than b: the windows [t, t + L] of the grid that run past the end of the flight (the ITT cache has only
    those with t <= b - L)."""
    k0 = int(np.floor((b - L - a) / step)) + 1 if b - L >= a else 0
    k1 = int(np.floor((b - a) / step))
    return a + step * np.arange(k0, k1 + 1) if k1 >= k0 else np.zeros(0)


def labels_at(u, states, grouped):
    """Label (0 none or S, 1 A, 2 G) at the seconds u (viewer clock) of one flight, per run: `states` = [(a, b, code)] and `grouped` = [bool] per run. Returns (len(u), runs) int8."""
    from analyses.motion.group import populations as pop

    out = np.zeros((len(u), len(states)), np.int8)
    for r, ((a, b, code), g) in enumerate(zip(states, grouped)):
        s = pop.state_at(u, a, b, code) if len(a) else np.zeros(len(u), np.int8)
        out[:, r] = np.where(s == pop.GROUP, 2, np.where((s == pop.SOLO) & g, 1, 0))
    return out


def tail_windows(U, ft, terr, L, fs):
    """Universe of the tail windows (start points past b - L of the flights of the flight table, label > 0 in some run), same fields as light_itt, with `landed` = 1."""
    from analyses.motion.group import itt_windows as itt

    runs = [itt.load_run(p) for p in itt.RUNS.values()]
    keys = terr.index.to_numpy(np.int64)
    pk = pd.DataFrame({"f": keys // v4.load.PIECE_KEY, "p": keys % v4.load.PIECE_KEY, "t": terr.to_numpy()}).sort_values(["f", "p"])
    last_terr = pk.groupby("f")["t"].last()
    fl, st, lab, terrain = [], [], [], []
    for f, row in fs[fs.index.isin(ft.index)].iterrows():
        t = tail_starts(row["a"], row["b"], L)
        if not len(t):
            continue
        u = t - row["shift"]
        lb = labels_at(u, [r[0].get(int(f), (np.zeros(0), np.zeros(0), np.zeros(0, np.int8))) for r in runs], [int(f) in r[1] for r in runs])
        keep = (lb > 0).any(1)
        if not keep.any():
            continue
        fl.append(np.full(keep.sum(), f, np.int64)), st.append(t[keep]), lab.append(lb[keep]), terrain.append(np.full(keep.sum(), last_terr.get(f, None), object))
    if not fl:
        return None
    flight, start = np.concatenate(fl), np.concatenate(st)
    return v4.Universe(L=L, flight=flight, cell=ft["cell"].reindex(flight).to_numpy().astype(np.int64), terrain=np.concatenate(terrain), hour=v4.hour_of_day(ft, flight, start, L), start=start,
                       label=np.concatenate(lab), dropped=0)


def concat_universe(A, B):
    """The Universe of the windows of A followed by those of B (same fields)."""
    d = {k: (np.concatenate([getattr(A, k), getattr(B, k)]) if isinstance(getattr(A, k), np.ndarray) else getattr(A, k)) for k in ("flight", "cell", "terrain", "hour", "start", "label")}
    return v4.Universe(L=A.L, dropped=0, **d)


def compare_cols(U, A, ref_idx, oth_idx, Dm, spec, qfun):
    """As v7_clock_past.compare with any quantities: `A` = feature rows of the windows, qfun(R) -> {name: rows}. Returns counts and, raw and reweighted ('w'), ref / oth / diff of each quantity."""
    if not len(ref_idx) or not len(oth_idx):
        return None
    cell_r, cell_o = U.cell[ref_idx], U.cell[oth_idx]
    br, bo, nbins, _ = v4.make_bins({k: getattr(U, k)[ref_idx] for k, _ in spec}, {k: getattr(U, k)[oth_idx] for k, _ in spec}, spec)
    w_oth, w_ref, ess, _, _ = v4.bin_weights(Dm, cell_r, br, cell_o, bo, nbins)
    X = lambda idx: A[idx]
    Rr_raw, Rr_w = v4.weighted_sums(X, ref_idx, cell_r, br, Dm, (None, w_ref))
    Ra_raw, Ra_w = v4.weighted_sums(X, oth_idx, cell_o, bo, Dm, (None, w_oth))
    out = {"counts": {"flights": int(len(np.intersect1d(U.flight[ref_idx], U.flight[oth_idx]))), "ref_windows": int(len(ref_idx)), "oth_windows": int(len(oth_idx))}, "ess_other_reweighted": v4.ess_numbers(ess)}
    for name, (Rg, Ra) in (("raw", (Rr_raw, Ra_raw)), ("w", (Rr_w, Ra_w))):
        qg, qa = qfun(Rg), qfun(Ra)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[name] = {k: {"ref": v4.q1(qg[k]), "oth": v4.q1(qa[k]), "diff": v4.q1(qg[k] - qa[k])} for k in qg}
    return out


def slim(cell, keys=None):
    """A comparison cell reduced to the counts and the weighted diff (and the ref / oth values) of the quantities `keys` (default all), with the flag of a small cell."""
    if cell is None:
        return None
    w = cell["w"]
    keys = list(w) if keys is None else keys
    return {"counts": cell["counts"], "flag_small": bool(cell["counts"]["flights"] < MIN_FLIGHTS), "ess_other_reweighted": cell["ess_other_reweighted"],
            "w": {k: {"ref": w[k]["ref"]["value"], "oth": w[k]["oth"]["value"], "diff": {**w[k]["diff"], "band_has_point": band_has_point(w[k]["diff"]["value"], w[k]["diff"]["band"])}} for k in keys},
            "raw": {k: {"diff": cell["raw"][k]["diff"]} for k in keys}}


def land_q(R):
    return {"landed": q_land(R)[:, 0]}


def clock_step(terrains=("high", "low"), Ls=T3_L, Ds=T3_D, only=None):
    from analyses.motion.group import near_miss_contacts as nm
    from analyses.motion.group import v5_class as v5

    t0 = time.time()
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
    ph = pd.read_parquet(v7.PHASES, columns=["flight_id", "kind", "cls", "duration", "t_start"])
    ph = ph[ph["flight_id"].isin(ft.index) & ph["kind"].isin(v7.KINDS)].astype({"kind": str, "cls": str})
    geom = pd.read_parquet(v7.GEOM)
    geom = geom[geom["ok"]].drop(columns="ok")
    pw = v7.PhaseWindows(ph.merge(geom, on=["flight_id", "t_start", "kind"], how="left"), ft["cell"])
    del ph, geom
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / ("decisive_clock.json" if fz.FREEZE else "decisive_clock_lab.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    res["params"] = {"band": f"{fz.LEVEL}% percentile band of the pigeonhole bootstrap ({'x'.join(fz.FACTORS)})", "n_boot": v4.N_BOOT, "Ls": list(Ls), "D_s": list(Ds), "tau_star_s": v6.TAU_STAR_S,
                     "year_halves": "2004-2017 and 2018-2026 (UTC year of the window start)", "min_flights": MIN_FLIGHTS, "spec_full": [[n, c] for n, c in v6.SPECS["full"]], "spec_nostr": [[n, c] for n, c in v6.SPECS["nostr"]],
                     "landing": "P(the flight ends within L after t): ITT-cache windows (landed = 0) plus the tail start points of the 5-min grid later than b - L (landed = 1); labels of the tail from the run membership"}
    fz.stamp(res, "relief80, clock of the past-only label, decisive tests (v9)", departure=None)
    fs = flight_spans(Ls[0])
    for L in Ls:
        t1 = time.time()
        U = v6.prepare(light_itt(ft, terr, L), ft, dep, route, tracks, fl_id, fl_t)
        head_n = U.n
        tail = tail_windows(U, ft, terr, L, fs)
        print(f"L={L}: head windows {head_n}, tail windows {0 if tail is None else tail.n}, {time.time() - t0:.0f} s", flush=True)
        if "landing" in (only or ("landing", "search")):
            # ---- T2 clock: landing -------------------------------------------------------------------------------------------------------------
            E = v6.prepare(concat_universe(U, tail) if tail is not None else U, ft, dep, route, tracks, fl_id, fl_t)
            landed = np.r_[np.zeros(head_n), np.ones(E.n - head_n)]
            A = land_features(landed)
            old = E.label[:, 0]
            base_ok = ~np.isnan(E.hour) & ~np.isnan(E.dist) & ~np.isnan(E.elapsed)
            for D in Ds:
                E.sstr = v6.past_straightness(tracks, E.row, E.clock, D)
                t_real, g, a, p, a_clean = v7.labels(real, near, E.cell, E.utc, old, D)
                ok = base_ok & (E.elapsed >= D) & ~np.isnan(E.sstr)
                for t in terrains:
                    inside = ok & (E.terrain == t)
                    cellp = res.setdefault("landing", {}).setdefault(str(L), {}).setdefault(t, {}).setdefault(str(D), {})
                    for kind, (ref, oth) in {"G_past-A_past": (g, a), "P_past-A_past": (p, a_clean), "G_past-P_past": (g, p)}.items():
                        ri, oi = v4.paired_idx(E, ref & inside, oth & inside)
                        c = compare_cols(E, A, ri, oi, Dm, v6.SPECS["full"], land_q)
                        cellp[kind] = slim(c)
                        print(f"  landing L={L} D={D} {t} {kind}: flights {c['counts']['flights'] if c else 0}, {time.time() - t0:.0f} s", flush=True)
                    path.write_text(json.dumps(res))
            del E, A
        if "search" in (only or ("landing", "search")):
            # ---- T3: search gain by year half, without the straightness weight, near-miss placebo --------------------------------------------
            A = pw.features(U.cell, U.start - ft["shift"].reindex(U.flight).to_numpy(), L)
            old = U.label[:, 0]
            base_ok = ~np.isnan(U.hour) & ~np.isnan(U.dist) & ~np.isnan(U.elapsed)
            year = pd.to_datetime(U.utc, unit="s").year.to_numpy()
            halves = {"y2004_2017": year <= 2017, "y2018_2026": year >= 2018}
            for D in Ds:
                U.sstr = v6.past_straightness(tracks, U.row, U.clock, D)
                t_real, g, a, p, a_clean = v7.labels(real, near, U.cell, U.utc, old, D)
                ok_full = base_ok & (U.elapsed >= D) & ~np.isnan(U.sstr)
                ok_nostr = base_ok & (U.elapsed >= D)
                for t in ("high",):
                    node = res.setdefault("search", {}).setdefault(str(L), {}).setdefault(t, {}).setdefault(str(D), {})
                    inside_f, inside_n = ok_full & (U.terrain == t), ok_nostr & (U.terrain == t)
                    ri, oi = v4.paired_idx(U, g & inside_f, a & inside_f)
                    node["full_all_years"] = slim(v7.compare(U, A, ri, oi, Dm, v6.SPECS["full"]), SEARCH_Q)
                    for hname, hm in halves.items():
                        ri, oi = v4.paired_idx(U, g & inside_f & hm, a & inside_f & hm)
                        node[f"full_{hname}"] = slim(v7.compare(U, A, ri, oi, Dm, v6.SPECS["full"]), SEARCH_Q)
                    for kind, (ref, oth) in {"real": (g, a), "near": (p, a_clean), "GP": (g, p)}.items():
                        ri, oi = v4.paired_idx(U, ref & inside_n, oth & inside_n)
                        node[f"nostr_{kind}"] = slim(v7.compare(U, A, ri, oi, Dm, v6.SPECS["nostr"]), SEARCH_Q)
                    print(f"  search L={L} D={D} {t}: all-years flights {node['full_all_years']['counts']['flights'] if node['full_all_years'] else 0}, {time.time() - t0:.0f} s", flush=True)
                    path.write_text(json.dumps(res))
            del A
        del U, tail
        print(f"L={L} done, {time.time() - t1:.0f} s", flush=True)
    res["near_miss_from_v7_json"] = near_from_v7()
    path.write_text(json.dumps(res))
    print("written", path, flush=True)


def near_from_v7():
    """The near-miss placebo cells of the frozen v7 JSON (full weights, HM): P_past - A_past (`near`) and G_past - P_past (`GP`) for the search quantities, with the flights; cells under MIN_FLIGHTS flagged."""
    j = json.loads(V7_JSON.read_text())
    out = {}
    for L in T3_L:
        for D in T3_D:
            for kind in ("real", "near", "GP"):
                c = j[str(L)]["high"][str(D)].get(kind)
                if not c:
                    continue
                out.setdefault(str(L), {}).setdefault(str(D), {})[kind] = {"flights": c["counts"]["flights"], "flag_small": bool(c["counts"]["flights"] < MIN_FLIGHTS),
                                                                            "w": {k: c["w"][k]["diff"] for k in SEARCH_Q}}
    return out


# =====================================================================================================================================================
# tallies without the degenerate cells
# =====================================================================================================================================================

def is_degenerate(q, n, min_n=MIN_FLIGHTS):
    """A cell is degenerate with fewer than min_n units, a non-finite band or a band of zero width."""
    band = np.asarray(q["band"], float)
    return bool(n < min_n or not np.isfinite(band).all() or band[1] - band[0] <= 0)


def excludes(q):
    b = q["band"]
    return bool(np.isfinite(b).all() and (b[0] > 0 or b[1] < 0))


def tally_v7(j, min_n=MIN_FLIGHTS):
    """Per comparison (real, near, GP) and spec (w, raw): cells with a band, degenerate cells, hits (band excludes zero) among all and among the non-degenerate cells, in total, high mountains, and the search quantities in HM."""
    out = {}
    for kind in ("real", "near", "GP"):
        for spec in ("w", "raw"):
            acc = {s: {"cells": 0, "degenerate": 0, "hits_all": 0, "hits_nondegenerate": 0, "which_nondegenerate": []} for s in ("all", "high", "high_search")}
            for L, rl in j.items():
                if L == "params":
                    continue
                for t in v4.TERRAINS:
                    for D, cell in rl.get(t, {}).items():
                        c = cell.get(kind)
                        if not c:
                            continue
                        for qname, qd in c[spec].items():
                            q = qd["diff"]
                            scopes = ["all"] + (["high"] if t == "high" else []) + (["high_search"] if t == "high" and qname in SEARCH_Q else [])
                            deg, hit = is_degenerate(q, c["counts"]["flights"], min_n), excludes(q)
                            for s in scopes:
                                a = acc[s]
                                a["cells"] += 1
                                a["degenerate"] += int(deg)
                                a["hits_all"] += int(hit)
                                if hit and not deg:
                                    a["hits_nondegenerate"] += 1
                                    a["which_nondegenerate"].append(f"{L}/{t}/{D}/{qname}")
            for s in acc:
                a = acc[s]
                a["expected_by_noise_nondegenerate"] = round((1 - fz.LEVEL / 100) * (a["cells"] - a["degenerate"]), 1)
                if s != "all":
                    a.pop("which_nondegenerate") if len(a["which_nondegenerate"]) > 60 else None
            out[f"{kind}/{spec}"] = acc
    return out


LEAD_TALLY_SKIP = ("climb_rate",)  # both pilots of a pair share the thermal, so its strength sets the climb rate: not an outcome of the leader-follower contrast (2026-12-13)


def tally_lead(j, min_n=MIN_FLIGHTS):
    """Per subset and contrast of v8_lead.json: cells with a band, degenerate ones (pilot-pair-days or windows under min_n, zero-width bands), hits among all and the non-degenerate ones.
    The climb rate is left out (LEAD_TALLY_SKIP): 10 outcomes x 2 lengths x 3 terrains = 60 cells."""
    out = {}
    for sname in lead.SUBSETS:
        for src, key, ncount in (("lead", "role_swap", "pilot_pair_days"), ("lead", "did", "did_windows"), ("side", "role_swap", "pilot_pair_days"), ("side", "did", "did_windows")):
            a = {"cells": 0, "degenerate": 0, "hits_all": 0, "hits_nondegenerate": 0, "which_nondegenerate": []}
            for tname in lead.TERR:
                for L in lead.LS:
                    cell = j.get(sname, {}).get(tname, {}).get(str(L), {}).get(src)
                    if not cell:
                        continue
                    n = cell["counts"][ncount]
                    for o, qd in cell[key].items():
                        if o in LEAD_TALLY_SKIP or not np.isfinite(qd["band"]).all():
                            continue
                        a["cells"] += 1
                        deg, hit = is_degenerate(qd, n, min_n), excludes(qd)
                        a["degenerate"] += int(deg)
                        a["hits_all"] += int(hit)
                        if hit and not deg:
                            a["hits_nondegenerate"] += 1
                            a["which_nondegenerate"].append(f"{lead.TERR_NAME[tname]}/{L}/{o}")
            a["expected_by_noise_nondegenerate"] = round((1 - fz.LEVEL / 100) * (a["cells"] - a["degenerate"]), 1)
            out[f"{sname}/{src}/{key}"] = a
    return out


def tally_step():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = {"params": {"min_units": MIN_FLIGHTS, "v7": str(V7_JSON), "lead": str(LEAD_JSON), "rule": "degenerate = fewer than min_units flights (v7), pilot-pair-days or windows (lead), a non-finite or zero-width band"}}
    fz.stamp(res, "tallies of v7 and v8 lead without the degenerate cells (v9)", departure=None)
    res["v7"] = tally_v7(json.loads(V7_JSON.read_text()))
    res["lead"] = tally_lead(json.loads(LEAD_JSON.read_text()))
    path = OUT_DIR / ("decisive_tally.json" if fz.FREEZE else "decisive_tally_lab.json")
    path.write_text(json.dumps(res))
    print("written", path)


def merge_step():
    """decisive.json = the parts decisive_<step>.json (thermal, lead, clock, tally) of the same freeze setting."""
    suffix = "" if fz.FREEZE else "_lab"
    out = {}
    for part in ("thermal", "lead", "clock", "tally"):
        p = OUT_DIR / f"decisive_{part}{suffix}.json"
        if p.exists():
            out[part] = json.loads(p.read_text())
    out["params"] = {"freeze": fz.FREEZE, "parts": list(out), "stamp": {k: v["params"].get("git_sha") for k, v in out.items() if "params" in v}}
    path = OUT_DIR / f"decisive{suffix}.json"
    path.write_text(json.dumps(out))
    print("written", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["augment", "thermal", "lead", "clock", "tally", "merge"])
    ap.add_argument("--terrain", nargs="+", default=list(TERR_T))
    ap.add_argument("--variants", nargs="+", default=["full"])
    ap.add_argument("--only", nargs="+", choices=["landing", "search"], default=None, help="clock: only these parts")
    ap.add_argument("--boot", type=int, default=None, help="thermal: draws (a trial)")
    args = ap.parse_args()
    if args.step == "augment":
        for t in args.terrain:
            for v in args.variants:
                augment_variant(t, v)
    elif args.step == "thermal":
        thermal_step(args.terrain, args.variants, args.boot)
    elif args.step == "lead":
        lead_step()
    elif args.step == "clock":
        clock_step(only=tuple(args.only) if args.only else None)
    elif args.step == "tally":
        tally_step()
    else:
        merge_step()


if __name__ == "__main__":
    main()
