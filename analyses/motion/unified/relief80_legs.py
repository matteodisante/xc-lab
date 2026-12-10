"""Steps 2-4 of the relief80 turn-back study: heading memory with and without turn-backs, per terrain and subset, two-way bootstrap.

Estimators of analyses/motion/model/{noturn_memory,turn_decomp}.py on the flights of the relief80 cache: C(u) = <t_i . t_(i+k)> of the coarse route resampled
every 250 m (one weight per flight; a flight enters a lag when its length >= u / 0.8; lags kept while >= 100 flights enter).

Features of a flight (flat vector, FEATURES):
  cache_S, _N, _P, _A, _F, _M : decomposition of the pairs by the number n of turn-backs between the two points (turn_decomp.decomp): pair-pooled sums;
  cache_SC, _FN               : the same with the flight's OWN mean C_n of each class (flight-weighted: every flight weighs one, in C_0, C_n and p_n);
  nt_*                        : legs = routes cut at the turn-backs (noturn_memory.stretch_c);
  ax_*, axnt_*                : axial memory C2(u) = <cos 2 delta theta> (tangent -> (cos 2 theta, sin 2 theta)) of routes and legs;
  coh<i>_*                    : leg cohorts, stretches 10-20 / 20-40 / 40-80 / 80-160 km, lags u <= lower edge;
  rc<i>_*                     : route cohorts, routes 20-40 / 40-80 / 80-160 / 160-320 km, lags u <= lower edge (lobe: min, its u and u/L).
Uncertainty: two-way bootstrap, pilots and days drawn independently with replacement (counts a_p, b_d), a flight weighs a_p b_d; 200 draws, band 5-95%.
Each flight is added into one cell (profile_80, region, open/closed) with its 1 + 200 weights (matrix product), so the memory does not grow with the flights;
a subset is the sum of its cells.

    common/memguard.sh 4.5 uv run python -m analyses.motion.unified.relief80_legs [--workers N] [--chunks N]
"""

import argparse
import multiprocessing as mp
import resource
import time

import numpy as np

from analyses.motion import freeze as fz
from analyses.motion.model import noturn_memory as nm
from analyses.motion.model import turn_decomp as td
from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import turnbacks as tbm

NL, NCL, NLC = nm.NL, td.NCL, len(td.KS_COH)
LEG_CLASSES = td.CLASSES_KM  # ((10, 20), (20, 40), (40, 80), (80, 160))
ROUTE_CLASSES = rc.LENGTH_CLASSES_KM
KM_AT = (3, 5, 10, 20, 30, 45, 65, 100, 150)
N_BOOT = fz.nboot(nm.N_BOOT)
BAND = fz.PCT
_STATE = {"minf": nm.MIN_FLIGHTS}
CELLS = rc.CACHE.parent  # weighted sums per cell (1 + n_boot draws), for the real-minus-null comparison


def _layout():
    shapes = {}
    for k in ("S", "N", "P", "SC", "FN"):
        shapes[f"cache_{k}"] = (NCL, NL)
    shapes["cache_A"], shapes["cache_F"], shapes["cache_M"] = (NL,), (NL,), (2,)
    for pre in ("nt", "ax", "axnt"):
        for k in "SNF":
            shapes[f"{pre}_{k}"] = (NL,)
    shapes["nt_cnt"] = (2,)  # flights with a leg, legs
    for i in range(len(LEG_CLASSES)):
        shapes[f"coh{i}_S"], shapes[f"coh{i}_N"], shapes[f"coh{i}_n"] = (NLC,), (NLC,), (1,)
    for i in range(len(ROUTE_CLASSES)):
        shapes[f"rc{i}_S"], shapes[f"rc{i}_N"], shapes[f"rc{i}_n"] = (NLC,), (NLC,), (2,)  # flights, sum of L (m)
    shapes["flights"] = (1,)
    lay, o = {}, 0
    for k, sh in shapes.items():
        n = int(np.prod(sh))
        lay[k] = (o, o + n, sh)
        o += n
    return lay, o


FEATURES, NFEAT = _layout()


def axial(T):
    """Double-angle vectors (cos 2 theta, sin 2 theta) of unit tangents T (n, 2): their dot product is cos 2 delta theta."""
    return np.column_stack([T[:, 0] ** 2 - T[:, 1] ** 2, 2 * T[:, 0] * T[:, 1]])


def flight_vector(cs, cx, cy, tb_s, tb_ang):
    """Flat feature vector (NFEAT) of one flight from its coarse polyline and turn-backs; None when the route is too short for tangents."""
    T = nm.tangents(cs, cx, cy)
    if T is None:
        return None
    v = np.zeros(NFEAT)

    def put(name, arr):
        a, b, _ = FEATURES[name]
        v[a:b] += np.asarray(arr, float).ravel()

    tb_s = np.asarray(tb_s, float)
    tb_ang = np.asarray(tb_ang, float)
    S, N, P, A, ok = td.decomp(T, tb_s)
    own = np.where(N > 0, S / np.maximum(N, 1), 0.0)  # the flight's own mean cosine of each class
    for k, x in (("S", S), ("N", N), ("P", P), ("SC", own), ("FN", (N > 0).astype(float)), ("A", A * ok), ("F", ok.astype(float))):
        put(f"cache_{k}", x)
    put("cache_M", [np.cos(tb_ang).sum(), len(tb_ang)])
    T2 = axial(T)
    c2, o2 = nm.stretch_c(T2)
    put("ax_S", c2 * o2)
    put("ax_N", o2.astype(float))
    put("ax_F", o2.astype(float))
    runs = nm.runs_noturn(len(T), tb_s)
    lst = [nm.stretch_c(T[x:y]) for x, y in runs]
    if lst:
        put("nt_S", sum(c * o for c, o in lst))
        put("nt_N", sum(o.astype(float) for _, o in lst))
        put("nt_F", np.any([o for _, o in lst], axis=0).astype(float))
        put("nt_cnt", [1, len(lst)])
        l2 = [nm.stretch_c(T2[x:y]) for x, y in runs]
        put("axnt_S", sum(c * o for c, o in l2))
        put("axnt_N", sum(o.astype(float) for _, o in l2))
        put("axnt_F", np.any([o for _, o in l2], axis=0).astype(float))
    for x, y in runs:
        L = (y - x) * nm.H_M / 1e3
        for ic, (lo, hi) in enumerate(LEG_CLASSES):
            if lo <= L < hi:
                c, o = td.cohort_c(T[x:y])
                put(f"coh{ic}_S", c * o)
                put(f"coh{ic}_N", o.astype(float))
                put(f"coh{ic}_n", [1])
    Lc = cs[-1]
    for ic, (lo, hi) in enumerate(ROUTE_CLASSES):
        if lo * 1e3 <= Lc < hi * 1e3:
            c, o = td.cohort_c(T)
            put(f"rc{ic}_S", c * o)
            put(f"rc{ic}_N", o.astype(float))
            put(f"rc{ic}_n", [1, Lc])
    put("flights", [1])
    return v


def cell_of(row):
    return f"{row['profile_80']}|{row['region']}|{row['type']}"


def rejoin_random_sign(cx, cy, tb_s, rng):
    """Null route: the legs of the route (cut at the turn-backs) keep their shape and length, and each is turned rigidly so that its mean heading is the previous
    leg's mean heading, or its opposite, with probability 1/2 each (random-sign headings, one axis). Reversals happen at half the joints, at random. Returns
    (x, y) of the new polyline (same number of points)."""
    n = len(cx)
    cs = tbm.arc(cx, cy)
    z = np.diff(cx) + 1j * np.diff(cy)
    brk = np.unique(np.clip(np.searchsorted(cs, np.asarray(tb_s, float)), 1, n - 2)) if len(tb_s) else np.zeros(0, int)
    bounds = np.r_[0, brk, n - 1]
    out, prev = [], None
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        head = np.angle(z[a:b].sum())
        target = head if prev is None else prev + (0.0 if rng.random() < 0.5 else np.pi)
        out.append(z[a:b] * np.exp(1j * (target - head)))
        prev = target
    w = np.concatenate(out)
    p = np.r_[0.0, np.cumsum(w)]
    return cx[0] + p.real, cy[0] + p.imag


def draw_weights(table, n_boot=N_BOOT, seed=nm.SEED):
    """Two-way bootstrap counts: (1 + n_boot, pilots) and (1 + n_boot, days); row 0 is the data (ones)."""
    rng = np.random.default_rng(seed)
    pc = np.unique(table["pilot"], return_inverse=True)[1]
    dates = table["date"].fillna("").to_numpy().astype(object)
    dates = np.where(dates == "", ["flight %d" % i for i in range(len(dates))], dates)  # a flight without a date is its own day
    dc = np.unique(dates, return_inverse=True)[1]
    out = []
    for codes in (pc, dc):
        n = codes.max() + 1
        w = rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(np.float32)
        out.append(np.vstack([np.ones((1, n), np.float32), w]))
    return pc, dc, out[0], out[1]


def cut_route(cs, cx, cy, tb_s, tb_ang, s_dep):
    """The route after arc position s_dep (departure): polyline from the interpolated point at s_dep, arc restarting at 0, and the turn-backs at or after s_dep
    (positions shifted); None when fewer than two coarse points are left. Used when _STATE['sdep'] (arc position of the departure per flight row; NaN: no departure) is set."""
    i = int(np.searchsorted(cs, s_dep, side="right"))
    if i >= len(cs):
        return None
    f = (s_dep - cs[i - 1]) / (cs[i] - cs[i - 1]) if i > 0 else 0.0
    x0, y0 = cx[i - 1] + f * (cx[i] - cx[i - 1]), cy[i - 1] + f * (cy[i] - cy[i - 1])
    keep = tb_s >= s_dep
    return (np.r_[0.0, cs[i:] - s_dep], np.r_[x0, cx[i:]], np.r_[y0, cy[i:]], tb_s[keep] - s_dep, tb_ang[keep])


def batch(files):
    """Process the chunk files of a batch: {cell: (1 + n_boot, NFEAT) weighted sums}."""
    acc = {}
    for f in files:
        z = np.load(f)
        rows = _STATE["base"][f] + np.arange(len(z["i"]))
        n_c, n_t = z["n_coarse"], z["n_tb"]
        oc, ot = np.r_[0, np.cumsum(n_c)], np.r_[0, np.cumsum(n_t)]
        cs, cx, cy, tbs, tba = (z[k].astype(float) for k in ("cs", "cx", "cy", "tb_s", "tb_ang"))
        V, idx = [], []
        for r, i in enumerate(rows):
            a, b, c, e = oc[r], oc[r + 1], ot[r], ot[r + 1]
            o = np.argsort(tbs[c:e])
            if _STATE.get("null"):
                rng = np.random.default_rng(nm.SEED + int(i))
                nx, ny = rejoin_random_sign(cx[a:b], cy[a:b], tbs[c:e][o], rng)
                ts, ta, _ = tbm.turnbacks(nx, ny)
                v = flight_vector(tbm.arc(nx, ny), nx, ny, ts, ta)
            elif _STATE.get("sdep") is not None:  # the route after departure (paper/relief80dep_opening.py)
                s_dep = _STATE["sdep"][i]
                cut = None if np.isnan(s_dep) else cut_route(cs[a:b], cx[a:b], cy[a:b], tbs[c:e][o], tba[c:e][o], s_dep)
                v = None if cut is None else flight_vector(*cut)
            else:
                v = flight_vector(cs[a:b], cx[a:b], cy[a:b], tbs[c:e][o], tba[c:e][o])
            if v is not None:
                V.append(v)
                idx.append(i)
        if not V:
            continue
        V, idx = np.array(V), np.array(idx)
        W = (_STATE["A"][:, _STATE["pc"][idx]] * _STATE["B"][:, _STATE["dc"][idx]]).astype(np.float64)
        cells = np.array([_STATE["cell"][i] for i in idx])
        for cell in np.unique(cells):
            m = cells == cell
            s = W[:, m] @ V[m]
            if cell in acc:
                acc[cell] += s
            else:
                acc[cell] = s
    return acc


# --- subsets of cells ------------------------------------------------------------------------------------------------------------------

def is_closed(t):
    return t in rc.CLOSED_TYPES


def cell_groups():
    """{group name: predicate on (profile, region, declared type)}."""
    g = {"all": lambda p, r, t: True}
    for tr in rc.TERRAINS:
        g[tr] = lambda p, r, t, tr=tr: p == tr
        for oc, f in (("open", lambda t: not is_closed(t)), ("closed", is_closed)):
            g[f"{tr}/{oc}"] = lambda p, r, t, tr=tr, f=f: p == tr and f(t)
        g[f"{tr}/free"] = lambda p, r, t, tr=tr: p == tr and t == "Dist libre"  # free distance: no turn point scored
    for reg in ("alps", "pyrenees"):
        g[f"high mountains/{reg}"] = lambda p, r, t, reg=reg: p == "high mountains" and r == reg
        for oc, f in (("open", lambda t: not is_closed(t)), ("closed", is_closed)):
            g[f"high mountains/{reg}/{oc}"] = lambda p, r, t, reg=reg, f=f: p == "high mountains" and r == reg and f(t)
    for typ in rc.OPEN_TYPES + rc.CLOSED_TYPES:
        g[f"high mountains/type:{typ}"] = lambda p, r, t, typ=typ: p == "high mountains" and t == typ
    return g


def group_sums(cells, pred):
    """(1 + n_boot, NFEAT): the weighted sums of the cells of the group."""
    tot = None
    for cell, s in cells.items():
        if pred(*cell.split("|")):
            tot = s.copy() if tot is None else tot + s
    return tot


def feat(sums, name):
    a, b, sh = FEATURES[name]
    return sums[:, a:b].reshape((len(sums),) + sh)


def band(v):
    return [float(np.nanpercentile(v[1:], BAND[0])), float(np.nanpercentile(v[1:], BAND[1]))]


def vb(v):
    return {"value": float(v[0]), "band": band(v)}


def curve(Y):
    """{value, band lo, hi} of a (D, lags) array of draws."""
    return {"value": Y[0].tolist(), "band": [np.nanpercentile(Y[1:], BAND[0], axis=0).tolist(), np.nanpercentile(Y[1:], BAND[1], axis=0).tolist()]}


def at_km(u, Y, km):
    """Value and band of the draws Y (D, lags) interpolated at km (None beyond the lags)."""
    if km * 1e3 > u[-1]:
        return None
    return vb(td.interp_rows(u, Y, km * 1e3))


def first_cross(u, Y, level=0.0, below=True):
    return vb(np.array([td.crossing(u, r, level, below) for r in Y]))


def valid_lags(F):
    """Number of lags kept: the first where fewer than MIN_FLIGHTS flights enter (the data row decides)."""
    ok = F[0] >= _STATE["minf"]
    return len(ok) if ok.all() else int(np.argmin(ok))


def decomp_summary(sums, flight_weighted):
    """Curves of the decomposition by the number of turn-backs between the two points of a pair, flight-weighted (SC, FN) or pair-pooled (S, N)."""
    P, A, F, M = feat(sums, "cache_P"), feat(sums, "cache_A"), feat(sums, "cache_F"), feat(sums, "cache_M")
    S, N = (feat(sums, "cache_SC"), feat(sums, "cache_FN")) if flight_weighted else (feat(sums, "cache_S"), feat(sums, "cache_N"))
    nl = valid_lags(F)
    u = nm.U[:nl]
    cv = td.derive(S[:, :, :nl], N[:, :, :nl], P[:, :, :nl], A[:, :nl], F[:, :nl], M)
    with np.errstate(invalid="ignore", divide="ignore"):
        cv["lobe_gap"] = cv["p_0C_0"] - cv["p_1"] * np.abs(cv["C_1"])  # > 0: the legs still outweigh the inverted single-turn-back pairs
    keys = ("C_all", "C_sum", "C_pred", "C_0", "p_0", "p_1", "p_2", "p_3p", "C_1", "C_2", "C_3p", "across", "p_0C_0", "lobe_gap")
    res = {"u_m": u.tolist(), "flights": F[0, :nl].astype(int).tolist(), "m": vb(M[:, 0] / M[:, 1]), "n_turnbacks": int(M[0, 1]),
           "curves": {k: curve(cv[k]) for k in keys}}
    res["at_km"] = {k: {str(km): at_km(u, cv[k], km) for km in KM_AT} for k in ("C_all", "C_sum", "C_pred", "C_0", "C_1", "C_2", "C_3p", "p_0", "p_1", "across")}
    res["pred_minus_C_at_km"] = {str(km): (vb(td.interp_rows(u, cv["C_pred"], km * 1e3) - td.interp_rows(u, cv["C_all"], km * 1e3)) if km * 1e3 <= u[-1] else None)
                                 for km in KM_AT}
    res["pred_minus_sum_at_km"] = {str(km): (vb(td.interp_rows(u, cv["C_pred"], km * 1e3) - td.interp_rows(u, cv["C_sum"], km * 1e3)) if km * 1e3 <= u[-1] else None)
                                   for km in KM_AT}
    res["first_nonpositive_u_m"] = {k: first_cross(u, cv[k]) for k in ("C_all", "C_sum", "C_pred", "C_0")}
    res["lobe_start_u_m"] = first_cross(u, cv["lobe_gap"])  # first lag where p_1 |C_1| >= p_0 C_0
    res["p0_crosses_u_m"] = {"0.75": first_cross(u, cv["p_0"], 0.75), "0.5": first_cross(u, cv["p_0"], 0.5)}
    k = np.nanargmin(cv["C_all"], axis=1)
    mn = cv["C_all"][np.arange(len(k)), k]
    res["min_C_all"] = {"C": vb(mn), "u_m": float(u[k[0]])}
    res["rms_pred_minus_C"] = vb(np.sqrt(np.nanmean((cv["C_pred"] - cv["C_all"]) ** 2, axis=1)))
    return res


def ratio_curve(sums, S, N, F=None):
    """C = S / N per draw on the kept lags: (u, (D, lags))."""
    Sx, Nx = feat(sums, S), feat(sums, N)
    nl = valid_lags(feat(sums, F)) if F else valid_lags(Nx)
    with np.errstate(invalid="ignore", divide="ignore"):
        return nm.U[:nl], (Sx / Nx)[:, :nl]


def simple_summary(sums, S, N, F):
    u, C = ratio_curve(sums, S, N, F)
    res = {"u_m": u.tolist(), "C": curve(C), "C_at_km": {str(km): at_km(u, C, km) for km in KM_AT}, "first_nonpositive_u_m": first_cross(u, C)}
    k = np.nanargmin(C, axis=1)
    res["min"] = {"C": vb(C[np.arange(len(k)), k]), "u_m": float(u[k[0]])}
    return res


def cohort_summary(sums, prefix, classes, min_flights=20):
    """Per length class: C(u) (lags u <= lower edge), minimum with band, its u (and u/L for routes), C at km."""
    res = {}
    for ic, (lo, hi) in enumerate(classes):
        n = feat(sums, f"{prefix}{ic}_n")[0]
        nfl = int(n[0])
        if nfl < min_flights:
            continue
        nl = int(np.searchsorted(td.KS_COH * nm.H_M, lo * 1e3, side="right"))
        with np.errstate(invalid="ignore", divide="ignore"):
            C = (feat(sums, f"{prefix}{ic}_S") / feat(sums, f"{prefix}{ic}_N"))[:, :nl]
        u = td.KS_COH[:nl] * nm.H_M
        r = {"class_km": [lo, hi], "n_units": nfl, "u_m": u.tolist(), "C": curve(C)}
        k = np.nanargmin(C, axis=1)
        mn = C[np.arange(len(C)), k]
        r["min"] = {"C": vb(mn), "u_m": float(u[k[0]])}
        if prefix == "rc":
            Lm = float(n[1] / n[0])
            r["mean_L_km"] = Lm / 1e3
            r["u_over_L"] = (u / Lm).tolist()
            r["min"]["u_over_L"] = vb(u[k] / Lm)
        r["C_at_km"] = {str(km): at_km(u, C, km) for km in (5, 10, 20, 40, 80)}
        res[f"{lo}-{hi}"] = r
    return res


def safe(f, *args):
    """f(*args), or None where the group has too few lags (a small group)."""
    try:
        return f(*args)
    except (ValueError, IndexError):
        return None


def summarize_group(sums):
    nfl = int(feat(sums, "flights")[0, 0])
    r = {"n_flights": nfl}
    r["decomp_flight"] = safe(decomp_summary, sums, True)  # main: one weight per flight in C_0, C_n, p_n and C
    r["decomp_pair"] = safe(decomp_summary, sums, False)  # pairs pooled in C_0 and C_n (old convention)
    r["legs"] = safe(simple_summary, sums, "nt_S", "nt_N", "nt_F")
    r["axial_route"] = safe(simple_summary, sums, "ax_S", "ax_N", "ax_F")
    r["axial_legs"] = safe(simple_summary, sums, "axnt_S", "axnt_N", "axnt_F")
    r["leg_cohorts"] = cohort_summary(sums, "coh", LEG_CLASSES)
    r["route_cohorts"] = cohort_summary(sums, "rc", ROUTE_CLASSES)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--chunks", type=int, default=0)
    ap.add_argument("--null", action="store_true", help="null routes: legs re-joined with random-sign headings, the same detector (legs_null.json)")
    a = ap.parse_args()
    _STATE["null"] = a.null
    t0 = time.time()
    table = rc.load_flights(with_profile90=False)
    files = rc.chunk_files()
    base, o = {}, 0
    for f in files:
        base[f] = o
        o += len(np.load(f)["i"])
    assert o == len(table)
    files = files[:a.chunks or None]
    pc, dc, A, B = draw_weights(table)
    _STATE.update(table=table, base=base, cell=[cell_of(r) for r in table.to_dict("records")], pc=pc, dc=dc, A=A, B=B)
    nb = max(1, a.workers * 4)
    batches = [files[i::nb] for i in range(nb)]
    cells = {}
    if a.workers > 1:
        with mp.get_context("fork").Pool(a.workers) as pool:
            for p in pool.imap_unordered(batch, batches):
                for k, v in p.items():
                    cells[k] = cells[k] + v if k in cells else v
    else:
        for b_ in batches:
            for k, v in batch(b_).items():
                cells[k] = cells[k] + v if k in cells else v
    tag = ("null" if a.null else "legs") + ("_test" if a.chunks else "")
    np.savez_compressed(CELLS / f"legs_cells_{tag}.npz", **{k: v for k, v in cells.items()})
    print(f"{len(cells)} cells, {time.time() - t0:.0f} s", flush=True)
    cellcol = np.array(_STATE["cell"])
    out = {"groups": {}, "params": {"h_m": nm.H_M, "support": nm.SUPPORT, "min_flights": nm.MIN_FLIGHTS, "n_boot": N_BOOT, "seed": nm.SEED, "bootstrap": "two-way, pilots x days",
                                    "ks": nm.KS.tolist(), "ncl": NCL, "leg_classes_km": LEG_CLASSES, "route_classes_km": ROUTE_CLASSES, "km_at": KM_AT,
                                    "chunks": len(files), "cut_m": nm.CUT_M}}
    for name, pred in cell_groups().items():
        sums = group_sums(cells, pred)
        if sums is None or feat(sums, "flights")[0, 0] < 60:
            continue
        _STATE["minf"] = int(min(nm.MIN_FLIGHTS, feat(sums, "flights")[0, 0] // 4))  # a small group keeps the lags a quarter of its flights reach
        r = summarize_group(sums)
        m = np.array([pred(*c.split("|")) for c in cellcol])
        r["n_pilots"] = int(table.loc[m, "pilot"].nunique())
        out["groups"][name] = r
        print(f"{name}: {r['n_flights']} flights, {time.time() - t0:.0f} s", flush=True)
    out["seconds"] = time.time() - t0
    out["peak_rss_mb"] = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 2 ** 20
    rc.write_json(tag, out)
    print(f"{out['seconds']:.0f} s, peak RSS {out['peak_rss_mb']:.0f} MB")


if __name__ == "__main__":
    main()
