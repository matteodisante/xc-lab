"""Model v2, step 1b: inputs of the process (process.md section 6) measured on the relief80 flights. Builds on heading.py (same populations, same steps, same bootstrap).

Populations: `open` (open-class flights, route after the departure) and `outward` (departure -> farthest point), per terrain LL / LM / HM; item 5 uses every flight with phases.
Frame Lambert-93, coarse steps of 500 m, glide step = >= 80% of its time in glide phases, `far` = 1.5 km from any detected turn-back (as heading.py).

 1  heading noise: G(u) = 1 - <cos(theta(s+u) - theta(s))> on glide steps with no turn-back in between (all steps between are glide and far), u = 0.5 .. 6 km (1 .. 12 steps), per terrain x coherence bin (c at s)
    and per wind class (open); fit G = sigma_eta^2 + D u by least squares on u <= 3 km
 2  axial order: kappa_n from I1(k)/I0(k) = Delta S (also from S and from S_null) per coherence bin (the step-0 sums)
 3  goal direction held out (open flights, route >= 20 km): theta_g = chord of the first half of the route (arc length), second half: step-level <cos(theta - theta_g)> and <cos(theta - theta_w)>;
    distribution of theta_g - theta_w per wind class, kappa_g from I1/I0 = mean cos
 4  relaxation of q = cos 2 psi - <cos 2 psi>_bin along glide routes (c > 0.4 at both points, lags 0.5 .. 10 km), e-folding length; prediction from the heading SDE (sde_check simulator) at the measured
    D (item 1) and a_n c = 2 D kappa_n (item 2), coarse-grained like the data, homogeneous axis and an axis field with the measured correlation length of item 6
 5  reset at stops: cos(theta_after - theta_before) across a single climb / search flanked by glides of >= 500 m (chords of the last / first 500 m of the glides, on the coarse polyline), per stop duration,
    against chords of the same glide at the same arc separation and at 1 km
 6  axis correlation length: <cos 2 (phi_n(s) - phi_n(s + u))> along the routes at u = 0.5 .. 40 km against straight lines in random directions from the same start points

    common/memguard.sh 5 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.heading.inputs --stage build --workers 6 [--sample 0.02]
    common/memguard.sh 4 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.heading.inputs --stage summary [--sample 0.02]
    common/memguard.sh 3 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.heading.inputs --stage figures [--sample 0.02]
"""

import argparse
import glob
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import i0e, i1e

from analyses.motion.model import outward as ou
from analyses.motion.model.v2.heading import axis_field as af
from analyses.motion.model.v2.heading import heading as hd
from analyses.motion.paper import departure as dp
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = HERE / "out" / "step1b"
CACHE_ROOT = hd.CACHE_ROOT
TERRAINS = hd.TERRAINS
STEP_KM = 0.5  # nominal coarse step
LAGS1 = (1, 2, 3, 4, 6, 8, 12)  # steps: u = 0.5 .. 6 km
LAGS4 = (1, 2, 3, 4, 6, 8, 10, 12, 16, 20)  # 0.5 .. 10 km
LAGS6 = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80)  # 0.5 .. 40 km, sampling of the axis every 0.5 km
FIT_MAX_KM = 3.0
RELAX_BINS = (2, 3)  # coherence bins above 0.4
LREF_KM = (0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)  # arc separation of the reference chords (midpoint to midpoint)
CHORD_M = 500.0
STOP_BINS_S = (0.0, 120.0, 300.0, 600.0, 1e9)  # < 2, 2-5, 5-10, > 10 min
STOP_LABELS = ("<2 min", "2-5 min", "5-10 min", ">10 min")
GOAL_MIN_M = 20e3
KINDS = {"climb": 1, "search": 2}
WIND_FINE = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 99))
N_NULL = hd.N_NULL
SEED = 20261212
KAPPA_MAX = 700.0


def vm(k):
    """I1(k) / I0(k)."""
    return i1e(k) / i0e(k)


def kappa_from_order(r):
    """Concentration kappa with I1(kappa)/I0(kappa) = r: 0 for r <= 0, NaN for r >= 1 (or beyond kappa 700). brentq."""
    r = float(r)
    if not np.isfinite(r) or r >= vm(KAPPA_MAX):
        return np.nan
    if r <= 0:
        return 0.0
    return brentq(lambda k: vm(k) - r, 0.0, KAPPA_MAX)


def kappa_draws(r):
    return np.vectorize(kappa_from_order)(r)


def _layout():
    n1, n4, n6, nl = len(LAGS1), len(LAGS4), len(LAGS6), len(LREF_KM)
    shapes = {"meta": (4,),  # L (m), wx, wy (flight mean climb wind), climbs
              "G": (n1, 5, 2),  # lag, coherence bin 0..3 and all, (sum 1 - cos, n)
              "Gsep": (n1, 2),  # lag, (sum of the arc separation of the step midpoints (m), n) over all pairs
              "goal": (3,),  # second half: sum len cos(theta - theta_g), sum len cos(theta - theta_w), sum len
              "gang": (3,),  # cos, sin of theta_g - theta_w, 1 (open flights >= 20 km; else 0)
              "relax": (n4, 2, 2, 4),  # lag, bin of s (2 or 3), bin of s + u, (sum xx', sum x, sum x', n)
              "bstat": (4, 3),  # coherence bin, (sum x, n, sum c) over the valid steps
              "rsep": (n4, 2),
              "axc": (n6, 2, 2)}  # lag, data / null, (sum cos 2 dphi, n)
    lay, o = {}, 0
    for k, sh in shapes.items():
        n = int(np.prod(sh))
        lay[k] = (o, o + n, sh)
        o += n
    return lay, o


LAY, NFEAT = _layout()
NSTOP = 2 * (len(STOP_BINS_S) - 1) * 3
LAY_S = {"stops": (0, NSTOP, (2, len(STOP_BINS_S) - 1, 3)), "ref": (NSTOP, NSTOP + 2 * len(LREF_KM), (len(LREF_KM), 2))}  # stops: kind x duration bin x (sum cos, n, sum displacement m)
NFEAT_S = NSTOP + 2 * len(LREF_KM)


def get(V, name, lay=None):
    a, b, sh = (lay or LAY)[name]
    return V[..., a:b].reshape(V.shape[:-1] + sh)


def put(v, name, arr, lay=None):
    a, b, _ = (lay or LAY)[name]
    v[a:b] = np.asarray(arr, float).ravel()


# ------------------------------------------------------------------------------------------------------------ item 1: G(u)
def pair_mask(valid, j):
    """Pairs (k, k + j) with all steps k .. k + j valid: bool array of length n - j."""
    n = len(valid)
    if n <= j:
        return np.zeros(0, bool)
    c = np.r_[0, np.cumsum(valid)]
    return (c[j + 1:] - c[:n - j]) == j + 1


def g_sums(th, sm, valid, coh):
    """G (n1, 5, 2) and Gsep (n1, 2) of one route."""
    G, S = np.zeros((len(LAGS1), 5, 2)), np.zeros((len(LAGS1), 2))
    b = np.where(np.isfinite(coh), np.clip(np.searchsorted(hd.COH_EDGES, np.where(np.isfinite(coh), coh, 0), side="right") - 1, 0, 3), -1)
    for i, j in enumerate(LAGS1):
        m = pair_mask(valid, j)
        if not m.any():
            continue
        g = 1 - np.cos(th[j:][m] - th[:len(th) - j][m])
        bb = b[:len(th) - j][m]
        for q in range(4):
            G[i, q] = (g[bb == q].sum(), (bb == q).sum())
        G[i, 4] = (g.sum(), len(g))
        S[i] = ((sm[j:][m] - sm[:len(th) - j][m]).sum(), m.sum())
    return G, S


# ------------------------------------------------------------------------------------------------------------ item 4: relaxation
def relax_sums(th, sm, valid, phi, coh):
    """relax (n4, 2, 2, 4), bstat (4, 3), rsep (n4, 2): pairs of valid steps k, k + j (all steps between valid) with c in the bins 2 or 3 at both points; x = cos 2 (theta - phi)."""
    x = np.cos(2 * (th - phi))
    fin = np.isfinite(x) & np.isfinite(coh)
    b = np.where(fin, np.clip(np.searchsorted(hd.COH_EDGES, np.where(fin, coh, 0), side="right") - 1, 0, 3), -1)
    ok = valid & fin
    bstat = np.zeros((4, 3))
    for q in range(4):
        m = ok & (b == q)
        bstat[q] = (x[m].sum(), m.sum(), coh[m].sum())
    R, S = np.zeros((len(LAGS4), 2, 2, 4)), np.zeros((len(LAGS4), 2))
    n = len(th)
    for i, j in enumerate(LAGS4):
        m = pair_mask(valid, j)
        if not m.any():
            continue
        k = np.flatnonzero(m)
        m2 = fin[k] & fin[k + j]
        k = k[m2]
        bk, bj = b[k], b[k + j]
        for a, q in enumerate(RELAX_BINS):
            for c_, q2 in enumerate(RELAX_BINS):
                mm = (bk == q) & (bj == q2)
                R[i, a, c_] = ((x[k][mm] * x[k + j][mm]).sum(), x[k][mm].sum(), x[k + j][mm].sum(), mm.sum())
        mm = np.isin(bk, RELAX_BINS) & np.isin(bj, RELAX_BINS)
        S[i] = ((sm[k + j][mm] - sm[k][mm]).sum(), mm.sum())
    return R, bstat, S


# ------------------------------------------------------------------------------------------------------------ item 6: axis along the route
def axis_sums(F, x, y, a, xy0, rng):
    """(n6, 2, 2): <cos 2 (phi(s) - phi(s + u))> along the route resampled every 0.5 km (data) and along straight lines of the same length from its start in random directions (null, N_NULL draws)."""
    n = int(a[-1] // (STEP_KM * 1e3)) + 1
    out = np.zeros((len(LAGS6), 2, 2))
    if n < 2:
        return out
    s = np.arange(n) * STEP_KM * 1e3
    tracks = [(np.interp(s, a, x), np.interp(s, a, y))] + [(x[0] + s * np.cos(al), y[0] + s * np.sin(al)) for al in rng.uniform(0, 2 * np.pi, N_NULL)]
    for d, (px, py) in enumerate(tracks):
        phi = F.at(px, py)[0]
        for i, j in enumerate(LAGS6):
            if n <= j:
                continue
            c = np.cos(2 * (phi[:n - j] - phi[j:]))
            f = np.isfinite(c)
            out[i, min(d, 1)] += (c[f].sum(), f.sum())
    return out


# ------------------------------------------------------------------------------------------------------------ one route part
def part_inputs(s, x, y, t, tbs, xy0, glide_iv, win, F, rng, kind):
    """Flat feature vector (NFEAT) of one route part (as heading.part_vector); None without steps."""
    if len(x) < 2:
        return None
    v = np.zeros(NFEAT)
    a = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    wx, wy, ncl = hd.flight_wind(win)
    put(v, "meta", [a[-1], wx, wy, ncl])
    put(v, "axc", axis_sums(F, x, y, a, xy0, rng))
    st = hd.steps_of(s, x, y, t)
    ok = st["ok"]
    if not ok.any():
        return v
    th, ln, sm = st["theta"], st["ln"], st["sm"]
    glide = ok & ((hd.glide_fraction(st["t0"], st["t1"], *glide_iv) >= hd.GLIDE_SHARE) if glide_iv is not None else False)
    valid = glide & (hd.dist_to_sorted(sm, np.sort(tbs)) > hd.TB_CLEAR_M)
    phi, coh = F.at(st["xm"], st["ym"])
    G, S = g_sums(th, sm, valid, coh)
    put(v, "G", G), put(v, "Gsep", S)
    R, B, RS = relax_sums(th, sm, valid, phi, coh)
    put(v, "relax", R), put(v, "bstat", B), put(v, "rsep", RS)
    if kind == 0 and a[-1] >= GOAL_MIN_M and ncl > 0:
        half = a[-1] / 2
        xh, yh = np.interp(half, a, x), np.interp(half, a, y)
        tg = np.arctan2(yh - y[0], xh - x[0])
        tw = np.arctan2(wy, wx)
        am = (a[:-1] + a[1:]) / 2
        m = ok & (am >= half)
        put(v, "goal", [(ln[m] * np.cos(th[m] - tg)).sum(), (ln[m] * np.cos(th[m] - tw)).sum(), ln[m].sum()])
        put(v, "gang", [np.cos(tg - tw), np.sin(tg - tw), 1.0])
    return v


# ------------------------------------------------------------------------------------------------------------ item 5: stops
def chord_dir(cs, lx, ly, s1, s2):
    """Direction of the chord between the points at arc s1 and s2 of the coarse polyline."""
    return np.arctan2(np.interp(s2, cs, ly) - np.interp(s1, cs, ly), np.interp(s2, cs, lx) - np.interp(s1, cs, lx))


def stops_vector(ph, ct, cs, lx, ly):
    """Item 5 vector (NFEAT_S) of one flight. ph: phases of the flight sorted by piece and time (k 0 glide / 1 climb / 2 search, p piece, a start, b end (s))."""
    v = np.zeros(NFEAT_S)
    if len(ph["k"]) < 3 or len(ct) < 3:
        return v
    k, p, a, b = ph["k"], ph["p"], ph["a"], ph["b"]
    sa, sb = np.interp(a, ct, cs), np.interp(b, ct, cs)
    inside = (a >= ct[0] - 5) & (b <= ct[-1] + 5)
    gl = (k == 0) & inside & (sb - sa >= CHORD_M)  # glides of >= 500 m ground length
    # reference: the chords of one glide at the same separation (last chord and the chord l before it)
    ref = np.zeros((len(LREF_KM), 2))
    for g in np.flatnonzero(gl):
        for i, l in enumerate(LREF_KM):
            if sb[g] - sa[g] >= l * 1e3 + CHORD_M:
                t2 = chord_dir(cs, lx, ly, sb[g] - CHORD_M, sb[g])
                t1 = chord_dir(cs, lx, ly, sb[g] - CHORD_M - l * 1e3, sb[g] - l * 1e3)
                ref[i] += (np.cos(t2 - t1), 1)
    put(v, "ref", ref, LAY_S)
    # stops: one climb / search directly between two glides of the same piece, no gap
    i = np.flatnonzero(((k[1:-1] == 1) | (k[1:-1] == 2)) & gl[:-2] & gl[2:] & (p[:-2] == p[1:-1]) & (p[2:] == p[1:-1]) & (np.abs(a[1:-1] - b[:-2]) <= 10) & (np.abs(a[2:] - b[1:-1]) <= 10)) + 1
    st = np.zeros((2, len(STOP_BINS_S) - 1, 3))
    for j in i:
        t_b = chord_dir(cs, lx, ly, sb[j - 1] - CHORD_M, sb[j - 1])
        t_a = chord_dir(cs, lx, ly, sa[j + 1], sa[j + 1] + CHORD_M)
        d = np.hypot(np.interp(sa[j + 1], cs, lx) - np.interp(sb[j - 1], cs, lx), np.interp(sa[j + 1], cs, ly) - np.interp(sb[j - 1], cs, ly))
        q = int(np.searchsorted(STOP_BINS_S, b[j] - a[j], side="right") - 1)
        st[k[j] - 1, min(q, len(STOP_BINS_S) - 2)] += (np.cos(t_a - t_b), 1, d)
    put(v, "stops", st, LAY_S)
    return v


# ------------------------------------------------------------------------------------------------------------ the cache
G = {}


def load_phases():
    """Csr of the glide / climb / search phases per flight, sorted by piece and start time."""
    p = pd.read_parquet(hd.PHASES, columns=["flight_id", "piece", "kind", "t_start", "duration"])
    p = p[p["kind"] != "break"]
    p = p.assign(k=p["kind"].map({"glide": 0, "climb": 1, "search": 2}).astype(np.int8)).sort_values(["flight_id", "piece", "t_start"])
    return hd.Csr(p["flight_id"].to_numpy(np.int64), k=p["k"].to_numpy(), p=p["piece"].to_numpy(np.int32), a=p["t_start"].to_numpy(float), b=(p["t_start"] + p["duration"]).to_numpy(float))


def chunk(f):
    """One chunk of the relief80 cache -> CACHE/<name>.npz: rows, kind (0 open, 1 outward), vec (n, NFEAT); rows_s, vec_s (n, NFEAT_S) of item 5 (every flight with a terrain)."""
    name = Path(f).name
    out = G["cache"] / name
    if out.exists():
        return name, 0, 0.0
    t0 = time.time()
    z = np.load(f)
    oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
    cs, cx, cy, ct = (z[k].astype(float) for k in ("cs", "cx", "cy", "ct"))
    lx, ly, tbs = z["lx"], z["ly"], z["tb_s"].astype(float)
    rows, kinds, vecs, rows_s, vecs_s = [], [], [], [], []
    F = G["field"]
    for r in range(len(z["i"])):
        i = G["base"][f] + r
        if G["terr"][i] < 0:
            continue
        a, b, c, e = oc[r], oc[r + 1], ot[r], ot[r + 1]
        fid = int(G["fid"][i])
        ph = G["phases"].get(fid)
        if ph is not None and b - a >= 3:
            rows_s.append(i), vecs_s.append(stops_vector(ph, ct[a:b], cs[a:b], lx[a:b], ly[a:b]).astype(np.float32))
        s_dep = G["s_dep"][i]
        if np.isnan(s_dep):
            continue
        gl = G["glide"].get(fid)
        gl = None if gl is None else (gl["a"], gl["b"])
        wn = G["wind"].get(fid)
        wn = None if wn is None else (wn["w"], wn["n"], wn["wx"], wn["wy"])
        xy0 = (lx[a], ly[a])
        k = ou.far_index(cx[a:b], cy[a:b])
        for kind, k_end in [(1, k)] + ([(0, None)] if G["cls"][i] == 0 else []):
            if kind == 1 and not cs[a + k] > s_dep:
                continue
            part = hd.cut_part(cs[a:b], lx[a:b], ly[a:b], ct[a:b], s_dep, k_end)
            if part is None:
                continue
            rng = np.random.default_rng([SEED, i, kind])
            v = part_inputs(*part, tbs[c:e], xy0, gl, wn, F, rng, kind)
            if v is not None:
                rows.append(i), kinds.append(kind), vecs.append(v.astype(np.float32))
    tmp = G["cache"] / ("tmp_" + name)
    np.savez(tmp, rows=np.array(rows, np.int64), kind=np.array(kinds, np.int8), vec=np.array(vecs, np.float32).reshape(-1, NFEAT),
             rows_s=np.array(rows_s, np.int64), vec_s=np.array(vecs_s, np.float32).reshape(-1, NFEAT_S))
    tmp.rename(out)
    return name, len(rows), time.time() - t0


def cache_dir(sample):
    return CACHE_ROOT / ("inputs_flights_dep3km_si3" + (f"_sample{sample:g}" if sample < 1 else ""))


def run_build(workers, sample):
    fl = rc.load_flights(with_profile90=False)
    d = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep", "opening_class"])
    assert (d["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    G["fid"] = fl["flight_id"].to_numpy(np.int64)
    G["s_dep"] = d["s_dep"].to_numpy(float)
    G["cls"] = d["opening_class"].map(ou.CLASS_OF).fillna(-1).to_numpy().astype(int)
    G["terr"] = fl["profile_80"].map({v: i for i, v in enumerate(hd.LONG.values())}).fillna(-1).to_numpy().astype(int)
    G["base"], o = {}, 0
    for f in rc.chunk_files():
        G["base"][f] = o
        o += len(np.load(f)["i"])
    assert o == len(fl)
    t0 = time.time()
    G["glide"], gi = hd.load_glide(fl)
    G["wind"] = hd.load_wind()
    G["phases"] = load_phases()
    print(f"phases and wind read in {time.time() - t0:.0f} s; {gi}", flush=True)
    G["field"] = af.AxisField(hd.SIGMAS[hd.MAIN])
    cache = cache_dir(sample)
    cache.mkdir(parents=True, exist_ok=True)
    G["cache"] = cache
    todo = [f for f in hd.pick_chunks(sample) if not (cache / Path(f).name).exists()]
    print(len(todo), "chunks to do", flush=True)
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        for n, (name, nr, sec) in enumerate(pool.imap_unordered(chunk, todo), 1):
            if n % 20 == 0 or n == len(todo):
                print(f"[{n}/{len(todo)}] {name}: {nr} records {sec:.0f} s; {(time.time() - t0) / 60:.1f} min", flush=True)
    (cache / "PARAMETERS.md").write_text(
        "# inputs_flights (model v2, step 1b)\n\nWritten by `analyses/motion/model/v2/heading/inputs.py --stage build`. One `chunk_<k>.npz` per chunk of the relief80 turn-back cache, resumable.\n\n"
        "- `rows`, `kind` (0 open: route after the departure of an open-class flight; 1 outward: departure to the farthest point), `vec` (n, NFEAT) float32 sums per flight (layout `inputs.LAY`): "
        "G(u) sums, goal direction, relaxation sums, axis correlation along the route and along random straight lines. Axis field: sigma_i 3 km "
        "(`/Volumes/SSD_DATA/xc-lab/model_v2/terrain_axis_dem200_sd400_si3`).\n"
        "- `rows_s`, `vec_s` (n, NFEAT_S): item 5, every flight with phases (layout `inputs.LAY_S`): single climbs / searches flanked by glides of >= 500 m, cos of the chords across them per duration bin; "
        f"reference chords inside glides at separations {LREF_KM} km.\n- Departure dep3km, open class rho > 0.8, Lambert-93, glide >= {hd.GLIDE_SHARE:g} of the step, far = {hd.TB_CLEAR_M:g} m from turn-backs, seed {SEED}.\n"
        f"- Sample fraction of the chunks: {sample:g}.\n")


# ------------------------------------------------------------------------------------------------------------ statistics
def read_records(sample):
    zs = [np.load(f) for f in sorted(glob.glob(str(cache_dir(sample) / "chunk_*.npz")))]
    cat = lambda k: np.concatenate([z[k] for z in zs])
    return cat("rows"), cat("kind"), cat("vec"), cat("rows_s"), cat("vec_s")


def fit_G(u_km, G):
    """Least squares G = sigma^2 + D u on the points u <= FIT_MAX_KM. G (..., n_lags). Returns (D, sigma2, rms residual)."""
    m = u_km <= FIT_MAX_KM + 1e-9
    u = u_km[m]
    g = G[..., m]
    ub, gb = u.mean(), g.mean(-1, keepdims=True)
    D = ((u - ub) * (g - gb)).sum(-1) / ((u - ub) ** 2).sum()
    s2 = gb[..., 0] - D * ub
    res = np.sqrt(((g - (s2[..., None] + D[..., None] * u)) ** 2).mean(-1))
    return D, s2, res


def efold(u, R, u0=None):
    """E-folding length of R(u) (R = 1 at u0): slope of ln R against u - u0 through the origin, over the points with R > 0.05. NaN when the slope is not negative. Works on leading draw axes."""
    u0 = u[0] if u0 is None else u0
    x = u - u0
    R = np.asarray(R, float)
    ok = (R > 0.05) & (x > 0)
    lr = np.log(np.where(ok, R, 1.0))
    num = (np.where(ok, x, 0) * lr).sum(-1)
    den = (np.where(ok, x, 0) ** 2).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = num / den
    return np.where((slope < 0) & (den > 0), -1.0 / slope, np.nan)


def crossing(u, C, level=1 / np.e):
    """First u at which C(u) falls to `level` (linear interpolation between lags); NaN if it never does. Leading draw axes allowed."""
    C = np.atleast_2d(C)
    out = np.full(len(C), np.nan)
    for r in range(len(C)):
        c = C[r]
        j = np.flatnonzero(np.isfinite(c) & (c <= level))
        if len(j) and j[0] > 0 and np.isfinite(c[j[0] - 1]):
            j0 = j[0]
            out[r] = u[j0 - 1] + (c[j0 - 1] - level) / (c[j0 - 1] - c[j0]) * (u[j0] - u[j0 - 1])
        elif len(j) and j[0] == 0:
            out[r] = u[0]
    return out


def band(x):
    lo, hi = np.nanpercentile(x[1:], hd.PCT, axis=0) if np.isfinite(x[1:]).any() else (np.nan, np.nan)
    return {"value": x[0], "band": [lo, hi]}


def smooth_len_factor(seed=1):
    """E-folding length (km) of <cos 2 dphi> of sde_check.Smooth(l = 1 km) (the axis field of the prediction): scale the field length by ell_n / this."""
    from analyses.motion.model.v2.heading import sde_check as sc

    f = sc.Smooth(1.0, 0.7, seed=seed, nf=64)
    r = np.random.default_rng(seed)
    p = r.uniform(-1e4, 1e4, (4000, 2))
    u = np.linspace(0.05, 4, 40)
    C = []
    for uu in u:
        al = r.uniform(0, 2 * np.pi, len(p))
        a = f.at(p[:, 0], p[:, 1])[0]
        b = f.at(p[:, 0] + uu * 1e3 * np.cos(al), p[:, 1] + uu * 1e3 * np.sin(al))[0]
        C.append(np.cos(2 * (a - b)).mean())
    return float(crossing(u, np.array(C))[0])


def predict_relax(D, kappa, c_typ, ell_km, n_w=600, seed=3):
    """Relaxation of q = cos 2 psi - mean along coarse routes of the heading SDE d theta = - a_n c sin 2 (theta - phi) dl + sqrt(2 D) dW with a_n c = 2 D kappa: same estimator as the data (relax_sums on the
    steps of the 500 m coarse graining, no position noise). Axis field: homogeneous (ell_km None) or sde_check.Smooth with the e-folding length ell_km. Returns (u_km, R(u) normalized to lag 0.5)."""
    from analyses.motion.model.v2.heading import sde_check as sc

    field = sc.Const(c_typ) if ell_km is None else sc.Smooth(ell_km / smooth_len_factor(), c_typ, seed=seed)
    a_n = 2 * D * kappa / c_typ
    X0, Y0, TH, XF, YF, _ = sc.simulate_theta(0.0, a_n, D, field, n_w, seed=seed)
    routes = sc.coarse_routes(XF, YF, 0.0, np.random.default_rng(seed))
    R = np.zeros((len(LAGS4), 2, 2, 4))
    B = np.zeros((4, 3))
    S = np.zeros((len(LAGS4), 2))
    for s, x, y, t, *_ in routes:
        st = hd.steps_of(s, x, y, t)
        ok = st["ok"]
        phi, coh = field.at(st["xm"], st["ym"])
        r_, b_, s_ = relax_sums(st["theta"], st["sm"], ok, phi, coh)
        R, B, S = R + r_, B + b_, S + s_
    q = relax_curve(R[None], B[None], S[None], int(np.clip(np.searchsorted(hd.COH_EDGES, c_typ, side="right") - 1, 0, 3)))
    return q["u_km"], q["R"][0]


def relax_curve(R, B, S, b):
    """Normalized relaxation of the fluctuation q in coherence bin b (both points in the bin): R (draws, n4, 2, 2, 4), B (draws, 4, 3), S (draws, n4, 2). Returns dict(u_km (n4,), C (draws, n4), R (draws, n4))."""
    a = RELAX_BINS.index(b)
    sxx, sx, sx2, n = (R[:, :, a, a, i] for i in range(4))
    m = B[:, b, 0] / np.maximum(B[:, b, 1], 1)  # bin mean of x
    with np.errstate(invalid="ignore", divide="ignore"):
        C = (sxx - m[:, None] * (sx + sx2) + n * m[:, None] ** 2) / n
    Cn = C / C[:, :1]
    u = (S[:, :, 0] / np.maximum(S[:, :, 1], 1))[0] / 1e3
    return {"u_km": u, "C": C, "R": Cn}


def summary(sample):
    fl = rc.load_flights(with_profile90=False)
    rows, kind, V, rows_s, Vs = read_records(sample)
    tw = rc.TwoWay(fl, n_boot=hd.N_BOOT, seed=rc.SEED)
    Wall = np.stack([tw.w(b)[rows] for b in range(hd.N_BOOT)]).astype(np.float32)
    Ws = np.stack([tw.w(b)[rows_s] for b in range(hd.N_BOOT)]).astype(np.float32)
    tof = fl["profile_80"].map({v: k for k, v in hd.LONG.items()}).to_numpy()
    terr, terr_s = tof[rows], tof[rows_s]
    meta = get(V, "meta").astype(float)
    speed = np.hypot(meta[:, 1], meta[:, 2])
    has_wind = meta[:, 3] > 0
    L = meta[:, 0]
    nb = hd.N_BOOT
    res = {"params": {"n_boot": nb, "band": "95% pigeonhole bootstrap pilots x days", "lags1_km": [j * STEP_KM for j in LAGS1], "fit_max_km": FIT_MAX_KM, "lags4_km": [j * STEP_KM for j in LAGS4],
                      "lags6_km": [j * STEP_KM for j in LAGS6], "stop_bins_s": STOP_BINS_S[:-1], "stop_labels": STOP_LABELS, "lref_km": LREF_KM, "wind_classes": hd.WIND_CLASSES, "sample": sample, "records": int(len(rows)),
                      "stop_records": int(len(rows_s))}}
    pops = {"open": kind == 0, "outward": kind == 1}

    def cell(mk):
        return hd.boot_sums(V[mk], Wall[:, mk]), int(mk.sum())

    # ---- 1 heading noise
    res["item1"] = {}
    for pop, pm in pops.items():
        res["item1"][pop] = {}
        for code in TERRAINS:
            tm = pm & (terr == code)
            groups = {f"bin{q}": (tm, q) for q in range(4)}
            groups["all"] = (tm, 4)
            if pop == "open":
                for lo, hi in hd.WIND_CLASSES:
                    groups[f"wind{lo:g}-{hi:g}"] = (tm & has_wind & (speed >= lo) & (speed < hi), 4)
            ent = {}
            for gname, (mk, col) in groups.items():
                if mk.sum() < 10:
                    continue
                S, n = cell(mk)
                g, gs = get(S, "G", LAY)[:, :, col, :], get(S, "Gsep", LAY)
                Gm = g[..., 0] / np.maximum(g[..., 1], 1)
                u = (gs[0, :, 0] / np.maximum(gs[0, :, 1], 1)) / 1e3
                D, s2, rms = fit_G(u, Gm)
                ent[gname] = {"flights": n, "pairs_lag1": float(g[0, 0, 1]), "u_km": u, "G": band(Gm), "D": band(D), "sigma_eta2": band(s2), "fit_rms": band(rms),
                              "fit_G": (s2[0] + D[0] * u)}
            res["item1"][pop][code] = ent

    # ---- 2 kappa_n from the step-0 orders
    hrows, hkind, HV = hd.read_records(sample)
    HW = np.stack([tw.w(b)[hrows] for b in range(nb)]).astype(np.float32)
    hterr = tof[hrows]
    res["item2"] = {}
    for pop, k_ in (("open", 0), ("outward", 1)):
        res["item2"][pop] = {}
        for code in TERRAINS:
            mk = (hkind == k_) & (hterr == code)
            S_ = hd.boot_sums(HV[mk], HW[:, mk])
            dS = hd.get(S_, "dS")[:, hd.MAIN]  # (draws, d/n, all/glide, bin, 2)
            num, ln = dS[:, :, 0, :, 0], dS[:, :, 0, :, 1]
            Sb = num / np.maximum(ln, 1e-9)
            ent = {}
            for q in range(4):
                dsb = Sb[:, 0, q] - Sb[:, 1, q]
                ent[f"bin{q}"] = {"S": band(Sb[:, 0, q]), "S_null": band(Sb[:, 1, q]), "dS": band(dsb), "kappa_dS": band(kappa_draws(dsb)), "kappa_S": band(kappa_draws(Sb[:, 0, q])),
                                  "kappa_null": band(kappa_draws(Sb[:, 1, q])), "length_km": float(ln[0, 0, q] / 1e3)}
            res["item2"][pop][code] = ent
    # D draws (item 1) kept to combine with the kappa draws: a_n c = 2 D kappa_n
    Ddraw = {}
    for pop, pm in pops.items():
        for code in TERRAINS:
            for q in range(4):
                mk = pm & (terr == code)
                if mk.sum() < 10:
                    continue
                S, n = cell(mk)
                g, gs = get(S, "G", LAY)[:, :, q, :], get(S, "Gsep", LAY)
                Gm = g[..., 0] / np.maximum(g[..., 1], 1)
                u = (gs[0, :, 0] / np.maximum(gs[0, :, 1], 1)) / 1e3
                Ddraw[(pop, code, q)] = fit_G(u, Gm)[0]
    # kappa draws once more, aligned with D draws: a_n c = 2 D kappa_n
    for pop, k_ in (("open", 0), ("outward", 1)):
        for code in TERRAINS:
            mk = (hkind == k_) & (hterr == code)
            S_ = hd.boot_sums(HV[mk], HW[:, mk])
            dS = hd.get(S_, "dS")[:, hd.MAIN]
            num, ln = dS[:, :, 0, :, 0], dS[:, :, 0, :, 1]
            Sb = num / np.maximum(ln, 1e-9)
            for q in range(4):
                if (pop, code, q) in Ddraw:
                    kap = kappa_draws(Sb[:, 0, q] - Sb[:, 1, q])
                    res["item2"][pop][code][f"bin{q}"]["a_n_c"] = band(2 * Ddraw[(pop, code, q)] * kap)

    # ---- 3 goal direction held out
    res["item3"] = {}
    gang = get(V, "gang").astype(float)
    goal = get(V, "goal").astype(float)
    has_goal = (kind == 0) & (gang[:, 2] > 0) & has_wind
    classes = {f"{lo:g}-{hi:g}": (lo, hi) for lo, hi in hd.WIND_CLASSES}
    fine = {f"{lo:g}-{hi:g}": (lo, hi) for lo, hi in WIND_FINE}
    for code in TERRAINS:
        res["item3"][code] = {}
        for gname, (lo, hi) in {**classes, **{"fine " + k: v for k, v in fine.items()}, "all": (0, 99)}.items():
            mk = has_goal & (terr == code) & (speed >= lo) & (speed < hi)
            if mk.sum() < 20:
                continue
            S, n = cell(mk)
            gl, ga = get(S, "goal", LAY), get(S, "gang", LAY)
            cosg, cosw = gl[:, 0] / gl[:, 2], gl[:, 1] / gl[:, 2]
            mc, ms = ga[:, 0] / ga[:, 2], ga[:, 1] / ga[:, 2]
            ang = np.arctan2(gang[mk, 1], gang[mk, 0])
            counts = np.array([np.sum(np.floor((ang + np.pi) / (2 * np.pi) * 12).astype(int).clip(0, 11) == q) for q in range(12)])
            res["item3"][code][gname] = {"flights": n, "mean_speed": float(speed[mk].mean()), "cos_goal": band(cosg), "cos_wind": band(cosw), "mean_cos_gw": band(mc), "mean_sin_gw": band(ms),
                                         "kappa_g": band(kappa_draws(mc)), "hist_gw_30deg": counts}
    # ---- 4 relaxation
    ell = {}
    res["item6"] = {}
    axc = get(V, "axc")
    u6 = np.array(LAGS6) * STEP_KM
    for pop, pm in pops.items():
        res["item6"][pop] = {}
        for code in TERRAINS:
            mk = pm & (terr == code)
            S, n = cell(mk)
            a = get(S, "axc", LAY)
            C = a[..., 0] / np.maximum(a[..., 1], 1)  # (draws, lag, d/n)
            ents = {"flights": n, "u_km": u6, "C_data": band(C[..., 0]), "C_null": band(C[..., 1]), "ell_data_km": band(crossing_d(u6, C[..., 0])), "ell_null_km": band(crossing_d(u6, C[..., 1])),
                    "ell_data_logfit_km": band(efold(u6, C[..., 0], 0.0)), "ell_null_logfit_km": band(efold(u6, C[..., 1], 0.0))}
            ents["ell_data_reached_within_40km"] = bool(np.isfinite(ents["ell_data_km"]["value"]))
            res["item6"][pop][code] = ents
            ell[(pop, code)] = ents["ell_null_km"]["value"]  # the field's own correlation length (what a walker meets), not the one along a route that follows the valleys
    res["item4"] = {}
    relax = get(V, "relax")
    for pop, pm in pops.items():
        res["item4"][pop] = {}
        for code in ("LM", "HM"):
            mk = pm & (terr == code)
            S, n = cell(mk)
            Rr, Bb, Ss = get(S, "relax", LAY), get(S, "bstat", LAY), get(S, "rsep", LAY)
            ent = {}
            for q in RELAX_BINS:
                cv = relax_curve(Rr, Bb, Ss, q)
                el = efold(cv["u_km"], cv["R"])
                cx = crossing_d(cv["u_km"], cv["R"])
                c_typ = float(Bb[0, q, 2] / max(Bb[0, q, 1], 1))
                ent[f"bin{q}"] = {"flights": n, "pairs_lag1": float(Rr[0, 0, RELAX_BINS.index(q), RELAX_BINS.index(q), 3]), "u_km": cv["u_km"], "R": band(cv["R"]), "efold_km": band(el), "cross_1e_km": band(cx),
                                  "c_typ": c_typ}
            res["item4"][pop][code] = ent
    # prediction (open population)
    res["item4_prediction"] = {}
    for code in ("LM", "HM"):
        res["item4_prediction"][code] = {}
        for q in RELAX_BINS:
            D = res["item1"]["open"][code][f"bin{q}"]["D"]["value"]
            kap = res["item2"]["open"][code][f"bin{q}"]["kappa_dS"]["value"]
            c_typ = res["item4"]["open"][code][f"bin{q}"]["c_typ"]
            ent = {"D": D, "kappa_n": kap, "c_typ": c_typ, "a_n_c": 2 * D * kap}
            for lab, el in (("homogeneous", None), ("axis_field", ell[("open", code)])):
                u, R = predict_relax(D, kap, c_typ, el)
                ent[lab] = {"u_km": u, "R": R, "efold_km": float(efold(u, R[None])[0]), "ell_n_km": el}
            res["item4_prediction"][code][f"bin{q}"] = ent
    # ---- 5 reset at stops
    res["item5"] = {}
    sv = Vs.astype(np.float64)
    for code in TERRAINS:
        mk = terr_s == code
        S = np.vstack([sv[mk].sum(0), Ws[:, mk].astype(np.float64) @ sv[mk]])
        st, rf = get(S, "stops", LAY_S), get(S, "ref", LAY_S)
        refc = rf[..., 0] / np.maximum(rf[..., 1], 1)  # (draws, nL)
        lref = np.array(LREF_KM)
        ent = {"flights": int(mk.sum()), "ref_cos": band(refc), "lref_km": lref, "ref_pairs": rf[0, :, 1]}
        for kname, kk in KINDS.items():
            ent[kname] = {}
            for q in range(len(STOP_BINS_S) - 1):
                c, n, d = st[:, kk - 1, q, 0], st[:, kk - 1, q, 1], st[:, kk - 1, q, 2]
                mean_c = np.where(n > 0, c / np.maximum(n, 1), np.nan)
                disp = np.where(n > 0, d / np.maximum(n, 1), np.nan) / 1e3
                l_match = disp + CHORD_M / 1e3  # midpoint to midpoint separation of the chords
                ref_match = np.array([np.interp(l_match[i], lref, refc[i]) if np.isfinite(l_match[i]) else np.nan for i in range(len(l_match))])
                ent[kname][STOP_LABELS[q]] = {"stops": float(n[0]), "cos": band(mean_c), "mean_displacement_km": band(disp), "ref_matched": band(ref_match),
                                                                                       "ref_1km": band(refc[:, 1]), "diff_matched": band(mean_c - ref_match)}
        res["item5"][code] = ent
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ("inputs.json" if sample >= 1 else f"inputs_sample{sample:g}.json")
    out.write_text(json.dumps(hd.tolist(res), indent=1))
    print("wrote", out)
    return res


def crossing_d(u, C):
    """crossing(1/e) for draws (draws, lags)."""
    return crossing(u, C)


# ------------------------------------------------------------------------------------------------------------ figures
def figures(sample):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    col = {"LL": palette.TERRAIN["lowland"], "LM": palette.TERRAIN["low"], "HM": palette.TERRAIN["high"]}
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ("inputs.json" if sample >= 1 else f"inputs_sample{sample:g}.json")
    R = json.loads(out.read_text())
    W = figstyle.TEXT_WIDTH_IN
    sfx = "" if sample >= 1 else f"_sample{sample:g}"
    f_ = lambda a: np.array([np.nan if x is None else x for x in a], float)
    save = lambda fig, name: (fig.savefig(OUT / f"{name}{sfx}.pdf"), fig.savefig(OUT / f"{name}{sfx}.png", dpi=150), plt.close(fig))

    # item 1
    fig, ax = plt.subplots(2, 3, figsize=(W, 4.2), sharey="row")
    shades = ["#bdbdbd", "#8a8a8a", "#4d4d4d", "#000000"]
    for j, code in enumerate(TERRAINS):
        ent = R["item1"]["open"][code]
        for q in range(4):
            d = ent.get(f"bin{q}")
            if d is None:
                continue
            u = f_(d["u_km"])
            ax[0, j].errorbar(u, f_(d["G"]["value"]), yerr=[f_(d["G"]["value"]) - f_(d["G"]["band"][0]), f_(d["G"]["band"][1]) - f_(d["G"]["value"])], color=shades[q], lw=1, marker="o", ms=2,
                              label=f"c {hd.COH_EDGES[q]:g}-{hd.COH_EDGES[q + 1]:g}" if j == 0 else None)
        for k, (lo, hi) in enumerate(hd.WIND_CLASSES):
            d = ent.get(f"wind{lo:g}-{hi:g}")
            if d is None:
                continue
            u = f_(d["u_km"])
            ax[1, j].plot(u, f_(d["G"]["value"]), color=["#bdbdbd", "#6b6b6b", col[code]][k], lw=1.2, marker="o", ms=2, label=(f"{lo:g}-{hi:g} m/s" if hi < 90 else f">{lo:g} m/s") if j == 0 else None)
            ax[1, j].fill_between(u, f_(d["G"]["band"][0]), f_(d["G"]["band"][1]), color=["#bdbdbd", "#6b6b6b", col[code]][k], alpha=0.15, lw=0)
        ax[0, j].set_title(code)
        ax[1, j].set_xlabel("u (km)")
    ax[0, 0].set_ylabel("G(u) = 1 - <cos d theta>  (open)")
    ax[1, 0].set_ylabel("G(u), by wind class")
    ax[0, 0].legend(frameon=False, fontsize=5)
    ax[1, 0].legend(frameon=False, fontsize=5)
    fig.tight_layout()
    save(fig, "i1_heading_noise")

    # item 2
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.4), sharey=True)
    for p, pop in enumerate(("open", "outward")):
        for j, code in enumerate(TERRAINS):
            e = R["item2"][pop][code]
            for q in range(4):
                v = e[f"bin{q}"]["kappa_dS"]
                if v["value"] is None:
                    continue
                ax[p].errorbar(q + (j - 1) * 0.2, v["value"], yerr=[[v["value"] - (v["band"][0] or 0)], [(v["band"][1] or 0) - v["value"]]], fmt="o", color=col[code], ms=3, lw=1, label=code if q == 0 and p == 0 else None)
        ax[p].set_xticks(range(4), [f"{hd.COH_EDGES[q]:g}-{hd.COH_EDGES[q + 1]:g}" for q in range(4)])
        ax[p].set_xlabel("coherence c")
        ax[p].set_title(pop, fontsize=7)
    ax[0].set_ylabel("kappa_n from Delta S")
    ax[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "i2_kappa_n")

    # item 3
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.5))
    labels = [f"{lo:g}-{hi:g}" if hi < 90 else f">{lo:g}" for lo, hi in hd.WIND_CLASSES]
    for j, code in enumerate(TERRAINS):
        for i, (lo, hi) in enumerate(hd.WIND_CLASSES):
            d = R["item3"][code].get(f"{lo:g}-{hi:g}")
            if d is None:
                continue
            x = i + (j - 1) * 0.2
            for key, mk, fc in (("cos_goal", "o", col[code]), ("cos_wind", "s", "white")):
                v = d[key]
                ax[0].errorbar(x + (0.05 if key == "cos_wind" else -0.05) * 0.5, v["value"], yerr=[[v["value"] - v["band"][0]], [v["band"][1] - v["value"]]], fmt=mk, color=col[code], mfc=fc, ms=3, lw=1)
            for a_, key in ((ax[1], "kappa_g"), (ax[2], "mean_cos_gw")):
                v = d[key]
                if v["value"] is not None:
                    a_.errorbar(x, v["value"], yerr=[[v["value"] - v["band"][0]], [v["band"][1] - v["value"]]], fmt="o", color=col[code], ms=3, lw=1, label=code if i == 0 and a_ is ax[1] else None)
    for a_, t in zip(ax, ("second half: cos to goal (filled), to wind (open)", "kappa_g", "mean cos(theta_g - theta_w)")):
        a_.set_xticks(range(3), labels)
        a_.set_xlabel("wind speed (m/s)")
        a_.set_title(t, fontsize=6)
    ax[1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "i3_goal_direction")

    # item 4
    fig, ax = plt.subplots(2, 2, figsize=(W, 4.0), sharex=True, sharey=True)
    for r_, code in enumerate(("LM", "HM")):
        for c_, q in enumerate(RELAX_BINS):
            a = ax[r_, c_]
            d = R["item4"]["open"][code][f"bin{q}"]
            u = f_(d["u_km"])
            a.plot(u, f_(d["R"]["value"]), color=col[code], lw=1.5, marker="o", ms=2, label="data")
            a.fill_between(u, f_(d["R"]["band"][0]), f_(d["R"]["band"][1]), color=col[code], alpha=0.2, lw=0)
            p = R["item4_prediction"][code][f"bin{q}"]
            a.plot(f_(p["homogeneous"]["u_km"]), f_(p["homogeneous"]["R"]), color="#555555", ls="--", lw=1.2, label="Langevin, homogeneous axis")
            a.plot(f_(p["axis_field"]["u_km"]), f_(p["axis_field"]["R"]), color="#999999", ls=":", lw=1.5, label="Langevin, axis field")
            a.axhline(1 / np.e, color=figstyle.GUIDE, lw=0.6)
            a.set_title(f"{code}, c {hd.COH_EDGES[q]:g}-{hd.COH_EDGES[q + 1]:g}", fontsize=7)
            a.set_ylim(-0.2, 1.05)
    ax[0, 0].legend(frameon=False, fontsize=5)
    for a in ax[1]:
        a.set_xlabel("u (km)")
    fig.supylabel("autocorrelation of q, normalized to 0.5 km", fontsize=7)
    fig.tight_layout()
    save(fig, "i4_relaxation")

    # item 5
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.6), sharey=True)
    bins = list(R["item5"]["LL"]["climb"])
    for j, code in enumerate(TERRAINS):
        e = R["item5"][code]
        for kname, mk, off in (("climb", "o", -0.15), ("search", "s", 0.15)):
            xs = np.arange(len(bins)) + off
            v = np.array([e[kname][b]["cos"]["value"] if e[kname][b]["cos"]["value"] is not None else np.nan for b in bins])
            lo = f_([e[kname][b]["cos"]["band"][0] for b in bins])
            hi = f_([e[kname][b]["cos"]["band"][1] for b in bins])
            ax[j].errorbar(xs, v, yerr=[v - lo, hi - v], fmt=mk, color=col[code], ms=3, lw=1, label=kname if j == 0 else None)
        rm = np.array([e["climb"][b]["ref_matched"]["value"] if e["climb"][b]["ref_matched"]["value"] is not None else np.nan for b in bins])
        ax[j].plot(np.arange(len(bins)), rm, color="#555555", ls="--", lw=1, label="glide-glide, same separation" if j == 0 else None)
        r1 = e["climb"][bins[0]]["ref_1km"]["value"]
        ax[j].axhline(r1, color="#999999", ls=":", lw=1, label="glide-glide, 1 km" if j == 0 else None)
        ax[j].set_xticks(range(len(bins)), bins, fontsize=6)
        ax[j].set_xlabel("stop duration (min)")
        ax[j].set_title(code)
    ax[0].set_ylabel("cos(theta_after - theta_before)")
    ax[0].legend(frameon=False, fontsize=5)
    fig.tight_layout()
    save(fig, "i5_reset_at_stops")

    # item 6
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.5), sharey=True)
    for j, code in enumerate(TERRAINS):
        for pop, ls in (("open", "-"), ("outward", "--")):
            d = R["item6"][pop][code]
            u = f_(d["u_km"])
            ax[j].plot(u, f_(d["C_data"]["value"]), color=col[code], ls=ls, lw=1.3, label=f"{pop} route" if j == 0 else None)
            if pop == "open":
                ax[j].plot(u, f_(d["C_null"]["value"]), color="#777777", ls="-", lw=1.0, label="random straight line" if j == 0 else None)
                ax[j].fill_between(u, f_(d["C_null"]["band"][0]), f_(d["C_null"]["band"][1]), color="#777777", alpha=0.15, lw=0)
        ax[j].set_xscale("log")
        ax[j].set_title(code)
        ax[j].set_xlabel("u (km)")
        ax[j].axhline(1 / np.e, color=figstyle.GUIDE, lw=0.6)
    ax[0].set_ylabel("<cos 2 d phi_n>")
    ax[0].legend(frameon=False, fontsize=5)
    fig.tight_layout()
    save(fig, "i6_axis_correlation")
    print("figures in", OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("build", "summary", "figures"), required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sample", type=float, default=1.0)
    a = ap.parse_args()
    if a.stage == "build":
        run_build(min(a.workers, 6), a.sample)
    elif a.stage == "summary":
        summary(a.sample)
    else:
        figures(a.sample)


if __name__ == "__main__":
    main()
