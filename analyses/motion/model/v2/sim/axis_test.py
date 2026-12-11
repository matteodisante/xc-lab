"""Model v2, step 2a: does a heading walker with the measured local pull toward the terrain axis follow the axis lines of France as the data do?

Walkers start from the real starts of the open-class HM flights (the item-6 population of `heading.inputs`), walk along the heading SDE of process.md section 2 on the real axis field (sigma_i 3 km),
and the axis correlation length l_n along their routes is measured exactly as item 6 of inputs.py (<cos 2 (phi(s) - phi(s + u))> on samples every 0.5 km, crossing of 1/e, LAGS6).

    d theta = - a_g sin(theta - theta_g) dl - A_n(c(x)) sin 2 (theta - phi(x)) dl + sqrt(2 D dl) xi, jumps at rate lam per km of angle pi + U(-30, 30) deg, Euler step 25 m.

Variants: A full; B no lock; C lock x2; D lock x4; E streamlines (theta = phi or phi + pi, whichever is nearer; no goal, no noise, no jumps) = the upper bound of any local pull.

    common/memguard.sh 5 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.axis_test --stage starts [--sample 0.05]
    common/memguard.sh 10 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.axis_test --stage walk [--n 500]
    common/memguard.sh 3 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.axis_test --stage figure
"""

import argparse
import glob
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.model import outward as ou
from analyses.motion.model.v2.heading import axis_field as af
from analyses.motion.model.v2.heading import heading as hd
from analyses.motion.model.v2.heading import inputs as ip
from analyses.motion.paper import departure as dp
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = HERE / "out" / "step2a"
CACHE = Path("/Volumes/SSD_DATA/xc-lab/model_v2/sim_starts_HM_open")
INPUTS = HERE.parent / "heading" / "out" / "step1b" / "inputs.json"
DL_KM = 0.025
SAMPLE_STEPS = 20  # one axis sample every 500 m
STEP_M = 500.0
JUMP_SPREAD = np.radians(30.0)
TERRAIN = "HM"
N_BOOT = 100
SEED = 20261213
VARIANTS = {"A": "full", "B": "no lock", "C": "lock x2", "D": "lock x4", "E": "streamlines"}
LOCK_MULT = {"A": 1.0, "B": 0.0, "C": 2.0, "D": 4.0, "E": 0.0}
G = {}


def vm(k):
    return ip.vm(k)


# ------------------------------------------------------------------------------------------------------------ stage 1: starts
def chunk(f):
    """One chunk of the relief80 cache -> CACHE/<name>.npz: per open HM flight row, start (x0, y0), route length L, initial heading, wind, turn-backs in the part."""
    name = Path(f).name
    out = CACHE / name
    if out.exists():
        return name, 0
    z = np.load(f)
    oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
    cs, ct = z["cs"].astype(float), z["ct"].astype(float)
    lx, ly, tbs = z["lx"], z["ly"], z["tb_s"].astype(float)
    rec, rt_n, rt_x, rt_y = [], [], [], []
    for r in range(len(z["i"])):
        i = G["base"][f] + r
        if G["terr"][i] != G["hm"] or G["cls"][i] != 0 or np.isnan(G["s_dep"][i]):
            continue
        a, b, c, e = oc[r], oc[r + 1], ot[r], ot[r + 1]
        part = hd.cut_part(cs[a:b], lx[a:b], ly[a:b], ct[a:b], G["s_dep"][i], None)
        if part is None or len(part[1]) < 2:
            continue
        s, x, y, _ = part
        arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        p = min(STEP_M, arc[-1])
        th0 = np.arctan2(np.interp(p, arc, y) - y[0], np.interp(p, arc, x) - x[0]) if arc[-1] > 0 else 0.0
        wn = G["wind"].get(int(G["fid"][i]))
        wx, wy, ncl = hd.flight_wind(None if wn is None else (wn["w"], wn["n"], wn["wx"], wn["wy"]))
        ntb = int(((tbs[c:e] >= s[0]) & (tbs[c:e] <= s[-1])).sum())
        rec.append((i, x[0], y[0], arc[-1], th0, wx, wy, ncl, ntb))
        n = int(arc[-1] // STEP_M) + 1  # the route resampled every 500 m of arc, as inputs.axis_sums
        sg = np.arange(n) * STEP_M
        rt_n.append(n), rt_x.append(np.interp(sg, arc, x).astype(np.float32)), rt_y.append(np.interp(sg, arc, y).astype(np.float32))
    tmp = CACHE / ("tmp_" + name)
    np.savez(tmp, rec=np.array(rec, float).reshape(-1, 9), rn=np.array(rt_n, np.int64), rx=np.concatenate(rt_x + [np.zeros(0, np.float32)]), ry=np.concatenate(rt_y + [np.zeros(0, np.float32)]))
    tmp.rename(out)
    return name, len(rec)


def run_starts(workers, sample):
    t0 = time.time()
    fl = rc.load_flights(with_profile90=False)
    d = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep", "opening_class"])
    assert (d["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    G["fid"] = fl["flight_id"].to_numpy(np.int64)
    G["s_dep"] = d["s_dep"].to_numpy(float)
    G["cls"] = d["opening_class"].map(ou.CLASS_OF).fillna(-1).to_numpy().astype(int)
    G["terr"] = fl["profile_80"].map({v: i for i, v in enumerate(hd.LONG.values())}).fillna(-1).to_numpy().astype(int)
    G["hm"] = list(hd.TERRAINS).index(TERRAIN)
    G["base"], o = {}, 0
    for f in rc.chunk_files():
        G["base"][f] = o
        o += len(np.load(f)["i"])
    assert o == len(fl)
    G["wind"] = hd.load_wind()
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [f for f in hd.pick_chunks(sample) if not (CACHE / Path(f).name).exists()]
    print(len(todo), "chunks to do", flush=True)
    with get_context("fork").Pool(workers) as pool:
        for n, (name, nr) in enumerate(pool.imap_unordered(chunk, todo), 1):
            if n % 20 == 0 or n == len(todo):
                print(f"[{n}/{len(todo)}] {name}: {nr} flights; {(time.time() - t0) / 60:.1f} min", flush=True)
    merge_starts(sample)
    (CACHE / "PARAMETERS.md").write_text(
        "# sim_starts_HM_open (model v2, step 2a)\n\nWritten by `analyses/motion/model/v2/sim/axis_test.py --stage starts`. One `chunk_<k>.npz` per chunk of the relief80 turn-back cache (resumable), `starts.npz` the merged table.\n\n"
        "- Population: open-class flights (opening class 'open', route after the departure s_dep, dep3km) whose terrain profile_80 is high mountains (HM); the item-6 population of `heading/inputs.py`.\n"
        "- `rec` columns: row (index in the relief80 flights table), x0, y0 (Lambert-93 m, start of the part), L (m, polyline length of the part), theta0 (rad, chord over the first 500 m), wx, wy (m/s, flight mean climb wind; 0 without), ncl (climbs behind the wind), ntb (detected turn-backs inside the part).\n"
        f"- `starts.npz`: those columns by name, plus `lam_per_km` = total turn-backs / total route km. Sample fraction of the chunks in `starts.npz`: {sample:g}.\n")


def merge_starts(sample):
    fs = sorted(CACHE / Path(f).name for f in hd.pick_chunks(sample))
    zs = [np.load(f) for f in fs if f.exists()]
    rec = np.vstack([z["rec"] for z in zs])
    sfx = "" if sample >= 1 else f"_sample{sample:g}"
    np.savez(CACHE / f"routes{sfx}.npz", rn=np.concatenate([z["rn"] for z in zs]), rx=np.concatenate([z["rx"] for z in zs]), ry=np.concatenate([z["ry"] for z in zs]))
    cols = dict(zip(("row", "x0", "y0", "L", "theta0", "wx", "wy", "ncl", "ntb"), rec.T))
    lam = float(rec[:, 8].sum() / (rec[:, 3].sum() / 1e3))
    np.savez(CACHE / ("starts.npz" if sample >= 1 else f"starts_sample{sample:g}.npz"), lam_per_km=lam, **cols)
    print(f"{len(rec)} flights, total {rec[:, 3].sum() / 1e3:.0f} km, {int(rec[:, 8].sum())} turn-backs, lam {lam:.4f} per km", flush=True)


def load_routes(sample=1.0):
    """Real routes (N, ncol) float32 x, y every 500 m of arc (NaN beyond the route) and the samples per route n."""
    z = np.load(CACHE / ("routes.npz" if sample >= 1 else f"routes_sample{sample:g}.npz"))
    n = z["rn"]
    ncol = int(n.max())
    off = np.r_[0, np.cumsum(n)[:-1]]
    rows, cols = np.repeat(np.arange(len(n)), n), np.arange(n.sum()) - np.repeat(off, n)
    X, Y = np.full((len(n), ncol), np.nan, np.float32), np.full((len(n), ncol), np.nan, np.float32)
    X[rows, cols], Y[rows, cols] = z["rx"], z["ry"]
    return X, Y, n


def load_starts(sample=1.0):
    z = np.load(CACHE / ("starts.npz" if sample >= 1 else f"starts_sample{sample:g}.npz"))
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------------------ parameters
def jump_cos():
    """Mean cosine of the jump kernel: angle pi + U(-30, 30) deg."""
    return float(-np.sin(JUMP_SPREAD) / JUMP_SPREAD)


def read_params(inp, lam):
    """All walker parameters from inputs.json (items 1-3, HM, open) and lambda."""
    ph = inp["item1"]["open"][TERRAIN]["all"]["D"]["value"]
    an = [inp["item2"]["open"][TERRAIN][f"bin{q}"]["a_n_c"]["value"] for q in range(4)]
    cls = {f"{lo:g}-{hi:g}": (lo, hi) for lo, hi in hd.WIND_CLASSES}
    kc = jump_cos()
    p = {"D": ph, "A_n": an, "lam": lam, "jump_cos": kc, "wind_classes": {}}
    for name in cls:
        cg = inp["item3"][TERRAIN][name]["cos_goal"]["value"]
        kp = ip.kappa_from_order(cg)
        p["wind_classes"][name] = {"cos_goal": cg, "kappa_prime": kp, "a_g": kp * (ph + lam * (1 - kc)), "kappa_g": inp["item3"][TERRAIN].get(name, {}).get("kappa_g", {}).get("value")}
    return p, cls


def flight_goals(st, p, cls, seed):
    """Per flight: goal direction theta_g and pull a_g. With wind (climbs > 0 and |w| >= 2 m/s): von Mises around the downwind direction (the wind vector points where the air goes), kappa_g of the class 2-4 or 4-99;
    otherwise uniform. The pull is that of the wind class of |w| (0-2 for flights without wind)."""
    rng = np.random.default_rng(seed)
    n = len(st["L"])
    sp = np.hypot(st["wx"], st["wy"])
    sp = np.where(st["ncl"] > 0, sp, 0.0)
    cname = np.array(list(cls))
    ci = np.zeros(n, int)
    for k, (lo, hi) in enumerate(cls.values()):
        ci[(sp >= lo) & (sp < hi)] = k
    a_g = np.array([p["wind_classes"][c]["a_g"] for c in cname])[ci]
    kap = np.array([p["wind_classes"][c]["kappa_g"] or 0.0 for c in cname])[ci]
    tw = np.arctan2(st["wy"], st["wx"])
    tg_u = rng.uniform(-np.pi, np.pi, n)
    tg_w = rng.vonmises(tw, np.maximum(kap, 1e-6))
    windy = (st["ncl"] > 0) & (sp >= hd.WIND_MIN)
    return np.where(windy, tg_w, tg_u), a_g, ci, windy


# ------------------------------------------------------------------------------------------------------------ walker
def lock_of(c, an_bins):
    """A_n per walker from the coherence c (piecewise by bin; 0 where c is NaN)."""
    ok = np.isfinite(c)
    b = np.clip(np.searchsorted(hd.COH_EDGES, np.where(ok, c, 0), side="right") - 1, 0, 3)
    return np.where(ok, np.asarray(an_bins)[b], 0.0)


def walk(F, x0, y0, th0, L, tg, a_g, D, lam, an_bins, streamline=False, seed=1, return_theta=False):
    """Euler walk in arc length (25 m) of all walkers at once; walker j stops after floor(L_j / 500 m) * 20 steps, so that its samples are those of `axis_sums` (every 500 m, 0 .. floor(L/500) * 500 m).
    a_g, tg per walker (arrays), D and lam scalars, an_bins the four A_n(c) values per km. Returns dict: phi_s (N, ncol) float32 of the axis at the samples (NaN beyond the route and off the ground),
    S (N, 4, 2) per coherence bin sums of cos 2 psi and counts of the 500 m chord steps (psi = chord heading - phi at the chord midpoint), n (N,) samples per route, th_s (theta at the samples, if asked)."""
    N = len(L)
    nsm = np.floor(np.asarray(L) / STEP_M).astype(int)
    ns = nsm * SAMPLE_STEPS
    o = np.argsort(-ns, kind="stable")
    x, y, th, tg, ag = (np.asarray(a, float)[o].copy() for a in (x0, y0, th0, tg, a_g))
    nsd = -ns[o]
    ncol = int(nsm.max()) + 1
    phi_s = np.full((N, ncol), np.nan, np.float32)
    th_s = np.full((N, ncol), np.nan, np.float32) if return_theta else None
    x_s, y_s = np.full((N, ncol), np.nan, np.float32), np.full((N, ncol), np.nan, np.float32)
    S = np.zeros(N * 4 * 2)
    xp, yp = x.copy(), y.copy()
    rng = np.random.default_rng(seed)
    sd = np.sqrt(2 * D * DL_KM)
    for i in range(int(ns.max()) + 1):
        nr = int(np.searchsorted(nsd, -i, side="right"))  # walkers with ns >= i: still sampled
        na = int(np.searchsorted(nsd, -i, side="left"))  # walkers with ns > i: still walking
        ph, c = F.at(x[:nr], y[:nr])
        if i % SAMPLE_STEPS == 0:
            k = i // SAMPLE_STEPS
            phi_s[o[:nr], k] = ph
            x_s[o[:nr], k], y_s[o[:nr], k] = x[:nr], y[:nr]
            if return_theta:
                th_s[o[:nr], k] = th[:nr]
            if k >= 1:
                dx, dy = x[:nr] - xp[:nr], y[:nr] - yp[:nr]
                phm, cm = F.at((x[:nr] + xp[:nr]) / 2, (y[:nr] + yp[:nr]) / 2)
                ok = np.isfinite(phm)
                b = np.clip(np.searchsorted(hd.COH_EDGES, np.where(ok, cm, 0), side="right") - 1, 0, 3)
                cs_ = np.cos(2 * (np.arctan2(dy, dx) - np.where(ok, phm, 0)))
                idx = (o[:nr] * 4 + b)[ok]
                S[: N * 4] += np.bincount(idx, cs_[ok], N * 4)
                S[N * 4:] += np.bincount(idx, minlength=N * 4)
            xp[:nr], yp[:nr] = x[:nr], y[:nr]
        if na == 0:
            break
        t = th[:na]
        okp = np.isfinite(ph[:na])
        if streamline:
            p0 = np.where(okp, ph[:na], 0.0)
            t = np.where(okp, np.where(np.cos(t - p0) >= 0, p0, p0 + np.pi), t)
        else:
            A = lock_of(c[:na], an_bins)
            p0 = np.where(okp, ph[:na], 0.0)
            xi = rng.normal(size=na)
            jump = rng.uniform(size=na) < lam * DL_KM
            ja = np.pi + rng.uniform(-JUMP_SPREAD, JUMP_SPREAD, na)
            t = t - ag[:na] * np.sin(t - tg[:na]) * DL_KM - A * np.sin(2 * (t - p0)) * DL_KM + sd * xi + np.where(jump, ja, 0.0)
        th[:na] = t
        x[:na] += DL_KM * 1e3 * np.cos(t)
        y[:na] += DL_KM * 1e3 * np.sin(t)
    S = S.reshape(2, N, 4).transpose(1, 2, 0)
    out = {"phi_s": phi_s, "S": S, "n": nsm + 1, "x_s": x_s, "y_s": y_s}
    if return_theta:
        out["th_s"] = th_s
    return out


# ------------------------------------------------------------------------------------------------------------ measures
def pair_sums(phi_s, n):
    """(N, n_lags, 2) per flight: sum of cos 2 (phi(s) - phi(s + u)) and number of pairs at LAGS6 on the samples 0 .. n - 1 of each route (NaN pairs dropped), as `inputs.axis_sums`."""
    N, ncol = phi_s.shape
    out = np.zeros((N, len(ip.LAGS6), 2))
    col = np.arange(ncol)
    for i, j in enumerate(ip.LAGS6):
        if j >= ncol:
            continue
        c = np.cos(2 * (phi_s[:, : ncol - j].astype(float) - phi_s[:, j:].astype(float)))
        m = np.isfinite(c) & ((col[: ncol - j][None] + j) < np.asarray(n)[:, None])
        out[:, i, 0] = np.where(m, c, 0).sum(1)
        out[:, i, 1] = m.sum(1)
    return out


R_EDGES_KM = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48], float)  # ground-distance bins (the brief lists 0-1, 1-2, 2-3, 4-6, ...; 3-4 is added)


def ground_sums(phi_s, x_s, y_s, n, block=2500):
    """Per flight, over the pairs (s, s + u) at LAGS6 of the samples 0 .. n - 1: chord (N, n_lags, 2) = sum of the ground distance |x(s + u) - x(s)| (m) and pairs; rbin (N, n_bins, 3) = pooled over the lags and binned
    by the ground distance r (R_EDGES_KM): sum of cos 2 (phi(s) - phi(s + u)) (NaN dropped), pairs, sum of r (km)."""
    N, ncol = phi_s.shape
    nl, nb = len(ip.LAGS6), len(R_EDGES_KM) - 1
    chord, rb = np.zeros((N, nl, 2)), np.zeros((N, nb, 3))
    col = np.arange(ncol)
    for a in range(0, N, block):
        ph, x, y, m_n = (arr[a: a + block].astype(float) for arr in (phi_s, x_s, y_s, np.asarray(n)))
        nn = len(ph)
        rows = np.arange(nn)[:, None]
        for i, j in enumerate(ip.LAGS6):
            if j >= ncol:
                continue
            r = np.hypot(x[:, j:] - x[:, : ncol - j], y[:, j:] - y[:, : ncol - j])
            mp = ((col[: ncol - j][None] + j) < m_n[:, None]) & np.isfinite(r)
            chord[a: a + nn, i] = np.c_[np.where(mp, r, 0).sum(1), mp.sum(1)]
            c = np.cos(2 * (ph[:, : ncol - j] - ph[:, j:]))
            rk = r / 1e3
            b = np.searchsorted(R_EDGES_KM, np.where(mp, rk, -1), side="right") - 1
            m = mp & np.isfinite(c) & (b >= 0) & (b < nb)
            idx = (rows * nb + b)[m]
            for k, wgt in enumerate((c[m], None, rk[m])):
                rb[a: a + nn, :, k] += np.bincount(idx, wgt, nn * nb).reshape(nn, nb)
    return chord, rb


def all_sums(phi_s, x_s, y_s, n):
    chord, rb = ground_sums(phi_s, x_s, y_s, n)
    return {"pair": pair_sums(phi_s, n), "chord": chord, "rb": rb}


def null_pair_sums(F, st, seed, block=1500, along_theta0=False):
    """Straight lines of the same length from the same starts, N_NULL random directions per flight, sampled every 500 m (`axis_sums` null). along_theta0 (extra, not in the brief): one line per flight along the
    initial heading theta0 of the walkers, which shows what the start direction alone gives."""
    rng = np.random.default_rng(seed)
    N = len(st["L"])
    n = np.floor(st["L"] / STEP_M).astype(int) + 1
    al = rng.uniform(0, 2 * np.pi, (N, hd.N_NULL))
    if along_theta0:
        al = st["theta0"][:, None]
    out = {"pair": 0, "chord": 0, "rb": 0}
    o = np.argsort(n)
    for a in range(0, N, block):
        idx = o[a: a + block]
        s = np.arange(int(n[idx].max())) * STEP_M
        for d in range(al.shape[1]):
            px = st["x0"][idx][:, None] + s[None] * np.cos(al[idx, d])[:, None]
            py = st["y0"][idx][:, None] + s[None] * np.sin(al[idx, d])[:, None]
            sm = all_sums(F.at(px, py)[0].astype(np.float32), px.astype(np.float32), py.astype(np.float32), n[idx])
            for k, v in sm.items():
                if isinstance(out[k], int):
                    out[k] = np.zeros((N,) + v.shape[1:])
                out[k][idx] += v
    return out


def boot_weights(N, seed):
    r = np.random.default_rng(seed)
    return np.vstack([np.ones(N), r.multinomial(N, np.full(N, 1.0 / N), size=N_BOOT)]).astype(float)


def lengths(ps, W):
    """(draws, lags) C(u) and the 1/e crossing per draw from per-flight pair sums."""
    T = np.einsum("dn,nlk->dlk", W, ps)
    C = T[..., 0] / np.maximum(T[..., 1], 1)
    return C, ip.crossing(np.array(ip.LAGS6) * ip.STEP_KM, C)


def bandof(x):
    lo, hi = np.nanpercentile(x[1:], hd.PCT, axis=0)
    return {"value": x[0], "band": [lo, hi]}


def s_bins(S, W):
    T = np.einsum("dn,nbk->dbk", W, S)
    return T[..., 0] / np.maximum(T[..., 1], 1)


# ------------------------------------------------------------------------------------------------------------ stage 2: walk
def ground_measures(sm, W):
    """Bootstrap measures of the ground distance: R(u) = mean chord (km), R/u, R(20 km)/20 (mean of the lags 16 and 24 km), C(r) per bin, mean r per bin, 1/e crossing r_n in r, arc l_n, pairs per bin."""
    u = np.array(ip.LAGS6) * ip.STEP_KM
    T = np.einsum("dn,nlk->dlk", W, sm["chord"])
    R = T[..., 0] / np.maximum(T[..., 1], 1) / 1e3
    i16, i24 = list(u).index(16.0), list(u).index(24.0)
    B = np.einsum("dn,nbk->dbk", W, sm["rb"])
    cnt = np.maximum(B[..., 1], 1)
    C, rm = B[..., 0] / cnt, B[..., 2] / cnt
    rn = np.array([ip.crossing(rm[d], C[d])[0] for d in range(len(W))])
    return {"R_km": bandof(R), "R_over_u": bandof(R / u), "R20_over_20": bandof((R[:, i16] + R[:, i24]) / 2 / 20), "C_r": bandof(C), "r_mean_km": rm[0], "pairs_r": B[0, :, 1], "r_n_km": bandof(rn),
            "ell_km": bandof(lengths(sm["pair"], W)[1])}


def run_variant(args):
    v, st, goals, p, seed = args
    F = af.AxisField(hd.SIGMAS[hd.MAIN])
    tg, a_g = goals
    t0 = time.time()
    if v == "E":
        r = walk(F, st["x0"], st["y0"], st["theta0"], st["L"], tg, a_g, 0.0, 0.0, [0] * 4, streamline=True, seed=seed)
    else:
        an = np.array(p["A_n"]) * LOCK_MULT[v]
        r = walk(F, st["x0"], st["y0"], st["theta0"], st["L"], tg, a_g, p["D"], p["lam"], an, seed=seed)
    ps = all_sums(r["phi_s"], r["x_s"], r["y_s"], r["n"])
    nan_share = float((np.isnan(r["phi_s"]) & (np.arange(r["phi_s"].shape[1])[None] < r["n"][:, None])).sum() / r["n"].sum())
    return v, ps, r["S"], time.time() - t0, nan_share


def run_walk(n, sample, workers):
    t0 = time.time()
    st = load_starts(sample)
    keep = slice(None) if n is None else slice(0, n)
    lam = float(st["lam_per_km"])
    st = {k: v[keep] for k, v in st.items() if np.ndim(v) > 0}
    N = len(st["L"])
    inp = json.loads(INPUTS.read_text())
    p, cls = read_params(inp, lam)
    tg, a_g, ci, windy = flight_goals(st, p, cls, SEED)
    W = boot_weights(N, SEED + 1)
    F = af.AxisField(hd.SIGMAS[hd.MAIN])
    null = null_pair_sums(F, st, SEED + 2)
    null0 = null_pair_sums(F, st, SEED + 2, along_theta0=True)
    X, Y, nr = load_routes(sample)
    X, Y, nr = X[keep], Y[keep], nr[keep]
    assert (nr == np.floor(st["L"] / STEP_M).astype(int) + 1).all()
    dphi = F.at(np.nan_to_num(X), np.nan_to_num(Y))[0]
    dphi[np.isnan(X)] = np.nan
    data_sums = all_sums(dphi.astype(np.float32), X, Y, nr)
    jobs = [(v, st, (tg, a_g), p, SEED + 3) for v in VARIANTS]
    res = {}
    with get_context("fork").Pool(min(workers, len(jobs))) as pool:
        for v, ps, S, sec, nan_share in pool.imap_unordered(run_variant, jobs):
            res[v] = (ps, S, sec, nan_share)
            print(f"variant {v}: {sec:.0f} s", flush=True)
    u = np.array(ip.LAGS6) * ip.STEP_KM
    d6 = inp["item6"]["open"][TERRAIN]
    out = {"params": {**p, "n_flights": N, "n_boot": N_BOOT, "bootstrap": "flights, multinomial, 100 draws, same draws for every variant", "seed": SEED, "dl_km": DL_KM, "jump_kernel": "pi + U(-30, 30) deg",
                      "lam_per_km": lam, "windy_flights_goal_downwind": int(windy.sum()), "flights_by_wind_class": {k: int((ci == i).sum()) for i, k in enumerate(cls)},
                      "total_route_km": float(st["L"].sum() / 1e3), "start_theta0": "chord of the first 500 m of the real route", "variants": VARIANTS, "lock_mult": LOCK_MULT},
           "u_km": u, "data": {"ell_km": d6["ell_data_km"], "ell_null_km": d6["ell_null_km"], "C_data": d6["C_data"], "C_null": d6["C_null"]},
           "S_data": [inp["item2"]["open"][TERRAIN][f"bin{q}"]["S"] for q in range(4)]}
    C, ell = lengths(null["pair"], W)
    out["null"] = {"C": bandof(C), "ell_km": bandof(ell)}
    C, ell = lengths(null0["pair"], W)
    out["null_theta0"] = {"C": bandof(C), "ell_km": bandof(ell), "note": "extra: straight line along the initial heading of the walker (chord of the first 500 m of the real route)"}
    out["variants"] = {}
    for v, (ps, S, sec, nan_share) in res.items():
        C, ell = lengths(ps["pair"], W)
        out["variants"][v] = {"label": VARIANTS[v], "C": bandof(C), "ell_km": bandof(ell), "S_bins": bandof(s_bins(S, W)), "seconds": sec, "share_samples_nan_phi": nan_share,
                              "C_at_40km": float(C[0, -1])}
    gsrc = {"data": data_sums, "null": null, **{v: res[v][0] for v in ("A", "B", "E")}}
    out["ground"] = {"u_km": u, "r_edges_km": R_EDGES_KM, "note": "C(r): pairs of all LAGS6 lags pooled, binned by the ground distance r; r_n = 1/e crossing in r (NaN: not reached below 48 km); data = the real routes resampled every 500 m",
                     **{k: ground_measures(v, W) for k, v in gsrc.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / ("axis_test.json" if n is None and sample >= 1 else "axis_test_small.json")
    f.write_text(json.dumps(hd.tolist(out), indent=1))
    print("wrote", f, f"{(time.time() - t0) / 60:.1f} min", flush=True)
    return out


# ------------------------------------------------------------------------------------------------------------ stage 3: figure
def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    R = json.loads((OUT / "axis_test.json").read_text())
    f_ = lambda a: np.array([np.nan if x is None else x for x in a], float)
    u = f_(R["u_km"])
    col = {"data": palette.TERRAIN["high"], "null": "#777777", "A": palette.TERM["topology"], "B": "#a8a8a8", "E": palette.TERM["intermittency"], "C": "#1f8a99", "D": "#0b0b0b"}
    fig, ax = plt.subplots(1, 3, figsize=(figstyle.TEXT_WIDTH_IN, 2.5), gridspec_kw={"width_ratios": [1, 1, 0.8]})

    def curve(a, key, c, label, ls="-", band=None):
        d = key
        a.plot(u, f_(d["value"]), color=c, ls=ls, lw=1.3, label=label)
        if band:
            a.fill_between(u, f_(d["band"][0]), f_(d["band"][1]), color=c, alpha=0.2, lw=0)

    def ell_txt(e):
        return f"{e['value']:.0f}" if e["value"] is not None else ">40"

    dat = R["data"]
    for a, names in ((ax[0], ["A", "B", "E"]), (ax[1], ["A", "C", "D"])):
        curve(a, dat["C_data"], col["data"], f"data, l_n = {ell_txt(dat['ell_km'])} km", band=True)
        if a is ax[0]:
            curve(a, dat["C_null"], col["null"], f"straight lines, l_n = {ell_txt(R['null']['ell_km'])} km", ls=":")
        for v in names:
            e = R["variants"][v]
            curve(a, e["C"], col[v], f"{v} {e['label']}, l_n = {ell_txt(e['ell_km'])} km", band=True)
        a.set_xscale("log")
        a.set_yscale("log")
        a.axhline(1 / np.e, color=figstyle.GUIDE, lw=0.6)
        a.set_xlabel("u (km)")
        a.legend(frameon=False, fontsize=5, loc="lower left")
    ax[0].set_ylabel("<cos 2 d phi_n> along the route")
    q = np.arange(4)
    sd = [d["value"] for d in R["S_data"]]
    ax[2].errorbar(q - 0.1, sd, yerr=[[d["value"] - d["band"][0] for d in R["S_data"]], [d["band"][1] - d["value"] for d in R["S_data"]]], fmt="o", color=col["data"], ms=3, lw=1, label="data")
    sa = R["variants"]["A"]["S_bins"]
    ax[2].errorbar(q + 0.1, f_(sa["value"]), yerr=[f_(sa["value"]) - f_(sa["band"][0]), f_(sa["band"][1]) - f_(sa["value"])], fmt="s", color=col["A"], ms=3, lw=1, label="A full")
    ax[2].set_xticks(q, [f"{hd.COH_EDGES[i]:g}-{hd.COH_EDGES[i + 1]:g}" for i in q], rotation=40, ha="right", fontsize=6)
    ax[2].set_xlabel("coherence c")
    ax[2].set_ylabel("S = <cos 2 psi>")
    ax[2].legend(frameon=False, fontsize=5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"a1_axis_correlation.{ext}", dpi=150)
    print("figure in", OUT)


def figure_ground():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    R = json.loads((OUT / "axis_test.json").read_text())
    g = R["ground"]
    f_ = lambda a: np.array([np.nan if x is None else x for x in a], float)
    u = f_(g["u_km"])
    col = {"data": palette.TERRAIN["high"], "null": "#777777", "A": palette.TERM["topology"], "B": "#a8a8a8", "E": palette.TERM["intermittency"]}
    lab = {"data": "data", "null": "straight lines", "A": "A full", "B": "B no lock", "E": "E streamlines"}
    fig, ax = plt.subplots(1, 2, figsize=(figstyle.TEXT_WIDTH_IN, 2.6))
    for k in ("data", "null", "A", "B", "E"):
        e = g[k]
        rn = e["r_n_km"]["value"]
        r = f_(e["r_mean_km"])
        v, lo, hi = f_(e["C_r"]["value"]), f_(e["C_r"]["band"][0]), f_(e["C_r"]["band"][1])
        ax[0].plot(r, v, color=col[k], ls=":" if k == "null" else "-", lw=1.3, marker="o", ms=2, label=f"{lab[k]}, r_n = {rn:.0f} km")
        ax[0].fill_between(r, lo, hi, color=col[k], alpha=0.2, lw=0)
        if k != "null":
            q = e["R_over_u"]
            ax[1].plot(u, f_(q["value"]), color=col[k], lw=1.3, label=lab[k])
            ax[1].fill_between(u, f_(q["band"][0]), f_(q["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].axhline(1 / np.e, color=figstyle.GUIDE, lw=0.6)
    ax[0].set_xlabel("ground distance r (km)")
    ax[0].set_ylabel("<cos 2 d phi_n> at ground distance r")
    ax[0].legend(frameon=False, fontsize=5, loc="lower left")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("arc length u (km)")
    ax[1].set_ylabel("R(u) / u, mean chord per arc")
    ax[1].axhline(1.0, color=figstyle.GUIDE, lw=0.6)
    ax[1].legend(frameon=False, fontsize=5, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"a2_ground_distance.{ext}", dpi=150)
    print("figure in", OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("starts", "walk", "figure"), required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sample", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=None, help="walk: first n flights only")
    a = ap.parse_args()
    if a.stage == "starts":
        run_starts(a.workers, a.sample)
    elif a.stage == "walk":
        run_walk(a.n, a.sample, 5)
    else:
        figure()
        figure_ground()


if __name__ == "__main__":
    main()
