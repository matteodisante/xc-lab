"""Model v2, step 2d: the guidance enters as a measured input, the axis of real traffic.

Flights are split by year of the flight date (`flights.parquet` of the relief80 cache, column `date`): odd years = build set, even years = test set.
Traffic axis field (build set only): every HM flight with a departure, route after the departure (coarse cache, as `heading/inputs.py`), steps of >= 100 m (`heading.steps_of`); on a 500 m grid over the DEM extent the
axial vector sum_w e^{2 i theta} (w = step length), the length sum and the step count are accumulated and Gaussian-smoothed (sigma_t 2 and 4 km). Per cell phi_T = 1/2 arg, c_T = |sum w e^{2i theta}| / sum w,
density rho_T = smoothed steps in the support (smoothed count x 2 pi sigma^2 in cells); NaN where rho_T < 5.
Lock strength (no free parameter): on the TEST open HM routes, glide steps far (1.5 km) from turn-backs, S_T = <cos 2 (theta - phi_T)> per c_T bin against the null of the take-off rotation (4 draws, as `heading.order_sums`),
kappa_T from I1/I0 = S_T - S_T,null, A_T = 2 D kappa_T. Walker T = walker A with its lock on (phi_T, c_T, A_T) (`guide.heading_step`, form "traffic"); starts of the test flights.

    common/memguard.sh 7 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.traffic --stage build --workers 4
    common/memguard.sh 7 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.traffic --stage run --workers 4
    common/memguard.sh 3 env PYTHONPATH=. .venv/bin/python -m analyses.motion.model.v2.sim.traffic --stage figure
"""

import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from analyses.motion.model import outward as ou
from analyses.motion.model.v2.heading import axis_field as af
from analyses.motion.model.v2.heading import heading as hd
from analyses.motion.model.v2.heading import inputs as ip
from analyses.motion.model.v2.sim import axis_test as at
from analyses.motion.model.v2.sim import guide as gd
from analyses.motion.paper import departure as dp
from analyses.motion.unified import relief80_common as rc

HERE = Path(__file__).parent
OUT = HERE / "out" / "step2d"
ROOT = Path("/Volumes/SSD_DATA/xc-lab/model_v2")
CELL_M = 500.0
SIGMAS_T_KM = (2.0, 4.0)
MIN_STEPS = 5.0
MULTS = (1.0, 1.5, 2.0, 3.0, 4.0)
S_TOL = 0.02
G = {}


def folder(sigma_km):
    return ROOT / f"traffic_axis_HM_odd_s{sigma_km:g}"


def year_of(fl):
    """Year of the flight date (NaN where the date is missing)."""
    return pd.to_numeric(fl["date"].str[:4], errors="coerce").to_numpy()


def grid_info():
    g = json.loads((af.DEM / "grid.json").read_text())
    nr, nc = np.load(folder_dem_phi(), mmap_mode="r").shape
    return g["x0"], g["y0"], int(np.ceil(nr * g["cell"] / CELL_M)), int(np.ceil(nc * g["cell"] / CELL_M))


def folder_dem_phi():
    return af.folder(hd.SIGMAS[hd.MAIN]) / "phi.npy"


# ------------------------------------------------------------------------------------------------------------ setup shared by the chunk loops
def setup():
    fl = rc.load_flights(with_profile90=False)
    d = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep", "opening_class"])
    assert (d["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    G["fid"] = fl["flight_id"].to_numpy(np.int64)
    G["s_dep"] = d["s_dep"].to_numpy(float)
    G["cls"] = d["opening_class"].map(ou.CLASS_OF).fillna(-1).to_numpy().astype(int)
    G["terr"] = fl["profile_80"].map({v: i for i, v in enumerate(hd.LONG.values())}).fillna(-1).to_numpy().astype(int)
    G["hm"] = list(hd.TERRAINS).index("HM")
    G["year"] = year_of(fl)
    G["base"], o = {}, 0
    for f in rc.chunk_files():
        G["base"][f] = o
        o += len(np.load(f)["i"])
    assert o == len(fl)
    return fl


def parts_of(f, select):
    """Yield (i, row, part, tbs, xy0, glide arrays) of the HM flights of a chunk for which select(i) holds and that have a departure and a route part of >= 2 points."""
    z = np.load(f)
    oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
    cs, ct = z["cs"].astype(float), z["ct"].astype(float)
    lx, ly, tbs = z["lx"], z["ly"], z["tb_s"].astype(float)
    for r in range(len(z["i"])):
        i = G["base"][f] + r
        if G["terr"][i] != G["hm"] or np.isnan(G["s_dep"][i]) or not select(i):
            continue
        a, b, c, e = oc[r], oc[r + 1], ot[r], ot[r + 1]
        part = hd.cut_part(cs[a:b], lx[a:b], ly[a:b], ct[a:b], G["s_dep"][i], None)
        if part is None or len(part[1]) < 2:
            continue
        yield i, r, part, tbs[c:e], (lx[a], ly[a])


# ------------------------------------------------------------------------------------------------------------ the traffic field
def acc_chunk(f):
    """Sparse sums of one chunk over the build-set flights: (flat cell index, sum w cos 2 th, sum w sin 2 th, sum w, steps), number of flights."""
    x0, y0, nr, nc = G["grid"]
    xs, ys, cs_, sn_, ws = [], [], [], [], []
    nf = 0
    for i, r, (s, x, y, t), tbs, xy0 in parts_of(f, lambda i: G["year"][i] % 2 == 1):
        st = hd.steps_of(s, x, y, t)
        ok = st["ok"]
        if not ok.any():
            continue
        nf += 1
        th, ln = st["theta"][ok], st["ln"][ok]
        xs.append(st["xm"][ok]), ys.append(st["ym"][ok]), cs_.append(ln * np.cos(2 * th)), sn_.append(ln * np.sin(2 * th)), ws.append(ln)
    if not xs:
        return np.zeros(0, np.int64), *[np.zeros(0)] * 4, 0
    xs, ys, cs_, sn_, ws = (np.concatenate(a) for a in (xs, ys, cs_, sn_, ws))
    c = np.floor((xs - x0) / CELL_M).astype(np.int64)
    r = np.floor((y0 - ys) / CELL_M).astype(np.int64)
    ok = (r >= 0) & (r < nr) & (c >= 0) & (c < nc)
    flat = (r * nc + c)[ok]
    u, inv = np.unique(flat, return_inverse=True)
    return u, np.bincount(inv, cs_[ok]), np.bincount(inv, sn_[ok]), np.bincount(inv, ws[ok]), np.bincount(inv), nf


def axis_from_sums(Cx, Cy, Wt, Nn, sigma_km):
    """(phi_T, c_T, rho_T) float32 maps from the grids of sum w cos 2 th, sum w sin 2 th, sum w and the step count, Gaussian-smoothed at sigma_t; NaN where rho_T (smoothed steps in the support) < MIN_STEPS."""
    s = sigma_km * 1e3 / CELL_M
    sm = [ndimage.gaussian_filter(a, s, mode="constant", cval=0.0) for a in (Cx, Cy, Wt, Nn)]
    rho = sm[3] * 2 * np.pi * s * s
    ok = (rho >= MIN_STEPS) & (sm[2] > 0)
    phi = np.where(ok, np.mod(0.5 * np.arctan2(sm[1], sm[0]), np.pi), np.nan).astype(np.float32)
    coh = np.where(ok, np.hypot(sm[0], sm[1]) / np.maximum(sm[2], 1e-12), np.nan).astype(np.float32)
    return phi, coh, np.where(ok, rho, np.nan).astype(np.float32)


def log_density(Nn, sigma_km):
    """(log(rho + 1), d/dx east, d/dy north) float32 of the unthresholded smoothed step density rho (steps in the support), gradient per m by central differences on the grid."""
    s = sigma_km * 1e3 / CELL_M
    rho = ndimage.gaussian_filter(Nn, s, mode="constant", cval=0.0) * 2 * np.pi * s * s
    lr = np.log(rho + 1.0)
    gr, gc = np.gradient(lr, CELL_M)
    return lr.astype(np.float32), gc.astype(np.float32), (-gr).astype(np.float32)


def build_fields(workers):
    t0 = time.time()
    setup()
    x0, y0, nr, nc = grid_info()
    G["grid"] = (x0, y0, nr, nc)
    files = rc.chunk_files()
    tot = [np.zeros(nr * nc) for _ in range(4)]
    nflights = 0
    with get_context("fork").Pool(workers) as pool:
        for n, (u, a, b, w, k, nf) in enumerate(pool.imap_unordered(acc_chunk, files), 1):
            for t, v in zip(tot, (a, b, w, k)):
                t[u] += v
            nflights += nf
            if n % 50 == 0 or n == len(files):
                print(f"[{n}/{len(files)}] {(time.time() - t0) / 60:.1f} min", flush=True)
    Cx, Cy, Wt, Nn = (t.reshape(nr, nc) for t in tot)
    out = {"flights": nflights, "steps": int(Nn.sum()), "km": float(Wt.sum() / 1e3)}
    for sg in SIGMAS_T_KM:
        phi, coh, rho = axis_from_sums(Cx, Cy, Wt, Nn, sg)
        ok = np.isfinite(phi)
        f = folder(sg)
        f.mkdir(parents=True, exist_ok=True)
        lr, lgx, lgy = log_density(Nn, sg)
        for name, a in (("phi", phi), ("coh", coh), ("rho", rho), ("logrho", lr), ("lgx", lgx), ("lgy", lgy)):
            np.save(f / f"{name}.npy", a)
        (f / "PARAMETERS.md").write_text(
            f"# traffic_axis_HM_odd_s{sg:g}\n\nAxis of the real traffic of the high-mountain flights of the odd years (build set), written by `analyses/motion/model/v2/sim/traffic.py --stage build` (do not edit by hand).\n\n"
            f"- Flights: relief80 flights with profile_80 high mountains and a departure (all classes), odd year of the date; route after the departure; steps of >= 100 m of the 500 m coarse route (`heading.steps_of`). {nflights:,} flights, {int(Nn.sum()):,} steps, {Wt.sum() / 1e3:,.0f} km.\n"
            f"- Grid: {CELL_M:g} m cells, Lambert-93, x0 = {x0}, y0 = {y0} (north edge), shape {nr} x {nc}; sums of w e^(2 i theta), w, and step count Gaussian-smoothed at sigma_t = {sg:g} km.\n"
            f"- `phi.npy` float32 axis phi_T = 1/2 arg in [0, pi), `coh.npy` c_T = |sum w e^(2i theta)| / sum w, `rho.npy` steps in the support (smoothed count x 2 pi sigma^2 in cells); NaN where rho < {MIN_STEPS:g}. "
            "`logrho.npy` log(rho + 1) of the unthresholded density and `lgx.npy`, `lgy.npy` its gradient per m (east, north), for the corridor drift (step 2d-bis). "
            f"{int(ok.sum()):,} valid cells; mean c_T {float(np.nanmean(coh)):.3f}.\n")
        out[f"s{sg:g}"] = {"valid_cells": int(ok.sum()), "mean_coh": float(np.nanmean(coh))}
    print(out, f"{(time.time() - t0) / 60:.1f} min", flush=True)
    return out


class TrafficField:
    """Memory-mapped (phi_T, c_T) maps of one sigma_t; `at(x, y)` samples the nearest cell at Lambert-93 positions (NaN off the grid or where the density is low), like `AxisField`; `rho` is the density map."""

    def __init__(self, sigma_km):
        f = folder(sigma_km)
        g = json.loads((af.DEM / "grid.json").read_text())
        self.x0, self.y0, self.cell = g["x0"], g["y0"], CELL_M
        self.phi, self.coh, self.rho = (np.load(f / f"{k}.npy", mmap_mode="r") for k in ("phi", "coh", "rho"))
        self.shape = self.phi.shape
        if (f / "logrho.npy").exists():
            self.logrho, self.lgx, self.lgy = (np.load(f / f"{k}.npy", mmap_mode="r") for k in ("logrho", "lgx", "lgy"))

    def _ix(self, x, y):
        c = np.floor((np.asarray(x, float) - self.x0) / self.cell).astype(np.int64)
        r = np.floor((self.y0 - np.asarray(y, float)) / self.cell).astype(np.int64)
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        return np.where(ok, r, 0), np.where(ok, c, 0), ok

    def lrho(self, x, y):
        """log(rho_T + 1) at the nearest cell (NaN off the grid)."""
        r, c, ok = self._ix(x, y)
        return np.where(ok, self.logrho[r, c], np.nan).astype(float)

    def lgrad(self, x, y):
        """Gradient (east, north; per m) of log(rho_T + 1) at the nearest cell (NaN off the grid)."""
        r, c, ok = self._ix(x, y)
        return np.where(ok, self.lgx[r, c], np.nan).astype(float), np.where(ok, self.lgy[r, c], np.nan).astype(float)

    def at(self, x, y):
        c = np.floor((np.asarray(x, float) - self.x0) / self.cell).astype(np.int64)
        r = np.floor((self.y0 - np.asarray(y, float)) / self.cell).astype(np.int64)
        ok = (r >= 0) & (r < self.shape[0]) & (c >= 0) & (c < self.shape[1])
        r, c = np.where(ok, r, 0), np.where(ok, c, 0)
        return np.where(ok, self.phi[r, c], np.nan).astype(float), np.where(ok, self.coh[r, c], np.nan).astype(float)


# ------------------------------------------------------------------------------------------------------------ lock strength on the test routes
def kappa_chunk(f):
    """(n_fields, 2 data / null, 4 bins, 2) sums of len cos 2 psi and len over the glide steps far from turn-backs of the test-set open HM routes."""
    out = np.zeros((len(SIGMAS_T_KM), 2, 4, 2))
    for i, r, (s, x, y, t), tbs, xy0 in parts_of(f, lambda i: G["year"][i] % 2 == 0 and G["cls"][i] == 0):
        st = hd.steps_of(s, x, y, t)
        ok = st["ok"]
        if not ok.any():
            continue
        gl = G["glide"].get(int(G["fid"][i]))
        gl = None if gl is None else (gl["a"], gl["b"])
        glide = ok & ((hd.glide_fraction(st["t0"], st["t1"], *gl) >= hd.GLIDE_SHARE) if gl is not None else False)
        valid = glide & (hd.dist_to_sorted(st["sm"], np.sort(tbs)) > hd.TB_CLEAR_M)
        if not valid.any():
            continue
        th, ln, xm, ym = st["theta"][valid], st["ln"][valid], st["xm"][valid], st["ym"][valid]
        alphas = np.random.default_rng([at.SEED, i]).uniform(0, 2 * np.pi, hd.N_NULL)
        for k, T in enumerate(G["T"]):
            for d, al in enumerate([None] + list(alphas)):
                if al is None:
                    phi, coh = T.at(xm, ym)
                    ang = th
                else:
                    xr, yr = hd.rotate(xm, ym, xy0[0], xy0[1], al)
                    phi, coh = T.at(xr, yr)
                    ang = th + al
                v = np.isfinite(phi)
                b = np.clip(np.searchsorted(hd.COH_EDGES, np.where(v, coh, 0), side="right") - 1, 0, 3)
                c2 = ln * np.cos(2 * (ang - np.where(v, phi, 0)))
                out[k, min(d, 1), :, 0] += np.bincount(b[v], c2[v], 4)
                out[k, min(d, 1), :, 1] += np.bincount(b[v], ln[v], 4)
    return out


def measure_kappa(fl, D, workers):
    G["glide"], _ = hd.load_glide(fl)
    G["T"] = [TrafficField(sg) for sg in SIGMAS_T_KM]
    with get_context("fork").Pool(workers) as pool:
        tot = sum(pool.imap_unordered(kappa_chunk, rc.chunk_files()))
    res = {}
    for k, sg in enumerate(SIGMAS_T_KM):
        S = tot[k, 0, :, 0] / np.maximum(tot[k, 0, :, 1], 1e-9)
        Sn = tot[k, 1, :, 0] / np.maximum(tot[k, 1, :, 1], 1e-9)
        kap = np.array([ip.kappa_from_order(v) for v in S - Sn])
        res[f"s{sg:g}"] = {"S_T": S, "S_T_null": Sn, "dS": S - Sn, "kappa_T": kap, "A_T": 2 * D * np.nan_to_num(kap), "length_km": tot[k, 0, :, 1] / 1e3, "D": D}
    return res


# ------------------------------------------------------------------------------------------------------------ measures on sampled routes
def route_S(F, X, Y, n, block=3000):
    """(N, 4, 2) per route: sums of cos 2 (chord heading - phi) and counts of the 500 m chords between consecutive samples, binned by the coherence of F at the chord midpoint (as the walkers' S)."""
    N, ncol = X.shape
    out = np.zeros((N, 4, 2))
    col = np.arange(1, ncol)[None]
    for a in range(0, N, block):
        x, y = X[a: a + block].astype(float), Y[a: a + block].astype(float)
        nn = len(x)
        dx, dy = x[:, 1:] - x[:, :-1], y[:, 1:] - y[:, :-1]
        mx, my = (x[:, 1:] + x[:, :-1]) / 2, (y[:, 1:] + y[:, :-1]) / 2
        phi, coh = F.at(np.nan_to_num(mx), np.nan_to_num(my))
        ok = np.isfinite(phi) & np.isfinite(dx) & (col < np.asarray(n)[a: a + block, None])
        b = np.clip(np.searchsorted(hd.COH_EDGES, np.where(ok, coh, 0), side="right") - 1, 0, 3)
        c = np.cos(2 * (np.arctan2(dy, dx) - np.where(ok, phi, 0)))
        idx = (np.arange(nn)[:, None] * 4 + b)[ok]
        out[a: a + nn, :, 0] = np.bincount(idx, c[ok], nn * 4).reshape(nn, 4)
        out[a: a + nn, :, 1] = np.bincount(idx, minlength=nn * 4).reshape(nn, 4)
    return out


def farthest_km(X, Y, x0, y0):
    """Farthest distance (km) of the samples of each route from its start."""
    return np.nanmax(np.hypot(X.astype(float) - x0[:, None], Y.astype(float) - y0[:, None]), 1) / 1e3


def measures_d(sm, S3, ST, ps, far, W, idx):
    m = gd.measures(sm, S3, ps, W)
    m["S_T_bins"] = at.bandof(at.s_bins(ST, W))
    q = np.percentile(far[idx], [50, 90], axis=1)  # (2, draws)
    q0 = np.percentile(far, [50, 90])
    m["far_km"] = {"median": {"value": q0[0], "band": list(np.percentile(q[0], hd.PCT))}, "p90": {"value": q0[1], "band": list(np.percentile(q[1], hd.PCT))}}
    return m


def run_job(args):
    label, sg, mult = args  # sg None: walker A
    t0 = time.time()
    st, p = G["st"], G["p"]
    F3 = af.AxisField(hd.SIGMAS[hd.MAIN])
    if sg is None:
        P = {"F": F3, "A_n": np.array(p["A_n"]), "form": "drift"}
        T = TrafficField(SIGMAS_T_KM[0])
    else:
        T = TrafficField(sg)
        P = {"F": F3, "T": T, "A_T": np.array(G["kap"][f"s{sg:g}"]["A_T"]) * mult, "form": "traffic"}
    P.update(D=p["D"], lam=p["lam"], u0=0.0, sign=1.0, g_med=1.0)
    r = gd.walk_guide(st["x0"], st["y0"], st["theta0"], st["L"], G["tg"], G["a_g"], P, seed=at.SEED + 3)
    sm = at.all_sums(r["phi_s"], r["x_s"], r["y_s"], r["n"])
    M = gd.Maps(1.0)
    psi = M.at(np.nan_to_num(r["x_s"]), np.nan_to_num(r["y_s"]))
    psi[np.isnan(r["x_s"])] = np.nan
    S3 = route_S(F3, r["x_s"], r["y_s"], r["n"])
    STs = {f"s{s_:g}": route_S(TrafficField(s_), r["x_s"], r["y_s"], r["n"]) for s_ in SIGMAS_T_KM}
    far = farthest_km(r["x_s"], r["y_s"], st["x0"], st["y0"])
    return label, sm, S3, STs, gd.psi_sums(psi, r["n"]), far, time.time() - t0


def run_traffic(workers):
    t0 = time.time()
    fl = setup()
    year = G["year"]
    st = at.load_starts()
    lam = float(st["lam_per_km"])
    rows = st["row"].astype(int)
    test = (year[rows] % 2 == 0)
    counts = {"HM_flights_with_year": int(((fl["profile_80"] == "high mountains").to_numpy() & np.isfinite(year)).sum()),
              "open_HM_flights_all_years": int(len(rows)), "open_HM_odd_years_build": int((year[rows] % 2 == 1).sum()), "open_HM_even_years_test": int(test.sum())}
    st = {k: v[test] for k, v in st.items() if np.ndim(v) > 0}
    X, Y, n = at.load_routes()
    X, Y, n = X[test], Y[test], n[test]
    N = len(n)
    inp = json.loads(at.INPUTS.read_text())
    p, cls = at.read_params(inp, lam)
    tg, a_g, ci, windy = at.flight_goals(st, p, cls, at.SEED)
    G.update(st=st, p=p, tg=tg, a_g=a_g)
    kap = measure_kappa(fl, p["D"], workers)
    G["kap"] = kap
    for sg in SIGMAS_T_KM:
        print(f"kappa_T sigma_t {sg:g}: S_T {np.round(kap[f's{sg:g}']['S_T'], 3)} null {np.round(kap[f's{sg:g}']['S_T_null'], 3)} kappa {np.round(kap[f's{sg:g}']['kappa_T'], 2)} A_T {np.round(kap[f's{sg:g}']['A_T'], 3)}", flush=True)
    W = at.boot_weights(N, at.SEED + 1)
    idx = np.random.default_rng(at.SEED + 5).integers(0, N, (at.N_BOOT, N))
    F3 = af.AxisField(hd.SIGMAS[hd.MAIN])
    # data of the test routes, resampled every 500 m of arc
    phi = F3.at(np.nan_to_num(X), np.nan_to_num(Y))[0]
    phi[np.isnan(X)] = np.nan
    dsm = at.all_sums(phi.astype(np.float32), X, Y, n)
    M = gd.Maps(1.0)
    pd_ = M.at(np.nan_to_num(X), np.nan_to_num(Y))
    pd_[np.isnan(X)] = np.nan
    data = measures_d(dsm, route_S(F3, X, Y, n), route_S(TrafficField(SIGMAS_T_KM[0]), X, Y, n), gd.psi_sums(pd_, n), farthest_km(X, Y, st["x0"], st["y0"]), W, idx)
    data["S_T_bins_by_sigma"] = {f"s{s_:g}": at.bandof(at.s_bins(route_S(TrafficField(s_), X, Y, n), W)) for s_ in SIGMAS_T_KM}
    nsum = at.null_pair_sums(F3, st, at.SEED + 2)
    null = {"ell_km": at.bandof(at.lengths(nsum["pair"], W)[1]), **{k: v for k, v in at.ground_measures(nsum, W).items() if k in ("r_n_km", "C_r", "r_mean_km", "R_over_u")}}
    print(f"test routes {N}: data r_n {data['r_n_km']['value']:.1f} l_n {data['ell_km']['value']:.1f}; null r_n {null['r_n_km']['value']:.1f}", flush=True)
    runs = {}

    def batch(jobs):
        with get_context("fork").Pool(min(workers, len(jobs))) as pool:
            for label, sm, S3, STs, ps, far, sec in pool.imap_unordered(run_job, jobs):
                e = measures_d(sm, S3, STs["s2"], ps, far, W, idx)
                e["S_T_bins_by_sigma"] = {k: at.bandof(at.s_bins(v, W)) for k, v in STs.items()}
                e["seconds"] = sec
                runs[label] = e
                print(f"{label}: r_n {e['r_n_km']['value'] or float('nan'):.1f} l_n {e['ell_km']['value'] or float('nan'):.1f} psi {e['psi_mean_m']['value']:.1f} R24/24 {e['R_over_u']['24.0']:.2f} far p50 {e['far_km']['median']['value']:.1f} ({sec:.0f} s)", flush=True)

    batch([("A", None, 1.0)] + [(f"T{sg:g}_x{m:g}", sg, m) for sg in SIGMAS_T_KM for m in MULTS])
    # multiplier matching S_T of the test data (an input): least squares over the 4 bins, linear interpolation in m
    matched = {}
    mm = np.linspace(MULTS[0], MULTS[-1], 301)
    for sg in SIGMAS_T_KM:
        key = f"s{sg:g}"
        d = np.array(data["S_T_bins_by_sigma"][key]["value"])
        Sg = np.array([runs[f"T{sg:g}_x{m:g}"]["S_T_bins_by_sigma"][key]["value"] for m in MULTS])
        Si = np.stack([np.interp(mm, MULTS, Sg[:, q]) for q in range(4)], 1)
        mf = (((Si - d) / S_TOL) ** 2).sum(1)
        matched[sg] = float(mm[np.argmin(mf)])
        print(f"sigma_t {sg:g}: S_T data {np.round(d, 3)}; multiplier matching S_T {matched[sg]:.2f} (misfit {mf.min():.1f}; at x1 {((Sg[0] - d) / S_TOL) @ ((Sg[0] - d) / S_TOL):.1f})", flush=True)
    batch([(f"T{sg:g}_matched", sg, matched[sg]) for sg in SIGMAS_T_KM])
    res = {"counts": counts, "split": "year of the flight date (flights.parquet, column date): odd = build, even = test", "kappa_T": kap, "A_T_note": "A_T = 2 D kappa_T per c_T bin, D = open HM item 1",
           "params": {"D": p["D"], "lam_per_km": lam, "note": "D, kappa_g, lambda are the all-years values of step 1b (not split)", "seed": at.SEED + 3, "bootstrap": "flights of the test set, 100 draws", "n_test_routes": N, "mults_scanned": MULTS,
                      "matched_multiplier": {f"s{k:g}": v for k, v in matched.items()}, "S_tol": S_TOL},
           "data_test": data, "null_test": null, "runs": runs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "traffic.json").write_text(json.dumps(hd.tolist(res), indent=1))
    print("wrote", OUT / "traffic.json", f"{(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------------------------ step 2d-bis: corridor drift
U0_SCAN = (0.0, 0.1, 0.2, 0.4, 0.8, 1.6)


def lrho_sums(T, X, Y, n):
    v = T.lrho(np.nan_to_num(X), np.nan_to_num(Y))
    v[np.isnan(X)] = np.nan
    return gd.psi_sums(v, n)


def run_job_c(args):
    label, u0 = args  # label "A": walker A with the terrain lock
    t0 = time.time()
    st, p = G["st"], G["p"]
    F3 = af.AxisField(hd.SIGMAS[hd.MAIN])
    T = TrafficField(SIGMAS_T_KM[0])
    base = {"D": p["D"], "lam": p["lam"], "sign": 1.0, "g_med": G["g_med"]}
    if label == "A":
        r = gd.walk_guide(st["x0"], st["y0"], st["theta0"], st["L"], G["tg"], G["a_g"], {"F": F3, "A_n": np.array(p["A_n"]), "form": "drift", "u0": 0.0, **base}, seed=at.SEED + 3)
    else:
        r = gd.walk_drift(st["x0"], st["y0"], st["theta0"], st["L"], G["tg"], G["a_g"], {"F": F3, "T": T, "A_T": G["AT"], "form": "corridor", "u0": u0, **base}, seed=at.SEED + 3)
    sm = at.all_sums(r["phi_s"], r["x_s"], r["y_s"], r["n"])
    M = gd.Maps(1.0)
    psi = M.at(np.nan_to_num(r["x_s"]), np.nan_to_num(r["y_s"]))
    psi[np.isnan(r["x_s"])] = np.nan
    S3 = route_S(F3, r["x_s"], r["y_s"], r["n"])
    STs = {f"s{s_:g}": route_S(TrafficField(s_), r["x_s"], r["y_s"], r["n"]) for s_ in SIGMAS_T_KM}
    far = farthest_km(r["x_s"], r["y_s"], st["x0"], st["y0"])
    return label, u0, sm, S3, STs, gd.psi_sums(psi, r["n"]), far, lrho_sums(T, r["x_s"], r["y_s"], r["n"]), time.time() - t0


def run_corridor(workers):
    t0 = time.time()
    fl = setup()
    year = G["year"]
    st = at.load_starts()
    lam = float(st["lam_per_km"])
    test = (year[st["row"].astype(int)] % 2 == 0)
    st = {k: v[test] for k, v in st.items() if np.ndim(v) > 0}
    X, Y, n = at.load_routes()
    X, Y, n = X[test], Y[test], n[test]
    N = len(n)
    inp = json.loads(at.INPUTS.read_text())
    p, cls = at.read_params(inp, lam)
    tg, a_g, ci, windy = at.flight_goals(st, p, cls, at.SEED)
    tj = json.loads((OUT / "traffic.json").read_text())
    mult = tj["params"]["matched_multiplier"]["s2"]
    AT = np.array(tj["kappa_T"]["s2"]["A_T"]) * mult
    T = TrafficField(SIGMAS_T_KM[0])
    Xn, Yn = np.nan_to_num(X), np.nan_to_num(Y)
    gx, gy = T.lgrad(Xn, Yn)
    px, py = gd.perp_gradient(gx, gy, T.at(Xn, Yn)[0])
    mag = np.hypot(px, py)
    valid = (np.arange(X.shape[1])[None] < n[:, None]) & np.isfinite(mag) & ~np.isnan(X)
    g_med = float(np.median(mag[valid]))
    G.update(st=st, p=p, tg=tg, a_g=a_g, AT=AT, g_med=g_med)
    print(f"test routes {N}; matched multiplier {mult:.2f}; A_T {np.round(AT, 3)}; g_med {g_med:.3e} per m", flush=True)
    W = at.boot_weights(N, at.SEED + 1)
    idx = np.random.default_rng(at.SEED + 5).integers(0, N, (at.N_BOOT, N))
    F3 = af.AxisField(hd.SIGMAS[hd.MAIN])
    phi = F3.at(Xn, Yn)[0]
    phi[np.isnan(X)] = np.nan
    dsm = at.all_sums(phi.astype(np.float32), X, Y, n)
    M = gd.Maps(1.0)
    pd_ = M.at(Xn, Yn)
    pd_[np.isnan(X)] = np.nan
    data = measures_d(dsm, route_S(F3, X, Y, n), route_S(T, X, Y, n), gd.psi_sums(pd_, n), farthest_km(X, Y, st["x0"], st["y0"]), W, idx)
    lmean = lambda ls: at.bandof(np.einsum("dn,nk->dk", W, ls)[:, 0] / np.einsum("dn,nk->dk", W, ls)[:, 1])
    data["lrho_mean"] = lmean(lrho_sums(T, X, Y, n))
    nsum = at.null_pair_sums(F3, st, at.SEED + 2)
    null = {"ell_km": at.bandof(at.lengths(nsum["pair"], W)[1]), **{k: v for k, v in at.ground_measures(nsum, W).items() if k in ("r_n_km", "C_r", "r_mean_km", "R_over_u")}}
    ls_null = 0
    for qx, qy, nn in gd.null_positions(st, at.SEED + 2, X.shape[1]):
        ls_null = ls_null + gd.psi_sums(T.lrho(qx, qy), nn)
    null["lrho_mean"] = lmean(ls_null)
    print(f"mean log(rho+1): test data {data['lrho_mean']['value']:.3f}, straight null {null['lrho_mean']['value']:.3f}", flush=True)
    runs = {}

    def batch(jobs):
        with get_context("fork").Pool(min(workers, len(jobs))) as pool:
            for label, u0, sm, S3, STs, ps, far, ls, sec in pool.imap_unordered(run_job_c, jobs):
                e = measures_d(sm, S3, STs["s2"], ps, far, W, idx)
                e["lrho_mean"] = lmean(ls)
                e["u0"] = u0
                e["seconds"] = sec
                key = label if label == "A" else f"C_u{u0:.4g}"
                runs[key] = e
                print(f"{key}: r_n {e['r_n_km']['value'] or float('nan'):.1f} l_n {e['ell_km']['value'] or float('nan'):.1f} lrho {e['lrho_mean']['value']:.3f} psi {e['psi_mean_m']['value']:.1f} R24/24 {e['R_over_u']['24.0']:.2f} far {e['far_km']['median']['value']:.1f}/{e['far_km']['p90']['value']:.1f} ({sec:.0f} s)", flush=True)

    batch([("A", 0.0)] + [("C", u) for u in U0_SCAN])
    target = data["lrho_mean"]["value"]
    lm = np.array([runs[f"C_u{u:.4g}"]["lrho_mean"]["value"] for u in U0_SCAN])
    o = np.argsort(lm)
    u_star = float(np.interp(target, lm[o], np.array(U0_SCAN)[o]))
    reach = bool(lm.min() <= target <= lm.max())
    print(f"mean log rho by u0 {np.round(lm, 3)}; target {target:.3f} -> u0 {u_star:.3f} (reachable {reach})", flush=True)
    batch([("C", u_star)])
    res = {"form": "corridor", "note": "walker T matched (sigma_t 2 km, multiplier from traffic.json) + position drift toward grad log(rho_T + 1), build-set (odd years) field; u0 calibrated so that the mean log(rho_T + 1) along the walkers' routes equals that along the test routes (an input); r_n, l_n, R(u)/u, Psi, S_T, farthest distance are the test",
           "params": {"u0_scan": U0_SCAN, "u0_calibrated": u_star, "target_reachable": reach, "g_med_per_m": g_med, "A_T": AT, "multiplier": mult, "n_test_routes": N, "D": p["D"], "lam_per_km": lam},
           "data_test": data, "null_test": null, "runs": runs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "corridor.json").write_text(json.dumps(hd.tolist(res), indent=1))
    print("wrote", OUT / "corridor.json", f"{(time.time() - t0) / 60:.1f} min", flush=True)


def figure_corridor():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    R = json.loads((OUT / "corridor.json").read_text())
    f_ = lambda a: np.array([np.nan if x is None else x for x in a], float)
    runs = R["runs"]
    cal = [k for k in runs if k.startswith("C_u") and abs(runs[k]["u0"] - R["params"]["u0_calibrated"]) < 1e-9][-1]
    T0 = runs["C_u0"]
    col = {"data": palette.TERRAIN["high"], "null": "#777777", "T": palette.TERM["topology"], "C": "#b0303a"}
    rn = lambda e: f"{e['r_n_km']['value']:.0f} km" if e["r_n_km"]["value"] is not None else "none"
    fig, ax = plt.subplots(1, 2, figsize=(figstyle.TEXT_WIDTH_IN, 2.6))
    for k, e, ls, lab in (("data", R["data_test"], "-", f"test data, r_n = {rn(R['data_test'])}"), ("null", R["null_test"], ":", f"straight lines, r_n = {rn(R['null_test'])}"),
                          ("T", T0, "-", f"T (traffic lock), r_n = {rn(T0)}"), ("C", runs[cal], "-", f"corridor u0 = {R['params']['u0_calibrated']:.2f}, r_n = {rn(runs[cal])}")):
        r = f_(e["r_mean_km"])
        ax[0].plot(r, f_(e["C_r"]["value"]), color=col[k], ls=ls, lw=1.3, marker="o", ms=2, label=lab)
        ax[0].fill_between(r, f_(e["C_r"]["band"][0]), f_(e["C_r"]["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].axhline(1 / np.e, color=figstyle.GUIDE, lw=0.6)
    ax[0].set_xlabel("ground distance r (km)")
    ax[0].set_ylabel("<cos 2 d phi_n> (3 km field) at r")
    ax[0].legend(frameon=False, fontsize=5, loc="lower left")
    u = np.array(ip.LAGS6) * ip.STEP_KM
    for k, e, lab in (("data", R["data_test"], "test data"), ("T", T0, "T"), ("C", runs[cal], "corridor")):
        q = e["R_over_u_curve"]
        ax[1].plot(u, f_(q["value"]), color=col[k], lw=1.3, label=lab)
        ax[1].fill_between(u, f_(q["band"][0]), f_(q["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[1].set_xscale("log")
    ax[1].axhline(1.0, color=figstyle.GUIDE, lw=0.6)
    ax[1].set_xlabel("arc length u (km)")
    ax[1].set_ylabel("R(u) / u, mean chord per arc")
    ax[1].legend(frameon=False, fontsize=5, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"d2_corridor.{ext}", dpi=150)
    print("figure in", OUT)


# ------------------------------------------------------------------------------------------------------------ step 2d-ter: joint calibration of lock, drift and goal
M_GRID = (0.75, 1.0, 1.52)
U_GRID = (0.2, 0.4, 0.8, 1.6)
GOAL_GRID = (1.0, 2.0, 4.0)
TOL_S, TOL_L, TOL_G = 0.02, 0.05, 0.02
CCDF_KM = np.arange(0, 201, 5.0)


def goal_sums(X, Y, n, min_km=20.0):
    """Held-out goal cosine as item 3 of `heading/inputs.py`, on routes sampled every 500 m (chords between consecutive samples are the steps): routes of >= 20 km of arc; theta_g' = chord of the first half
    (arc length), second-half steps: (sum of 500 m cos(theta - theta_g'), count). Returns (N, 2) and the boolean of routes that qualify."""
    N = len(n)
    out = np.zeros((N, 2))
    kh = (np.asarray(n) - 1) // 2
    ok = (np.asarray(n) - 1) * at.STEP_M >= min_km * 1e3
    r = np.arange(N)
    tgp = np.arctan2(Y[r, kh] - Y[:, 0], X[r, kh] - X[:, 0])
    th = np.arctan2(np.diff(Y.astype(float), axis=1), np.diff(X.astype(float), axis=1))
    k = np.arange(th.shape[1])[None]
    m = (k >= kh[:, None]) & (k < (np.asarray(n) - 1)[:, None]) & ok[:, None] & np.isfinite(th)
    out[:, 0] = np.where(m, np.cos(th - tgp[:, None]), 0).sum(1)
    out[:, 1] = m.sum(1)
    return out, ok


def goal_stats(gs, ok, st, W):
    """Pooled (wind flights) and per wind class held-out goal cosine with bootstrap bands."""
    sp = np.hypot(st["wx"], st["wy"])
    base = ok & (st["ncl"] > 0)
    res = {}
    for name, mk in [("all", base)] + [(f"{lo:g}-{hi:g}", base & (sp >= lo) & (sp < hi)) for lo, hi in hd.WIND_CLASSES]:
        T = W @ (gs * mk[:, None])
        res[name] = {"routes": int(mk.sum()), **at.bandof(T[:, 0] / np.maximum(T[:, 1], 1))}
    return res


def run_job_j(args):
    label, m, u0, gm = args
    t0 = time.time()
    st, p = G["st"], G["p"]
    F3 = af.AxisField(hd.SIGMAS[hd.MAIN])
    T = TrafficField(SIGMAS_T_KM[0])
    P = {"F": F3, "T": T, "A_T": G["AT0"] * m, "form": "corridor", "u0": u0, "D": p["D"], "lam": p["lam"], "sign": 1.0, "g_med": G["g_med"]}
    r = gd.walk_drift(st["x0"], st["y0"], st["theta0"], st["L"], G["tg"], G["a_g"] * gm, P, seed=at.SEED + 3)
    sm = at.all_sums(r["phi_s"], r["x_s"], r["y_s"], r["n"])
    psi = gd.Maps(1.0).at(np.nan_to_num(r["x_s"]), np.nan_to_num(r["y_s"]))
    psi[np.isnan(r["x_s"])] = np.nan
    gs, ok = goal_sums(r["x_s"], r["y_s"], r["n"])
    return (label, m, u0, gm), sm, route_S(F3, r["x_s"], r["y_s"], r["n"]), route_S(T, r["x_s"], r["y_s"], r["n"]), gd.psi_sums(psi, r["n"]), \
        farthest_km(r["x_s"], r["y_s"], st["x0"], st["y0"]), lrho_sums(T, r["x_s"], r["y_s"], r["n"]), gs, time.time() - t0


def metric_vector(e):
    return np.r_[e["S_T_bins"]["value"], e["lrho_mean"]["value"], e["goal_cos"]["all"]["value"]]


def joint_misfit(v, tgt):
    v = np.asarray(v)
    return (((v[..., :4] - tgt[:4]) / TOL_S) ** 2).sum(-1) + ((v[..., 4] - tgt[4]) / TOL_L) ** 2 + ((v[..., 5] - tgt[5]) / TOL_G) ** 2


def run_joint(workers):
    from scipy.interpolate import RegularGridInterpolator

    t0 = time.time()
    setup()
    year = G["year"]
    st = at.load_starts()
    lam = float(st["lam_per_km"])
    test = (year[st["row"].astype(int)] % 2 == 0)
    st = {k: v[test] for k, v in st.items() if np.ndim(v) > 0}
    X, Y, n = at.load_routes()
    X, Y, n = X[test], Y[test], n[test]
    N = len(n)
    inp = json.loads(at.INPUTS.read_text())
    p, cls = at.read_params(inp, lam)
    tg, a_g, ci, windy = at.flight_goals(st, p, cls, at.SEED)
    tj = json.loads((OUT / "traffic.json").read_text())
    AT0 = np.array(tj["kappa_T"]["s2"]["A_T"])
    T = TrafficField(SIGMAS_T_KM[0])
    cj = json.loads((OUT / "corridor.json").read_text())
    g_med = float(cj["params"]["g_med_per_m"])
    G.update(st=st, p=p, tg=tg, a_g=a_g, AT0=AT0, g_med=g_med)
    W = at.boot_weights(N, at.SEED + 1)
    idx = np.random.default_rng(at.SEED + 5).integers(0, N, (at.N_BOOT, N))
    F3 = af.AxisField(hd.SIGMAS[hd.MAIN])
    Xn, Yn = np.nan_to_num(X), np.nan_to_num(Y)
    phi = F3.at(Xn, Yn)[0]
    phi[np.isnan(X)] = np.nan
    pd_ = gd.Maps(1.0).at(Xn, Yn)
    pd_[np.isnan(X)] = np.nan
    far_d = farthest_km(X, Y, st["x0"], st["y0"])
    data = measures_d(at.all_sums(phi.astype(np.float32), X, Y, n), route_S(F3, X, Y, n), route_S(T, X, Y, n), gd.psi_sums(pd_, n), far_d, W, idx)
    lmean = lambda ls: at.bandof(np.einsum("dn,nk->dk", W, ls)[:, 0] / np.einsum("dn,nk->dk", W, ls)[:, 1])
    data["lrho_mean"] = lmean(lrho_sums(T, X, Y, n))
    gs_d, ok_d = goal_sums(X, Y, n)
    data["goal_cos"] = goal_stats(gs_d, ok_d, st, W)
    data["far_ccdf"] = [float((far_d > d).mean()) for d in CCDF_KM]
    tgt = metric_vector(data)
    print(f"test routes {N}; data targets: S_T {np.round(tgt[:4], 3)} lrho {tgt[4]:.3f} goal cos {tgt[5]:.3f} per class { {k: round(v['value'], 3) for k, v in data['goal_cos'].items()} }", flush=True)
    runs = {}

    def batch(jobs):
        with get_context("fork").Pool(min(workers, len(jobs))) as pool:
            for (label, m, u0, gm), sm, S3, ST, ps, far, ls, gs, sec in pool.imap_unordered(run_job_j, jobs):
                e = measures_d(sm, S3, ST, ps, far, W, idx)
                e["lrho_mean"] = lmean(ls)
                e["goal_cos"] = goal_stats(gs, ok_d, st, W)
                e["far_ccdf"] = [float((far > d).mean()) for d in CCDF_KM]
                e.update(m=m, u0=u0, g=gm, seconds=sec, misfit=float(joint_misfit(metric_vector(e), tgt)))
                key = label if label != "grid" else f"m{m:g}_u{u0:g}_g{gm:g}"
                runs[key] = e
                print(f"{key}: r_n {e['r_n_km']['value'] or float('nan'):.1f} R24/24 {e['R_over_u']['24.0']:.2f} far p90 {e['far_km']['p90']['value']:.1f} misfit {e['misfit']:.0f} ({sec:.0f} s)", flush=True)

    batch([("T", 1.52, 0.0, 1.0), ("corr131", 1.52, 1.3134, 1.0)] + [("grid", m, u, g) for m in M_GRID for u in U_GRID for g in GOAL_GRID])
    V = np.array([[[metric_vector(runs[f"m{m:g}_u{u:g}_g{g:g}"]) for g in GOAL_GRID] for u in U_GRID] for m in M_GRID])
    mf = joint_misfit(V, tgt)
    i, j, k = np.unravel_index(np.argmin(mf), mf.shape)
    mm, uu, gg = np.linspace(M_GRID[0], M_GRID[-1], 31), np.linspace(0, 1, 41), np.linspace(0, 1, 21)  # u0 and g on a log scale
    lu, lg = np.log(U_GRID), np.log(GOAL_GRID)
    pts = np.stack(np.meshgrid(mm, lu[0] + uu * (lu[-1] - lu[0]), lg[0] + gg * (lg[-1] - lg[0]), indexing="ij"), -1).reshape(-1, 3)
    Vi = np.stack([RegularGridInterpolator((M_GRID, lu, lg), V[..., q])(pts) for q in range(6)], 1)
    mfi = joint_misfit(Vi, tgt)
    a = int(np.argmin(mfi))
    opt = (float(pts[a, 0]), float(np.exp(pts[a, 1])), float(np.exp(pts[a, 2])))
    print(f"grid optimum m {M_GRID[i]:g} u0 {U_GRID[j]:g} g {GOAL_GRID[k]:g} misfit {mf[i, j, k]:.1f}; interpolated m {opt[0]:.2f} u0 {opt[1]:.2f} g {opt[2]:.2f} misfit {mfi[a]:.1f}", flush=True)
    batch([("opt", *opt)])
    e = runs["opt"]
    print(f"rerun at the interpolated optimum: misfit {e['misfit']:.1f}; S_T {np.round(e['S_T_bins']['value'], 3)} lrho {e['lrho_mean']['value']:.3f} goal cos {e['goal_cos']['all']['value']:.3f}", flush=True)
    best = ("opt", e) if e["misfit"] <= mf[i, j, k] else ("grid", runs[f"m{M_GRID[i]:g}_u{U_GRID[j]:g}_g{GOAL_GRID[k]:g}"])
    bm, bu, bg = (opt if best[0] == "opt" else (M_GRID[i], U_GRID[j], GOAL_GRID[k]))
    res = {"calibration": f"minimize sum_bins (dS_T / {TOL_S})^2 + (d log rho / {TOL_L})^2 + (d goal cos / {TOL_G})^2 over m x u0 x g (trilinear interpolation, u0 and g on a log scale); targets measured on the test routes with the same estimators",
           "targets": {"S_T_bins": tgt[:4], "lrho": tgt[4], "goal_cos_all": tgt[5]}, "grid": {"m": M_GRID, "u0": U_GRID, "g": GOAL_GRID}, "grid_optimum": {"m": M_GRID[i], "u0": U_GRID[j], "g": GOAL_GRID[k], "misfit": float(mf[i, j, k])},
           "interpolated_optimum": {"m": opt[0], "u0": opt[1], "g": opt[2], "misfit_interpolated": float(mfi[a]), "misfit_rerun": e["misfit"]}, "chosen": {"which": best[0], "m": bm, "u0": bu, "g": bg},
           "params": {"n_test_routes": N, "lam_per_km": lam, "D": p["D"], "g_med_per_m": g_med, "A_T_base": AT0, "ccdf_km": CCDF_KM}, "data_test": data, "runs": runs}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "joint.json").write_text(json.dumps(hd.tolist(res), indent=1))
    cls_ = {f"{lo:g}-{hi:g}": {"speed_range_m_s": [lo, hi], "a_g_base_per_km": p["wind_classes"][f"{lo:g}-{hi:g}"]["a_g"], "a_g_per_km": bg * p["wind_classes"][f"{lo:g}-{hi:g}"]["a_g"], "kappa_g": p["wind_classes"][f"{lo:g}-{hi:g}"]["kappa_g"]}
            for lo, hi in hd.WIND_CLASSES}
    chosen = {"form": "corridor", "note": "joint calibration of step 2d-ter on the test routes (even years); load with guide.heading_step / guide.position_step / guide.walk_drift. Per-flight goals: draw theta_g and a_g as `axis_test.flight_goals` (von Mises around the downwind direction with kappa_g when climbs > 0 and |w| >= 2 m/s, else uniform) and multiply a_g by goal_multiplier.",
              "traffic_field": {"class": "analyses.motion.model.v2.sim.traffic.TrafficField", "sigma_km": SIGMAS_T_KM[0], "folder": str(folder(SIGMAS_T_KM[0]))},
              "P": {"form": "corridor", "A_T": list(AT0 * bm), "u0": bu, "g_med": g_med, "D": p["D"], "lam": lam, "sign": 1.0, "dl_km": gd.DL_KM, "jump_kernel": "pi + U(-30, 30) deg"},
              "lock_multiplier_on_2Dkappa_T": bm, "A_T_base_2Dkappa_T": list(AT0), "u0": bu, "goal_multiplier": bg, "goal_classes": cls_,
              "terrain_F_for_recording": "analyses.motion.model.v2.heading.axis_field.AxisField(3.0)", "misfit": best[1]["misfit"], "joint_json": "out/step2d/joint.json"}
    (OUT / "chosen_heading.json").write_text(json.dumps(hd.tolist(chosen), indent=1))
    print("wrote joint.json and chosen_heading.json", f"{(time.time() - t0) / 60:.1f} min", flush=True)


def figure_joint():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    R = json.loads((OUT / "joint.json").read_text())
    f_ = lambda a: np.array([np.nan if x is None else x for x in a], float)
    ch = R["chosen"]["which"]
    runs = R["runs"]
    opt = runs["opt"] if ch == "opt" else runs[f"m{R['chosen']['m']:g}_u{R['chosen']['u0']:g}_g{R['chosen']['g']:g}"]
    sets = (("data", R["data_test"], "test data", palette.TERRAIN["high"], "-"), ("T", runs["T"], "T (lock)", palette.TERM["topology"], "-"), ("corr", runs["corr131"], "corridor u0 1.31", "#1f8a99", "-"),
            ("opt", opt, f"optimum m {R['chosen']['m']:.2f} u0 {R['chosen']['u0']:.2f} g {R['chosen']['g']:.2f}", "#b0303a", "-"))
    fig, ax = plt.subplots(1, 3, figsize=(figstyle.TEXT_WIDTH_IN, 2.5))
    u = np.array(ip.LAGS6) * ip.STEP_KM
    for k, e, lab, c, ls in sets:
        r = f_(e["r_mean_km"])
        ax[0].plot(r, f_(e["C_r"]["value"]), color=c, ls=ls, lw=1.2, label=lab)
        ax[0].fill_between(r, f_(e["C_r"]["band"][0]), f_(e["C_r"]["band"][1]), color=c, alpha=0.15, lw=0)
        q = e["R_over_u_curve"]
        ax[1].plot(u, f_(q["value"]), color=c, lw=1.2, label=lab)
        ax[2].plot(R["params"]["ccdf_km"], f_(e["far_ccdf"]), color=c, lw=1.2, label=lab)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].axhline(1 / np.e, color=figstyle.GUIDE, lw=0.6)
    ax[0].set_xlabel("ground distance r (km)")
    ax[0].set_ylabel("<cos 2 d phi_n> at r")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("arc length u (km)")
    ax[1].set_ylabel("R(u) / u")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("farthest distance from start (km)")
    ax[2].set_ylabel("share of routes beyond")
    ax[0].legend(frameon=False, fontsize=5, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"d3_joint.{ext}", dpi=150)
    print("figure in", OUT)


# ------------------------------------------------------------------------------------------------------------ figure
def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from analyses.motion import figstyle
    from common import palette

    figstyle.apply(8)
    R = json.loads((OUT / "traffic.json").read_text())
    f_ = lambda a: np.array([np.nan if x is None else x for x in a], float)
    runs = R["runs"]
    cand = {k: v for k, v in runs.items() if k.endswith("matched")}
    dr = R["data_test"]["r_n_km"]["value"]
    best = min(cand, key=lambda k: abs((cand[k]["r_n_km"]["value"] if cand[k]["r_n_km"]["value"] is not None else 99) - dr))
    col = {"data": palette.TERRAIN["high"], "null": "#777777", "A": palette.TERM["topology"], "T": "#b0303a"}
    rn = lambda e: f"{e['r_n_km']['value']:.0f} km" if e["r_n_km"]["value"] is not None else "none"
    fig, ax = plt.subplots(1, 2, figsize=(figstyle.TEXT_WIDTH_IN, 2.6))
    for k, e, ls, lab in (("data", R["data_test"], "-", f"test data, r_n = {rn(R['data_test'])}"), ("null", R["null_test"], ":", f"straight lines, r_n = {rn(R['null_test'])}"),
                          ("A", runs["A"], "-", f"A (terrain lock), r_n = {rn(runs['A'])}"), ("T", runs[best], "-", f"T {best}, r_n = {rn(runs[best])}")):
        r = f_(e["r_mean_km"])
        ax[0].plot(r, f_(e["C_r"]["value"]), color=col[k], ls=ls, lw=1.3, marker="o", ms=2, label=lab)
        ax[0].fill_between(r, f_(e["C_r"]["band"][0]), f_(e["C_r"]["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].axhline(1 / np.e, color=figstyle.GUIDE, lw=0.6)
    ax[0].set_xlabel("ground distance r (km)")
    ax[0].set_ylabel("<cos 2 d phi_n> (3 km field) at r")
    ax[0].legend(frameon=False, fontsize=5, loc="lower left")
    u = np.array(ip.LAGS6) * ip.STEP_KM
    for k, e, lab in (("data", R["data_test"], "test data"), ("A", runs["A"], "A"), ("T", runs[best], f"T {best}")):
        q = e["R_over_u_curve"]
        ax[1].plot(u, f_(q["value"]), color=col[k], lw=1.3, label=lab)
        ax[1].fill_between(u, f_(q["band"][0]), f_(q["band"][1]), color=col[k], alpha=0.2, lw=0)
    ax[1].set_xscale("log")
    ax[1].axhline(1.0, color=figstyle.GUIDE, lw=0.6)
    ax[1].set_xlabel("arc length u (km)")
    ax[1].set_ylabel("R(u) / u, mean chord per arc")
    ax[1].legend(frameon=False, fontsize=5, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"d1_traffic.{ext}", dpi=150)
    print("figure in", OUT, "best", best)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("build", "run", "figure", "corridor", "figure2", "joint", "figure3"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.stage == "build":
        build_fields(a.workers)
    elif a.stage == "run":
        run_traffic(a.workers)
    elif a.stage == "corridor":
        run_corridor(a.workers)
    elif a.stage == "figure2":
        figure_corridor()
    elif a.stage == "joint":
        run_joint(a.workers)
    elif a.stage == "figure3":
        figure_joint()
    else:
        figure()


if __name__ == "__main__":
    main()
