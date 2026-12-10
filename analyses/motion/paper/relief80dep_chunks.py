"""The turn-back cache of the relief80 population with every route cut at its departure (first exit beyond 3 km from the first fix), and the per-flight features of the cut routes.

Cut chunks (CUT_CHUNKS = relief80_extra/chunks_dep3km/chunk_*.npz): same files, keys and flight order as the chunks of the uncut cache (`rc.chunk_files()`), but the coarse route of
a flight starts at its departure point (interpolated at s_dep, arc restarting at 0, `ct` and `lx`, `ly` interpolated the same way, `ct` keeps the clock of the uncut flight, so the
first point is at t_dep) and only the turn-backs at or after s_dep are kept (positions shifted by s_dep). A flight without a departure keeps its row with n_coarse = 0 and n_tb = 0.
L_c, chord, duration are those of the cut route. The come-back and thermal-reuse modules run on these files through `use_cut_cache()`.

Features of the cut routes (FEATURES = relief80_extra/features_dep3km.parquet): per flight, n_tb, L_c, chord, and cn_<u>, cc_<u> (tangent sums at the lag u km, u in 10, 30) as
extra_features.py on the cut route, for the same-pilots analysis.

    common/memguard.sh 1 uv run python -m analyses.motion.paper.relief80dep_chunks [--features]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.motion.paper import departure as dp
from analyses.motion.paper import extra_features as ef
from analyses.motion.unified import relief80_common as rc

EXTRA = Path("/Volumes/SSD_DATA/xc-lab/motion/relief80_extra")
CUT_CHUNKS = EXTRA / "chunks_dep3km"
FEATURES = EXTRA / "features_dep3km.parquet"
LAGS_KM = (10, 30)


def cut_arrays(s_dep, cs, arrays, tb_s, tb_ang):
    """The route after arc position s_dep: ([cs'] + cut arrays, tb_s', tb_ang') with cs' restarting at 0 and the first point interpolated at s_dep (as
    relief80_legs.cut_route); None when s_dep is NaN or fewer than two points are left. `arrays`: arrays sampled at the coarse points (cx, cy, ct, lx, ly)."""
    if np.isnan(s_dep):
        return None
    i = int(np.searchsorted(cs, s_dep, side="right"))
    if i >= len(cs):
        return None
    f = (s_dep - cs[i - 1]) / (cs[i] - cs[i - 1]) if i > 0 else 0.0
    out = [np.r_[0.0, cs[i:] - s_dep]]
    for a in arrays:
        out.append(np.r_[a[i - 1] + f * (a[i] - a[i - 1]) if i > 0 else a[0], a[i:]])
    keep = tb_s >= s_dep
    return out, tb_s[keep] - s_dep, tb_ang[keep]


def cut_chunk(z, s_dep_rows):
    """Dict of the arrays of a cut chunk, from the npz `z` of the uncut chunk and the arc position of the departure of its flights (NaN: none)."""
    n = len(z["i"])
    oc, ot = np.r_[0, np.cumsum(z["n_coarse"])], np.r_[0, np.cumsum(z["n_tb"])]
    cs, tbs, tba = z["cs"].astype(float), z["tb_s"].astype(float), z["tb_ang"].astype(float)
    arrs = {k: z[k].astype(float) for k in ("cx", "cy", "ct", "lx", "ly")}
    tb_flight = z["tb_flight"]
    cols = {k: [] for k in ("cs", "cx", "cy", "ct", "lx", "ly", "tb_s", "tb_ang", "tb_flight")}
    n_coarse, n_tb, L_c, chord, duration = [], [], np.zeros(n), np.zeros(n), np.zeros(n)
    for r in range(n):
        a, b, c, e = oc[r], oc[r + 1], ot[r], ot[r + 1]
        got = cut_arrays(s_dep_rows[r], cs[a:b], [arrs[k][a:b] for k in ("cx", "cy", "ct", "lx", "ly")], tbs[c:e], tba[c:e])
        if got is None:
            n_coarse.append(0), n_tb.append(0)
            continue
        (ccs, cx, cy, ct, lx, ly), ts, ta = got
        for k, v in zip(("cs", "cx", "cy", "ct", "lx", "ly", "tb_s", "tb_ang", "tb_flight"), (ccs, cx, cy, ct, lx, ly, ts, ta, np.full(len(ts), r))):
            cols[k].append(v)
        n_coarse.append(len(ccs)), n_tb.append(len(ts))
        L_c[r], chord[r], duration[r] = ccs[-1], np.hypot(cx[-1] - cx[0], cy[-1] - cy[0]), ct[-1] - ct[0]
    cat = lambda k, dt: np.concatenate(cols[k]).astype(dt) if cols[k] else np.zeros(0, dt)
    return dict(i=z["i"], L_c=L_c, chord=chord, duration=duration, n_coarse=np.array(n_coarse), n_tb=np.array(n_tb), cs=cat("cs", np.float32), cx=cat("cx", np.float32),
                cy=cat("cy", np.float32), ct=cat("ct", np.float32), tb_s=cat("tb_s", np.float32), tb_ang=cat("tb_ang", np.float32), tb_flight=cat("tb_flight", np.int32),
                lx=cat("lx", np.float64), ly=cat("ly", np.float64))


def build_chunks():
    CUT_CHUNKS.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep"])
    fl = rc.load_flights(with_profile90=False)
    assert (t["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    sdep = t["s_dep"].to_numpy(float)
    i0, t0 = 0, time.time()
    for f in rc.chunk_files():
        z = np.load(f)
        n = len(z["i"])
        out = CUT_CHUNKS / Path(f).name
        if not out.exists():
            tmp = out.with_name("tmp_" + out.name)
            np.savez(tmp, **cut_chunk(z, sdep[i0:i0 + n]))
            tmp.rename(out)
        i0 += n
    assert i0 == len(fl)
    (CUT_CHUNKS / "PARAMETERS.md").write_text(
        "# chunks_dep3km\n\nWritten by `analyses/motion/paper/relief80dep_chunks.py` (" + time.strftime("%Y-%m-%d") + f"): the chunks of `{rc.CACHE}` (same names, flights, keys) with every coarse route cut at its\n"
        f"departure (`{dp.TABLE.name}`: first exit beyond 3 km from the first fix, arc position s_dep): the route starts at the interpolated point at s_dep, arc restarting at 0, `ct` keeps the clock of\n"
        "the uncut flight, turn-backs at or after s_dep kept (positions shifted). A flight without a departure has n_coarse = 0 and n_tb = 0. L_c, chord, duration are those of the cut route.\n")
    print(f"{i0} flights, {time.time() - t0:.0f} s -> {CUT_CHUNKS}", flush=True)


def build_features():
    """FEATURES: flight_id, n_tb, L_c, chord, cn_u, cc_u (u in LAGS_KM) of the cut routes (rows of flights without departure: L_c = 0, no pairs)."""
    rows, ids = [], rc.load_flights(with_profile90=False)["flight_id"].to_numpy()
    ks = [int(u * 1e3 // ef.H_M) for u in LAGS_KM]
    for f in sorted(CUT_CHUNKS.glob("chunk_*.npz")):
        z = np.load(f)
        oc = np.r_[0, np.cumsum(z["n_coarse"])]
        cx, cy = z["cx"].astype(float), z["cy"].astype(float)
        for r in range(len(z["i"])):
            a, b = oc[r], oc[r + 1]
            v = np.zeros(2 * len(ks))
            if b - a >= 2 and z["L_c"][r] >= 2 * ef.H_M:
                num, cnt = ef.tangent_sums(cx[a:b] - cx[a], cy[a:b] - cy[a], ks=ks)
                v = np.r_[num, cnt]
            rows.append(v)
    v = np.array(rows)
    chunks = [np.load(f) for f in sorted(CUT_CHUNKS.glob("chunk_*.npz"))]
    df = pd.DataFrame({"flight_id": ids, **{k: np.concatenate([c[k] for c in chunks]) for k in ("n_tb", "L_c", "chord")}})
    for j, u in enumerate(LAGS_KM):
        df[f"cn_{u}"], df[f"cc_{u}"] = v[:, j], v[:, len(ks) + j]
    df.to_parquet(FEATURES)
    print(len(df), "flights ->", FEATURES, flush=True)


def use_cut_cache():
    """Make the come-back and thermal-reuse modules (and relief80_common) read the cut chunks: rc.chunk_files() lists CUT_CHUNKS."""
    rc.chunk_files = lambda: sorted(str(p) for p in CUT_CHUNKS.glob("chunk_*.npz"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", action="store_true")
    a = ap.parse_args()
    build_chunks()
    if a.features:
        build_features()
