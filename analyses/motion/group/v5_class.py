"""Is the ITT group gap a composition effect of the kind of flight? (groups paper, round-2 question on the high-mountain null / negative gap at L = 4000 s.)

The intent-to-treat windows of v4.py (start points every 5 min, labelled G or A by the state at the start point, paired flights, A reweighted on position decile x hour tercile) split by the
OPENING CLASS of the parent flight: rho = landing distance / maximum distance from the take-off, from the departure table (departure_3km.parquet, the classes of the motion paper: open rho > 0.8,
returned rho < 0.2, between). The class is a property of the whole flight, so it is not a pre-treatment variable; the distance from the take-off at the window start is. Writes
out/[freeze/]relief80_groups_v5_class.json, per L and terrain (lowland, low, high):

  shares      share of the G windows and of the A windows (raw, and A reweighted as the headline) in each opening class, G - A (paired flights; bootstrap bands)
  dist_km     median distance from the take-off at the window start (coarse route, km), G, A raw, A reweighted
  gap         G - A of alpha* (flight) within each class and pooled (`pooled`: the headline), A reweighted on position x hour inside the class (compare_alpha of v4.py)
  gap_dist    pooled gap with A reweighted on position x hour x distance-from-take-off-at-start quintile (pre-treatment state: the candidate adjustment)
  gap_class   pooled gap with the opening class added to the weights (sensitivity: the class is an outcome of the flight and may be a mediator)
  turnbacks   turn-backs per 100 km of detectable route, G / A ratio (A reweighted), within each class and pooled (compare_turnbacks of v4.py)
  turnbacks_dist, turnbacks_class   the pooled G / A turn-back ratio with A reweighted on position x hour x distance-from-take-off quintile, and x opening class (same weights as gap_dist,
              gap_class; the class-weighted ratio is the composition-free pooled ratio; `--only-tb` adds just these two keys to an existing JSON)

Bands: those of v4.py (pigeonhole pilot x calendar day, 1000 draws and 95% under XC_FREEZE=1).

    XC_FREEZE=1 XC_ITT4000=1 common/memguard.sh 8 uv run python -m analyses.motion.group.v5_class
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")

import argparse
import json
import time

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.group import itt_windows as itt
from analyses.motion.group import v4
from analyses.motion.paper import departure as dp
from analyses.motion.unified import relief80_common as rc

OUT = v4.HERE / "out" / ("freeze" if fz.FREEZE else "") / "relief80_groups_v5_class.json"
CLASSES = ("open", "between", "returned")  # codes 0, 1, 2 (3 = no class, not expected)
CLASS_EDGES = [0.5, 1.5, 2.5]
BASE = [("pos", v4.DECILES), ("hour", v4.HOUR_BINS)]  # the headline reweighting
DIST_QUINTILES = 5
KEY = "flight"
T_KEY = 1e6  # s, offset of a flight in the concatenated clock of the coarse routes (a flight lasts less)


# --- opening class and distance from the take-off -------------------------------------------------------------------------------------------

def departure_table():
    """departure_3km.parquet: flight_id, row (position in the turn-back cache), t_dep (s since the first cleaned fix), class code 0 open, 1 between, 2 returned, 3 none."""
    d = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep", "opening_class"])
    code = d["opening_class"].map({c: i for i, c in enumerate(CLASSES)}).fillna(3).astype(np.int8)
    return pd.DataFrame({"flight_id": d["flight_id"].to_numpy(np.int64), "t_dep": d["t_dep"].to_numpy(float), "cls": code.to_numpy()}).assign(row=np.arange(len(d)))


def coarse_routes(rows, n_rows):
    """(key, d): the distance d (m, float32) from the take-off (first coarse point) of the coarse route points of the flights `rows` (rows of the turn-back cache, `n_rows` in all),
    on the concatenated clock key = row * T_KEY + t (t = s since the first cleaned fix; increasing)."""
    want = np.zeros(n_rows, bool)
    want[rows] = True
    keys, dist, row0 = [], [], 0
    for f in rc.chunk_files():
        z = np.load(f)
        n = len(z["n_coarse"])
        oc = np.r_[0, np.cumsum(z["n_coarse"])]
        flight = np.repeat(np.arange(row0, row0 + n), z["n_coarse"])
        keep = want[flight]
        cx, cy, ct = (z[k].astype(float) for k in ("cx", "cy", "ct"))
        first = oc[:-1][flight - row0]
        d = np.hypot(cx - cx[first], cy - cy[first])
        keys.append(flight[keep] * T_KEY + ct[keep])
        dist.append(d[keep].astype(np.float32))
        row0 += n
    assert row0 == n_rows
    return np.concatenate(keys), np.concatenate(dist)


def distance_at(route, row, t):
    """Distance (m) from the take-off at time t (s since the first cleaned fix) of the flights `row` (rows of the turn-back cache), linear between the coarse points."""
    key, d = route
    return np.interp(row * T_KEY + t, key, d)


def window_distance(route, dep, fl_id, fl_t_dep_file, flight, start):
    """Distance from the take-off (m) at the start of each window: `flight` and `start` (file clock) per window; `fl_id`, `fl_t_dep_file` the departure time (file clock) of each flight of the
    ITT cache, `dep` the departure table. The cleaned-fix clock of the coarse routes is the file clock minus (t_dep file - t_dep table) of the flight."""
    d = dep.set_index("flight_id")
    off = pd.Series(fl_t_dep_file - d["t_dep"].reindex(fl_id).to_numpy(), index=fl_id)
    return distance_at(route, d["row"].reindex(flight).to_numpy(), start - off.reindex(flight).to_numpy())


def itt_departures():
    """(fl_id, fl_t_dep) of all flights of the ITT cache of v4.itt."""
    ids, t = [], []
    for f in sorted(itt.ITT.glob("chunk_*.npz")):
        z = np.load(f)
        ids.append(z["fl_id"])
        t.append(z["fl_t_dep"])
    return np.concatenate(ids), np.concatenate(t)


# --- weighted pieces --------------------------------------------------------------------------------------------------------------------------

def wmedian_draws(x, cell, D, w_bin=None, bin_=None):
    """Weighted median of x over the windows (cell = flight row, weight D[r, cell] * w_bin[r, bin_]) for every row r of D."""
    order = np.argsort(x, kind="stable")
    xs, cs = x[order], cell[order]
    bs = None if bin_ is None else bin_[order]
    out = np.empty(D.shape[0])
    step = max(1, int(1e7 // max(len(x), 1)))
    for a in range(0, D.shape[0], step):
        w = D[a:a + step][:, cs]
        if w_bin is not None:
            w = w * np.take_along_axis(w_bin[a:a + step], np.broadcast_to(bs, w.shape), 1)
        c = np.cumsum(w, 1)
        out[a:a + step] = xs[np.minimum((c < 0.5 * c[:, -1:]).sum(1), len(xs) - 1)]
    return out


def onehot(code):
    return lambda idx: np.eye(4)[code[idx]]


def composition(U, ri, oi, D, spec):
    """Class shares of the G windows (raw), the A windows (raw) and the A windows reweighted to G on `spec`, with G - A and G - A_w, and the median distance (km) from the take-off, all with bands."""
    cell_r, cell_o = U.cell[ri], U.cell[oi]
    br, bo, nbins, _ = v4.make_bins({k: getattr(U, k)[ri] for k, _ in spec}, {k: getattr(U, k)[oi] for k, _ in spec}, spec)
    w_oth, w_ref, _, _, _ = v4.bin_weights(D, cell_r, br, cell_o, bo, nbins)
    X = onehot(U.cls)
    (Rg,) = v4.weighted_sums(X, ri, cell_r, br, D, (None,))
    Ra, Ra_w = v4.weighted_sums(X, oi, cell_o, bo, D, (None, w_oth))
    share = lambda R: R[:, :3] / R.sum(1, keepdims=True)
    sg, sa, saw = share(Rg), share(Ra), share(Ra_w)
    out = {"shares": {"G": {}, "A": {}, "A_w": {}, "G-A": {}, "G-A_w": {}}, "dist_km": {}}
    for k, c in enumerate(CLASSES):
        out["shares"]["G"][c], out["shares"]["A"][c], out["shares"]["A_w"][c] = v4.q1(sg[:, k]), v4.q1(sa[:, k]), v4.q1(saw[:, k])
        out["shares"]["G-A"][c], out["shares"]["G-A_w"][c] = v4.q1(sg[:, k] - sa[:, k]), v4.q1(sg[:, k] - saw[:, k])
    dg = wmedian_draws(U.dist[ri], cell_r, D) / 1e3
    da = wmedian_draws(U.dist[oi], cell_o, D) / 1e3
    daw = wmedian_draws(U.dist[oi], cell_o, D, w_oth, bo) / 1e3
    out["dist_km"] = {"G": v4.q1(dg), "A": v4.q1(da), "A_w": v4.q1(daw), "G-A": v4.q1(dg - da), "G-A_w": v4.q1(dg - daw)}
    return out


def one_terrain(U, ok, t, D):
    """All the results of one terrain of one L."""
    g, a = v4.itt_masks(U, "q0.1")
    inside = ok & (U.terrain == t)
    ri, oi = v4.paired_idx(U, g & inside, a & inside)
    res = {"counts": {"G_windows": len(ri), "A_windows": len(oi), "flights": len(np.intersect1d(U.flight[ri], U.flight[oi]))}}
    res.update(composition(U, ri, oi, D, BASE))
    res["gap"], res["turnbacks"] = {}, {}
    for name, sel in [("pooled", inside)] + [(c, inside & (U.cls == k)) for k, c in enumerate(CLASSES)]:
        r_i, o_i = v4.paired_idx(U, g & sel, a & sel)
        res["gap"][name], _ = v4.compare_alpha(U, r_i, o_i, D, BASE, U.L)
        res["turnbacks"][name] = v4.compare_turnbacks(U, r_i, o_i, D, BASE)
    res["gap_dist"], _ = v4.compare_alpha(U, ri, oi, D, BASE + [("dist", DIST_QUINTILES)], U.L)
    res["gap_class"], _ = v4.compare_alpha(U, ri, oi, D, BASE + [("cls", CLASS_EDGES)], U.L)
    res.update(adjusted_turnbacks(U, ok, t, D))
    return res


def adjusted_turnbacks(U, ok, t, D):
    """Pooled G / A turn-back ratio of terrain t with A reweighted on position x hour x distance quintile (`turnbacks_dist`) and x opening class (`turnbacks_class`)."""
    g, a = v4.itt_masks(U, "q0.1")
    inside = ok & (U.terrain == t)
    ri, oi = v4.paired_idx(U, g & inside, a & inside)
    return {"turnbacks_dist": v4.compare_turnbacks(U, ri, oi, D, BASE + [("dist", DIST_QUINTILES)]),
            "turnbacks_class": v4.compare_turnbacks(U, ri, oi, D, BASE + [("cls", CLASS_EDGES)])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--L", type=int, nargs="+", default=list(v4.LS_ITT))
    p.add_argument("--only-tb", action="store_true", help="only add turnbacks_dist and turnbacks_class to the existing JSON")
    args = p.parse_args()
    ft = v4.flight_table()
    D = v4.draw_matrix(ft["pilot"].to_numpy(), ft["date"].to_numpy(), flight_id=ft.index.to_numpy())
    terr = v4.piece_terrain()
    dep = departure_table()
    route = coarse_routes(dep.loc[dep["flight_id"].isin(ft.index), "row"].to_numpy(), len(dep))
    fl_id, fl_t = itt_departures()
    cls_of = dep.set_index("flight_id")["cls"]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["params"] = {"n_boot": v4.N_BOOT, "band": f"{fz.LEVEL}% percentile band of the v4 pigeonhole bootstrap", "classes": CLASSES, "class_source": str(dp.TABLE), "freeze": fz.FREEZE,
                     "dist_quintiles": DIST_QUINTILES, "base_reweighting": "position decile x hour tercile", "Ls": args.L, "flights_in_table": len(ft)}
    fz.stamp(res, "relief80, group windows by route class (v5)", departure=None)
    for L in args.L:
        U = v4.read_itt(ft, terr, L)
        U.cls = cls_of.reindex(U.flight).fillna(3).to_numpy(np.int8)
        U.dist = window_distance(route, dep, fl_id, fl_t, U.flight, U.start)
        ok = ~np.isnan(U.hour) & ~np.isnan(U.dist)
        print("ITT", L, U.n, "windows; class codes", np.bincount(U.cls, minlength=4).tolist(), flush=True)
        res.setdefault(str(L), {})
        for t in v4.TERRAINS:
            t0 = time.time()
            if args.only_tb:
                res[str(L)][t].update(adjusted_turnbacks(U, ok, t, D))
            else:
                res[str(L)][t] = one_terrain(U, ok, t, D)
            print(L, t, res[str(L)][t]["counts"], f"{time.time() - t0:.0f} s", flush=True)
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(res))
        del U
    OUT.write_text(json.dumps(res))


if __name__ == "__main__":
    main()
