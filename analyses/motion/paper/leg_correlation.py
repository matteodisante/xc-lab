"""Are the legs on either side of a turn-back independent? Correlation of consecutive leg lengths, reversal angle, and the diffusion length of an endless flight they predict.

Why: the motion paper says a flight kept going for ever would diffuse because turn-backs are uncorrelated reversals. Along the axis of motion that holds only if consecutive leg
lengths are independent with non-zero variance (I_inf = Var(L) / (2 E[L])); equal legs, or a way back as long as the way out (homing, a corridor), would confine.

Legs = arc length of the coarse route between consecutive turn-backs (W = 3 km, 120 deg), flights from the departure (s_dep, 3 km from the take-off) to the landing, per terrain x
opening class (rho < 0.2 returned, > 0.8 open, between; all). With n turn-backs after the departure a flight has n + 1 legs: the way out (departure -> first turn-back, cut at the
departure), n - 1 complete legs (both ends turn-backs), and the last leg (last turn-back -> landing, cut by the landing: censored, its length is a lower bound). Pairs of legs:
  complete      (leg k, leg k+1), both complete: the test of independence
  out_back      (way out, next leg) of flights with >= 2 turn-backs: the next leg is complete
  out_back_cens (way out, last leg) of flights with exactly 1 turn-back: the way back ends at the landing (censored)
  last_cens     (last complete leg, last leg) of flights with >= 2 turn-backs (censored)
  lag2, lag3    (leg k, leg k+2), (leg k, leg k+3), all complete: a correlation as large at every lag is a scale of the flight (heterogeneity), not a memory of the previous leg
Per pair set: Spearman and Pearson correlation of L_k, L_k+1 and Pearson of log L, median and IQR of the ratio L_k+1 / L_k. A flight weighs a_pilot * b_day in every draw (two-way
pigeonhole bootstrap, relief80_common.TwoWay): all the pairs of a flight carry its weight; Spearman = Pearson of the weighted mid-ranks.

Reversal: the signed heading change theta at each turn-back after the departure (|theta| in 120-180 deg), its mean cos (C1 of a route made of straight legs, as C1 = <cos theta>),
mean sin, and a histogram.

Prediction (route of straight legs, legs independent of each other and of the angles, theta_k i.i.d.): heading phi_k+1 = phi_k + theta_k, step vectors L_k e^(i phi_k), so with
z = E[e^(i theta)] (mean cos + i mean sin) and E[L_j L_k] = E[L]^2 for j != k, the mean square displacement after n legs is
    MSD_n = n E[L^2] + 2 E[L]^2 sum_(m=1..n-1) (n - m) Re(z^m)  ~  n (E[L^2] + 2 E[L]^2 Re(z / (1 - z)))        (n large; |z| < 1)
and with s = n E[L] the route length, MSD = 2 I s, so
    I_inf = (E[L^2] + 2 E[L]^2 Re(z / (1 - z))) / (2 E[L]) = Var(L) / (2 E[L]) + E[L] (1 + c) / (2 (1 - c))        (z = c real: symmetric angles)
which is the 1-D axis value Var(L) / (2 E[L]) for exact reversals (c = -1; the second term is the cost of the angle off 180 deg, 0 at c = -1). E[L], Var(L): complete legs, pooled
over flights (a flight weighs a_p b_d); the legs cut by the departure or the landing are not in them (but the long legs are the ones the landing cuts: E[L] is a little low).

    XC_FREEZE=1 MOTION_POPULATION=relief80 MOTION_DEPARTURE=dep3km common/memguard.sh 2 uv run python -m analyses.motion.paper.leg_correlation
"""

import os

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import argparse
import json
import time

import numpy as np
import pandas as pd

from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dp
from analyses.motion.paper import opening
from analyses.motion.unified import relief80_common as rc

OUT = fz.out("relief80dep_leg_correlation.json")
N_BOOT = fz.nboot(200)
PAIRS = ("complete", "out_back", "out_back_cens", "last_cens", "lag2", "lag3")
CLASSES = ("all",) + opening.CLASSES
REVERSAL_EDGES = np.arange(120.0, 181.0, 10.0)  # deg
SIGNED_EDGES = np.arange(120.0, 241.0, 10.0)  # deg, the signed turn mod 360: < 180 a left turn, > 180 a right turn (angles positive to the left)
STATS = ("pearson", "spearman", "pearson_log", "ratio_median", "ratio_q25", "ratio_q75")
MIN_PAIRS = 30


# --- legs and pairs of a set of flights -------------------------------------------------------------------------------------------------

def build(flight, tb_s, tb_ang, s_dep, L):
    """Legs and pairs of the flights from the departure on.

    flight, tb_s (m), tb_ang (rad, signed) of every turn-back (any order); s_dep (m, NaN: no departure, the flight is left out) and L (m, route length) per flight (row = flight index).
    Returns {"pairs": {name: (x, y, flight)}, "legs": (L_k, flight) of the complete legs, "angles": (theta, flight) of the turn-backs after the departure}; only legs > 0."""
    flight = np.asarray(flight, np.int64)
    s_dep, L = np.asarray(s_dep, float), np.asarray(L, float)
    pos = np.asarray(tb_s, float) - s_dep[flight]
    keep = pos >= 0  # NaN s_dep: False
    f, pos, ang = flight[keep], pos[keep], np.asarray(tb_ang, float)[keep]
    o = np.lexsort((pos, f))
    f, pos, ang = f[o], pos[o], ang[o]
    n = len(f)
    idx = np.arange(n)
    first = np.r_[True, f[1:] != f[:-1]] if n else np.zeros(0, bool)
    last = np.r_[f[1:] != f[:-1], True] if n else np.zeros(0, bool)
    k = idx - np.maximum.accumulate(np.where(first, idx, 0)) if n else idx  # 0 for the first turn-back of a flight
    leg = pos - np.where(first, 0.0, np.r_[0.0, pos[:-1]])  # the leg that ends at this turn-back (k = 0: the way out)
    final = (L[f] - s_dep[f] - pos)  # the leg after this turn-back to the landing (used at the last one)
    same = np.r_[f[1:] == f[:-1], False] if n else np.zeros(0, bool)  # the next turn-back is of the same flight
    nxt = np.r_[leg[1:], 0.0] if n else leg

    def ahead(a, m, fill):
        """a shifted by m places (the value m turn-backs later; `fill` past the end)."""
        out = np.full(n, fill, dtype=a.dtype)
        out[: max(n - m, 0)] = a[m:]
        return out

    def pair(mask, x, y):
        ok = mask & (x > 0) & (y > 0)
        return x[ok], y[ok], f[ok]

    pairs = {"complete": pair(same & (k >= 1), leg, nxt),
             "out_back": pair(same & (k == 0), leg, nxt),
             "out_back_cens": pair(last & (k == 0), leg, final),
             "last_cens": pair(last & (k >= 1), leg, final)}
    for m in (2, 3):  # lag m among the complete legs: a correlation that is the same at every lag is a scale of the flight, not a memory of the previous leg
        pairs[f"lag{m}"] = pair((f == ahead(f, m, -1)) & (k >= 1), leg, ahead(leg, m, 0.0))
    comp = (k >= 1) & (leg > 0)
    return {"pairs": pairs, "legs": (leg[comp], f[comp]), "angles": (ang, f)}


def weighted_ranks(order, w):
    """Weighted mid-ranks in [0, 1] of the values sorted by `order`, weights w (in the order of the values)."""
    cw = np.cumsum(w[order])
    r = np.empty(len(w))
    r[order] = (cw - w[order] / 2) / cw[-1]
    return r


def wcorr(x, y, w):
    """Weighted Pearson correlation."""
    sw = w.sum()
    mx, my = (w @ x) / sw, (w @ y) / sw
    vx, vy = (w @ (x - mx) ** 2) / sw, (w @ (y - my) ** 2) / sw
    return float((w @ ((x - mx) * (y - my))) / sw / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else np.nan


def wquantiles(sorted_v, cw, qs):
    """Weighted quantiles of values sorted ascending with cumulative weights cw."""
    return [float(sorted_v[min(np.searchsorted(cw, q * cw[-1]), len(cw) - 1)]) for q in qs]


class PairSet:
    """The pairs (x, y) of one pair type in one cell, with the order statistics prepared once, so that each bootstrap draw costs a few passes."""

    def __init__(self, x, y, flight):
        self.x, self.y, self.f = x, y, flight
        self.lx, self.ly = np.log(x), np.log(y)
        self.ox, self.oy = np.argsort(x), np.argsort(y)
        self.ratio = y / x
        self.orat = np.argsort(self.ratio)
        self.sr = self.ratio[self.orat]

    def stats(self, wf):
        """[pearson, spearman, pearson of logs, median, q25, q75 of y / x] with the flight weights wf (array over flights)."""
        w = wf[self.f]
        if w.sum() <= 0:
            return np.full(len(STATS), np.nan)
        sp = wcorr(weighted_ranks(self.ox, w), weighted_ranks(self.oy, w), w)
        q = wquantiles(self.sr, np.cumsum(w[self.orat]), (0.5, 0.25, 0.75))
        return np.array([wcorr(self.x, self.y, w), sp, wcorr(self.lx, self.ly, w), *q])


def memory_factor(rhos):
    """Factor of Var(L) from the correlation of the legs at lags 1, 2, 3 (Pearson of the lengths): the displacement of a reversing walk is sum (-1)^k L_k, whose variance per leg is
    Var(L) (1 + 2 sum_m (-1)^m rho_m) (sum truncated at lag 3); 0 for exactly equal legs (all rho = 1: it is the Abel sum, the walk is confined)."""
    return 1 + 2 * sum((-1) ** m * r for m, r in enumerate(rhos, 1))


def ipred(m1, m2, z):
    """(I_axis, I_inf): Var(L) / (2 E[L]) and the 2-D value for straight legs with i.i.d. reversal angles of mean e^(i theta) = z, from E[L] = m1, E[L^2] = m2 (see the docstring)."""
    z = complex(z)
    return (m2 - m1 ** 2) / (2 * m1), (m2 + 2 * m1 ** 2 * (z / (1 - z)).real) / (2 * m1)


class Cell:
    """The legs, pairs and turn-back angles of the flights of one cell."""

    def __init__(self, data, mask):
        self.flights = mask
        self.pairs = {}
        for name, (x, y, f) in data["pairs"].items():
            m = mask[f]
            if m.sum() >= MIN_PAIRS:
                self.pairs[name] = PairSet(x[m], y[m], f[m])
        leg, f = data["legs"]
        self.leg, self.lf = leg[mask[f]], f[mask[f]]
        ang, fa = data["angles"]
        self.ang, self.af = ang[mask[fa]], fa[mask[fa]]
        self.abs_deg = np.degrees(np.abs(self.ang))
        self.mod_deg = np.mod(np.degrees(self.ang), 360.0)

    def draw(self, wf):
        """All the statistics of the cell for the flight weights wf: {name: float or array}."""
        out = {"n_eff_flights": float(wf[self.flights].sum())}
        for name, ps in self.pairs.items():
            out[f"pairs/{name}"] = ps.stats(wf)
        w = wf[self.lf]
        if w.sum() > 0:
            m1, m2 = (w @ self.leg) / w.sum(), (w @ self.leg ** 2) / w.sum()
            out.update({"E_L_km": m1 / 1e3, "sd_L_km": np.sqrt(m2 - m1 ** 2) / 1e3, "cv_L": np.sqrt(m2 - m1 ** 2) / m1})
        wa = wf[self.af]
        if wa.sum() > 0:
            c, s = (wa @ np.cos(self.ang)) / wa.sum(), (wa @ np.sin(self.ang)) / wa.sum()
            out.update({"mean_cos": c, "mean_sin": s, "mean_abs_deg": (wa @ self.abs_deg) / wa.sum(),
                        "hist": np.array([(wa * ((self.abs_deg >= a) & (self.abs_deg < b + (b == 180))) ).sum() for a, b in zip(REVERSAL_EDGES[:-1], REVERSAL_EDGES[1:])]) / wa.sum(),
                        "hist_signed": np.histogram(self.mod_deg, bins=SIGNED_EDGES, weights=wa)[0] / wa.sum()})
            if w.sum() > 0:
                out["I_axis_km"], out["I_inf_2d_km"] = (v / 1e3 for v in ipred(m1, m2, c + 1j * s))
                rhos = [out.get(f"pairs/{n}", [np.nan])[0] for n in ("complete", "lag2", "lag3")]
                if np.isfinite(rhos).all():
                    out["memory_factor"] = memory_factor(rhos)
                    out["I_axis_memory_km"] = max(out["memory_factor"], 0.0) * out["I_axis_km"]
        return out


# --- bootstrap and JSON ------------------------------------------------------------------------------------------------------------------

def vb(draws, key, i=None):
    """{value, band}: draw 0 is the data, the others the bootstrap."""
    v = np.array([d[key] if i is None else d[key][i] for d in draws if key in d], float)
    if len(v) != len(draws):
        return None
    return {"value": float(v[0]), "band": fz.lo_hi(v[1:])}


def summarize(cell, draws, n_flights):
    d0 = draws[0]
    res = {"n_flights": int(n_flights), "n_turnbacks": int(len(cell.ang)), "n_complete_legs": int(len(cell.leg)), "pairs": {}}
    for name, ps in cell.pairs.items():
        res["pairs"][name] = {"n_pairs": int(len(ps.x)), "n_flights": int(len(np.unique(ps.f))),
                              **{s: vb(draws, f"pairs/{name}", i) for i, s in enumerate(STATS)}}
    if "E_L_km" in d0:
        res["legs"] = {k: vb(draws, k) for k in ("E_L_km", "sd_L_km", "cv_L")}
    if "mean_cos" in d0:
        h = np.array([d["hist"] for d in draws])
        res["reversal"] = {"mean_cos": vb(draws, "mean_cos"), "mean_sin": vb(draws, "mean_sin"), "mean_abs_deg": vb(draws, "mean_abs_deg"),
                           "hist_edges_deg": REVERSAL_EDGES.tolist(), "hist_share": h[0].tolist(), "hist_band": fz.lo_hi(h[1:], axis=0)}
        hs = np.array([d["hist_signed"] for d in draws])
        res["reversal"].update({"signed_edges_deg": SIGNED_EDGES.tolist(), "signed_convention": "signed turn mod 360: < 180 left, > 180 right",
                                "signed_share": hs[0].tolist(), "signed_band": fz.lo_hi(hs[1:], axis=0)})
    if "I_axis_km" in d0:
        res["prediction"] = {"I_axis_km": vb(draws, "I_axis_km"), "I_inf_2d_km": vb(draws, "I_inf_2d_km"), "memory_factor": vb(draws, "memory_factor"), "I_axis_memory_km": vb(draws, "I_axis_memory_km"),
                             "formula": "I_inf = (E[L^2] + 2 E[L]^2 Re(z/(1-z))) / (2 E[L]), z = E exp(i theta); I_axis = Var(L) / (2 E[L]); I_axis_memory = I_axis * max(0, 1 + 2 sum_(m=1..3) (-1)^m rho_m), rho_m = Pearson of legs at lag m"}
    return res


def cells_of(table):
    """{key: boolean mask over the flights}: terrain x class (all, open, between, returned), flights with a departure only."""
    dep = table["s_dep"].notna().to_numpy()
    out = {}
    for t in opening.TERRAINS:
        for cl in CLASSES:
            out[f"{t}/{cl}"] = dep & (table["profile_80"] == t).to_numpy() & ((table["opening_class"] == cl).to_numpy() if cl != "all" else True)
    return out


def compute(table, tb, n_boot):
    data = build(tb["flight"].to_numpy(), tb["s"].to_numpy(), tb["ang"].to_numpy(), table["s_dep"].to_numpy(float), table["L_c"].to_numpy(float))
    cells = {k: Cell(data, m) for k, m in cells_of(table).items()}
    tw = rc.TwoWay(table, n_boot=n_boot, seed=rc.SEED)
    draws = {k: [] for k in cells}
    for b in range(-1, n_boot):
        wf = np.ones(len(table)) if b < 0 else tw.w(b)
        for k, c in cells.items():
            draws[k].append(c.draw(wf))
    masks = cells_of(table)
    return {k: summarize(c, draws[k], masks[k].sum()) for k, c in cells.items() if len(c.leg) >= MIN_PAIRS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", type=int, default=0, help="fewer draws for a quick look (the JSON is not written)")
    a = ap.parse_args()
    t0 = time.time()
    fl = rc.load_flights(with_profile90=False)
    dep = pd.read_parquet(dp.TABLE, columns=["flight_id", "s_dep"])
    op = pd.read_parquet(opening.TABLE, columns=["flight_id", "opening_class"])
    assert (dep["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all() and (op["flight_id"].to_numpy() == fl["flight_id"].to_numpy()).all()
    table = fl[["flight_id", "profile_80", "pilot", "date", "L_c"]].copy()
    table["s_dep"], table["opening_class"] = dep["s_dep"].to_numpy(), op["opening_class"].to_numpy()
    tb = rc.load_turnbacks(len(fl))
    res = {"cells": compute(table, tb, a.draws or N_BOOT)}
    res["params"] = {"bootstrap": "two-way pigeonhole, pilots x days; a flight weighs a_pilot * b_day for all its pairs", "seed": rc.SEED, "classes": {"returned": f"rho < {opening.LOW}", "open": f"rho > {opening.HIGH}", "between": "otherwise"},
                     "turnbacks": "W = 3 km, 120 deg, at or after the departure; legs = route arc lengths", "pairs": {
                         "complete": "(leg k, leg k+1), both complete", "out_back": "(way out, next leg), flights with >= 2 turn-backs", "out_back_cens": "(way out, last leg to the landing), flights with exactly 1 turn-back: censored",
                         "last_cens": "(last complete leg, last leg to the landing), flights with >= 2 turn-backs: censored", "lag2": "(leg k, leg k+2), complete legs", "lag3": "(leg k, leg k+3), complete legs"}}
    fz.stamp(res, "relief80, routes after the departure cut (dep3km)", n_boot=a.draws or N_BOOT)
    for k, c in res["cells"].items():
        p = c["pairs"].get("complete")
        r = c.get("prediction")
        print(f"{k:28s} flights {c['n_flights']:6d} legs {c['n_complete_legs']:6d}"
              + (f" | complete rho_S {p['spearman']['value']:+.3f} {p['spearman']['band']} pearson_log {p['pearson_log']['value']:+.3f}" if p else "")
              + (f" | cos {c['reversal']['mean_cos']['value']:+.3f} | I_axis {r['I_axis_km']['value']:.1f} I_2d {r['I_inf_2d_km']['value']:.1f} km" if r else ""), flush=True)
    if not a.draws:
        OUT.write_text(json.dumps(res, indent=1))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
