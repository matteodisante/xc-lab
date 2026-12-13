"""Null test of the plateau of C_0(u): synthetic routes with known memory through the SAME chain as `air_c0.route_vector` (coarse route 500 m, detector 3 km / 120 deg,
`relief80_legs.cut_route` at the departure s = 0, `flight_vector`, sums over routes, `decomp_summary`). Question: does C_0 (pairs with no turn-back between them)
decay like the true exp(-u / l), or does the conditioning alone make a plateau like the measured air curves?

Sets (3000 routes each, fixed seed): correlated random walk, speed 10 m/s, a point every 100 m, heading Brownian so that the true C(u) = exp(-u / l), l = 5, 10, 20, 40 km;
and "l20+rev": l = 20 km plus reversals after exponential legs of mean 60 km, angle uniform in [120, 180] deg with a random sign. Route length uniform in [60, 200] km.
Output out/c0_null.json and out/c0_null.png (with the measured air C_0 of lowland and high mountains from out/freeze/air_c0.json).

    common/memguard.sh 4 python -m analyses.motion.model.c0_null [--n 3000] [--workers 4]
"""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from analyses.motion.model import noturn_memory as nm
from analyses.motion.unified import relief80_legs as rl
from analyses.motion.unified import turnbacks as tb

HERE = Path(__file__).parent
OUT = HERE / "out"
STEP_M, SPEED = 100.0, 10.0
L_RANGE_KM = (60.0, 200.0)
SEED = 20261213
SETS = {"l5": (5e3, None), "l10": (10e3, None), "l20": (20e3, None), "l40": (40e3, None), "l20+rev": (20e3, 60e3)}
KM_AT = (3, 10, 30, 60, 100)
CHUNK = 50


def walk(rng, length_m, ell_m, leg_m=None):
    """x, y (m) of a correlated random walk: a point every STEP_M, heading Brownian with variance 2 STEP_M / ell per step (true C(u) = exp(-u / ell));
    when leg_m is given, reversals of uniform size 120-180 deg and random sign after exponential legs of mean leg_m."""
    n = int(length_m // STEP_M)
    dth = rng.normal(0.0, np.sqrt(2 * STEP_M / ell_m), n)
    if leg_m is not None:
        pos, k = np.cumsum(rng.exponential(leg_m, 4 + int(3 * length_m / leg_m))), 0
        idx = (pos // STEP_M).astype(int)
        idx = idx[idx < n]
        dth[idx] += rng.choice([-1, 1], len(idx)) * np.deg2rad(rng.uniform(120, 180, len(idx)))
    th = rng.uniform(0, 2 * np.pi) + np.cumsum(dth)
    return np.r_[0.0, np.cumsum(STEP_M * np.cos(th))], np.r_[0.0, np.cumsum(STEP_M * np.sin(th))]


def route_vector(x, y):
    """Same chain as air_c0.route_vector with the departure at s = 0: (flight_vector or None, route length m, number of turn-backs)."""
    t = np.arange(len(x)) * STEP_M / SPEED
    k = tb.coarse(t, x, y)
    px, py = x[k], y[k]
    s = tb.arc(px, py)
    s_tb, ang, _ = tb.turnbacks(px, py)
    cut = rl.cut_route(s, px, py, s_tb, ang, 0.0)
    if cut is None:
        return None, 0.0, 0
    v = rl.flight_vector(*cut)
    return v, float(cut[0][-1]), len(cut[3])


def chunk(a):
    name, i0, i1, seed = a
    ell, leg = SETS[name]
    rng = np.random.default_rng([seed, i0])
    tot, length, ntb, n = np.zeros(rl.NFEAT), 0.0, 0, 0
    for _ in range(i0, i1):
        L = rng.uniform(*L_RANGE_KM) * 1e3
        v, ln, nt = route_vector(*walk(rng, L, ell, leg))
        if v is not None:
            tot += v
            length += ln
            ntb += nt
            n += 1
    return name, tot, length, ntb, n


def summarize(tot, length, ntb):
    rl._STATE["minf"] = nm.MIN_FLIGHTS
    d = rl.decomp_summary(np.vstack([tot, tot, tot]), True)
    u = np.array(d["u_m"])
    cur = {k: d["curves"][k]["value"] for k in ("C_0", "C_all", "p_0")}
    at = {k: {str(km): (float(np.interp(km * 1e3, u, v)) if km * 1e3 <= u[-1] else None) for km in KM_AT} for k, v in cur.items()}
    return {"u_m": u.tolist(), **cur, "at_km": at, "turnbacks_per_100km": ntb / (length / 1e5), "last_lag_km": float(u[-1] / 1e3)}


def run(n, workers):
    jobs = [(name, i, min(i + CHUNK, n), SEED + 1000 * j) for j, name in enumerate(SETS) for i in range(0, n, CHUNK)]
    acc = {name: [np.zeros(rl.NFEAT), 0.0, 0, 0] for name in SETS}
    with get_context("fork").Pool(workers) as pool:
        for name, tot, length, ntb, m in pool.imap_unordered(chunk, jobs):
            a = acc[name]
            a[0] += tot
            a[1] += length
            a[2] += ntb
            a[3] += m
    res = {"params": {"n_routes": n, "seed": SEED, "step_m": STEP_M, "speed_m_s": SPEED, "length_km": L_RANGE_KM, "min_flights": nm.MIN_FLIGHTS,
                      "reversal": "exponential legs mean 60 km, angle uniform 120-180 deg, random sign"}, "sets": {}}
    for name, (ell, leg) in SETS.items():
        tot, length, ntb, m = acc[name]
        r = summarize(tot, length, ntb)
        r.update(ell_km=ell / 1e3, routes=m, true_exp={str(km): float(np.exp(-km * 1e3 / ell)) for km in KM_AT})
        res["sets"][name] = r
    return res


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meas = json.loads((OUT / "freeze" / "air_c0.json").read_text())["cells"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    cols = {"l5": "#1f77b4", "l10": "#2ca02c", "l20": "#d62728", "l40": "#9467bd", "l20+rev": "#e377c2"}
    uu = np.linspace(0, 150, 200)
    for name, r in res["sets"].items():
        u = np.array(r["u_m"]) / 1e3
        ax.plot(u, r["C_0"], color=cols[name], lw=1.8, ls="-" if name != "l20+rev" else "-.", label=f"C$_0$ synthetic, {name}")
        if name != "l20+rev":
            ax.plot(uu, np.exp(-uu / r["ell_km"]), color=cols[name], lw=0.8, ls="--")
    for key, c, lab in (("lowland|open|a", "k", "measured air C$_0$, lowland"), ("high mountains|open|a", "0.55", "measured air C$_0$, high mountains")):
        m = meas[key]
        ax.plot(np.array(m["u_m"]) / 1e3, m["C_0"], "o", color=c, ms=4, label=lab)
    ax.plot([], [], "k--", lw=0.8, label="true exp(-u/$\\ell$), same colour")
    ax.axhline(0, color="0.8", lw=0.6)
    ax.set_xlim(0, 150)
    ax.set_ylim(-0.2, 1)
    ax.set_xlabel("u (km)")
    ax.set_ylabel("C$_0$(u)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    res = run(a.n, a.workers)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "c0_null.json").write_text(json.dumps(res, indent=1))
    plot(res, OUT / "c0_null.png")
    for name, r in res["sets"].items():
        print(name, r["routes"], "tb/100km", round(r["turnbacks_per_100km"], 2), "C0", r["at_km"]["C_0"], "p0", r["at_km"]["p_0"])


if __name__ == "__main__":
    main()
