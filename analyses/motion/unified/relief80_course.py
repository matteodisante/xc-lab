"""Course corners of the closed flights and what the 120 deg detector does with them.

A declared closed flight has K scored turn points (triangle and FAI triangle 2, out-and-back 1, quadrilateral 3), chosen after the flight as the points of the
route that maximise the course length (`turnbacks.best_course`, start and end fixed). At each scored turn point the turn angle is measured between the chords of W = 3 km
before and after it (as the detector); a corner with an exterior angle of 60-120 deg is MISSED by the detector (threshold 120 deg), >= 120 deg is a turn-back by the
angle, and the turn-back is DETECTED when one of the route's turn-backs lies within W of the scored point. Shares per declared type and terrain.
Open flights with K >= 1 (1/2/3 points) are included for reference.

    common/memguard.sh 3 uv run python -m analyses.motion.unified.relief80_course [--workers N]
"""

import argparse
import multiprocessing as mp
import numpy as np
import pandas as pd

from analyses.motion.unified import relief80_common as rc
from analyses.motion.unified import turnbacks as tbm

KOF = {"triangle": 2, "triangle FAI": 2, "Aller-Retour": 1, "Quadrilatère": 3, "Dist 1 pt": 1, "Dist 2 pts": 2, "Dist 3 pts": 3}
_STATE = {}


def corners(px, py, K, tb_s, W=tbm.W_M):
    """For the K scored turn points of the route: (abs angle deg, detected) arrays, or None when the course cannot be placed."""
    pts = np.column_stack([px, py])
    idx = tbm.best_course(pts, K)
    if idx is None or len(idx) == 0:
        return None
    s = tbm.arc(px, py)
    ang = np.abs(np.rad2deg(tbm.angles(px, py, W, s)[idx]))
    near = tbm.near_course(tb_s, s, idx, W) if len(tb_s) else np.zeros(0, bool)
    det = np.array([bool(len(tb_s)) and bool((np.abs(tb_s - s[i]) <= W).any()) for i in idx])
    return ang, det


def chunk(f):
    z = np.load(f)
    t = _STATE["table"]
    rows = _STATE["base"][f] + np.arange(len(z["i"]))
    n_c, n_t = z["n_coarse"], z["n_tb"]
    oc, ot = np.r_[0, np.cumsum(n_c)], np.r_[0, np.cumsum(n_t)]
    cx, cy, tbs = z["cx"].astype(float), z["cy"].astype(float), z["tb_s"].astype(float)
    out = []
    for r, i in enumerate(rows):
        typ = t["type"].iat[i]
        K = KOF.get(typ)
        if K is None:
            continue
        a, b = oc[r], oc[r + 1]
        if b - a < K + 2:
            continue
        res = corners(cx[a:b], cy[a:b], K, tbs[ot[r]:ot[r + 1]])
        if res is None:
            continue
        for ang, det in zip(*res):
            out.append((int(i), float(ang) if np.isfinite(ang) else np.nan, bool(det)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    t = rc.load_flights(with_profile90=False)
    files = rc.chunk_files()
    base, o = {}, 0
    for f in files:
        base[f] = o
        o += len(np.load(f)["i"])
    _STATE.update(table=t, base=base)
    with mp.get_context("fork").Pool(a.workers) as pool:
        parts = pool.map(chunk, files, chunksize=4) if a.workers > 1 else [chunk(f) for f in files]
    d = pd.DataFrame([r for p in parts for r in p], columns=["i", "angle", "detected"])
    d["terrain"] = t["profile_80"].to_numpy()[d["i"]]
    d["type"] = t["type"].to_numpy()[d["i"]]
    d["region"] = t["region"].to_numpy()[d["i"]]
    d = d[np.isfinite(d["angle"])]
    d["bin"] = np.where(d["angle"] >= 120, ">=120", np.where(d["angle"] >= 60, "60-120", "<60"))
    res = {"groups": {}}

    def block(x):
        n = len(x)
        return {"n_corners": int(n), "share_ge120": float((x["angle"] >= 120).mean()), "share_60_120": float(((x["angle"] >= 60) & (x["angle"] < 120)).mean()),
                "share_lt60": float((x["angle"] < 60).mean()), "share_detected_within_W": float(x["detected"].mean()),
                "median_angle_deg": float(x["angle"].median()), "hist_10deg": np.histogram(x["angle"], bins=18, range=(0, 180))[0].tolist()}

    for typ in KOF:
        for terr in list(rc.TERRAINS) + ["all"]:
            x = d[(d["type"] == typ) & ((d["terrain"] == terr) | (terr == "all"))]
            if len(x) >= 50:
                res["groups"][f"{terr}/{typ}"] = block(x)
        x = d[(d["type"] == typ) & (d["terrain"] == "high mountains")]
    for terr in list(rc.TERRAINS) + ["all"]:
        x = d[d["type"].isin(rc.CLOSED_TYPES) & ((d["terrain"] == terr) | (terr == "all"))]
        if len(x) >= 50:
            res["groups"][f"{terr}/closed"] = block(x)
    rc.write_json("course", res)
    for k, v in res["groups"].items():
        if k.startswith("high") or k.startswith("all"):
            print(f"{k:34s} n={v['n_corners']:6d} >=120 {v['share_ge120']:.2f} 60-120 {v['share_60_120']:.2f} <60 {v['share_lt60']:.2f} detected {v['share_detected_within_W']:.2f}")


if __name__ == "__main__":
    main()
