"""Where does the air-frame route turn, and how do breaks and glides point relative to the previous glide and to the wind? Data only (the model B contrast on the same flights is added where cheap).

Population: open flights (rho > 0.8) with a departure and a wind estimate (icrw_open), after the departure, air frame exactly as icrw_open (`wind_air.air_positions` on the 1 s pieces put one after the other).
Sample: SAMPLE random flights per terrain (the "all" numbers) plus, for the wind-class cells, up to EXTRA_CLASS random flights of each of the classes 0-2 and > 4 m/s (a cell is reported with at least 30 flights).
Bands: bootstrap over flights (one-way, 200 draws, 90%): the sample is a random one, so pilots and days are not redrawn.

1  Air turn-backs: the headline detector (500 m coarse route, 3 km chords, >= 120 deg, `unified/turnbacks`) on the whole air route, those at or after the departure. For each, the share of the time
   of the window from 3 km before to 3 km after it (both chords) spent in breaks (break = between two glides, `objects.legs`), and the same in the pivot window of 1 km each side. Reported: the share of
   turn-backs whose window is mostly (> 50% of the time) in breaks, and the break share of the time of the whole route after the departure (the share to expect if breaks played no part).
2  Breaks of at least 60 s (with a preceding glide of at least 30 s and 200 m of air chord): angle in [0, 180] deg between the air chord of the break and the air heading (chord) of the preceding glide,
   and cos of the break chord with the downwind unit vector (wind of the window at the break start, flights with a wind of at least 0.5 m/s). Median angle, mean cos, share pointing backwards
   (> 120 deg), each unweighted and weighted by the break chord length.
3  Glides (>= 30 s, chord >= 100 m): cos between the air heading (chord) and the downwind direction, time-weighted, over the flight after the departure, over the part with air route arc < 5 km from
   the departure and over arc >= 20 km.

    MOTION_POPULATION=relief80 common/memguard.sh 6 python -m analyses.motion.model.diag_air --stage data --workers 4
"""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
import pandas as pd

from analyses.motion.decomposition import objects as ob
from analyses.motion.decomposition import run_objects as ro
from analyses.motion.model import estimate as es
from analyses.motion.model import icrw_open as io
from analyses.motion.model import simulate as sm
from analyses.motion.paper import departure as dp
from analyses.motion.paper import wind_air as wa
from analyses.motion.paper.departure_sample import read_flight
from analyses.motion.unified import turnbacks as tb

OUT = io.OUT
SAMPLE = 3000
EXTRA_CLASS = 1000
SAMPLE_MODEL = 1000
SEED = 20261216
MIN_BREAK_S, MIN_PREV_GLIDE_S, MIN_PREV_CHORD_M = 60, 30, 200.0
MIN_GLIDE_S, MIN_GLIDE_CHORD_M = 30, 100.0
MIN_WIND = 0.5  # m/s: below it the wind direction is not defined
BACK_DEG = 120.0
ARC_NEAR_M, ARC_FAR_M = 5000.0, 20000.0
PIVOT_M = 1000.0
N_BOOT = 200
MIN_CELL = 30
CLASSES = {"all": None, "0-2": 0, "2-3": 1, "3-4": 2, ">4": 3}
G = {}


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------------------------------------------------ one track
def window_break_share(T, G_, pt, s, i, half):
    """Share of the recorded seconds between the coarse points at arc s[i] - half and s[i] + half spent in breaks."""
    n = len(s)

    def nearest(target):
        j = int(np.clip(np.searchsorted(s, target), 1, n - 1))
        return j - 1 if target - s[j - 1] <= s[j] - target else j

    a, b = nearest(s[i] - half), nearest(s[i] + half)
    ia, ib = np.searchsorted(T, pt[a]), np.searchsorted(T, pt[b], side="right")
    seg = G_[ia:ib]
    return float((~seg).mean()) if len(seg) else np.nan


def analyse_track(pieces, t_dep, wind_fn):
    """Per-flight numbers of an air-frame track. pieces: [(t0, xy (N, 2) air positions on a 1 s grid, glide flags)] in time order (flight clock), t_dep: departure time (same clock), wind_fn(t) -> wind vector.
    Returns dict of arrays: tb_win, tb_piv (break share of the window of every air turn-back after the departure), break_time_share, n_tb; breaks: b_ang (deg), b_cos, b_len; glides: g_dur, g_cos, g_arc,
    g_rel (rad, heading minus downwind)."""
    T = np.concatenate([p[0] + np.arange(len(p[1])) for p in pieces])
    XY = np.vstack([p[1] for p in pieces])
    Gl = np.concatenate([np.asarray(p[2], bool) for p in pieces])
    k = tb.coarse(T, XY[:, 0], XY[:, 1])
    px, py, pt = XY[k, 0], XY[k, 1], T[k]
    s = tb.arc(px, py)
    _, _, idx = tb.turnbacks(px, py)
    idx = [i for i in idx if pt[i] >= t_dep]
    out = {"n_tb": len(idx), "tb_win": np.array([window_break_share(T, Gl, pt, s, i, tb.W_M) for i in idx]), "tb_piv": np.array([window_break_share(T, Gl, pt, s, i, PIVOT_M) for i in idx])}
    cut = [c for c in (dp.cut_piece(t0, xy, g, t_dep) for t0, xy, g in pieces) if c is not None]
    tot = brk = 0.0
    bang, bcos, blen, gdur, gcos, garc, grel = [], [], [], [], [], [], []
    bsang, bnb, bnp = [], [], []
    offset = 0.0
    for t0, xy, g in cut:
        tot += len(g)
        brk += float((~np.asarray(g, bool)).sum())
        cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        L = ob.legs(g)
        for j, (a, b, isg) in enumerate(L):
            ch = xy[b] - xy[a]
            n = float(np.hypot(*ch))
            w = np.asarray(wind_fn(t0 + a), float)
            wn = float(np.hypot(*w))
            if isg:
                if b - a >= MIN_GLIDE_S and n >= MIN_GLIDE_CHORD_M and wn >= MIN_WIND:
                    rel = float(wrap(np.arctan2(ch[1], ch[0]) - np.arctan2(w[1], w[0])))
                    gdur.append(b - a)
                    gcos.append(np.cos(rel))
                    grel.append(rel)
                    garc.append(offset + cum[(a + b) // 2])
            elif j > 0 and b - a >= MIN_BREAK_S and n > 1.0:
                a0, b0, _ = L[j - 1]
                cg = xy[b0] - xy[a0]
                if b0 - a0 >= MIN_PREV_GLIDE_S and np.hypot(*cg) >= MIN_PREV_CHORD_M:
                    sa = float(np.degrees(wrap(np.arctan2(ch[1], ch[0]) - np.arctan2(cg[1], cg[0]))))
                    bsang.append(sa)
                    nb_, np_ = np.nan, np.nan
                    if j + 1 < len(L):  # the next glide: its direction against the break and against the glide before the break
                        a1, b1, g1 = L[j + 1]
                        cn = xy[b1] - xy[a1]
                        if g1 and b1 - a1 >= MIN_PREV_GLIDE_S and np.hypot(*cn) >= MIN_PREV_CHORD_M:
                            nb_ = float(np.degrees(wrap(np.arctan2(cn[1], cn[0]) - np.arctan2(ch[1], ch[0]))))
                            np_ = float(np.degrees(wrap(np.arctan2(cn[1], cn[0]) - np.arctan2(cg[1], cg[0]))))
                    bnb.append(nb_)
                    bnp.append(np_)
                    bang.append(abs(sa))
                    blen.append(n)
                    bcos.append(float(ch @ w / (n * wn)) if wn >= MIN_WIND else np.nan)
        offset += cum[-1]
    out.update(break_time_share=(brk / tot if tot else np.nan), time_s=tot, b_ang=np.array(bang), b_cos=np.array(bcos), b_len=np.array(blen), g_dur=np.array(gdur, float), g_cos=np.array(gcos),
               g_arc=np.array(garc), g_rel=np.array(grel), b_sang=np.array(bsang), b_next_break=np.array(bnb), b_next_prev=np.array(bnp))
    return out


# ------------------------------------------------------------------------------------------------------------ data pass
def sample_flights():
    """DataFrame of the sampled flights (flight_id, ti, wcls, main): SAMPLE random flights with a wind estimate per terrain (main) and up to EXTRA_CLASS more of the classes 0-2 and > 4."""
    fl = io.G["fl"]
    fl = fl[fl["own"]]
    rng = np.random.default_rng(SEED)
    parts = []
    for t in range(3):
        d = fl[fl["ti"] == t]
        main = d.iloc[np.sort(rng.choice(len(d), min(SAMPLE, len(d)), replace=False))]
        parts.append(main.assign(main=True))
        rest = d[~d["flight_id"].isin(main["flight_id"])]
        for c in (0, 3):
            r = rest[rest["wcls"] == c]
            parts.append(r.iloc[np.sort(rng.choice(len(r), min(EXTRA_CLASS, len(r)), replace=False))].assign(main=False))
    have = set(pd.concat(parts)["flight_id"])
    for t in range(3):  # classes 2-3 and 3-4 (added later: drawn after the others, so the earlier cells are unchanged)
        for c in (1, 2):
            r = fl[(fl["ti"] == t) & (fl["wcls"] == c) & ~fl["flight_id"].isin(have)]
            parts.append(r.iloc[np.sort(rng.choice(len(r), min(EXTRA_CLASS, len(r)), replace=False))].assign(main=False))
    return pd.concat(parts)[["flight_id", "ti", "wcls", "main"]].reset_index(drop=True)


def chunk(job):
    k, rows = job
    f = G["cache"] / "diag_air" / f"chunk_{k:05d}.pkl"
    if f.exists():
        return k, 0
    runs = ro.read_runs(rows)
    empty = pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"])
    recs = []
    for row in rows.itertuples():
        fid = int(row.flight_id)
        i = io.G["popidx"][fid]
        wins, fb, shift = io.pack_to_wins(io.G["pop"]["wind"][i])
        try:
            got = read_flight(row, runs.get(fid, empty))
            if got is None:
                continue
            plist, t_first, t_dep, _, _ = got
            if np.isnan(t_dep) or not plist:
                continue
            plist = sorted(plist, key=lambda p: p["t0"])
            xa = io.air_pieces(plist, t_first, wins, fb, shift)
            pieces = [(p["t0"] - t_first, xy, p["glide"]) for p, xy in zip(plist, xa)]
            wind_fn = lambda t: wins.get(int(np.floor((t + shift) / 3600.0)), fb)
            recs.append({"fid": fid, **analyse_track(pieces, t_dep - t_first, wind_fn)})
        except Exception as e:
            print(f"flight {fid}: {type(e).__name__}: {e}", flush=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(recs))
    tmp.rename(f)
    return k, len(recs)


def stage_data(workers, limit=None):
    io.setup()
    cache = io.G["cache"] = io.cache_dir()
    G["cache"] = cache
    (cache / "diag_air").mkdir(exist_ok=True)
    smp = sample_flights()
    table = io.G["table"][io.G["table"]["flight_id"].isin(smp["flight_id"])]
    jobs = [(k, table.iloc[a:a + 100]) for k, a in enumerate(range(0, len(table), 100))]
    jobs = [j for j in jobs if not (cache / "diag_air" / f"chunk_{j[0]:05d}.pkl").exists()]
    jobs = jobs[:limit] if limit else jobs
    (cache / "diag_air" / "sample.parquet").parent.mkdir(exist_ok=True)
    smp.to_parquet(cache / "diag_air" / "sample.parquet")
    print(f"{len(smp)} flights sampled ({int(smp['main'].sum())} main), {len(jobs)} chunks", flush=True)
    io.run_pool(chunk, jobs, workers, "diag_air")


def read_records(cache):
    recs = []
    for f in sorted((cache / "diag_air").glob("chunk_?????.pkl")):
        recs += pickle.loads(f.read_bytes())
    return recs


# ------------------------------------------------------------------------------------------------------------ model B contrast
def model_records(smp):
    """analyse_track of the model B (air frame, beta start, fitted nothing) on the first SAMPLE_MODEL main-sample flights per terrain (same flights, durations, winds, beta as icrw_open)."""
    cache = io.cache_dir()
    fl, _ = io.read_data(cache)
    m = fl.merge(io.G["fl"][["flight_id", "ti", "wcls"]], left_on="fid", right_on="flight_id")
    io.G["pools"] = io.beta_pools(m, m["ti"].to_numpy(), m["wcls"].to_numpy())
    io.ld.load_inputs()
    pop = io.G["pop"]
    out = []
    for t in range(3):
        for fid in smp[(smp["ti"] == t) & smp["main"]]["flight_id"].to_numpy()[:SAMPLE_MODEL]:
            i = io.G["popidx"].get(int(fid))
            if i is None:
                continue
            ti, T, t_dep = int(pop["ti"][i]), float(pop["T"][i]), float(pop["t_dep"][i])
            tt = io.ld.G["inputs"]["E"][io.TERR[ti]]
            P = tt["P"].copy()
            P[sm.T_H] = -1.0
            wx, wy, k0, shift, fx, fy = pop["wind"][i]
            beta = io.draw_beta(io.G["pools"], ti, int(pop["wcls"][i]), bool(pop["own"][i]), int(fid))
            w = io.wind_at(wx, wy, k0, shift, fx, fy, max(int(t_dep), 1))
            seed = int(np.random.SeedSequence([io.SEED0, io.ld.RUNGS["loo_home"][0], int(fid)]).generate_state(1)[0])
            x, y, g, n = sm.simulate_dur(seed, T, t_dep, P, io.rung_flags()["B"], tt["legx"], tt["legS"], wx, wy, k0, shift, fx, fy, float(np.arctan2(w[1], w[0]) + beta), io.NOTAB)
            xy = np.column_stack([x[:n + 1], y[:n + 1]])
            wind_fn = lambda t_, wx=wx, wy=wy, k0=k0, shift=shift, fx=fx, fy=fy: io.wind_at(wx, wy, k0, shift, fx, fy, t_)
            out.append({"fid": int(fid), **analyse_track([(0.0, xy, g[:n + 1])], t_dep, wind_fn)})
    return out


# ------------------------------------------------------------------------------------------------------------ statistics
def wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def stats(recs):
    """The numbers of points 1-3 of a list of flight records."""
    cat = lambda k: np.concatenate([r[k] for r in recs]) if recs else np.zeros(0)
    tw, tp = cat("tb_win"), cat("tb_piv")
    ang, cs, ln = cat("b_ang"), cat("b_cos"), cat("b_len")
    gd, gc, ga = cat("g_dur"), cat("g_cos"), cat("g_arc")
    tot = sum(r["time_s"] for r in recs)
    brk = sum(r["break_time_share"] * r["time_s"] for r in recs if r["time_s"])
    ok = np.isfinite(cs)
    nbk, npv = cat("b_next_break"), cat("b_next_prev")
    both = np.isfinite(nbk) & np.isfinite(npv)

    def tmean(m):
        return float((gd[m] * gc[m]).sum() / gd[m].sum()) if gd[m].sum() > 0 else np.nan

    return {
        "n_flights": len(recs), "n_air_turnbacks": int(len(tw)),
        "tb_share_window_mostly_break": float((tw[np.isfinite(tw)] > 0.5).mean()) if np.isfinite(tw).any() else np.nan,
        "tb_share_pivot_mostly_break": float((tp[np.isfinite(tp)] > 0.5).mean()) if np.isfinite(tp).any() else np.nan,
        "tb_mean_break_share_window": float(np.nanmean(tw)) if len(tw) else np.nan,
        "route_break_time_share": float(brk / tot) if tot else np.nan,
        "n_breaks": int(len(ang)),
        "break_angle_median_deg": float(np.median(ang)) if len(ang) else np.nan,
        "break_angle_median_deg_chordweighted": wmedian(ang, ln) if len(ang) else np.nan,
        "break_cos_wind_mean": float(cs[ok].mean()) if ok.any() else np.nan,
        "break_cos_wind_mean_chordweighted": float((cs[ok] * ln[ok]).sum() / ln[ok].sum()) if ok.any() else np.nan,
        "break_share_backward": float((ang > BACK_DEG).mean()) if len(ang) else np.nan,
        "break_share_backward_chordweighted": float(ln[ang > BACK_DEG].sum() / ln.sum()) if len(ang) else np.nan,
        "glide_cos_downwind_timeweighted": tmean(np.ones(len(gd), bool)),
        "glide_cos_downwind_first5km": tmean(ga < ARC_NEAR_M),
        "glide_cos_downwind_after20km": tmean(ga >= ARC_FAR_M),
        "n_breaks_with_next_glide": int(both.sum()),
        "next_glide_vs_break_median_abs_deg": float(np.median(np.abs(nbk[both]))) if both.any() else np.nan,
        "next_glide_vs_previous_glide_median_abs_deg": float(np.median(np.abs(npv[both]))) if both.any() else np.nan,
        "next_glide_closer_to_break_share": float((np.abs(nbk[both]) < np.abs(npv[both])).mean()) if both.any() else np.nan,
        "n_glides": int(len(gd)), "n_glides_first5km": int((ga < ARC_NEAR_M).sum()), "n_glides_after20km": int((ga >= ARC_FAR_M).sum()),
    }


def with_band(recs, rng):
    pt = stats(recs)
    if len(recs) < MIN_CELL:
        return None
    boot = [stats([recs[i] for i in rng.integers(0, len(recs), len(recs))]) for _ in range(N_BOOT)]
    out = {}
    for k, v in pt.items():
        if k.startswith("n_"):
            out[k] = v
            continue
        b = np.array([x[k] for x in boot], float)
        lo, hi = (np.nanpercentile(b, (5, 95)) if np.isfinite(b).any() else (np.nan, np.nan))
        out[k] = {"value": v, "lo": float(lo), "hi": float(hi)}
    return out


def stage_analysis():
    io.setup()
    cache = io.cache_dir()
    smp = pd.read_parquet(cache / "diag_air" / "sample.parquet").set_index("flight_id")
    recs = read_records(cache)
    mrecs = model_records(smp.reset_index())
    rng = np.random.default_rng(SEED)
    res = {"definition": __doc__.split("\n\n")[0], "terrains": {}}
    for t, code in enumerate(io.TERR):
        res["terrains"][code] = {}
        for name, c in CLASSES.items():
            sel = lambda rs: [r for r in rs if smp.loc[r["fid"], "ti"] == t and (smp.loc[r["fid"], "main"] if c is None else smp.loc[r["fid"], "wcls"] == c)]
            d = sel(recs)
            cell = {"data": with_band(d, rng)}
            if c is None:
                cell["model_B"] = with_band([r for r in mrecs if smp.loc[r["fid"], "ti"] == t], rng)
            res["terrains"][code][name] = cell
    # histogram data of the figure: break angle (0-180, 18 bins) and glide heading relative to downwind (-180..180, 36 bins), main sample
    H = {}
    for t, code in enumerate(io.TERR):
        d = [r for r in recs if smp.loc[r["fid"], "ti"] == t and smp.loc[r["fid"], "main"]]
        ang, ln = np.concatenate([r["b_ang"] for r in d]), np.concatenate([r["b_len"] for r in d])
        rel, gd = np.concatenate([r["g_rel"] for r in d]), np.concatenate([r["g_dur"] for r in d])
        sang = np.concatenate([r["b_sang"] for r in d])
        H[code] = {"jump_quantiles_deg": np.quantile(sang, np.linspace(0, 1, 1001)).tolist(), "n_jump_angles": int(len(sang)), "break_angle_bins_deg": list(np.linspace(0, 180, 19)), "break_angle_share": (np.histogram(ang, np.linspace(0, 180, 19))[0] / max(len(ang), 1)).tolist(),
                   "break_angle_share_chordweighted": (np.histogram(ang, np.linspace(0, 180, 19), weights=ln)[0] / max(ln.sum(), 1)).tolist(),
                   "glide_rel_bins_deg": list(np.linspace(-180, 180, 37)), "glide_rel_share_timeweighted": (np.histogram(np.degrees(rel), np.linspace(-180, 180, 37), weights=gd)[0] / max(gd.sum(), 1)).tolist()}
    res["hist"] = H
    res["params"] = {"sample_per_terrain": SAMPLE, "extra_per_class": EXTRA_CLASS, "n_boot": N_BOOT, "level": 0.9, "bootstrap": "flights, one-way", "model_flights_per_terrain": SAMPLE_MODEL,
                     "min_break_s": MIN_BREAK_S, "min_prev_glide_s": MIN_PREV_GLIDE_S, "min_prev_chord_m": MIN_PREV_CHORD_M, "min_glide_s": MIN_GLIDE_S, "min_glide_chord_m": MIN_GLIDE_CHORD_M,
                     "min_wind_ms": MIN_WIND, "backward_deg": BACK_DEG, "seed": SEED}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diag_air.json").write_text(json.dumps(res, indent=1))
    return res


def stage_figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from common import palette as pal

    res = json.loads((OUT / "diag_air.json").read_text())
    tcol = (pal.TERRAIN["lowland"], pal.TERRAIN["low"], pal.TERRAIN["high"])
    names = ("lowland", "low mountains", "high mountains")
    fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharey="row")
    for j, code in enumerate(io.TERR):
        H = res["hist"][code]
        S = res["terrains"][code]["all"]["data"]
        ax = axs[0, j]
        b = np.array(H["break_angle_bins_deg"])
        ax.bar(b[:-1], H["break_angle_share"], width=np.diff(b), align="edge", color=tcol[j], alpha=0.8, label="breaks")
        ax.step(b, [*H["break_angle_share_chordweighted"], H["break_angle_share_chordweighted"][-1]], where="post", color="0.1", lw=1.3, label="weighted by chord")
        ax.axvline(S["break_angle_median_deg"]["value"], color="0.4", ls=":")
        ax.set_title(f"{names[j]}: {S['n_breaks']} breaks of at least 60 s", fontsize=9)
        ax.set_xlabel("break chord vs preceding glide (deg)")
        ax = axs[1, j]
        b = np.array(H["glide_rel_bins_deg"])
        ax.bar(b[:-1], H["glide_rel_share_timeweighted"], width=np.diff(b), align="edge", color=tcol[j], alpha=0.8)
        ax.axvline(0, color="0.4", ls=":")
        ax.set_xlabel("glide air heading vs downwind (deg)")
        ax.set_title(f"mean cos {S['glide_cos_downwind_timeweighted']['value']:.2f}", fontsize=9)
        if j == 0:
            axs[0, 0].set_ylabel("share of breaks")
            axs[1, 0].set_ylabel("share of glide time")
            axs[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"diag_air.{ext}", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("data", "analysis", "figure"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    t0 = time.time()
    {"data": lambda: stage_data(a.workers, a.limit), "analysis": stage_analysis, "figure": stage_figure}[a.stage]()
    print(f"{a.stage} done {(time.time() - t0) / 60:.1f} min", file=sys.stdout, flush=True)


if __name__ == "__main__":
    main()
