"""Fit of the clock of the unified model per population: a two-state renewal, fast phase = glide, slow phase = break (search + climb
between two glides, fitted as one phase by durations/fit.py).

Laws: the law of each phase is the one `durations.fit.chosen` picks at x0 = 15 s from analyses/motion/durations/out/<mode>/<pop>/durations.json
(highest tail score; a Lomax at its exponential limit is the exponential); the law is conditional on T > x0 + 1/2 (common/laws.py `Law`).
E[T] and Var T are those of that conditional law (quad of the survival). The same with x0 = 30 s is stored as a sensitivity.
Speeds (not in the phase caches, measured here by a pass over a random sample of the flights of the model caches, `--speeds`, one process per
mode with MOTION_POPULATION): per kept piece (decomposition objects, glides as flown on the 1 s grid, breaks along their chord)
v_f = sum of the arc length of the glides / sum of their time, v_s = sum of the chords of the breaks / sum of their time (time-weighted,
so that f_m v_f + (1 - f_m) v_s is the mean speed of the pieces). 90% band: 200 bootstraps of the flights.
Clock: f_m = E[T_f] / (E[T_f] + E[T_s]), v_bar = f_m v_f + (1 - f_m) v_s and the diffusion coefficient of the clock in arc length of the alternating
renewal process D_S = (v_f - v_s)^2 E[T_f]^2 E[T_s]^2 (Var T_f / E[T_f]^2 + Var T_s / E[T_s]^2) / (2 (E[T_f] + E[T_s])^3); a simulation checks it
(test_fits.py). The time share of the glides in the sample pass (T-weighted) is stored beside f_m of the laws.

    MOTION_POPULATION=mountain common/memguard.sh 2 uv run python -m analyses.motion.unified.fit_clock --speeds [--flights 6000]
    MOTION_POPULATION=lowland  common/memguard.sh 2 uv run python -m analyses.motion.unified.fit_clock --speeds
    common/memguard.sh 1 uv run python -m analyses.motion.unified.fit_clock        # laws + speeds -> out/fits.json (clock)
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from common.laws import Law

HERE = Path(__file__).parent
OUT = HERE / "out"
DURATIONS = HERE.parent / "durations" / "out"
FOLDERS = {"plain": "lowland/plain", "hill": "lowland/hill", "alps": "mountain/alps", "pyrenees": "mountain/pyrenees"}
MODE_OF = {"plain": "lowland", "hill": "lowland", "alps": "mountain", "pyrenees": "mountain"}
POPS = tuple(FOLDERS)
PHASES = {"fast": "glide", "slow": "break"}
N_FLIGHTS = 6000
N_BOOT = 200
SEED = 20261208
CHUNK = 200


# ---- laws and the two-state clock ------------------------------------------------------------------------------------------------

def chosen_law(point):
    """The law of a fit point as durations/fit.py `chosen`: highest tail score, a Lomax at its limit is the exponential."""
    law = point["best_tail"]
    return "exponential" if law in point["limit"] else law


def law_of(point):
    """(Law, name) of a fit point of durations.json: conditional on T > x0 + 1/2."""
    name = chosen_law(point)
    return Law(name, point["laws"][name]["params"], point["x0"] + 0.5), name


def moments(law):
    """E[T] and Var T of the conditional law."""
    x0 = law.x0
    m1 = x0 + quad(lambda t: float(law.surv(t)), x0, np.inf, limit=200)[0]
    m2 = x0 ** 2 + 2 * quad(lambda t: t * float(law.surv(t)), x0, np.inf, limit=200)[0]
    return m1, m2 - m1 ** 2


def two_state(ef, vf_var, es, vs_var, v_f, v_s):
    """f_m, v_bar and D_S of the alternating renewal (E and Var of the fast and slow durations, speeds)."""
    f_m = ef / (ef + es)
    v_bar = f_m * v_f + (1 - f_m) * v_s
    d_s = (v_f - v_s) ** 2 * ef ** 2 * es ** 2 * (vf_var / ef ** 2 + vs_var / es ** 2) / (2 * (ef + es) ** 3)
    return {"f_m": f_m, "v_bar": v_bar, "D_S": d_s}


def laws_block(pop, x0_key="15"):
    d = json.loads((DURATIONS / FOLDERS[pop] / "durations.json").read_text())
    out = {}
    for role, phase in PHASES.items():
        point = d["phases"][phase]["fits"][x0_key]
        law, name = law_of(point)
        m, v = moments(law)
        out[role] = {"phase": phase, "x0": point["x0"], "law": name, "params": list(law.p), "param_names": point["laws"][name]["names"],
                     "mean_s": m, "var_s2": v, "best_aic": point["best_aic"], "best_tail": point["best_tail"], "agree": point["agree"],
                     "km_mean_s": d["phases"][phase]["km"]["mean"]["value"], "source": f"{DURATIONS / FOLDERS[pop] / 'durations.json'}:phases/{phase}/fits/{x0_key}"}
    return out


# ---- speeds: a pass over a sample of flights --------------------------------------------------------------------------------------

def leg_sums(xy, glide):
    """(T_g, S_g, T_b, C_b): time (s) and arc length (m) of the glides, time and sum of chords of the breaks of a piece (objects.legs)."""
    from analyses.motion.decomposition import objects
    tg = sg = tb = cb = 0.0
    for a, b, is_glide in objects.legs(glide):
        if is_glide:
            tg += b - a
            sg += float(np.hypot(*np.diff(xy[a:b + 1], axis=0).T).sum())
        else:
            tb += b - a
            cb += float(np.hypot(*(xy[b] - xy[a])))
    return tg, sg, tb, cb


def speeds_pass(n_flights, seed=SEED):
    """Per-flight sums (flight_id, population, T_g, S_g, T_b, C_b, pieces) over a random sample of the selected flights of this mode."""
    import pandas as pd
    from analyses.motion.decomposition import objects, pieces, selection
    from analyses.motion.decomposition import run_objects as ro
    table, counts = selection.selected()
    sample = table.sample(min(n_flights, len(table)), random_state=seed).sort_values("flight_id").reset_index(drop=True)
    ro.init()
    rows_out = []
    t0 = time.time()
    for a in range(0, len(sample), CHUNK):
        rows = sample.iloc[a:a + CHUNK]
        runs = ro.read_runs(rows)
        for row in rows.itertuples():
            r = runs.get(row.flight_id, pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"]))
            try:
                found, _, _ = pieces.flight_pieces(selection.TRACKS / row.path, row.sampling_s, row.shift, r)
            except Exception as e:
                print(f"flight {row.flight_id}: {type(e).__name__}: {e}", flush=True)
                continue
            acc = np.zeros(5)
            label = None
            for p in found:
                made = objects.piece_objects(p["xy"], p["glide"])
                if made is None or made[1]["n_glides"] < 1:
                    continue
                best, _ = selection.piece_label(ro._STATE["masks"], made[0]["route_clock"], getattr(row, "label", None))
                if best is None:
                    continue
                label = best  # one label per flight in the lowland; the mountain range of the last piece (flights of one range)
                acc += np.r_[leg_sums(p["xy"], p["glide"]), 1]
            if acc[4] and label:
                pop = label.split("/")[0]
                if pop in POPS:
                    rows_out.append((int(row.flight_id), pop, *acc))
        print(f"{a + len(rows)}/{len(sample)} flights, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows_out, columns=["flight_id", "pop", "T_g", "S_g", "T_b", "C_b", "pieces"])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"speeds_{selection.MODE}.parquet"
    df.to_parquet(path)
    print(path, len(df), "flights", df.groupby("pop").size().to_dict(), flush=True)


def speeds_block(pop, n_boot=N_BOOT, seed=SEED):
    """v_f, v_s, the glide time share and their 90% flight-bootstrap bands from out/speeds_<mode>.parquet."""
    import pandas as pd
    path = OUT / f"speeds_{MODE_OF[pop]}.parquet"
    df = pd.read_parquet(path)
    df = df[df["pop"] == pop]
    tg, sg, tb, cb = (df[c].to_numpy(float) for c in ("T_g", "S_g", "T_b", "C_b"))

    def est(w):
        return np.array([w @ sg / (w @ tg), w @ cb / (w @ tb), w @ tg / (w @ tg + w @ tb)])

    one = est(np.ones(len(df)))
    rng = np.random.default_rng(seed)
    boot = np.array([est(np.bincount(rng.integers(0, len(df), len(df)), minlength=len(df)).astype(float)) for _ in range(n_boot)])
    pct = lambda j: [float(np.percentile(boot[:, j], 5)), float(np.percentile(boot[:, j], 95))]
    return {"v_f": {"value": float(one[0]), "band": pct(0)}, "v_s": {"value": float(one[1]), "band": pct(1)},
            "glide_time_share_data": {"value": float(one[2]), "band": pct(2)}, "flights": int(len(df)), "n_boot": n_boot,
            "source": f"{path}: sample pass of fit_clock.speeds_pass over the flights of the {MODE_OF[pop]} model selection (decomposition objects)"}


def clock_block(pop):
    laws = laws_block(pop)
    sp = speeds_block(pop)
    out = {"laws": laws, "speeds": sp}
    out.update(two_state(laws["fast"]["mean_s"], laws["fast"]["var_s2"], laws["slow"]["mean_s"], laws["slow"]["var_s2"], sp["v_f"]["value"], sp["v_s"]["value"]))
    alt = laws_block(pop, "30")  # sensitivity: x0 = 30 s
    out["x0_30"] = {"fast_law": alt["fast"]["law"], "slow_law": alt["slow"]["law"],
                    **two_state(alt["fast"]["mean_s"], alt["fast"]["var_s2"], alt["slow"]["mean_s"], alt["slow"]["var_s2"], sp["v_f"]["value"], sp["v_s"]["value"])}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speeds", action="store_true", help="the sample pass of this MOTION_POPULATION mode (mountain or lowland)")
    p.add_argument("--flights", type=int, default=N_FLIGHTS)
    a = p.parse_args()
    if a.speeds:
        speeds_pass(a.flights)
        return
    from analyses.motion.unified.fit_route import update_fits
    clock = {pop: clock_block(pop) for pop in POPS}
    update_fits("clock", clock)
    for pop, c in clock.items():
        print(pop, {k: round(c[k], 4) for k in ("f_m", "v_bar", "D_S")}, round(c["speeds"]["v_f"]["value"], 2), round(c["speeds"]["v_s"]["value"], 2))
    print(OUT / "fits.json")


if __name__ == "__main__":
    main()
