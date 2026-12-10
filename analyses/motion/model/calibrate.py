"""Calibration of the unobserved course parameters of the simulator, input to input (no target is used): the detour stiffness kappa and relaxation length l_d, the course-wander length l_phi, and the scale
of the reversal-angle excess eps (psi = pi - eps, eps exponential truncated at 60 deg) are set so that the SIMULATED air route, read by the detector and `flight_vector` exactly as the real air route, has
the measured air-frame heading memory C_0(u) at 1, 3 and 10 km (`air_c0.json`, open flights, frame a) and the measured mean cosine of the detected turn-backs (same file).
The simulation is the air frame: bend + reversals with the measured pairing, no wind, no clock, no homing; the flights are a random sample of each terrain with their own duration and departure time;
seeds are fixed per flight so the objective is smooth. Nelder-Mead on log-parameters.

    XC_FREEZE=1 common/memguard.sh 3 python -m analyses.motion.model.calibrate
"""

import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("MOTION_POPULATION", "relief80")
os.environ.setdefault("MOTION_DEPARTURE", "dep3km")

import numpy as np
from scipy.optimize import minimize

from analyses.motion import freeze as fz
from analyses.motion.model import estimate as es
from analyses.motion.model import inputs as inp
from analyses.motion.model import ladder as ld
from analyses.motion.model import numbers as nb
from analyses.motion.model import simulate as sm
from analyses.motion.unified import relief80_legs as rl

HERE = Path(__file__).parent
OUT = HERE / "out" / ("freeze" if fz.FREEZE else "")
SHARED = Path("/Volumes/SSD_DATA/xc-lab/motion/model/freeze")
N_FLIGHTS = 200
KM = (1.0, 3.0, 10.0)
START = {"kappa": 4.0, "ell_d_m": 5000.0, "ell_phi_m": 2e6, "eps_scale_rad": 0.35}
LO = np.log([0.2, 200.0, 1e3, 0.02])
HI = np.log([200.0, 1e6, 1e9, 1.0])
FLAGS = ld.flags(sm.BEND, sm.REV, sm.PAIRED)
G = {}


def targets(code):
    """(C_0 at KM, mean cos) of the measured air route of the open flights of the terrain."""
    c = nb.frozen("air_c0.json")["cells"][f"{inp.LONG[code]}|open|a"]
    return np.interp(np.array(KM) * 1e3, c["u_m"], c["C_0"]), c["mean_cos_turnback"]


def simulate_targets(theta, code):
    """(C_0 at KM, mean cos) of the simulated air routes of the sample of the terrain at the parameters theta = log (kappa, l_d, l_phi, eps)."""
    k, ld_, lp, eps = np.exp(np.clip(theta, LO, HI))
    t = G["inputs"][code]
    P = t["P"].copy()
    P[sm.KAPPA], P[sm.ELL_D], P[sm.ELL_PHI], P[sm.EPS], P[sm.T_H] = k, ld_, lp, eps, -1.0
    V = np.zeros(rl.NFEAT)
    pop = G["pop"]
    for i in G["sample"][code]:
        T, t_dep, fid = float(pop["T"][i]), float(pop["t_dep"][i]), int(pop["fid"][i])
        seed = int(np.random.SeedSequence([ld.SEED0, 77, fid]).generate_state(1)[0])
        x, y, _, n = sm.simulate(seed, T, t_dep, P, FLAGS, t["legx"], t["legS"], np.zeros(1), np.zeros(1), 0, 0.0, 0.0, 0.0)
        v = es.route_vector(x, y, n, t_dep)
        if v is not None:
            V += v
    rl._STATE["minf"] = 30
    d = rl.decomp_summary(np.vstack([V, V]), True)
    return np.interp(np.array(KM) * 1e3, d["u_m"], d["curves"]["C_0"]["value"]), d["m"]["value"]


def objective(theta, code, want):
    c0, m = simulate_targets(theta, code)
    return float(np.sum((c0 - want[0]) ** 2) + (m - want[1]) ** 2)


def fit(code):
    want = targets(code)
    th0 = np.log([START["kappa"], START["ell_d_m"], START["ell_phi_m"], START["eps_scale_rad"]])
    t0 = time.time()
    r = minimize(objective, th0, args=(code, want), method="Nelder-Mead", options={"maxiter": 120, "xatol": 0.03, "fatol": 1e-5, "initial_simplex": th0 + np.vstack([np.zeros(4), np.eye(4) * 0.7])})
    k, ld_, lp, eps = np.exp(np.clip(r.x, LO, HI))
    c0, m = simulate_targets(r.x, code)
    return code, {"kappa": float(k), "ell_d_m": float(ld_), "ell_phi_m": float(lp), "eps_scale_rad": float(eps),
                  "fit": {"target_C_0_at_km": dict(zip(map(str, KM), map(float, want[0]))), "model_C_0_at_km": dict(zip(map(str, KM), map(float, c0))), "target_mean_cos": float(want[1]),
                          "model_mean_cos": float(m), "objective": float(r.fun), "evaluations": int(r.nfev), "n_flights": len(G["sample"][code]), "wall_s": time.time() - t0}}


def main():
    pop = ld.population()
    rng = np.random.default_rng(ld.SEED0)
    G["pop"] = pop
    G["sample"] = {c: rng.choice(np.flatnonzero(pop["ti"] == t), N_FLIGHTS, replace=False) for t, c in enumerate(es.TERR)}
    G["inputs"] = inp.terrain_inputs("E", {c: dict(START) for c in es.TERR})
    with get_context("fork").Pool(3) as pool:
        res = dict(pool.map(fit, es.TERR))
    out = {"terrains": res, "definition": __doc__.split("\n\n")[0]}
    out["params"] = {"n_boot": 0, "level": None}
    fz.stamp(out, "relief80, calibration sample of the flights with a departure", n_boot=0, seeds={"seed0": ld.SEED0, "per_flight": "SeedSequence([seed0, 77, flight id])"}, start=START)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(out, indent=1))
    if fz.FREEZE:
        SHARED.mkdir(parents=True, exist_ok=True)
        (SHARED / "calibration.json").write_bytes((OUT / "calibration.json").read_bytes())
    for c, r in res.items():
        print(c, {k: round(v, 4) for k, v in r.items() if k != "fit"}, r["fit"]["model_C_0_at_km"], r["fit"]["target_C_0_at_km"], round(r["fit"]["model_mean_cos"], 3), round(r["fit"]["target_mean_cos"], 3))


if __name__ == "__main__":
    main()
