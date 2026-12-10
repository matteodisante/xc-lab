"""Diagnostic (not frozen, not a target): turn-backs per 100 km after departure on 2500 random flights per terrain, rungs M1, M2, M3, loo_rev, M5, all flights and the open class.
Run: PYTHONPATH=. common/memguard.sh 1 python analyses/motion/model/diag_turnback_sources.py. Result of 2026-12-10 in RESUME.md."""
import sys, numpy as np
sys.path.insert(0, ".")
from analyses.motion.model import ladder as ld, simulate as sm, estimate as es
ld.load_inputs()
pop = ld.population()
rng = np.random.default_rng(1)
out = {}
sets = {"M1 bend only": ld.RUNGS["M1"][1], "M2 +rev": ld.RUNGS["M2"][1], "M3 +wind": ld.RUNGS["M3"][1], "loo_rev": ld.RUNGS["loo_rev"][1], "M5": ld.RUNGS["M5"][1]}
q = np.linspace(0, 1, 101)
for ti, code in enumerate(es.TERR):
    idx = rng.choice(np.flatnonzero(pop["ti"] == ti), 2500, replace=False)
    for name, fl in sets.items():
        I = ld.G["inputs"]["point"][code]
        n = {"all": [0, 0.0, 0], "open": [0, 0.0, 0]}
        for i in idx:
            fid, T, t_dep = int(pop["fid"][i]), float(pop["T"][i]), float(pop["t_dep"][i])
            P = I["P"].copy()
            rh = np.random.default_rng(np.random.SeedSequence([ld.SEED0, 99, fid])); u1, u2 = rh.random(2)
            P[sm.T_H] = float(np.interp(u2, q, I["eta_q"])) * T if (fl[sm.HOME] and u1 < I["q_T"]) else -1.0
            wx, wy, k0, shift, fx, fy = pop["wind"][i]
            seed = int(np.random.SeedSequence([ld.SEED0, 5, fid]).generate_state(1)[0])
            x, y, g, nn = sm.simulate(seed, T, t_dep, P, fl, I["legx"], I["legS"], wx, wy, k0, shift, fx, fy)
            st = es.flight_stats(x, y, g, nn, t_dep)
            for k, ok in (("all", True), ("open", st["cls"] == 0)):
                if ok: n[k][0] += st["n_after"]; n[k][1] += st["L_after"]; n[k][2] += 1
        print(code, name, {k: (round(1e5 * v[0] / v[1], 2) if v[1] else None, v[2]) for k, v in n.items()}, flush=True)
