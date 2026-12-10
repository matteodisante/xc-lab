"""Inputs of the ground-frame simulator (phase C) per terrain (LL, LM, HM): measured on the OUTWARD part of the flights (`outward.py`) and the fitted course parameters (`calibrate_ground.py`).

Measured: the Kaplan-Meier leg survival of the outward part (group `all`; `open` for the comparison), the ground speeds (break chord speed on the ground, and the glide speed that gives the measured mean ground speed MeanSpeed: the wind is in the ground route, so there is no drift term), the clock (ShareGlide, GlidesPerHour), the homing probability 1 - ShareOpen, the return-time law (eta of the flights that
do not stay open, `eta.json`), the way-home alignment (mean cosine, `outward_legs.json`).
Fitted (input to input, no test observable): kappa, l_d, eps scale (heading memory C_0 at 1, 2 km and mean cosine of the detected turn-backs of the outward part), the TRUE reversal hazard (the
detected simulated S(l) equals the data S(l): the wobble is not counted twice), the stiffness of the detour on the way home (the measured alignment).
The true leg table is the data survival with its hazard multiplied bin by bin by `ratio` (calibration.json); beyond the last bin with 100 legs at risk the hazard is constant (exponential tail
with the mean hazard of the last three bins).
"""

import numpy as np

from analyses.motion.model import numbers as nb
from analyses.motion.model import simulate as sm
from analyses.motion.paper import referee_tails as rtl

CODES = ("LL", "LM", "HM")
LONG = {"LL": "lowland", "LM": "low mountains", "HM": "high mountains"}
EDGES_M = rtl.EDGES_KM * 1e3
TAIL_BINS = 3


def true_table(S, ratio, k_end):
    """(x m, S_true, ell m): the leg table of the true reversals from the data survival S (per bin, upper edges) and the hazard ratio per bin, up to bin k_end, and the scale of the exponential tail
    beyond it (constant hazard = the mean of the last TAIL_BINS bins of the true hazard)."""
    S = np.minimum.accumulate(np.asarray(S, float))
    prev = np.r_[1.0, S[:-1]]
    h = np.where(prev > 0, 1.0 - S / np.maximum(prev, 1e-300), 0.0)
    lam = -np.log1p(-np.clip(h, 0, 0.999999)) * np.asarray(ratio, float)  # cumulative hazard of each bin, scaled
    St = np.exp(-np.cumsum(lam))
    x = EDGES_M[1:]
    k0 = max(k_end - TAIL_BINS + 1, 0)
    width = x[k_end] - (x[k0 - 1] if k0 > 0 else 0.0)
    rate = lam[k0:k_end + 1].sum() / width
    ell = 1.0 / max(rate, 1e-12)
    return np.r_[0.0, x[:k_end + 1]], np.r_[1.0, St[:k_end + 1]], float(ell)


def terrain_inputs_ground(group="all", cal=None, S_draw=None, codes=CODES):
    """{code: dict(P, legx, legS, q_T, eta_q, ...)} of the ground simulator. `cal`: calibration_ground.json["terrains"] (default: the frozen file); `S_draw`: {code: S per bin} to replace the data
    survival (an input draw; the hazard ratio of the point calibration is applied to it)."""
    M = nb.macros()
    out, brk, eta = nb.frozen("outward_legs.json"), nb.frozen("break_speed.json"), nb.frozen("eta.json")
    cal = cal if cal is not None else nb.frozen("calibration_ground.json")["terrains"]
    res = {}
    for code in codes:
        cell = out["cells"][f"{LONG[code]}/{group}"]
        L = cell["legs"]
        k_end = int(np.searchsorted(rtl.EDGES_KM[1:], L["x_end_km"]))
        S = np.array(L["S"]["value"]) if S_draw is None else np.asarray(S_draw[code], float)
        c = cal[code]
        legx, legS, ell = true_table(S, c["ratio"], k_end)
        P = np.zeros(17)
        f_m = M[f"ShareGlide{code}"] / 100.0
        cycle = 3600.0 / M[f"GlidesPerHour{code}"]
        # ground speeds: the break chord speed on the ground is measured (break_speed.json), the mean ground speed of the flights is the macro MeanSpeed (route length / time); the glide ground speed
        # follows from f_m v_f + (1 - f_m) v_s = MeanSpeed (a first version took MeanSpeed for the glide speed: its routes were 40% too short)
        P[sm.V_S] = brk["terrains"][LONG[code]]["v_ground_mean"]["value"]
        P[sm.V_F] = (M[f"MeanSpeed{code}"] - (1 - f_m) * P[sm.V_S]) / f_m
        P[sm.F_M], P[sm.T_F], P[sm.T_S] = f_m, f_m * cycle, (1 - f_m) * cycle
        P[sm.VBAR] = f_m * P[sm.V_F] + (1 - f_m) * P[sm.V_S]
        P[sm.KAPPA], P[sm.ELL_D], P[sm.ELL_PHI], P[sm.EPS], P[sm.KAPPA_H] = c["kappa"], c["ell_d_m"], 1e18, c["eps_scale_rad"], c["kappa_h"]
        P[sm.X_END], P[sm.S_END], P[sm.TAIL], P[sm.TAIL_P], P[sm.T_H] = legx[-1], legS[-1], 0.0, ell, -1.0
        res[code] = {"P": P, "legx": legx, "legS": legS, "q_T": 1.0 - M[f"ShareOpen{code}"] / 100.0, "eta_q": np.array(eta["terrains"][LONG[code]]["not_open"]["quantiles"]),
                     "home_cos": out["cells"][f"{LONG[code]}/nonopen"]["home_cos"]["value"]}
    return res
