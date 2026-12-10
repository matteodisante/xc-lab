"""Inputs of the simulator per terrain (LL, LM, HM) from the frozen motion macros and the frozen model inputs (air_legs.json, break_speed.json, eta.json, calibration.json).

Nothing here comes from a target: every number is a measured input (macros of the clock, the airspeed, the open share; air-frame legs, reversal angles, break speed, homing time)
or the calibration of the unobserved course parameters (kappa, l_d, l_phi, the reversal-angle scale) to the measured air-frame heading memory C_0(u) and mean cosine (calibrate.py).
"""

import numpy as np

from analyses.motion.model import numbers as nb
from analyses.motion.model import simulate as sm

TERR = {"lowland": "LL", "low mountains": "LM", "high mountains": "HM"}
CODES = ("LL", "LM", "HM")
LONG = {v: k for k, v in TERR.items()}


def leg_table(legs, x_end_km):
    """(x m, S) of the Kaplan-Meier curve of the air legs from 0 to its last bin (S = 1 at 0), made non-increasing."""
    x = np.array(legs["x_km"]) * 1e3
    S = np.minimum.accumulate(np.array(legs["S"]["value"]))
    k = int(np.searchsorted(x, x_end_km * 1e3))
    return np.r_[0.0, x[:k + 1]], np.r_[1.0, S[:k + 1]]


def terrain_inputs(tail="E", calibration=None, legs_file="air_legs.json"):
    """{code: dict(P, legx, legS, q_T, eta_q, ...)}; `tail` 'E' (exponential beyond the table) or 'P' (power law); `calibration` the dict of calibrate.py (or None: defaults)."""
    M = nb.macros()
    legs, brk, eta = nb.frozen(legs_file), nb.frozen("break_speed.json"), nb.frozen("eta.json")
    cal = calibration if calibration is not None else nb.frozen("calibration.json")["terrains"]
    out = {}
    for code in CODES:
        c = legs["cells"][f"{code}/open/all"]["a"]
        L = c["legs"]
        P = np.zeros(16)
        f_m = M[f"ShareGlide{code}"] / 100.0
        cycle = 3600.0 / M[f"GlidesPerHour{code}"]
        P[sm.V_F] = M[f"WindAirspeed{code}"]
        P[sm.V_S] = brk["terrains"][LONG[code]]["v_s_mean_air"]["value"]
        P[sm.F_M], P[sm.T_F], P[sm.T_S] = f_m, f_m * cycle, (1 - f_m) * cycle
        P[sm.VBAR] = f_m * P[sm.V_F] + (1 - f_m) * P[sm.V_S]
        k = cal[code]
        P[sm.KAPPA], P[sm.ELL_D], P[sm.ELL_PHI], P[sm.EPS] = k["kappa"], k["ell_d_m"], k["ell_phi_m"], k["eps_scale_rad"]
        P[sm.X_END], P[sm.S_END] = L["x_end_km"] * 1e3, L["S_end"]["value"]
        if tail == "E":
            P[sm.TAIL], P[sm.TAIL_P] = 0.0, L["exp"]["ell_km"]["value"] * 1e3
        else:
            P[sm.TAIL], P[sm.TAIL_P] = 1.0, L["power"]["beta"]["value"]
        r = c["pairs"]["pairs"]["complete"]["spearman"]["value"]
        P[sm.RHO_COP] = 2 * np.sin(np.pi * r / 6)
        legx, legS = leg_table(L, L["x_end_km"])
        out[code] = {"P": P, "legx": legx, "legS": legS, "q_T": 1.0 - M[f"ShareOpen{code}"] / 100.0, "eta_q": np.array(eta["terrains"][LONG[code]]["not_open"]["quantiles"]),
                     "spearman": r, "air_rate_per_100km": c["rate_per_100km"]["value"], "cos_air": c["pairs"]["reversal"]["mean_cos"]["value"]}
    return out
