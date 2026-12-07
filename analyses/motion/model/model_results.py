"""The curves of the section "An intermittent correlated random walk", from the JSONs of the decomposition (decomposition.json), of
aggregate_other.py (other_clock.json), of synthetic_zeta.py (synthetic_zeta.json) and of asymptotic.py (asymptotic.json).

The model is the Gaussian simulation of asymptotic.py (part `sim`: the measured C(u) up to its tail window, the exponential tail, the
real clocks), on the lags of step 1 that lie within the flights.
"""

import json
from pathlib import Path

import numpy as np

from analyses.motion.decomposition import twoway

HERE = Path(__file__).parent
OUT = HERE / "out" / "full"
DECOMPOSITION = HERE.parent / "decomposition" / "out" / "full" / "decomposition.json"
TAU_MIN_S = 60  # s; why: the window of H of step 1 starts past one turn of a spiral, and the error is read from there


def read(path):
    return json.loads(Path(path).read_text())


def sd_of(q):
    """The standard deviation of a quote {value, band}: its half-width over Z."""
    return (np.array(q["band"][1]) - np.array(q["band"][0])) / (2 * twoway.Z)


def share(model, ref):
    """(model - ref) / ref lag by lag, as a quote: the band from the two bands taken as independent (first order in the standard
    deviations)."""
    m, r = np.array(model["value"]), np.array(ref["value"])
    value, sd = (m - r) / r, np.hypot(sd_of(model) / r, m * sd_of(ref) / r**2)
    return {"value": value.tolist(), "band": [(value - twoway.Z * sd).tolist(), (value + twoway.Z * sd).tolist()]}


def load():
    """Everything the macros and the figures read: lags, alpha* of the four curves, the model error shares and the three JSONs."""
    d, o, a = read(DECOMPOSITION), read(OUT / "other_clock.json"), read(OUT / "asymptotic.json")
    lags = d["chain"]["lags"]
    n = len(lags)
    assert a["semi"]["lags"][:n] == lags and o["lags"] == lags, "the lags of the steps differ"
    sim, semi = a["sim"]["alpha"], a["semi"]["variants"]["positive"]["forms"]["exp"]["alpha"]
    model = {"value": sim["value"][:n], "band": [sim["band"][0][:n], sim["band"][1][:n]]}
    alpha = {"flight": d["chain"]["alpha"]["flight"], "route_clock": d["chain"]["alpha"]["route_clock"], "other_clock": o["alpha"]["other_clock"], "model": model}
    rolled = OUT / "rolled_clock.json"  # aggregate_rolled.py; the macros of the rolled clock are written when it exists
    if rolled.exists():
        assert read(rolled)["lags"] == lags, "the lags of the rolled clock differ"
    return {"lags": lags, "alpha": alpha, "rolled": read(rolled) if rolled.exists() else None, "share": {k: share(model, alpha[k]) for k in ("flight", "route_clock")},
            "semi_gap": float(np.abs(np.array(sim["value"][:n]) - np.array(semi["value"][:n])).max()), "d": d, "o": o, "a": a,
            "z": read(OUT / "synthetic_zeta.json")}
