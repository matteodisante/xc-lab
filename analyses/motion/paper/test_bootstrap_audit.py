"""Tests of bootstrap_audit.py: the weights and the CGM variance on synthetic data, the recommendation rule, and (when out/bootstrap_audit.json exists) its
four points against the headline JSONs and the numbers quoted in bootstrap_audit.md."""

import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion import freeze as fz
from analyses.motion.decomposition import twoway
from analyses.motion.paper import bootstrap_audit as ba

HERE = Path(__file__).parent
AUDIT = fz.out("bootstrap_audit.json")
needs_audit = pytest.mark.skipif(not AUDIT.exists(), reason="run bootstrap_audit first")


def toy_clusters(n=400, seed=1):
    rng = np.random.default_rng(seed)
    pilot, date = rng.integers(0, 40, n), rng.integers(0, 30, n)
    return ba.clusters(np.arange(n), pilot, date, date, __import__("pandas").Series(dtype=str)), pilot, date


def test_codes_are_dense_and_clusters_nest():
    cl, pilot, date = toy_clusters()
    assert cl["pilot"].max() + 1 == len(np.unique(pilot)) and cl["day"].max() + 1 == len(np.unique(date))
    assert cl["siteday"].max() + 1 == cl["day"].max() + 1  # no site known: a site-day is a day
    assert cl["site"].max() + 1 == len(cl["flight"])  # no site known: each flight its own site


def test_missing_date_is_own_day():
    import pandas as pd
    cl = ba.clusters(np.array([1, 2, 3]), ["a", "a", "b"], ["", "2020-01-01", "2020-01-01"], [0, 0, 0], pd.Series(dtype=str))
    assert len(set(cl["day"])) == 2 and cl["day"][1] == cl["day"][2]


@pytest.mark.parametrize("scheme", ba.SCHEMES)
def test_weights_shape_and_mean(scheme):
    cl, *_ = toy_clusters()
    W = ba.weights(scheme, cl, np.random.default_rng(0), 400)
    assert W.shape == ((1200 if scheme.split()[0] in ("g", "g0", "g2") else 400), 400)
    assert abs(W.mean() - 1) < 0.05  # every weight has mean 1


def test_cgm_summary_uses_twoway_variance():
    cl, *_ = toy_clusters()
    W = ba.weights("g0 CGM pilot x day", cl, np.random.default_rng(2), ba.N_DRAW)
    d = W @ np.random.default_rng(3).normal(size=W.shape[1])
    s = ba.summarise("g0 CGM pilot x day", 0.0, d)
    assert s["sd"] ** 2 == pytest.approx(float(twoway.variance(d[:, None])[0]))
    assert ba.Z == pytest.approx(1.96, abs=1e-3) and s["normal_band"][1] == pytest.approx(ba.Z * s["sd"])  # the audit quotes 95% bands
    p = ba.summarise("a flights", 0.0, np.arange(1001.0))
    assert p["percentile_band"] == pytest.approx([25.0, 975.0])  # the 2.5th and 97.5th percentiles


def test_pilot_only_signal_widens_the_pilot_scheme():
    rng = np.random.default_rng(4)
    pilot = np.repeat(np.arange(50), 8)
    import pandas as pd
    cl = ba.clusters(np.arange(400), pilot, rng.integers(0, 60, 400), rng.integers(0, 60, 400), pd.Series(dtype=str))
    y = rng.normal(size=50)[pilot] + 0.2 * rng.normal(size=400)  # a pilot effect: pilots are the clusters
    stat = lambda W: (W @ y) / W.sum(1)
    a = ba.summarise("a", 0, ba.evaluate(stat, ba.weights("a flights", cl, np.random.default_rng(5))))
    b = ba.summarise("b", 0, ba.evaluate(stat, ba.weights("b pilots", cl, np.random.default_rng(6))))
    assert b["sd"] > 2 * a["sd"]


def test_recommend_picks_the_simplest_passing():
    def q(widths):
        return {"schemes": {s: {"quoted_width": w} for s, w in zip(ba.SIMPLICITY, widths)}}

    wide = [1, 2, 3, 3, 10, 9, 7, 6, 6]
    r = ba.recommend({"x": q(wide), "y": q(wide)})
    assert r["choice"] == ba.SIMPLICITY[4] and r["also_passing"] == [ba.SIMPLICITY[4], ba.SIMPLICITY[5]]
    assert r["widest_reasonable"]["x"] == ba.SIMPLICITY[4]
    assert ba.recommend({"x": q([10] * 9)})["choice"] == ba.SIMPLICITY[0]


@needs_audit
def test_points_match_the_headline_jsons():
    d = json.loads(AUDIT.read_text())["quantities"]
    op = json.loads((fz.out("relief80dep_opening.json")).read_text())
    a = op["alpha"]["high mountains/open"]["alpha"]["flight"]["9350"]
    assert d["alpha_HM_open"]["point"] == pytest.approx(a["value"], abs=1e-6)
    for key, cell in (("rate_HM_open", "high mountains/open"), ("rate_LL_open", "lowland/open")):
        assert d[key]["point"] == pytest.approx(op["rate_per_100km"][cell]["per_100km"], rel=1e-9)
    g = json.loads((HERE.parent / "group" / "out" / "relief80" / "high" / "alpha.json").read_text())["gap"]["G-A"]["peak"]
    assert d["GA_peak_HM"]["lag_s"] == g["lag"] and d["GA_peak_HM"]["point"] == pytest.approx(g["value"], abs=1e-6)


@needs_audit
def test_headline_band_matches_audit_scheme_h_for_alpha():
    """The audit band of alpha* under scheme h (pilot x day x site, site = catalogue take-off name) is that of the headline JSON (pilot x day x site with the 2 km take-off clusters of the freeze) within 25%."""
    d = json.loads(AUDIT.read_text())["quantities"]["alpha_HM_open"]["schemes"]["h pilot x day x site pigeonhole"]
    op = json.loads((fz.out("relief80dep_opening.json")).read_text())["alpha"]["high mountains/open"]["alpha"]["flight"]["9350"]
    assert d["percentile_width"] == pytest.approx(op["band"][1] - op["band"][0], rel=0.25)


@needs_audit
def test_recommendation_numbers():
    j = json.loads(AUDIT.read_text())
    r = j["recommendation"]
    assert r["choice"] == "e pilot x day pigeonhole"
    for q, v in j["quantities"].items():
        w = {s: x["quoted_width"] for s, x in v["schemes"].items() if not s.startswith("h")}
        assert max(w.values()) <= 1.001 * max(w["e pilot x day pigeonhole"], w["f pilot x site-day pigeonhole"])
        assert w["e pilot x day pigeonhole"] >= 0.8 * max(w.values())
        assert v["schemes"]["g CGM pilot x site-day"]["quoted_width"] < 0.8 * max(w.values())  # the CGM band is more than 20% narrower, on each quantity
        assert 0.9 < r["percentile_over_normal_width_of_choice"][q] < 1.1
