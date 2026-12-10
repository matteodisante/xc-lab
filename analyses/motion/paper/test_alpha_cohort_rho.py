"""Tests of alpha_cohort_rho.py: the quoting helpers on toy chains, then out/relief80dep_cohort_rho.json against the headline JSON, the cohort definition and the aggregator files."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import alpha_cohort_rho as ac
from analyses.motion.paper import departure as dp

have = ac.OUT.exists() and ac.HEADLINE.exists() and dp.TABLE.exists()
needs_data = pytest.mark.skipif(not have, reason="outputs not built")


def chain(n_lags=4):
    lags = [1000, 2760, 5000, 9350][:n_lags]
    q = lambda v: {"value": v[:n_lags], "band": [[x - 0.1 for x in v[:n_lags]], [x + 0.1 for x in v[:n_lags]]]}
    alpha = {k: q([0.9, 0.8, 0.6, 0.4]) for k in ac.OBJECTS}
    return {"counts": {"flights": 500}, "chain": {"lags": lags, "flights": [500, 400, 200, 120][:n_lags], "alpha": alpha}}


def test_quote_reads_the_lags_and_the_longest():
    q = ac.quote(chain())
    assert q["alpha"]["flight"]["2760"]["value"] == pytest.approx(0.8) and q["alpha"]["flight"]["9350"]["value"] == pytest.approx(0.4)
    assert q["alpha"]["flight"]["longest"]["lag"] == 9350 and q["flights_at_lag"] == {"1000": 500, "2760": 400, "9350": 120, "longest": 120}
    q = ac.quote(chain(2))  # a chain that stops at 2760 s: 9350 s is None, the longest lag is 2760 s
    assert q["alpha"]["flight"]["9350"] is None and q["alpha"]["flight"]["longest"]["lag"] == 2760 and q["flights_at_lag"]["9350"] is None


def test_the_grid_has_no_3000_s():
    from analyses.motion.decomposition import sums
    assert 2760 in sums.LAGS and 3000 not in sums.LAGS and min(sums.LAGS, key=lambda l: abs(np.log(l / 3000))) == 2760
    assert all(l in sums.LAGS for l in ac.LAGS_QUOTED)


@needs_data
def test_cohort_definition_and_counts():
    t = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep", "duration", "terrain", "opening_class"])
    res = json.loads(ac.OUT.read_text())
    after = (t["duration"] - t["t_dep"]).to_numpy(float)
    for h in ac.HOURS:
        n = res[f"cohort_{h}h"]["flights_in_cohort"]
        for terr in ("lowland", "low", "high"):
            for c in ("returned", "between", "open"):
                m = ((t["terrain"] == {"lowland": "lowland", "low": "low mountains", "high": "high mountains"}[terr]) & (t["opening_class"] == c)).to_numpy() & (after >= h * 3600)
                assert n[f"{terr}/{c}"] == int(m.sum())
    if "cohort_2h" in res:  # the freeze runs the 3 h cohort only; the 2 h one is the lab check
        for k in res["cohort_3h"]["flights_in_cohort"]:
            assert res["cohort_3h"]["flights_in_cohort"][k] <= res["cohort_2h"]["flights_in_cohort"][k]  # 3 h is inside 2 h


@needs_data
def test_headline_and_cohort_values():
    res, head = json.loads(ac.OUT.read_text()), json.loads(ac.HEADLINE.read_text())["alpha"]
    for k, v in res["headline"].items():
        a = head[k]["alpha_series"]["flight"]
        i = head[k]["lags"].index(1000)
        assert v["alpha"]["flight"]["1000"]["value"] == pytest.approx(a["value"][i])
        assert v["alpha"]["flight"]["longest"]["value"] == pytest.approx(a["value"][-1])
        assert v["flights_at_lag"]["longest"] == head[k]["flights_at_lag"][-1]
    for h in ac.HOURS:
        for k, c in res[f"cohort_{h}h"]["cells"].items():
            n = res[f"cohort_{h}h"]["flights_in_cohort"][{"lowland": "lowland", "low mountains": "low", "high mountains": "high"}[k.split("/")[0]] + "/" + k.split("/")[1]]
            if c["status"] != "ok":
                assert n < ac.MIN_FLIGHTS
                continue
            assert c["counts"]["flights"] <= n  # the aggregator keeps the flights with a piece
            assert c["flights_at_lag"]["longest"] >= ac.MIN_FLIGHTS
            for l in ("1000", "2760", "9350"):
                x = c["alpha"]["flight"][l]
                if x is not None:
                    assert x["band"][0] <= x["value"] <= x["band"][1] and c["flights_at_lag"][l] >= ac.MIN_FLIGHTS
