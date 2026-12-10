"""Tests of the summary: helpers on toy input, and (when the runs exist) the numbers the outline quotes against the raw JSONs and the populations table."""

import json

import numpy as np
import pytest

from analyses.motion.decomposition import selection
from analyses.motion.model import autocorr
from analyses.motion.paper import run_relief80 as rr
from analyses.motion.paper import summary

HAVE = summary.OUT.exists()
needs_summary = pytest.mark.skipif(not HAVE, reason="relief80_summary.json not built")


def test_nearest_is_on_a_log_scale():
    u = [1000.0, 3000.0, 10000.0, 30000.0]
    assert summary.nearest(u, 9000) == 2 and summary.nearest(u, 1500) == 0 and summary.nearest(u, 1800) == 1  # 1.5 x below, 1.67 x above


def test_at_and_overlap_and_dominant():
    q = {"value": [1.0, 0.8], "band": [[0.9, 0.7], [1.1, 0.9]]}
    assert summary.at(q, [10, 20], 20) == {"lag": 20, "value": 0.8, "band": [0.7, 0.9]}
    other = {"value": [0.5, 0.6], "band": [[0.4, 0.5], [0.6, 0.75]]}
    assert summary.overlap(q, other) == [False, True]


def test_regime_follows_an_exponential_then_leaves_it():
    u = np.arange(1, 40) * 1000.0
    c = np.exp(-u / 10_000.0)
    c[25:] = 0.3  # the exponential ends at the lag 25
    route = {"u_m": u.tolist(), "C": {"route": {"value": c.tolist()}}, "tail": {"first_lag_m": 3000.0}}
    r = summary.regime(route)
    assert 24_000 <= r["break_lag_m"] <= 26_000 and abs(r["ell_m"] - 10_000) < 600 and r["better"] == "exp"
    assert r["first_not_positive_m"] is None


def test_compare_block_difference():
    def blk(v):
        q = {"value": [v, v], "band": [[v - 0.01] * 2, [v + 0.01] * 2]}
        at = {str(k): {"lag": k, "value": v, "band": [v - 0.01, v + 0.01]} for k in (60, 1000, 9350)} | {"longest": {"lag": 9350, "value": v, "band": [v - 0.01, v + 0.01]}}
        return {"alpha": {"lags": [1000, 9350], "series": {"flight": q}, "at": {"flight": at}}, "memory": {"at": {"10": {"value": v, "band": [v - 0.02, v + 0.02]}}}}
    c = summary.compare_block(blk(0.9), blk(0.7))
    assert np.isclose(c["alpha_flight"]["1000"]["diff"], -0.2) and not c["alpha_flight"]["1000"]["bands_overlap"]
    assert c["alpha_flight"]["longest_common"]["lag"] == 9350 and "60" not in c["alpha_flight"]
    assert np.isclose(c["C"]["10"]["diff"], -0.2)


@needs_summary
def test_counts_match_the_departure_population():
    """The summary is the frozen one (cut at departure): each terrain counts the flights of the departure population that keep a piece with a glide, never more."""
    import pandas as pd

    from analyses.motion.paper import departure as dp

    S = json.loads(summary.OUT.read_text())
    t = pd.read_parquet(dp.TABLE, columns=["t_dep", "terrain", "region"])
    t = t[t["t_dep"].notna()]
    for k, name in summary.TERRAIN_NAME.items():
        n_pop = int((t["terrain"] == name).sum())
        n_run = S["terrains"][k]["counts"]["flights"]
        assert 0.97 * n_pop <= n_run <= n_pop  # flights with at least one kept piece (a glide)
    for region in ("alps", "pyrenees"):
        n = int(((t["terrain"] == "high mountains") & (t["region"] == region)).sum())
        assert S["regions"][f"high/{region}"]["counts"]["flights"] <= n
    if "high/all/all/p90" in S["populations"]:
        assert S["populations"]["high/all/all/p90"]["flights"] <= S["populations"]["high"]["flights"]


@needs_summary
def test_alpha_values_are_the_raw_json_values_and_inside_their_bands():
    S = json.loads(summary.OUT.read_text())
    for t in rr.TERRAINS:
        raw = json.loads((summary.MOTION / "decomposition" / "out" / selection.OUT_MODE / t / "decomposition.json").read_text())["chain"]
        a = S["terrains"][t]["alpha"]
        for k in summary.OBJECTS:
            for key, q in a["at"][k].items():
                i = raw["lags"].index(q["lag"])
                assert q["value"] == raw["alpha"][k]["value"][i]
                assert q["band"][0] <= q["value"] <= q["band"][1]
                assert -1.0 < q["value"] <= 1.05  # a closed-flight terrain can have alpha* < 0 at long lags (the MSD falls)
        assert a["at"]["flight"]["longest"]["lag"] == raw["lags"][-1]
        # the log split adds up: -ln alpha_flight = topology + dynamics + composition + breaks... at every quoted lag
        tm = S["terrains"][t]["terms"]["at"]
        for key in ("60", "1000", "9350", "longest"):
            if not np.isfinite(tm["flight"][key]["value"]):
                continue  # alpha* <= 0: -ln alpha* undefined
            parts = sum(tm[k][key]["value"] for k in ("topology", "dynamics", "composition", "breaks"))
            assert abs(parts - tm["flight"][key]["value"]) < 1e-9
            assert abs(tm["flight"][key]["value"] + np.log(a["at"]["flight"][key]["value"])) < 1e-9


@needs_summary
def test_memory_numbers():
    S = json.loads(summary.OUT.read_text())
    for t in rr.TERRAINS:
        m = S["terrains"][t]["memory"]
        for km, q in m["at"].items():
            i = m["u_m"].index(q["u_m"])
            assert m["C"]["value"][i] == q["value"] and q["band"][0] <= q["value"] <= q["band"][1]
            assert 0.67 * int(km) * 1e3 <= q["u_m"] <= 1.5 * int(km) * 1e3
        assert m["C"]["value"][0] > 0.9 and m["C"]["value"][0] >= m["C"]["value"][-1]
        g = m["regime"]
        assert g["first_lag_m"] < g["break_lag_m"] and g["rms_exp"] >= 0 and g["rms_power"] >= 0
        # one window rule: the break is the last lag where an exponential through the window stays within the tolerance of C
        u, c = np.array(m["u_m"]), np.array(m["C"]["value"])
        i0, j = list(u).index(g["first_lag_m"]), list(u).index(g["break_lag_m"])
        assert j == autocorr.regime_break(u, c, i0)


@needs_summary
def test_open_closed_and_robustness_blocks_are_consistent():
    S = json.loads(summary.OUT.read_text())
    if not S["open_closed"]:
        pytest.skip("the frozen summary has no open / closed split (run_freeze.sh aggregates the terrains and regions only)")
    for t in rr.TERRAINS:
        d = S["open_closed"][t]["compare_closed_minus_open"]["alpha_flight"]["9350"]
        o, c = (S["open_closed"][t][k]["alpha"]["at"]["flight"]["9350"]["value"] for k in ("open", "closed"))
        assert np.isclose(d["diff"], c - o)
        lag = S["open_closed"][t]["compare_closed_minus_open"]["alpha_flight"]["longest_common"]["lag"]
        assert lag == min(S["open_closed"][t][k]["alpha"]["lags"][-1] for k in ("open", "closed"))
        r = S["robust_p90"][t]["compare_p90_minus_p80"]["alpha_flight"]["1000"]
        assert abs(r["diff"]) < 0.1  # the purity-0.9 flights are a subset of the purity-0.8 ones: alpha* at 1000 s moves little
        assert S["robust_p90"][t]["p90"]["counts"]["flights"] <= S["terrains"][t]["counts"]["flights"]


@needs_summary
def test_clock_shares_add_up():
    S = json.loads(summary.OUT.read_text())
    for t in rr.TERRAINS:
        q = S["terrains"][t]["clock"]["quantities"]
        assert abs(sum(q[f"share_{k}"]["value"] for k in ("glide", "search", "climb")) - 1) < 1e-6
        assert 3 < q["speed"]["value"] < 15
