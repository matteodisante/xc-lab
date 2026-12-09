"""Tests of the extra motion analyses: first-passage estimators on a toy table, the same-pilot contrast on a table where it is known, the quoted numbers against the raw data."""

import json

import numpy as np
import pandas as pd
import pytest

from analyses.motion.paper import extra_features as ef
from analyses.motion.paper import run_extra as rx
from analyses.motion.unified import relief80_common as rc


def test_first_passage_estimators():
    T = np.array([100.0, 200.0, 300.0, np.nan])
    reach, ts = rx.fp_prepare(T, np.arange(4))
    F, plateau, med = rx.fp_stats(reach, ts, 4.0, np.ones(4), grid=np.array([50.0, 150.0, 250.0, 1000.0]))
    assert F.tolist() == [0.0, 0.25, 0.5, 0.75]
    assert plateau == 0.75 and med == 200.0
    # the flight that never arrives weighs 3: the plateau falls to 3 / 6 and the median time among those that arrive does not change
    w = np.array([1.0, 1.0, 1.0, 3.0])
    F, plateau, med = rx.fp_stats(reach, ts, 6.0, w, grid=np.array([150.0, 1000.0]))
    assert F.tolist() == [1 / 6, 0.5] and plateau == 0.5 and med == 200.0


def test_weighted_median_and_slope():
    order, xs = rx.weighted_quantile_prep(np.array([5.0, np.nan, 1.0, 3.0]))
    assert xs.tolist() == [1.0, 3.0, 5.0]
    assert rx.wmedian(order, xs, np.array([1.0, 1.0, 1.0, 1.0])) == 3.0
    assert rx.wmedian(order, xs, np.array([1.0, 1.0, 1.0, 10.0])) == 1.0 or rx.wmedian(order, xs, np.array([1.0, 1.0, 10.0, 1.0])) == 1.0
    assert rx.loglog_slope([1, 10, 100], np.array([2.0, 20.0, 200.0])) == pytest.approx(1.0)
    assert rx.loglog_slope([1, 10, 100], np.array([2.0, 2 * 10 ** 0.5, 2 * 100 ** 0.5])) == pytest.approx(0.5)


def test_wind_classes():
    W = np.array([0.5, 2.0, 2.99, 3.5, 4.0, 9.0, np.nan])
    assert rx.wind_class(W).tolist() == [0, 1, 1, 2, 3, 3, -1]


def toy_table(rate_b=2.0, n_pilots=8, per=4):
    """Terrain A (lowland) with turn-back rate 1 per 100 km and terrain B (low mountains) with rate_b, the same pilots in both, C = 0.8 in A and 0.4 in B."""
    rows = []
    fid = 0
    for t, rate, c in (("lowland", 1.0, 0.8), ("low mountains", rate_b, 0.4)):
        for p in range(n_pilots):
            for i in range(per):
                L = 50e3
                row = dict.fromkeys(ef.COLUMNS, np.nan)
                row.update(flight_id=fid, pilot=f"p{p}", date=f"2020-01-{(fid % 28) + 1:02d}", closed=False, profile_80=t, profile_90=t, region="other", type="Dist libre",
                           L_c=L, chord=0.5 * L, n_tb=rate * L / 1e5)
                for u in ef.U_KM:
                    row[f"cc_{u}"], row[f"cn_{u}"] = 100.0, 100.0 * c
                rows.append(row)
                fid += 1
    return pd.DataFrame(rows)


def test_same_pilot_contrast_equals_all_pilot_contrast_when_nothing_depends_on_the_pilot():
    fl = toy_table()
    res = rx.same_pilots(fl, rc.TwoWay(fl, n_boot=20), 20)
    c = res["pairs"]["open/lowland|low mountains"]
    assert c["pilots_same"] == 8
    assert c["stats"]["rate_per_100km"]["ratio_all"]["value"] == pytest.approx(2.0)
    assert c["stats"]["rate_per_100km"]["ratio_same"]["value"] == pytest.approx(2.0)
    assert c["stats"]["C_10km"]["diff_all"]["value"] == pytest.approx(-0.4)
    assert c["stats"]["C_10km"]["diff_same"]["value"] == pytest.approx(-0.4)
    assert c["stats"]["end_to_start_over_path"]["all_A"]["value"] == pytest.approx(0.5)
    assert c["per_pilot"]["C_10km"]["share_same_sign_as_all"] == 1.0
    lo, hi = c["stats"]["C_10km"]["diff_same"]["band"]
    assert lo <= -0.4 + 1e-9 and hi >= -0.4 - 1e-9
    # pilots with fewer than MIN_PER_TERRAIN flights in a terrain are not "same" pilots
    fl2 = fl[~((fl["pilot"] == "p0") & (fl["profile_80"] == "low mountains") & (fl.groupby(["pilot", "profile_80"]).cumcount() >= 2))]
    assert rx.same_pilots(fl2, rc.TwoWay(fl2, n_boot=5), 5)["pairs"]["open/lowland|low mountains"]["pilots_same"] == 7


# --- the numbers the analyses quote, against the raw data (skipped without the disk or the run)
@pytest.fixture(scope="module")
def table():
    if not ef.FEATURES.exists() or not rx.OUT.exists():
        pytest.skip("features or run_extra output missing")
    return ef.load(), json.loads(rx.OUT.read_text())


def test_plateau_and_median_equal_the_direct_counts(table):
    fl, J = table
    m = ((fl["profile_80"] == "lowland") & ~fl["closed"]).to_numpy()
    for r in (5, 50):
        T = fl.loc[m, f"T_{r}km"].to_numpy()
        c = J["first_passage"]["cells"]["lowland/open"]
        assert c["plateau"][str(r)]["value"] == pytest.approx(np.isfinite(T).mean())
        assert c["median_s"][str(r)]["value"] == pytest.approx(np.nanmedian(T), abs=2.0)  # the weighted median takes the lower of the two middle values
        lo, hi = c["plateau"][str(r)]["band"]
        assert lo <= c["plateau"][str(r)]["value"] <= hi


def test_first_passage_is_monotone_and_ends_at_the_plateau(table):
    _, J = table
    for cell in J["first_passage"]["cells"].values():
        for r, F in cell["F"].items():
            v = np.array(F["value"], float)
            assert (np.diff(v) >= -1e-12).all()
            assert v[-1] <= cell["plateau"][r]["value"] + 1e-12
    for cell in J["first_passage"]["cells"].values():
        pl = [cell["plateau"][str(r)]["value"] for r in J["first_passage"]["r_km"]]
        assert (np.diff(pl) <= 1e-12).all()  # reaching 20 km implies having reached 10


def test_near_takeoff_shares_equal_the_event_table(table):
    fl, J = table
    ev = pd.read_parquet(rx.EVENTS)
    g = ev[(ev["terrain"] == "lowland") & ~ev["closed"]]
    c = J["near_takeoff"]["cells"]["lowland/open"]
    assert c["turnbacks"] == len(g)
    assert c["share_near_3km"] == pytest.approx((g["dist_takeoff_m"] < 3000).mean())
    assert c["share_first_15min"] == pytest.approx((g["t_since_start_s"] < 900).mean())
    r = c["rate_per_100km"]
    assert r["without_either"]["value"] < r["without_near_3km"]["value"] + 1e-9 < r["all"]["value"] + 1e-9
    m = ((fl["profile_80"] == "lowland") & ~fl["closed"]).to_numpy()
    assert len(g) == fl.loc[m, "n_tb"].sum()
    assert r["all"]["value"] == pytest.approx(rc.rate100(len(g), fl.loc[m, "L_c"].sum()))


def test_wind_cohort_counts(table):
    fl, J = table
    L = fl["L_c"]
    m = ((fl["profile_80"] == "lowland") & ~fl["closed"] & (L >= 40e3) & (L < 80e3)).sum()
    assert J["wind"]["cells"]["lowland"]["flights_in_cohort"] == m
    cl = J["wind"]["cells"]["lowland"]["classes"]
    assert sum(cl[k]["flights"] for k in ("0-2", "2-3", "3-4", "4-inf")) == J["wind"]["cells"]["lowland"]["flights_with_wind"]
