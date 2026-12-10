"""One population everywhere, and one provenance record in every frozen JSON.

The paper measures the flights that have a departure in both senses (departure.population: the coarse-route departure of departure_3km.parquet and the raw-fix one of the
pieces). Two things are checked: no frozen count or cache holds a flight outside it (run_dep3km.py had let 279 through, with a raw-fix departure but none on the coarse route),
and every JSON that numbers_tex.py reads says in `params` that it is the 95% band of 1000 pigeonhole draws.

    common/memguard.sh 3 uv run pytest analyses/motion/paper/test_population.py
"""

import json
import re

import numpy as np
import pandas as pd
import pytest

from analyses.motion import freeze as fz
from analyses.motion.paper import departure as dp
from analyses.motion.paper import numbers_tex as nt

FREEZE = nt.SRC
TERR = {"lowland": "lowland", "low mountains": "low", "high mountains": "high"}
DISK = dp.TABLE.exists()
needs_disk = pytest.mark.skipif(not DISK, reason="SSD_DATA not mounted")
needs_freeze = pytest.mark.skipif(not (FREEZE / "relief80dep_opening.json").exists(), reason="out/freeze/ not built (run_freeze.sh)")

# Files read by numbers_tex.py that carry no bootstrap of their own (counts and medians): none today (they carry the record with `bootstrap: "none ..."`).
# An entry here needs a comment saying why the file has no level and n_boot.
NO_BOOTSTRAP = {"relief80dep_crests.json": "written by relief80dep_crests.py with n_boot and band_percent (95) instead of level: checked in test_crests_params"}


def J(name):
    return json.loads((FREEZE / name).read_text())


def read_files():
    """The frozen JSONs numbers_tex.py reads through J()."""
    return sorted(set(re.findall(r'\bJ\("([^"]+\.json)"\)', (nt.HERE / "numbers_tex.py").read_text())))


@needs_freeze
@pytest.mark.parametrize("name", read_files())
def test_every_json_read_by_the_macros_has_the_provenance_record(name):
    if name in NO_BOOTSTRAP:
        pytest.skip(NO_BOOTSTRAP[name])
    p = J(name).get("params")
    assert isinstance(p, dict), f"{name} has no params"
    assert p.get("level") == pytest.approx(0.95), (name, p.get("level"))
    assert p.get("n_boot") == fz.N_FREEZE == 1000, (name, p.get("n_boot"))
    assert "population" in p and "departure" in p, name
    assert p["departure"] in ("dep3km", None), name


@needs_freeze
def test_crests_params():
    p = J("relief80dep_crests.json")["params"]
    assert p["n_boot"] == 1000 and p["band_percent"] == 95


def test_the_stamp_does_not_overwrite_and_fills_the_gaps(monkeypatch):
    monkeypatch.setattr(fz, "FREEZE", True)
    monkeypatch.setattr(fz, "LEVEL", 95)
    monkeypatch.setattr(fz, "git_state", lambda: ("abc1234", []))
    r = fz.stamp({"params": {"population": "mine"}}, "other", departure="dep3km")
    assert {k: v for k, v in r["params"].items() if not k.startswith("git_") and k not in ("factors", "flights_manifest_sha256", "site_km", "site_snap_m")} == {"population": "mine", "level": 0.95, "n_boot": 1000, "departure": "dep3km"}
    assert fz.stamp({}, "p", departure=None)["params"]["departure"] is None


@needs_disk
def test_population_is_the_flights_with_both_departures():
    t = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep", "terrain"])
    pop = dp.population()
    assert pop == set(t.loc[t["t_dep"].notna(), "flight_id"].astype(int))
    assert len(pop) == int(t["t_dep"].notna().sum())


def population_counts():
    t = pd.read_parquet(dp.TABLE, columns=["t_dep", "terrain"])
    t = t[t["t_dep"].notna()]
    return {k: int((t["terrain"] == k).sum()) for k in TERR}


@needs_disk
@needs_freeze
def test_flight_counts_of_the_departure_population_agree_across_the_jsons():
    pop = population_counts()
    total = sum(pop.values())
    O = J("relief80dep_opening.json")
    for k in TERR:
        for source, v in (("opening counts", O["counts"]["by_terrain"][k]["all"]), ("opening rate", O["rate_per_100km"][f"{k}/all"]["n_flights"]),
                          ("opening_rates", J("relief80dep_opening_rates.json")[f"{k}/all"]["n_flights"]),
                          ("extra flown cut", J("relief80dep_extra.json")["flown"]["cut"]["by_profile_80"][k]["n_flights"]),
                          ("referee_tails", J("relief80dep_referee_tails.json")["legs"][f"{k}/all"]["n_flights"])):
            assert v == pop[k], (source, k, v, pop[k])
    assert O["counts"]["n_flights"] == total == J("relief80dep_extra.json")["flown"]["params"]["flights_with_departure"]
    assert J("relief80dep_extra_v2.json")["flown_rho"]["params"]["flights_with_departure"] == total
    assert J("relief80dep_same_pilots.json")["params"]["flights"] == total
    assert J("relief80dep_same_pilots_rho.json")["params"]["flights_with_departure"] == total


@needs_disk
@needs_freeze
def test_flight_counts_of_the_decomposition_never_exceed_the_population_and_nearly_fill_it():
    """The decomposition and the model count the flights with a kept piece (a glide, 30 s after the cut): a few per cent fewer than the population, never more."""
    pop = population_counts()
    S = J("relief80dep_summary.json")
    for k, short in TERR.items():
        n = S["populations"][short]["flights"]
        assert 0.97 * pop[k] <= n <= pop[k], (k, n, pop[k])
        assert S["terrains"][short]["counts"]["flights"] == n
    assert S["populations"]["high/alps"]["flights"] + S["populations"]["high/pyrenees"]["flights"] <= pop["high mountains"]
    for k, short in TERR.items():
        for part in ("legs",):
            assert J("relief80dep_opening_legs.json")["groups"][f"{k}/all"]["n_flights"] <= pop[k]
        assert J("relief80dep_null_curves.json")["groups"][k]["real"]["n_flights"] <= pop[k]


@needs_disk
def test_no_cache_holds_a_flight_outside_the_population():
    """The cut decomposition and model caches, their meta and the phase table: every flight has both departures."""
    from analyses.motion.paper import prune_no_departure as pr

    pop = dp.population()
    for folder in (pr.DEC, pr.MOD):
        files = sorted(folder.glob("chunk_*.npz"))
        assert files
        ids = np.unique(np.concatenate([np.load(f)["flight_id"] for f in files]))
        assert not (set(ids.tolist()) - pop), (folder.name, len(set(ids.tolist()) - pop))
    meta = pd.concat([pd.read_parquet(f, columns=["flight_id"]) for f in sorted((pr.DEC / "meta").glob("chunk_*.parquet"))])
    assert set(meta["flight_id"].astype(int)) <= pop
    ph = pd.read_parquet(pr.PHASES, columns=["flight_id"])
    assert set(ph["flight_id"].astype(int).unique()) <= pop
    for folder in pr.PIECES:
        ids = np.unique(np.concatenate([np.load(f)["flight_id"] for f in sorted(folder.glob("chunk_*.npz"))]))
        assert not (set(ids.tolist()) - pop), folder.name
    deps = pd.read_parquet(pr.RADIUS / "departures.parquet")
    for r in pr.RADII_KM:
        coarse = set(deps.loc[deps[f"t_dep_{r}"].notna(), "flight_id"].astype(int))
        ids = np.unique(np.concatenate([np.load(f)["flight_id"] for f in sorted((pr.RADIUS / f"pieces_R{r}km").glob("chunk_*.npz"))]))
        assert not (set(ids.tolist()) - coarse), r


@needs_disk
def test_read_flight_gives_no_departure_to_a_flight_outside_the_population(monkeypatch):
    """departure_sample.read_flight: the raw-fix departure is dropped for a flight that is not in the population (selection.DEP is dep3km here)."""
    from analyses.motion.decomposition import selection
    from analyses.motion.paper import departure_sample as ds

    assert selection.DEP == "dep3km"
    outside = pd.read_parquet(dp.TABLE, columns=["flight_id", "t_dep"])
    outside = int(outside.loc[outside["t_dep"].isna(), "flight_id"].iloc[0])
    row = type("R", (), {"flight_id": outside, "path": "x", "shift": 0.0, "sampling_s": 1})()
    t = np.arange(0.0, 1000.0)
    xy = np.column_stack([t * 10.0, np.zeros_like(t)])  # leaves the 3 km circle at t = 300 s
    monkeypatch.setattr(ds.pieces, "read_fixes", lambda p: (t, xy, np.zeros(len(t), int), {"t_takeoff": 0.0}))
    monkeypatch.setattr(ds.pieces, "grid_pieces", lambda *a, **k: [])
    plist, t_first, t_dep, duration, shift = ds.read_flight(row, pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"]))
    assert np.isnan(t_dep)
    pop_id = next(iter(dp.population()))
    row.flight_id = pop_id
    assert ds.read_flight(row, pd.DataFrame(columns=["segment_id", "phase", "t_start", "t_end"]))[2] == pytest.approx(300.0)


def test_si_freeze_and_endless_stamp_the_departure_explicitly():
    """fz.stamp reads MOTION_DEPARTURE by default and writes None when it is unset; these two scripts always run on the dep3km routes, so they pass it (a rerun without the variable must not rewrite params.departure)."""
    import ast
    from pathlib import Path

    for f in ("si_freeze.py", "endless.py"):
        calls = [n for n in ast.walk(ast.parse((Path(__file__).parent / f).read_text())) if isinstance(n, ast.Call) and ast.unparse(n.func) == "fz.stamp"]
        assert calls and all(any(k.arg == "departure" and ast.literal_eval(k.value) == "dep3km" for k in c.keywords) for c in calls), f
