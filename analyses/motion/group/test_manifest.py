"""The flight manifest (analyses/motion/manifest.py): the ids of motion's population, their hash, and the check that the groups outputs ran on the same flights as motion's.

    XC_FREEZE=1 common/memguard.sh 3 uv run pytest analyses/motion/group/test_manifest.py
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion import freeze as fz
from analyses.motion import manifest as mf
from analyses.motion.group import equal_windows as ew  # first: sets MOTION_POPULATION=relief80
from analyses.motion.group import itt_windows as itt
from analyses.motion.group import load, v4

DISK = Path("/Volumes/SSD_DATA").exists()
needs_disk = pytest.mark.skipif(not DISK, reason="SSD_DATA not mounted")
needs_manifest = pytest.mark.skipif(not mf.MANIFEST.exists(), reason="manifest not written (python -m analyses.motion.manifest)")
GROUPS = Path(__file__).parent / "out" / "freeze"
MOTION_JSON = mf.MANIFEST.parent / "relief80dep_summary.json"


def params(path):
    return json.loads(path.read_text()).get("params", {})


@needs_manifest
def test_the_manifest_is_sorted_unique_and_its_hash_is_that_of_the_file():
    ids = [int(x) for x in mf.MANIFEST.read_text().split()]
    assert ids == sorted(set(ids)) and len(ids) > 100_000
    assert hashlib.sha256(mf.MANIFEST.read_bytes()).hexdigest() == mf.sha256()


@needs_disk
@needs_manifest
def test_the_manifest_is_motions_population():
    from analyses.motion.paper import departure as dp
    assert [int(x) for x in mf.MANIFEST.read_text().split()] == sorted(dp.population())


@needs_disk
def test_load_in_population_keeps_exactly_the_flights_of_motion():
    from analyses.motion.paper import departure as dp
    pop = sorted(dp.population())
    out = max(pop) + 1
    ok = load.in_population(np.array([pop[0], pop[-1], out, -5]))
    assert ok.tolist() == [True, True, False, False]


@needs_disk
def test_the_flight_table_of_the_groups_windows_is_inside_motions_population():
    from analyses.motion.paper import departure as dp
    if not itt.ITT.exists() or len(list(itt.ITT.glob("chunk_*.npz"))) < 200:
        pytest.skip("ITT cache not built")
    ft = v4.flight_table()
    assert len(ft) > 40_000 and set(ft.index.astype(int)) <= dp.population()
    assert ft["cell"].tolist() == list(range(len(ft)))


@needs_manifest
def test_a_stamp_carries_the_manifest_hash():
    res = fz.stamp({}, "test", departure=None)
    assert res["params"][mf.KEY] == mf.sha256()


@needs_manifest
@pytest.mark.skipif(not (MOTION_JSON.exists() and GROUPS.exists()), reason="frozen JSONs not built")
def test_groups_json_params_carry_the_same_manifest_hash_as_motions():
    sha = params(MOTION_JSON).get(mf.KEY)
    assert sha == mf.sha256()
    files = ["relief80_groups_summary.json", "relief80_groups_equal.json", "relief80_groups_v4.json", "relief80_groups_v5_class.json", "relief80_groups_v6_past.json",
             "relief80_groups_v6_near.json", "relief80/team_proxy.json", "relief80/team_proxy_itt.json"]
    got = {f: params(GROUPS / f).get(mf.KEY) for f in files if (GROUPS / f).exists()}
    assert len(got) >= 6, got
    assert all(v == sha for v in got.values()), got


@pytest.mark.skipif(not GROUPS.exists(), reason="frozen JSONs not built")
def test_groups_json_params_record_the_bootstrap_factors():
    files = ["relief80_groups_summary.json", "relief80_groups_equal.json", "relief80_groups_v4.json", "relief80_groups_v5_class.json", "relief80_groups_v6_past.json",
             "relief80_groups_v6_near.json", "relief80/team_proxy_itt.json"]
    got = {f: params(GROUPS / f).get("factors") for f in files if (GROUPS / f).exists()}
    assert len(got) >= 6, got
    assert all(v == list(fz.FACTORS) for v in got.values()), got
