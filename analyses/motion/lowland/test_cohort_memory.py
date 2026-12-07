import json
from pathlib import Path

import numpy as np
import pytest

from analyses.motion.lowland import cohort_memory as cm

RESULT = Path(__file__).parent / "out" / "cohort_memory" / "cohort_memory.json"


def test_fits_recover_power_and_exponential():
    u = np.geomspace(1e3, 5e4, 20)
    (_, rms_e), (beta, rms_p) = cm.fits(u, 0.8 * u ** -0.07)
    assert beta == pytest.approx(0.07) and rms_p < 1e-9 < rms_e
    (ell, rms_e), (_, rms_p) = cm.fits(u, np.exp(-u / 2e4))
    assert ell == pytest.approx(2e4) and rms_e < 1e-9 < rms_p


def test_straight_pieces_give_full_memory():
    """Pieces with t_i . t_(i+k) = 1 at every lag: C = 1 at every lag up to the lower edge, band included."""
    n, K = 300, len(cm.U_M)
    L = np.full(n, 50e3)
    cnt = np.where(cm.U_M[None, :] <= L[:, None], 100.0, 0.0)
    r = cm.cohort(cnt.copy(), cnt, L, np.arange(n), 40e3)
    assert np.allclose(r["C"], 1) and np.allclose(r["band"], 1)
    assert r["u_m"][-1] <= 40e3


@pytest.mark.skipif(not RESULT.exists(), reason="run cohort_memory first")
def test_quoted_results():
    p = json.loads(RESULT.read_text())["populations"]
    # plain: slow decay in every cohort, beta < 0.1 with its band
    assert all(c["power"]["band"][1] < 0.1 for c in p["plain"].values())
    # the level is selection: C at 10 km grows with the length class in every population
    for pop in p.values():
        c10 = [c["at"]["10"]["value"] for c in pop.values()]
        assert all(np.diff(c10) > 0), c10
    # Alps: the exponential fits better in every cohort
    assert all(c["better"] == "exp" for c in p["alps"].values())
