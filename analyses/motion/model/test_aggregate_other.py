import numpy as np

from analyses.motion.model import aggregate_other


def test_load_pair_old_other_cache_with_fewer_histogram_lags(tmp_path):
    """A mountain other-clock cache holds 4 histogram lags and the decomposition cache 5: the first 4 are compared."""
    n_obj, n_lag, n_q = 5, 3, 2
    main = dict(flight_id=np.array([1, 2]), piece=np.array([0, 0]), T=np.array([100.0, 200.0]), n=np.array([5, 6]), n_glides=np.array([1, 1]),
                sum2=np.ones((2, n_obj, n_lag)), sumq=np.ones((2, n_obj, n_q, n_lag)), hist=np.arange(2 * n_obj * 5 * 4).reshape(2, n_obj, 5, 4))
    other = dict(flight_id=main["flight_id"], piece=main["piece"], T=main["T"], n=main["n"], sum2=np.zeros((2, 1, n_lag)),
                 sumq=np.zeros((2, 1, n_q, n_lag)), hist=np.zeros((2, 1, 4, 4)))
    np.savez(tmp_path / "a.npz", **main)
    np.savez(tmp_path / "b.npz", **other)
    z = aggregate_other.load_pair((tmp_path / "a.npz", tmp_path / "b.npz"))
    assert z["hist"].shape == (2, 2, 4, 4)
    rc = aggregate_other.aggregate.INDEX["route_clock"]
    assert (z["hist"][:, 0] == main["hist"][:, rc, :4]).all()
