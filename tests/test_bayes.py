import numpy as np

from mmm.bayes import adstock_weights, hill_np, lag_matrix, saturated_np
from mmm.data import add_competitor_resid, add_features, load_raw
from mmm.synthetic import make_synthetic
from mmm.transforms import geometric_adstock, hill


def test_weights_sum_to_one():
    w = adstock_weights(np.array([0.2, 0.5, 0.9]))
    np.testing.assert_allclose(w.sum(axis=-1), 1.0)


def test_lag_matrix_columns():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    L = lag_matrix(x, l_max=2)
    np.testing.assert_allclose(L[:, 0], x)
    np.testing.assert_allclose(L[:, 1], [0, 1, 2, 3])
    np.testing.assert_allclose(L[:, 2], [0, 0, 1, 2])


def test_normalized_adstock_matches_unnormalized_up_to_constant():
    x = np.random.default_rng(0).random(40)
    theta = 0.6
    norm = lag_matrix(x) @ adstock_weights(theta)
    raw = geometric_adstock(x, theta, 8)
    np.testing.assert_allclose(norm * sum(theta**l for l in range(9)), raw)


def test_hill_np_matches_reference():
    x = np.linspace(0.01, 1, 20)
    np.testing.assert_allclose(hill_np(x, 0.4, 2.0), hill(x + 1e-6, 0.4, 2.0))


def test_synthetic_reproducible_and_positive_truth():
    df = add_competitor_resid(add_features(load_raw()))
    a, ta = make_synthetic(df, seed=1)
    b, tb = make_synthetic(df, seed=1)
    np.testing.assert_allclose(a["revenue"], b["revenue"])
    assert all(v > 0 for v in ta["roas"].values())
    assert (a["revenue"] > 0).all()