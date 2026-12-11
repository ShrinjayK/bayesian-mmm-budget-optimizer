import numpy as np

from mmm.baseline import fit_ridge_nn, tune
from mmm.data import N_TRAIN, add_competitor_resid, add_features, load_raw
from mmm.evaluation import mape, nrmse, hdi_np, interval_coverage, mean_pct_error
from mmm.units import beta_from_roas, roas


def test_media_coefs_nonnegative_controls_free():
    rng = np.random.default_rng(42)
    n = 200
    X = np.column_stack([np.ones(n), rng.random(n), rng.random(n), rng.normal(size=n)])
    y = 1 + (-2.0) * X[:, 1] + 3.0 * X[:, 2] - 1.5 * X[:, 3] + 0.01 * rng.normal(size=n)
    w = fit_ridge_nn(X, y, alpha=1e-6, n_media=2)  # cols 1,2 are media
    assert w[1] >= 0 and w[1] < 1e-6        # true value -2 is clipped to 0
    assert abs(w[2] - 3.0) < 0.1
    assert abs(w[3] + 1.5) < 0.1            # control may be negative


def test_roas_roundtrip():
    sat, spend = np.array([0.2, 0.5, 0.0]), np.array([10.0, 20.0, 0.0])
    b = beta_from_roas(2.2, sat, spend, y_scale=1e6)
    assert np.isclose(roas(b, sat, spend, 1e6), 2.2)


def test_metrics():
    y = np.array([100.0, 200.0])
    assert np.isclose(mape(y, y * 1.1), 10.0)
    assert np.isclose(nrmse(y, y), 0.0)


def test_tuning_ignores_holdout_revenue():
    df = add_competitor_resid(add_features(load_raw()))
    a = tune(df, N_TRAIN, alphas=(0.1,), sweeps=1)
    df2 = df.copy()
    rng = np.random.default_rng(0)
    df2.loc[df2.index[N_TRAIN:], "revenue"] = rng.uniform(1e5, 1e7, len(df2) - N_TRAIN)
    b = tune(df2, N_TRAIN, alphas=(0.1,), sweeps=1)
    assert a.params == b.params
    np.testing.assert_allclose(a.coefs, b.coefs)

def test_hdi_np_uniform():
    x = np.linspace(0, 1, 1001)
    lo, hi = hdi_np(x, 0.9)
    assert abs((hi - lo) - 0.9) < 0.01

def test_coverage_and_signed_error():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert interval_coverage(y, y - 0.5, y + 0.5) == 1.0
    assert interval_coverage(y, y + 0.1, y + 0.5) == 0.0
    assert np.isclose(mean_pct_error(np.array([100.0]), np.array([110.0])), 10.0)