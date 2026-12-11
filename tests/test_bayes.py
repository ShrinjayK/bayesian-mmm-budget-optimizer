import numpy as np

from mmm.bayes import adstock_weights, hill_np, lag_matrix, saturated_np
from mmm.data import add_competitor_resid, add_features, load_raw
from mmm.synthetic import make_synthetic
from mmm.transforms import geometric_adstock, hill
from mmm.bayes import build_model, prepare, fit, contribution_means, predict_mu, posterior_roas, PAID, response_curves
from mmm.calibration import make_lift_test, lift_test_from_roas
from mmm.data import N_TRAIN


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

def test_lift_term_added_and_window_valid():
    df = add_competitor_resid(add_features(load_raw()))
    df_syn, truth = make_synthetic(df, seed=1)
    prep = prepare(df_syn)
    y = df_syn["revenue"].to_numpy() / prep.y_scale
    lt = make_lift_test(prep, truth, "ooh_S", 1.0)
    assert 0 <= lt["start"] < lt["end"] <= N_TRAIN
    assert lt["roas_obs"] > 0 and lt["spend_sum"] > 0
    model = build_model(y[:N_TRAIN], prep.lagged[:, :N_TRAIN], prep.controls[:N_TRAIN], [lt])
    assert "lift_obs_0" in [v.name for v in model.observed_RVs]

def test_lift_test_from_roas():
    df = add_competitor_resid(add_features(load_raw()))
    prep = prepare(df)
    lt = lift_test_from_roas(prep, "ooh_S", 1.0)
    assert 0 <= lt["start"] < lt["end"] <= N_TRAIN
    assert np.isclose(lt["sd"], 0.2) and lt["y_scale"] == prep.y_scale

def test_fit_ignores_holdout_revenue():
    df = add_competitor_resid(add_features(load_raw()))
    prep = prepare(df)
    y = df["revenue"].to_numpy() / prep.y_scale
    y2 = y.copy()
    y2[N_TRAIN:] = 99.0                      # corrupt the holdout
    kw = dict(draws=30, tune=30, chains=1, seed=1)
    a, b = fit(prep, y, **kw), fit(prep, y2, **kw)
    np.testing.assert_allclose(a.posterior["beta"].values, b.posterior["beta"].values)

def test_components_sum_to_fitted_mean_and_curves_match_roas():
    df = add_competitor_resid(add_features(load_raw()))
    prep = prepare(df)
    y = df["revenue"].to_numpy() / prep.y_scale
    idata = fit(prep, y, draws=30, tune=30, chains=1, seed=1)

    comp = contribution_means(idata, prep)
    fitted = predict_mu(idata, prep).mean(axis=0) * prep.y_scale
    np.testing.assert_allclose(comp.sum(axis=1).to_numpy(), fitted, rtol=1e-8)

    curves = response_curves(idata, prep, scales=[0.5, 1.0, 1.5])
    R = posterior_roas(idata, prep, slice(0, prep.n_train))
    for m, ch in enumerate(PAID):
        got = curves[ch]["resp"][:, 1] / curves[ch]["spend"][1]
        np.testing.assert_allclose(got, R[:, m], rtol=1e-8)