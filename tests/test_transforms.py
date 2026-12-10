import numpy as np
from mmm.transforms import geometric_adstock, hill, steady_state_adstock


def test_adstock_impulse_response():
    x = np.zeros(6); x[0] = 1.0
    out = geometric_adstock(x, theta=0.5, l_max=8)
    np.testing.assert_allclose(out, [1, 0.5, 0.25, 0.125, 0.0625, 0.03125])


def test_adstock_zero_theta_is_identity():
    x = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(geometric_adstock(x, 0.0), x)


def test_adstock_truncates_at_lmax():
    x = np.zeros(12); x[0] = 1.0
    out = geometric_adstock(x, theta=0.5, l_max=3)
    assert out[3] > 0 and out[4] == 0


def test_hill_half_saturation_is_half():
    assert np.isclose(hill(np.array([2.0]), half_sat=2.0, slope=1.5)[0], 0.5)


def test_hill_monotone_bounded():
    x = np.linspace(0, 100, 50)
    y = hill(x, 10.0, 2.0)
    assert (np.diff(y) >= 0).all() and y.max() < 1.0


def test_steady_state_matches_long_series():
    x = np.full(30, 100.0)
    assert np.isclose(geometric_adstock(x, 0.6, 8)[-1], steady_state_adstock(100.0, 0.6, 8))