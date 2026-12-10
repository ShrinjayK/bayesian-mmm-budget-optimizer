"""NumPy adstock and Hill saturation, shared by Ridge baseline and optimizer."""
import numpy as np


def geometric_adstock(x: np.ndarray, theta: float, l_max: int = 8) -> np.ndarray:
    """x~_t = sum_{l=0}^{l_max} theta^l * x_{t-l} (zero-padded before t=0)."""
    assert 0.0 <= theta < 1.0
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    for lag in range(l_max + 1):
        w = theta**lag
        if lag == 0:
            out += x
        else:
            out[lag:] += w * x[:-lag]
    return out


def hill(x: np.ndarray, half_sat: float, slope: float) -> np.ndarray:
    """x^k / (x^k + mu^k). Range [0, 1). Expects non-negative x."""
    x = np.asarray(x, dtype=float)
    assert half_sat > 0 and slope > 0
    xk = np.power(x, slope)
    return xk / (xk + half_sat**slope)


def steady_state_adstock(weekly_spend: float, theta: float, l_max: int = 8) -> float:
    """Adstock level of a constant weekly spend after l_max weeks."""
    return weekly_spend * sum(theta**l for l in range(l_max + 1))