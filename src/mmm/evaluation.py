import numpy as np


def mape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean(np.abs((y - yhat) / y)) * 100)


def nrmse(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)) / np.mean(y))

def hdi_np(x, prob: float = 0.90):
    """Shortest interval containing `prob` of the draws."""
    x = np.sort(np.asarray(x))
    k = int(np.ceil(prob * len(x)))
    widths = x[k - 1:] - x[: len(x) - k + 1]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + k - 1])

def interval_coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_pct_error(y, yhat) -> float:
    """Signed: positive means the forecast is too high on average."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean((yhat - y) / y) * 100)