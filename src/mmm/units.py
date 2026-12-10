from __future__ import annotations
import numpy as np


def roas(beta: float, sat, spend, y_scale: float) -> float:
    """Average ROAS over a window, in revenue dollars per spend dollar."""
    return float(beta * np.sum(sat) * y_scale / np.sum(spend))


def beta_from_roas(target_roas: float, sat, spend, y_scale: float) -> float:
    """Inverse of roas(): the coefficient that implies target_roas on this window."""
    return float(target_roas * np.sum(spend) / (np.sum(sat) * y_scale))