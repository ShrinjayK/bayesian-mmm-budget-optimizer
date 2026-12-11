from __future__ import annotations

import numpy as np

from mmm.bayes import MEDIA, Prepared, saturated_np
from mmm.synthetic import TRUE


def pick_window(spend_m: np.ndarray, n_train: int, weeks: int = 4) -> tuple[int, int]:
    """Train window of `weeks` consecutive weeks with the highest total spend."""
    s = np.convolve(spend_m[:n_train], np.ones(weeks), mode="valid")
    start = int(np.argmax(s))
    return start, start + weeks


def true_window_roas(prep: Prepared, m: int, start: int, end: int, dollar_scale: float) -> float:
    sat = saturated_np(prep.lagged[m], TRUE["theta"][m], TRUE["lam"][m], TRUE["slope"][m])[:, 0]
    return float(TRUE["beta"][m] * sat[start:end].sum() * dollar_scale
                 / prep.spend[start:end, m].sum())


def make_lift_test(prep: Prepared, truth: dict, channel: str, factor: float,
                   sd_frac: float = 0.2, weeks: int = 4) -> dict:
    """Simulated experiment: observed ROAS = true window ROAS x factor (deterministic)."""
    m = MEDIA.index(channel)
    start, end = pick_window(prep.spend[:, m], prep.n_train, weeks)
    true_roas = true_window_roas(prep, m, start, end, truth["dollar_scale"])
    obs = true_roas * factor
    return {"channel": channel, "m": m, "start": start, "end": end,
            "spend_sum": float(prep.spend[start:end, m].sum()),
            "y_scale": prep.y_scale,            # the MODEL's scale, not the dollar scale
            "true_window_roas": true_roas, "factor": factor,
            "roas_obs": obs, "sd": sd_frac * obs}

def lift_test_from_roas(prep: Prepared, channel: str, roas_obs: float,
                        sd_frac: float = 0.2, weeks: int = 4) -> dict:
    """Lift test with a given observed ROAS (real-data version, no truth needed)."""
    m = MEDIA.index(channel)
    start, end = pick_window(prep.spend[:, m], prep.n_train, weeks)
    return {"channel": channel, "m": m, "start": start, "end": end,
            "spend_sum": float(prep.spend[start:end, m].sum()),
            "y_scale": prep.y_scale, "roas_obs": float(roas_obs),
            "sd": sd_frac * float(roas_obs)}