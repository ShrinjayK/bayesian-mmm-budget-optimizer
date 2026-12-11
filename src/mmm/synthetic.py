"""Synthetic revenue with KNOWN parameters, built on the real spend series."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mmm.bayes import CONTROLS, MEDIA, PAID, Prepared, prepare, saturated_np

# Order: tv, ooh, print, facebook, search, newsletter. Fixed BEFORE any model is fit.
TRUE = {
    "theta": [0.5, 0.4, 0.3, 0.5, 0.2, 0.5],
    "lam": [0.4, 0.4, 0.4, 0.5, 0.5, 0.5],
    "slope": [1.5, 1.5, 2.0, 2.0, 1.5, 1.5],
    "beta": [0.20, 0.15, 0.06, 0.05, 0.03, 0.08],
    "intercept": 1.0,
    # sin_1, cos_1, sin_2, cos_2, competitor_resid, ev_event1, ev_event2
    "gamma": [0.05, 0.50, 0.10, 0.05, 0.05, 0.25, -0.20],
    "sigma": 0.08,
}


def make_synthetic(df: pd.DataFrame, seed: int = 42, sigma: float | None = None):
    """Return (df_syn, truth). Spend and controls are the real ones; only revenue is replaced.

    truth["roas"] is the true average ROAS (revenue $ per spend $) on the train window.
    """
    prep = prepare(df)
    rng = np.random.default_rng(seed)
    sigma = TRUE["sigma"] if sigma is None else sigma

    media = np.zeros(len(df))
    sats = []
    for m in range(len(MEDIA)):
        sat = saturated_np(prep.lagged[m], TRUE["theta"][m], TRUE["lam"][m], TRUE["slope"][m])[:, 0]
        sats.append(sat)
        media += TRUE["beta"][m] * sat
    mu = TRUE["intercept"] + prep.controls @ np.array(TRUE["gamma"]) + media
    y = mu + rng.normal(0.0, sigma, len(df))

    df_syn = df.copy()
    df_syn["revenue"] = y * prep.y_scale  # dollars; prep.y_scale is the REAL train mean
    tr = slice(0, prep.n_train)
    roas = {
        c: TRUE["beta"][i] * sats[i][tr].sum() * prep.y_scale / prep.spend[tr, i].sum()
        for i, c in enumerate(PAID)
    }
    truth = {"roas": roas, "params": TRUE, "seed": seed, "dollar_scale": prep.y_scale}
    return df_syn, truth