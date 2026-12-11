"""Hand-written Bayesian MMM (PyMC) plus NumPy mirror of its response function."""
from __future__ import annotations

from dataclasses import dataclass

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

from mmm.data import N_TRAIN

L_MAX = 8
MEDIA = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S", "newsletter"]
PAID = MEDIA[:5]
CONTROLS = ["sin_1", "cos_1", "sin_2", "cos_2", "competitor_resid", "ev_event1", "ev_event2"]
EPS = 1e-6


def lag_matrix(x: np.ndarray, l_max: int = L_MAX) -> np.ndarray:
    """out[t, l] = x[t-l], zero before the start of the series."""
    n = len(x)
    out = np.zeros((n, l_max + 1))
    for l in range(l_max + 1):
        out[l:, l] = x[: n - l]
    return out


def adstock_weights(theta, l_max: int = L_MAX) -> np.ndarray:
    """Normalized geometric weights, shape (..., l_max+1), summing to 1."""
    w = np.asarray(theta, float)[..., None] ** np.arange(l_max + 1)
    return w / w.sum(axis=-1, keepdims=True)


def hill_np(x, lam, slope):
    xk = (x + EPS) ** slope
    return xk / (xk + lam**slope)


def saturated_np(lagged_m: np.ndarray, theta, lam, slope) -> np.ndarray:
    """lagged_m: (n, l_max+1); params: scalars or (S,). Returns (n, S)."""
    w = adstock_weights(np.atleast_1d(theta))          # (S, 9)
    ad = lagged_m @ w.T                                 # (n, S)
    return hill_np(ad, np.atleast_1d(lam)[None, :], np.atleast_1d(slope)[None, :])


@dataclass
class Prepared:
    lagged: np.ndarray    # (M, n, l_max+1), spend / train max, lagged over the FULL series
    controls: np.ndarray  # (n, K), competitor_resid z-scored with train stats
    spend: np.ndarray     # (n, M) dollars
    y_scale: float        # train mean revenue
    n_train: int


def prepare(df: pd.DataFrame, n_train: int = N_TRAIN) -> Prepared:
    spend = df[MEDIA].to_numpy(float)
    x_max = spend[:n_train].max(axis=0)
    lagged = np.stack([lag_matrix(spend[:, m] / x_max[m]) for m in range(len(MEDIA))])
    ctrl = df[CONTROLS].to_numpy(float).copy()
    j = CONTROLS.index("competitor_resid")
    ctrl[:, j] = (ctrl[:, j] - ctrl[:n_train, j].mean()) / ctrl[:n_train, j].std()
    return Prepared(lagged, ctrl, spend, float(df["revenue"].iloc[:n_train].mean()), n_train)


def build_model(y: np.ndarray, lagged: np.ndarray, controls: np.ndarray,
                lift_tests: list[dict] | None = None) -> pm.Model:
    lags = np.arange(L_MAX + 1)
    coords = {"media": MEDIA, "ctrl": CONTROLS, "obs": np.arange(len(y))}
    with pm.Model(coords=coords) as model:
        L = pm.Data("lagged", lagged)
        C = pm.Data("controls", controls)
        intercept = pm.Normal("intercept", 1.0, 0.5)
        gamma = pm.Normal("gamma", 0.0, 0.5, dims="ctrl")
        beta = pm.HalfNormal("beta", 0.3, dims="media")
        theta = pm.Beta("theta", 2, 3, dims="media")
        lam = pm.Beta("lam", 2, 2, dims="media")
        slope = pm.Gamma("slope", 3, 1.5, dims="media")
        sigma = pm.HalfNormal("sigma", 0.1)

        w = theta[:, None] ** lags[None, :]
        w = w / w.sum(axis=1, keepdims=True)
        ad = (L * w[:, None, :]).sum(axis=-1) + EPS
        xk = ad ** slope[:, None]
        sat = xk / (xk + lam[:, None] ** slope[:, None])
        mu = intercept + pm.math.dot(C, gamma) + (beta[:, None] * sat).sum(axis=0)
        pm.Normal("y", mu, sigma, observed=y, dims="obs")

        for k, lt in enumerate(lift_tests or []):
            r = (beta[lt["m"]] * sat[lt["m"], lt["start"]:lt["end"]].sum()
                 * lt["y_scale"] / lt["spend_sum"])
            pm.Deterministic(f"lift_roas_{k}", r)
            pm.Normal(f"lift_obs_{k}", mu=r, sigma=lt["sd"], observed=lt["roas_obs"])
    return model


def fit(prep: Prepared, y: np.ndarray, draws=1000, tune=1000, chains=4,
        target_accept=0.95, seed=42, lift_tests=None) -> az.InferenceData:
    n = prep.n_train
    model = build_model(y[:n], prep.lagged[:, :n], prep.controls[:n], lift_tests)
    with model:
        return pm.sample(draws=draws, tune=tune, chains=chains,
                         target_accept=target_accept, random_seed=seed)


def prior_predictive(prep: Prepared, y: np.ndarray, draws=300, seed=42,
                     lift_tests=None) -> az.InferenceData:
    n = prep.n_train
    model = build_model(y[:n], prep.lagged[:, :n], prep.controls[:n], lift_tests)
    with model:
        return pm.sample_prior_predictive(draws=draws, random_seed=seed)


def _draws(idata: az.InferenceData, name: str) -> np.ndarray:
    return idata.posterior[name].stack(s=("chain", "draw")).transpose("s", ...).values


def posterior_roas(idata: az.InferenceData, prep: Prepared, rows: slice) -> np.ndarray:
    """Average ROAS (revenue $ per spend $) over `rows`, shape (S, 5 paid channels)."""
    beta, theta, lam, slope = (_draws(idata, k) for k in ("beta", "theta", "lam", "slope"))
    out = np.empty((beta.shape[0], len(PAID)))
    for m in range(len(PAID)):
        sat = saturated_np(prep.lagged[m], theta[:, m], lam[:, m], slope[:, m])[rows]
        denom = prep.spend[rows, m].sum()
        out[:, m] = (beta[:, m] * sat.sum(axis=0) * prep.y_scale / denom) if denom > 0 else np.nan
    return out


def convergence_summary(idata: az.InferenceData) -> dict:
    s = az.summary(idata, var_names=["intercept", "gamma", "beta", "theta", "lam", "slope", "sigma"])
    return {
        "max_rhat": float(s["r_hat"].max()),
        "min_ess_bulk": float(s["ess_bulk"].min()),
        "divergences": int(idata.sample_stats["diverging"].sum()),
    }

def predict_mu(idata: az.InferenceData, prep: Prepared, rows: slice = slice(None)) -> np.ndarray:
    """Posterior draws of the mean (scaled revenue), shape (S, n_rows). No noise added.

    Computed on the FULL lagged series, then sliced, so carryover crosses the train/test boundary.
    """
    beta, theta, lam, slope = (_draws(idata, k) for k in ("beta", "theta", "lam", "slope"))
    gamma, intercept = _draws(idata, "gamma"), _draws(idata, "intercept")
    mu = intercept[:, None] + gamma @ prep.controls.T            # (S, n)
    for m in range(len(MEDIA)):
        sat = saturated_np(prep.lagged[m], theta[:, m], lam[:, m], slope[:, m])  # (n, S)
        mu = mu + beta[:, m][:, None] * sat.T
    return mu[:, rows]

GROUPS = {
    "seasonality": ["sin_1", "cos_1", "sin_2", "cos_2"],
    "competitor": ["competitor_resid"],
    "events": ["ev_event1", "ev_event2"],
}


def contribution_means(idata: az.InferenceData, prep: Prepared) -> pd.DataFrame:
    """Posterior-mean contribution of each component in revenue dollars, one row per week."""
    beta, theta, lam, slope = (_draws(idata, k) for k in ("beta", "theta", "lam", "slope"))
    gamma = _draws(idata, "gamma").mean(axis=0)                       # (K,)
    out = {"baseline": np.full(prep.controls.shape[0], _draws(idata, "intercept").mean())}
    for name, cols in GROUPS.items():
        idx = [CONTROLS.index(c) for c in cols]
        out[name] = prep.controls[:, idx] @ gamma[idx]
    for m, ch in enumerate(MEDIA):
        sat = saturated_np(prep.lagged[m], theta[:, m], lam[:, m], slope[:, m])   # (n, S)
        out[ch] = (sat * beta[:, m][None, :]).mean(axis=1)
    return pd.DataFrame(out) * prep.y_scale


def response_curves(idata: az.InferenceData, prep: Prepared, scales, n_draws=None, seed=42) -> dict:
    """Weekly revenue contribution ($) when a channel's TRAIN spend pattern is multiplied by `scales`.

    Keeps the historical flighting. Returns {channel: {"spend": mean weekly $ per scale,
    "resp": (draws, len(scales)) weekly revenue $}}.
    """
    beta, theta, lam, slope = (_draws(idata, k) for k in ("beta", "theta", "lam", "slope"))
    S = beta.shape[0]
    idx = (np.arange(S) if n_draws is None or n_draws >= S
           else np.random.default_rng(seed).choice(S, n_draws, replace=False))
    out = {}
    for m, ch in enumerate(PAID):
        resp = np.empty((len(idx), len(scales)))
        for j, s in enumerate(scales):
            sat = saturated_np(prep.lagged[m] * s, theta[idx, m], lam[idx, m], slope[idx, m])[: prep.n_train]
            resp[:, j] = beta[idx, m] * sat.mean(axis=0) * prep.y_scale
        out[ch] = {"spend": prep.spend[: prep.n_train, m].mean() * np.asarray(scales), "resp": resp}
    return out