from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.model_selection import TimeSeriesSplit

from mmm.transforms import geometric_adstock, hill
from mmm.units import roas

TARGET = "revenue"
PAID = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"]
MEDIA = PAID + ["newsletter"]
CONTROLS = ["sin_1", "cos_1", "sin_2", "cos_2", "competitor_resid", "ev_event1", "ev_event2"]
GRID = {"decay": [0.2, 0.4, 0.6, 0.8], "slope": [1.0, 2.0], "half_sat": [0.3, 0.6]}
DEFAULT = {"decay": 0.4, "slope": 1.0, "half_sat": 0.6}
L_MAX = 8


def _sat(df: pd.DataFrame, col: str, p: dict, n_train: int) -> np.ndarray:
    ad = geometric_adstock(df[col].to_numpy(float), p["decay"], L_MAX)
    return hill(ad / ad[:n_train].max(), p["half_sat"], p["slope"])


def _saturated(df, params, n_train) -> np.ndarray:
    return np.column_stack([_sat(df, c, params[c], n_train) for c in MEDIA])


def _design(df: pd.DataFrame, sat: np.ndarray, n_train: int) -> np.ndarray:
    ctrl = df[CONTROLS].to_numpy(float).copy()
    j = CONTROLS.index("competitor_resid")
    mu, sd = ctrl[:n_train, j].mean(), ctrl[:n_train, j].std()
    ctrl[:, j] = (ctrl[:, j] - mu) / sd
    return np.column_stack([np.ones(len(df)), sat, ctrl])  # col 0 = intercept


def fit_ridge_nn(X: np.ndarray, y: np.ndarray, alpha: float, n_media: int) -> np.ndarray:
    """min ||y - Xw||^2 + alpha*||w[1:]||^2  s.t. w[1:1+n_media] >= 0."""
    k = X.shape[1]
    A = np.vstack([X, np.sqrt(alpha) * np.eye(k)[1:]])
    b = np.concatenate([y, np.zeros(k - 1)])
    lb = np.full(k, -np.inf)
    lb[1 : 1 + n_media] = 0.0
    return lsq_linear(A, b, bounds=(lb, np.full(k, np.inf))).x


def _cv_rmse(df, y, params, alpha, n_train, splits) -> float:
    X = _design(df, _saturated(df, params, n_train), n_train)
    errs = []
    for tr, te in splits:
        w = fit_ridge_nn(X[tr], y[tr], alpha, len(MEDIA))
        errs.append(np.sqrt(np.mean((y[te] - X[te] @ w) ** 2)))
    return float(np.mean(errs))


@dataclass
class Baseline:
    params: dict
    alpha: float
    coefs: np.ndarray
    y_scale: float
    n_train: int
    cv_rmse: float

    def saturated(self, df: pd.DataFrame) -> pd.DataFrame:
        """Full-length frame (train rows first) of saturated media."""
        return pd.DataFrame(_saturated(df, self.params, self.n_train), columns=MEDIA, index=df.index)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Revenue in dollars for every row of the full frame; slice for holdout."""
        X = _design(df, self.saturated(df).to_numpy(), self.n_train)
        return X @ self.coefs * self.y_scale

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        sat = self.saturated(df)
        w = self.coefs[1 : 1 + len(MEDIA)]
        return pd.DataFrame(sat.to_numpy() * w * self.y_scale, columns=MEDIA, index=df.index)

    def roas_table(self, df: pd.DataFrame, rows: slice) -> pd.Series:
        sat = self.saturated(df).iloc[rows]
        out = {}
        for i, c in enumerate(PAID):
            out[c] = roas(self.coefs[1 + i], sat[c], df[c].iloc[rows], self.y_scale)
        return pd.Series(out, name="ridge_roas")


def tune(df, n_train, alphas=(0.01, 0.1, 1.0), sweeps=2, n_splits=4, test_size=26) -> Baseline:
    """Coordinate-descent tuning. Rows >= n_train are never used for fitting or scoring."""
    y_scale = float(df[TARGET].iloc[:n_train].mean())
    y = df[TARGET].to_numpy(float) / y_scale
    splits = list(TimeSeriesSplit(n_splits=n_splits, test_size=test_size).split(np.arange(n_train)))

    best = None
    for alpha in alphas:
        params = {c: dict(DEFAULT) for c in MEDIA}
        score = _cv_rmse(df, y, params, alpha, n_train, splits)
        for _ in range(sweeps):
            improved = False
            for c in MEDIA:
                for d, s, h in product(GRID["decay"], GRID["slope"], GRID["half_sat"]):
                    cand = {**params, c: {"decay": d, "slope": s, "half_sat": h}}
                    sc = _cv_rmse(df, y, cand, alpha, n_train, splits)
                    if sc < score - 1e-9:
                        params, score, improved = cand, sc, True
            if not improved:
                break
        if best is None or score < best[0]:
            best = (score, alpha, params)

    score, alpha, params = best
    X = _design(df, _saturated(df, params, n_train), n_train)
    coefs = fit_ridge_nn(X[:n_train], y[:n_train], alpha, len(MEDIA))
    return Baseline(params, alpha, coefs, y_scale, n_train, score)