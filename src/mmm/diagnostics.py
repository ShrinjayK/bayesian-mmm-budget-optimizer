"""EDA diagnostics: stationarity, STL, VIF, detrended cross-correlation."""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import STL
from statsmodels.stats.outliers_influence import variance_inflation_factor

from mmm.transforms import geometric_adstock


def stationarity_table(y: pd.Series) -> pd.DataFrame:
    adf_stat, adf_p, *_ = adfuller(y, autolag="AIC")
    kpss_c, kpss_c_p, *_ = kpss(y, regression="c", nlags="auto")
    kpss_ct, kpss_ct_p, *_ = kpss(y, regression="ct", nlags="auto")
    return pd.DataFrame(
        {
            "test": ["ADF (H0: unit root)", "KPSS level (H0: stationary)", "KPSS trend (H0: trend-stationary)"],
            "statistic": [adf_stat, kpss_c, kpss_ct],
            "p_value": [adf_p, kpss_c_p, kpss_ct_p],
        }
    )


def stl_summary(y: pd.Series, period: int = 52) -> tuple[pd.DataFrame, dict]:
    res = STL(y, period=period, robust=True).fit()
    comp = pd.DataFrame({"trend": res.trend, "seasonal": res.seasonal, "resid": res.resid})
    stats = {
        "seasonal_amplitude_pct_of_mean": float((res.seasonal.max() - res.seasonal.min()) / y.mean() * 100),
        "seasonal_variance_share": float(res.seasonal.var() / y.var()),
        "trend_variance_share": float(res.trend.var() / y.var()),
    }
    return comp, stats


def vif_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = df[cols].astype(float).copy()
    X = (X - X.mean()) / X.std()
    X.insert(0, "const", 1.0)
    vals = [variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])]
    return pd.DataFrame({"feature": cols, "VIF": vals}).sort_values("VIF", ascending=False)


def detrend_deseasonalize(y: pd.Series, period: int = 52) -> pd.Series:
    return STL(y, period=period, robust=True).fit().resid


def lagged_ccf(x: pd.Series, y_resid: pd.Series, max_lag: int = 8) -> pd.Series:
    """corr(x_{t-lag}, y_resid_t) for lag 0..max_lag. x is also STL-residualized."""
    x_resid = detrend_deseasonalize(x)
    out = {lag: x_resid.shift(lag).corr(y_resid) for lag in range(max_lag + 1)}
    return pd.Series(out, name="ccf")


def adstocked_frame(df: pd.DataFrame, cols: list[str], theta: float = 0.5) -> pd.DataFrame:
    return pd.DataFrame({c: geometric_adstock(df[c].values, theta) for c in cols})