"""Load, validate, and feature-engineer the Robyn simulated weekly MMM dataset."""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "dt_simulated_weekly.csv"
RAW_RDATA = ROOT / "data" / "raw" / "dt_simulated_weekly.RData"
RAW_URL = (
    "https://github.com/facebookexperimental/Robyn/raw/main/"
    "R/data/dt_simulated_weekly.RData"
)

SPEND_COLS = ["tv_S", "ooh_S", "print_S", "facebook_S", "search_S"]
OWNED_COLS = ["newsletter"]
CONTROL_COLS = ["competitor_sales_B"]
DIAGNOSTIC_ONLY = ["facebook_I", "search_clicks_P"]  # excluded from models
TARGET = "revenue"
EXPECTED_COLS = (
    ["DATE", TARGET] + SPEND_COLS + OWNED_COLS + CONTROL_COLS
    + ["events"] + DIAGNOSTIC_ONLY
)
N_WEEKS = 208
N_TRAIN = 182  # weeks 1-182 train, 183-208 holdout (26 weeks)


def download_and_cache() -> None:
    """Download the .RData file once and convert to CSV."""
    import pyreadr

    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(RAW_URL, RAW_RDATA)
    result = pyreadr.read_r(str(RAW_RDATA))
    df = result["dt_simulated_weekly"]
    df["DATE"] = pd.to_datetime(df["DATE"])
    df.to_csv(RAW_CSV, index=False)
    print(f"Saved {len(df)} rows to {RAW_CSV}")


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_CSV, parse_dates=["DATE"])
    validate(df)
    return df.sort_values("DATE").reset_index(drop=True)


def validate(df: pd.DataFrame) -> None:
    """Fail loudly if the data is not what the project assumes."""
    missing = set(EXPECTED_COLS) - set(df.columns)
    assert not missing, f"Missing columns: {missing}"
    assert len(df) == N_WEEKS, f"Expected {N_WEEKS} rows, got {len(df)}"
    assert df[EXPECTED_COLS].drop(columns=["events"]).notna().all().all(), "Nulls found"
    gaps = df["DATE"].sort_values().diff().dropna().dt.days.unique()
    assert list(gaps) == [7], f"Non-weekly spacing: {gaps}"
    assert (df[SPEND_COLS + OWNED_COLS] >= 0).all().all(), "Negative spend"
    print(f"OK: {df['DATE'].min().date()} -> {df['DATE'].max().date()}, {len(df)} weeks")


def add_features(df: pd.DataFrame, n_harmonics: int = 2, period: float = 52.0) -> pd.DataFrame:
    """Add linear trend, Fourier seasonality, and one-hot event dummies."""
    out = df.copy()
    out["t"] = np.arange(len(out))
    for s in range(1, n_harmonics + 1):
        out[f"sin_{s}"] = np.sin(2 * np.pi * s * out["t"] / period)
        out[f"cos_{s}"] = np.cos(2 * np.pi * s * out["t"] / period)
    dummies = pd.get_dummies(out["events"], prefix="ev").astype(float)
    dummies = dummies.drop(columns=[c for c in dummies if c.endswith("_na")], errors="ignore")
    return pd.concat([out, dummies], axis=1)

def add_competitor_resid(
    df: pd.DataFrame, n_train: int = N_TRAIN, n_harmonics: int = 2
) -> pd.DataFrame:
    """Residualize competitor_sales_B against Fourier terms.

    The regression is fit on TRAIN rows only, then the same coefficients are
    applied to all rows, so no holdout information leaks into the feature.
    """
    out = df.copy()
    fcols = [f"{f}_{s}" for s in range(1, n_harmonics + 1) for f in ("sin", "cos")]
    X = np.column_stack([np.ones(len(out)), out[fcols].to_numpy()])
    y = out["competitor_sales_B"].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X[:n_train], y[:n_train], rcond=None)
    out["competitor_resid"] = y - X @ beta
    return out

def train_test_split_ts(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Contiguous temporal split. Never shuffle."""
    return df.iloc[:N_TRAIN].copy(), df.iloc[N_TRAIN:].copy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if args.download:
        download_and_cache()
    validate(pd.read_csv(RAW_CSV, parse_dates=["DATE"]))