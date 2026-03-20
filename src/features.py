import pandas as pd
import numpy as np


def add_lag_features(
        dataset: pd.DataFrame,
        group_col: str,
        target_col: str,
        lag: int,
        time_col: str = "timestamp"
):
    out = dataset.copy().sort_values([group_col, time_col])
    out[f"{target_col}_lag_{lag}"] = out.groupby(group_col)[target_col].shift(lag)
    return out


def add_calendar_features(
        dataset: pd.DataFrame,
        time_col: str = "timestamp"
):
    out = dataset.copy()
    ts = out[time_col]

    out["year"] = ts.dt.year
    out["month"] = ts.dt.year
    out["is_year_end"] = ts.dt.is_year_end
    out["is_year_start"] = ts.dt.is_year_start
    out["is_quarter_start"] = ts.dt.is_quarter_start
    out["is_quarter_end"] = ts.dt.is_quarter_end

    return out


def add_fourier_features(
        dataset: pd.DataFrame,
        period: int,
        order: int,
        time_col: str = "timestamp"
):
    out = dataset.copy()
    t0 = out[time_col].min()
    t = ((out[time_col]) - t0).dt.total_seconds()
    seconds_per_day = 24 * 60 * 60
    x = t / (period * seconds_per_day)

    for k in range(1, order + 1):
        out[f"Fourier_sin_{k}"] = np.sin(2 * np.pi * k * x)
        out[f"Fourier_cos_{k}"] = np.cos(2 * np.pi * k * x)

    return out
