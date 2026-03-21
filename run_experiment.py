import pandas as pd

from statsforecast.models import Naive, SeasonalNaive, AutoETS, AutoTheta

from src.data_loader import load_data, align_dataset
from src.models import CatBoostRecursive, StatsforecastModel
from src.config import SEASONAL_PERIOD, HISTORY, HORIZON, FREQUENCY, MODEL_HORIZONS, RESULTS_DIR
from src.validation import expanding_window_validation
from src.features import add_lag_features, add_fourier_features, add_calendar_features
from src.metrics import mSMAPE

import warnings
warnings.filterwarnings("ignore")

# ==========DATASET PREPARING========

dataset = load_data()
dataset = align_dataset(dataset)
dataset_with_lags = add_lag_features(dataset, lag=1, group_col="id", target_col="target", time_col="timestamp")
dataset_with_lags_seasonal = add_lag_features(dataset_with_lags, lag=SEASONAL_PERIOD, group_col="id",
                                              target_col="target", time_col="timestamp")
dataset_with_lags_calendar = add_calendar_features(dataset_with_lags, time_col="timestamp")
dataset_with_lags_fourier = add_fourier_features(dataset_with_lags, period=30, order=3, time_col="timestamp")
dataset_with_lags_seasonal_calendar = add_calendar_features(dataset_with_lags_seasonal, time_col="timestamp")
dataset_with_lags_calendar_fourier = add_fourier_features(dataset_with_lags_calendar, period=30, order=3, time_col="timestamp")

#=============BASELINE=============

df_baseline = pd.DataFrame()

for horizon in MODEL_HORIZONS:
    all_naive_results = {}

    for model, model_name in [
        (StatsforecastModel(Naive(), FREQUENCY, horizon), "Naive"),
        (StatsforecastModel(SeasonalNaive(season_length=SEASONAL_PERIOD), FREQUENCY, horizon), "SeasonalNaive"),
        (StatsforecastModel(AutoETS(season_length=SEASONAL_PERIOD), FREQUENCY, horizon), "AutoETS"),
        (StatsforecastModel(AutoTheta(season_length=SEASONAL_PERIOD), FREQUENCY, horizon), "AutoTheta"),
    ]:
        print(f"Evaluating model: {model_name}")
        results_df = expanding_window_validation(
            data=dataset,
            model=model,
            horizon=horizon,
            history=HISTORY,
            start_train_size=HISTORY * 2,
            step_size=HORIZON,
            id_col="id",
            timestamp_col="timestamp",
            value_col="target",
        )

        all_naive_results[model_name] = results_df

    df_all_naive = (
        pd.concat(all_naive_results.values(), keys=all_naive_results.keys(), names=["model", "row_id"])
        .reset_index()
        .drop(columns=["row_id"])
    )
    df_all_naive["horizon"] = horizon

    df_baseline = pd.concat([df_baseline, df_all_naive], ignore_index=True)

baseline_metrics = (
    df_baseline
    .groupby(["model", "fold", "horizon"], as_index=False)
    .apply(mSMAPE, include_groups=False)
    .reset_index(drop=True)
)

baseline_metrics = (
    baseline_metrics
    .groupby(["model", "horizon"], as_index=False)
    .agg({"mSMAPE": ["mean", "std"]})
)

print("Saving metrics and predictions for baseline")

baseline_metrics.drop_duplicates().to_csv(RESULTS_DIR / "baseline_metrics.csv", index=False)
df_all_naive.to_csv(RESULTS_DIR / "baseline_predictions.csv", index=False)
print(baseline_metrics)

#=============CATBOOST=============

df_catboost = pd.DataFrame()

for name, (ds, (date_col, feature_cols)) in {
                             "base": (dataset, (None, None)), 
                             "simple_lags": (dataset_with_lags, (None, ["target_lag_1"],)), 
                             "simple_seasonal_lags": (dataset_with_lags_seasonal, (None, ["target_lag_1", "target_lag_12"])), 
                             "simple_calendar": (dataset_with_lags_calendar, (["year", "month", "is_year_end", "is_year_start", "is_quarter_start", "is_quarter_end"], ["target_lag_1"])), 
                             "simple_lags_fourier": (dataset_with_lags_fourier, (None, ["target_lag_1", "Fourier_sin_1", "Fourier_cos_1", "Fourier_sin_2", "Fourier_cos_2", "Fourier_sin_3", "Fourier_cos_3"])), 
                             "simple_lags_seasonal_calendar": (dataset_with_lags_seasonal_calendar, (["year", "month", "is_year_end", "is_year_start", "is_quarter_start", "is_quarter_end"], ["target_lag_1", "target_lag_12"])),
                             "simple_lags_calendar_fourier": (dataset_with_lags_calendar_fourier, (["year", "month", "is_year_end", "is_year_start", "is_quarter_start", "is_quarter_end"], ["target_lag_1", "Fourier_sin_1", "Fourier_cos_1", "Fourier_sin_2", "Fourier_cos_2", "Fourier_sin_3", "Fourier_cos_3"]))
                            }.items():
    for horizon in MODEL_HORIZONS:
        print(f"Evaluating dataset: '{name}' with horizon: {horizon}")
        results = expanding_window_validation(
            data=ds,
            model=CatBoostRecursive(
                model_horizon=horizon,
                history=HISTORY,
                horizon=horizon,
                freq=FREQUENCY,
            ),
            horizon=horizon,
            history=HISTORY,
            start_train_size=HISTORY * 2,
            step_size=HORIZON,
            id_col="id",
            timestamp_col="timestamp",
            date_col=date_col,
            feature_cols=feature_cols,
            value_col="target",
        )

        results["horizon"] = horizon

        df_catboost = pd.concat(
            [
                df_catboost,
                results.assign(model=name),
            ],
            ignore_index=True,
        )

catboost_metrics = (
    df_catboost
    .groupby(["model", "fold", "horizon"], as_index=False)
    .apply(mSMAPE, include_groups=False)
    .reset_index(drop=True)
)

catboost_metrics = (
    catboost_metrics
    .groupby(["model", "horizon"], as_index=False)
    .agg({"mSMAPE": ["mean", "std"]})
)

print("Saving metrics and predictions for catboost")

catboost_metrics.drop_duplicates().to_csv(RESULTS_DIR / "catboost_metrics.csv", index=False)
df_catboost.to_csv(RESULTS_DIR / "catboost_predictions.csv", index=False)
print(catboost_metrics)

print("End of experiment")