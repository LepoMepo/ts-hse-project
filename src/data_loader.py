import pandas as pd
from pathlib import Path

from src.config import DATA_DIR, DATASET_NAME, HISTORY, SEASONAL_PERIOD


def load_data():
    dataset = pd.read_csv(Path(DATA_DIR, DATASET_NAME), encoding="utf-8")
    dataset["timestamp"] = pd.to_datetime(dataset["timestamp"])

    return dataset


def align_dataset(dataset: pd.DataFrame):
    start_timestamp = dataset.groupby("id")["timestamp"].min().max()
    end_timestamp = dataset.groupby("id")["timestamp"].max().min()

    tmp_df = []

    for col in dataset["id"].unique():
        tmp_df.append(dataset[dataset["id"] == col][(dataset["timestamp"] >= start_timestamp) & (dataset["timestamp"] <= end_timestamp)])

    return pd.concat(tmp_df, ignore_index=True)


def train_val_test_split(dataset: pd.DataFrame):
    """
    Разделение датасета на train, val, test с историей равной HISTORY
    """
    df_train, df_val, df_test = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    for idx in dataset["id"].unique():
        tmp_dataset = dataset[dataset["id"] == idx].copy()
        last_timestamp = tmp_dataset["timestamp"].max() - pd.DateOffset(months=HISTORY + SEASONAL_PERIOD)
        df_train_val = tmp_dataset[tmp_dataset["timestamp"] < last_timestamp]
        tmp_df_val = df_train_val[df_train_val["timestamp"] >= last_timestamp - pd.DateOffset(months=HISTORY + SEASONAL_PERIOD)]
        tmp_df_train = df_train_val[df_train_val["timestamp"] < last_timestamp - pd.DateOffset(months=SEASONAL_PERIOD)]
        tmp_df_test = tmp_dataset[tmp_dataset["timestamp"] >= last_timestamp]
        
        df_train = pd.concat([df_train, tmp_df_train], ignore_index=True)
        df_val = pd.concat([df_val, tmp_df_val], ignore_index=True)
        df_test = pd.concat([df_test, tmp_df_test], ignore_index=True)

    return df_train, df_val, df_test
