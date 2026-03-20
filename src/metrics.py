import pandas as pd
import numpy as np


def mSMAPE(group: pd.DataFrame, pred_column: str = "predicted_value", true_column: str = "true_value", eps=1e-8) -> float:
    numerator = np.abs(group[true_column] - group[pred_column])
    denominator = np.maximum(np.abs(group[true_column]) + np.abs(group[pred_column]) + eps, 0.5 + eps) / 2
    msmape = 100 * np.mean(numerator / denominator)

    return pd.Series({"mSMAPE": msmape})


def calculate_wape(
    group: pd.DataFrame, pred_column: str = "predicted_value", true_column: str = "true_value"
) -> pd.Series:
    """Вычисляет метрику WAPE.

    Args:
        group: Датафрейм с прогнозами и реальными значениями.
        pred_column: Название колонки с прогнозами.
        true_column: Название колонки с реальными значениями.

    Returns:
        pd.Series с рассчитанной метрикой WAPE.

    """
    numerator = np.sum(np.abs(group[true_column] - group[pred_column]))
    denominator = np.sum(np.abs(group[true_column]))
    wape = np.divide(numerator, denominator)
    return pd.Series({"WAPE": wape})
