from statsmodels.graphics.tsaplots import plot_acf
import matplotlib.pyplot as plt
import pandas as pd


def visualize_acf(series: pd.Series, name: str, n_lags=50):
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_acf(series.dropna(), lags=n_lags, ax=ax)
    ax.set_title(f"График ACF Plot для ряда {name}")
    ax.legend()
    
    plt.show()