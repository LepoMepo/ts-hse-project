from pathlib import Path


PROJECT_PATH = Path(__file__).parent.parent
SOURCE_PATH = PROJECT_PATH / "src"
DATA_DIR = PROJECT_PATH / "data"
RESULTS_DIR = PROJECT_PATH / "results"
DATASET_NAME = "M4_dataset.csv"


SEASONAL_PERIOD = 12 # Период  сезонности временных рядов
FREQUENCY = "MS" # Частота временного ряда
HISTORY = 36 # История для обучения
HORIZON = 12 # Используется для шага по расширяющемуся окну во время обучения
MODEL_HORIZONS = [1, 6, 12, 18] # Горизонты прогнозирования моделей
