from pathlib import Path


PROJECT_PATH = Path(__file__).parent.parent
SOURCE_PATH = PROJECT_PATH / "src"
DATA_DIR = PROJECT_PATH / "data"
RESULTS_DIR = PROJECT_PATH / "results"
DATASET_NAME = "M4_dataset.csv"


SEASONAL_PERIOD = 12
FREQUENCY = "MS"
HISTORY = 24
HORIZON = 12
MODEL_HORIZONS = [1, 3, 6]
