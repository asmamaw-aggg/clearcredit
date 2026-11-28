"""Central configuration: paths, column names, and constants."""
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

# Raw data file (Home Credit Default Risk)
TRAIN_FILE = DATA_RAW / "application_train.csv"

# Columns
ID_COL = "SK_ID_CURR"
TARGET_COL = "TARGET"          # 1 = client had payment difficulties
SENSITIVE_COL = "CODE_GENDER"  # used only for the fairness audit, not as a model feature

# Reproducibility
RANDOM_SEED = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2  # share of training data held out for early stopping

# Experiment tracking
MLFLOW_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT_NAME = "clearcredit"

# Decision bands on default probability
APPROVE_BELOW = 0.08        # about the portfolio's average default rate
DECLINE_AT_OR_ABOVE = 0.20
