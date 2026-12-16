"""Common inputs and output conventions for both classifiers."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_TREES = 100
CV_FOLDS = 5
UCI_IDS = {"spambase": 94, "dry_bean": 602}

SPLIT_PATH = TABLES_DIR / "data_split_indices.csv"
CV_PATH = TABLES_DIR / "train_cv_folds.csv"
SPLIT_COLUMNS = ("dataset", "row_id", "split")
METRICS_PATHS = {"DT": TABLES_DIR / "dt_metrics.csv", "RF": TABLES_DIR / "rf_metrics.csv"}
METRICS_COLUMNS = (
    "dataset", "model", "n_train", "n_test", "n_correct", "n_errors",
    "train_accuracy", "test_accuracy", "test_error_rate", "fit_seconds", "predict_seconds",
)
