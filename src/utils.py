import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def ensure_directories() -> Tuple[Path, Path, Path]:
    models_dir = Path("models")
    reports_dir = Path("reports")
    plots_dir = reports_dir / "plots"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    return models_dir, reports_dir, plots_dir


def load_processed_data(
    x_train_path: Path = Path("processed/X_train.csv"),
    x_test_path: Path = Path("processed/X_test.csv"),
    y_train_path: Path = Path("processed/y_train.csv"),
    y_test_path: Path = Path("processed/y_test.csv"),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X_train = pd.read_csv(x_train_path)
    X_test = pd.read_csv(x_test_path)
    y_train_df = pd.read_csv(y_train_path)
    y_test_df = pd.read_csv(y_test_path)

    y_train = y_train_df.iloc[:, 0].squeeze()
    y_test = y_test_df.iloc[:, 0].squeeze()

    if isinstance(y_train, pd.DataFrame):
        y_train = y_train.iloc[:, 0]
    if isinstance(y_test, pd.DataFrame):
        y_test = y_test.iloc[:, 0]

    logging.info("Loaded processed data.")
    logging.info("X_train shape: %s | y_train shape: %s", X_train.shape, y_train.shape)
    logging.info("X_test shape: %s | y_test shape: %s", X_test.shape, y_test.shape)
    return X_train, X_test, y_train, y_test


def save_model(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logging.info("Saved model: %s", path)


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
