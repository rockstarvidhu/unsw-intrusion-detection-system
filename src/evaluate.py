import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> Tuple[Dict, pd.DataFrame, str]:
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_text = classification_report(y_test, y_pred, zero_division=0)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    cm_df = pd.DataFrame(cm)
    return metrics, cm_df, json.dumps(report_dict, indent=2), report_text


def evaluate_all_models(
    models: Dict[str, object],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    reports_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    all_metrics = {}
    confusion_matrices = {}
    reports_dir.mkdir(parents=True, exist_ok=True)

    for model_name, model in models.items():
        logging.info("Evaluating model: %s", model_name)
        metrics, cm_df, report_json, report_text = evaluate_model(model, X_test, y_test)
        all_metrics[model_name] = metrics
        confusion_matrices[model_name] = cm_df

        cm_df.to_csv(reports_dir / f"confusion_matrix_{model_name}.csv", index=False)
        with open(reports_dir / f"classification_report_{model_name}.json", "w", encoding="utf-8") as f:
            f.write(report_json)
        with open(reports_dir / f"classification_report_{model_name}.txt", "w", encoding="utf-8") as f:
            f.write(report_text)

        logging.info("\n%s", report_text)

    metrics_df = pd.DataFrame(all_metrics).T.reset_index().rename(columns={"index": "model"})
    return metrics_df, confusion_matrices


def select_best_model(metrics_df: pd.DataFrame) -> str:
    best_idx = metrics_df["f1_weighted"].idxmax()
    return str(metrics_df.loc[best_idx, "model"])
