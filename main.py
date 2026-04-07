import argparse
import logging
from pathlib import Path

import pandas as pd

from src.evaluate import evaluate_all_models, select_best_model
from src.models import get_models
from src.train import train_models
from src.utils import ensure_directories, load_processed_data, save_model, setup_logging
from src.visualize import plot_confusion_matrices, plot_model_comparison


def save_feature_importance(model_name: str, model, feature_names, reports_dir: Path, top_k: int = 15) -> None:
    if not hasattr(model, "feature_importances_"):
        return
    importances = model.feature_importances_
    fi_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_k)
    )
    fi_df.to_csv(reports_dir / f"top_{top_k}_features_{model_name}.csv", index=False)


def run(random_state: int = 42) -> None:
    setup_logging()
    models_dir, reports_dir, plots_dir = ensure_directories()

    X_train, X_test, y_train, y_test = load_processed_data()
    models = get_models(random_state=random_state)
    trained_models = train_models(models=models, X_train=X_train, y_train=y_train)

    metrics_df, confusion_matrices = evaluate_all_models(
        models=trained_models,
        X_test=X_test,
        y_test=y_test,
        reports_dir=reports_dir,
    )
    metrics_df.to_csv(reports_dir / "metrics.csv", index=False)

    best_model_name = select_best_model(metrics_df)
    best_model = trained_models[best_model_name]
    logging.info("Best model by weighted F1-score: %s", best_model_name)

    for name, model in trained_models.items():
        save_model(model, models_dir / f"{name}.pkl")
    save_model(best_model, models_dir / "best_model.pkl")

    save_feature_importance("RandomForest", trained_models["RandomForest"], X_train.columns, reports_dir, top_k=15)
    save_feature_importance("XGBoost", trained_models["XGBoost"], X_train.columns, reports_dir, top_k=15)

    plot_model_comparison(metrics_df, plots_dir / "model_f1_comparison.png")
    plot_confusion_matrices(confusion_matrices, plots_dir)
    logging.info("Pipeline complete. Artifacts saved to models/ and reports/.")


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate UNSW-NB15 intrusion detection models.")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(random_state=args.random_state)
