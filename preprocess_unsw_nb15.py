import argparse
import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class PreprocessConfig:
    train_path: Path
    test_path: Path
    output_dir: Path
    target_col: str = "label"  # "label" for binary, or "attack_cat" for multiclass
    apply_pca: bool = False
    pca_components: float = 0.95
    apply_smote: bool = True
    corr_threshold: float = 0.9
    random_state: int = 42


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def load_datasets(train_path: Path, test_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    logging.info("Loading training data: %s", train_path)
    train_df = pd.read_csv(train_path)
    logging.info("Loading testing data: %s", test_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def class_distribution(df: pd.DataFrame, col: str) -> Dict[str, float]:
    if col not in df.columns:
        return {}
    dist = (df[col].value_counts(normalize=True, dropna=False) * 100).round(4).to_dict()
    return {str(k): float(v) for k, v in dist.items()}


def get_eda_summary(df: pd.DataFrame, name: str) -> Dict:
    summary = {
        "name": name,
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "columns": list(df.columns),
        "dtypes": {k: str(v) for k, v in df.dtypes.to_dict().items()},
        "missing_values": {k: int(v) for k, v in df.isna().sum().to_dict().items() if v > 0},
        "class_distribution_label_pct": class_distribution(df, "label"),
        "class_distribution_attack_cat_pct": class_distribution(df, "attack_cat"),
    }
    return summary


def drop_irrelevant_columns(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    candidates = ["id"]
    drop_cols = [c for c in candidates if c in train_df.columns and c in test_df.columns]
    if drop_cols:
        logging.info("Dropping irrelevant columns: %s", drop_cols)
    return train_df.drop(columns=drop_cols, errors="ignore"), test_df.drop(columns=drop_cols, errors="ignore"), drop_cols


def enforce_identical_columns(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    common_cols = sorted(set(train_df.columns).intersection(set(test_df.columns)))
    train_only = sorted(set(train_df.columns) - set(test_df.columns))
    test_only = sorted(set(test_df.columns) - set(train_df.columns))

    if train_only:
        logging.warning("Columns only in train (dropped): %s", train_only)
    if test_only:
        logging.warning("Columns only in test (dropped): %s", test_only)

    return train_df[common_cols].copy(), test_df[common_cols].copy()


def split_features_targets(
    train_df: pd.DataFrame, test_df: pd.DataFrame, target_col: str
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    if target_col not in train_df.columns or target_col not in test_df.columns:
        raise ValueError(f"Target column '{target_col}' must exist in both train and test.")

    # Remove non-target labels to avoid leakage between objectives.
    other_target = "attack_cat" if target_col == "label" else "label"
    drop_feature_cols = [target_col]
    if other_target in train_df.columns and other_target in test_df.columns:
        drop_feature_cols.append(other_target)

    y_train = train_df[target_col].copy()
    y_test = test_df[target_col].copy()
    X_train = train_df.drop(columns=drop_feature_cols, errors="ignore").copy()
    X_test = test_df.drop(columns=drop_feature_cols, errors="ignore").copy()

    logging.info("Target column selected: %s", target_col)
    logging.info("Feature columns count: %d", X_train.shape[1])
    return X_train, y_train, X_test, y_test


def impute_missing_values(
    X_train: pd.DataFrame, X_test: pd.DataFrame, categorical_cols: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    X_train = X_train.copy()
    X_test = X_test.copy()

    numeric_cols = [c for c in X_train.columns if c not in categorical_cols]

    numeric_medians = X_train[numeric_cols].median(numeric_only=True)
    X_train[numeric_cols] = X_train[numeric_cols].fillna(numeric_medians)
    X_test[numeric_cols] = X_test[numeric_cols].fillna(numeric_medians)

    categorical_modes = {}
    for col in categorical_cols:
        mode_series = X_train[col].mode(dropna=True)
        fill_val = mode_series.iloc[0] if not mode_series.empty else "missing"
        categorical_modes[col] = fill_val
        X_train[col] = X_train[col].fillna(fill_val)
        X_test[col] = X_test[col].fillna(fill_val)

    impute_stats = {
        "numeric_medians": {k: float(v) for k, v in numeric_medians.to_dict().items()},
        "categorical_modes": {k: str(v) for k, v in categorical_modes.items()},
    }
    return X_train, X_test, impute_stats


def one_hot_encode(
    X_train: pd.DataFrame, X_test: pd.DataFrame, categorical_cols: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, OneHotEncoder]:
    if not categorical_cols:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        return X_train.copy(), X_test.copy(), encoder

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train_cat = encoder.fit_transform(X_train[categorical_cols])
    test_cat = encoder.transform(X_test[categorical_cols])

    cat_feature_names = encoder.get_feature_names_out(categorical_cols)
    train_cat_df = pd.DataFrame(train_cat, columns=cat_feature_names, index=X_train.index)
    test_cat_df = pd.DataFrame(test_cat, columns=cat_feature_names, index=X_test.index)

    X_train_num = X_train.drop(columns=categorical_cols)
    X_test_num = X_test.drop(columns=categorical_cols)

    X_train_encoded = pd.concat([X_train_num, train_cat_df], axis=1)
    X_test_encoded = pd.concat([X_test_num, test_cat_df], axis=1)

    X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0.0)
    return X_train_encoded, X_test_encoded, encoder


def remove_high_correlation_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame, threshold: float
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    corr_matrix = X_train.corr(numeric_only=True).abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if (upper[col] > threshold).any()]
    if to_drop:
        logging.info("Dropping highly correlated features (%d): threshold=%s", len(to_drop), threshold)
    return X_train.drop(columns=to_drop, errors="ignore"), X_test.drop(columns=to_drop, errors="ignore"), to_drop


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return (
        pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index),
        pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index),
        scaler,
    )


def apply_optional_pca(
    X_train: pd.DataFrame, X_test: pd.DataFrame, apply_pca: bool, pca_components: float, random_state: int
) -> Tuple[pd.DataFrame, pd.DataFrame, PCA]:
    if not apply_pca:
        return X_train, X_test, None

    pca = PCA(n_components=pca_components, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    cols = [f"pc_{i+1}" for i in range(X_train_pca.shape[1])]
    X_train_out = pd.DataFrame(X_train_pca, columns=cols, index=X_train.index)
    X_test_out = pd.DataFrame(X_test_pca, columns=cols, index=X_test.index)
    logging.info("PCA enabled. Components retained: %d", X_train_pca.shape[1])
    return X_train_out, X_test_out, pca


def encode_target_if_needed(y_train: pd.Series, y_test: pd.Series, target_col: str) -> Tuple[pd.Series, pd.Series, Dict]:
    if target_col == "label":
        y_train_out = pd.to_numeric(y_train, errors="coerce").fillna(0).astype(int)
        y_test_out = pd.to_numeric(y_test, errors="coerce").fillna(0).astype(int)
        label_map = {"0": 0, "1": 1}
        return y_train_out, y_test_out, label_map

    train_classes = pd.Index(y_train.astype(str).unique()).sort_values()
    mapping = {cls: idx for idx, cls in enumerate(train_classes)}
    y_train_encoded = y_train.astype(str).map(mapping)
    y_test_encoded = y_test.astype(str).map(mapping)

    unseen_test = y_test_encoded.isna().sum()
    if unseen_test > 0:
        logging.warning(
            "Found %d test rows with unseen '%s' classes. Encoding them as -1.",
            unseen_test,
            target_col,
        )
        y_test_encoded = y_test_encoded.fillna(-1)

    return y_train_encoded.astype(int), y_test_encoded.astype(int), mapping


def apply_smote_train_only(
    X_train: pd.DataFrame, y_train: pd.Series, apply_smote: bool, random_state: int
) -> Tuple[pd.DataFrame, pd.Series]:
    if not apply_smote:
        logging.info("SMOTE disabled by config.")
        return X_train, y_train

    logging.info("Applying SMOTE on training data only.")
    smote = SMOTE(random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return (
        pd.DataFrame(X_resampled, columns=X_train.columns),
        pd.Series(y_resampled, name=y_train.name),
    )


def save_outputs(
    output_dir: Path,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    scaler: StandardScaler,
    encoder: OneHotEncoder,
    pca: PCA,
    metadata: Dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(output_dir / "X_train.csv", index=False)
    X_test.to_csv(output_dir / "X_test.csv", index=False)
    y_train.to_frame(name="target").to_csv(output_dir / "y_train.csv", index=False)
    y_test.to_frame(name="target").to_csv(output_dir / "y_test.csv", index=False)

    with open(output_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(output_dir / "encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)
    if pca is not None:
        with open(output_dir / "pca.pkl", "wb") as f:
            pickle.dump(pca, f)

    with open(output_dir / "preprocessing_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logging.info("Saved outputs to: %s", output_dir)


def run_pipeline(config: PreprocessConfig) -> None:
    train_df, test_df = load_datasets(config.train_path, config.test_path)

    train_eda = get_eda_summary(train_df, "train")
    test_eda = get_eda_summary(test_df, "test")
    logging.info("Train shape: %s | Test shape: %s", train_df.shape, test_df.shape)
    logging.info("Train label distribution (pct): %s", train_eda["class_distribution_label_pct"])
    logging.info("Test label distribution (pct): %s", test_eda["class_distribution_label_pct"])

    train_df, test_df, dropped_cols = drop_irrelevant_columns(train_df, test_df)
    train_df, test_df = enforce_identical_columns(train_df, test_df)

    X_train, y_train, X_test, y_test = split_features_targets(train_df, test_df, config.target_col)

    # Per requirement, explicitly include known categorical columns when present.
    known_cat = ["proto", "service", "state"]
    inferred_cat = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    categorical_cols = sorted(set(inferred_cat).union({c for c in known_cat if c in X_train.columns}))
    logging.info("Categorical columns: %s", categorical_cols)

    X_train, X_test, impute_stats = impute_missing_values(X_train, X_test, categorical_cols)
    X_train, X_test, encoder = one_hot_encode(X_train, X_test, categorical_cols)
    X_train, X_test, dropped_corr = remove_high_correlation_features(X_train, X_test, config.corr_threshold)
    X_train, X_test, scaler = scale_features(X_train, X_test)
    X_train, X_test, pca_model = apply_optional_pca(
        X_train, X_test, config.apply_pca, config.pca_components, config.random_state
    )

    y_train, y_test, label_mapping = encode_target_if_needed(y_train, y_test, config.target_col)
    X_train, y_train = apply_smote_train_only(X_train, y_train, config.apply_smote, config.random_state)

    metadata = {
        "config": {
            "train_path": str(config.train_path),
            "test_path": str(config.test_path),
            "target_col": config.target_col,
            "apply_pca": config.apply_pca,
            "pca_components": config.pca_components,
            "apply_smote": config.apply_smote,
            "corr_threshold": config.corr_threshold,
            "random_state": config.random_state,
        },
        "eda": {"train": train_eda, "test": test_eda},
        "dropped_irrelevant_columns": dropped_cols,
        "categorical_columns": categorical_cols,
        "imputation": impute_stats,
        "dropped_high_corr_columns": dropped_corr,
        "output_shapes": {
            "X_train": [int(X_train.shape[0]), int(X_train.shape[1])],
            "X_test": [int(X_test.shape[0]), int(X_test.shape[1])],
            "y_train": int(y_train.shape[0]),
            "y_test": int(y_test.shape[0]),
        },
        "target_mapping": label_mapping,
    }

    save_outputs(config.output_dir, X_train, X_test, y_train, y_test, scaler, encoder, pca_model, metadata)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Leakage-safe preprocessing pipeline for UNSW-NB15.")
    parser.add_argument("--train-path", type=Path, default=Path("data/UNSW_NB15_training-set.csv"))
    parser.add_argument("--test-path", type=Path, default=Path("data/UNSW_NB15_testing-set.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("processed"))
    parser.add_argument("--target-col", type=str, default="label", choices=["label", "attack_cat"])
    parser.add_argument("--apply-pca", action="store_true")
    parser.add_argument("--pca-components", type=float, default=0.95)
    parser.add_argument("--no-smote", action="store_true")
    parser.add_argument("--corr-threshold", type=float, default=0.9)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    config = PreprocessConfig(
        train_path=args.train_path,
        test_path=args.test_path,
        output_dir=args.output_dir,
        target_col=args.target_col,
        apply_pca=args.apply_pca,
        pca_components=args.pca_components,
        apply_smote=not args.no_smote,
        corr_threshold=args.corr_threshold,
        random_state=args.random_state,
    )
    run_pipeline(config)


if __name__ == "__main__":
    main()
