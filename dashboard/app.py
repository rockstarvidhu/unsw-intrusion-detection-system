from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import json
import seaborn as sns


st.set_page_config(page_title="AI-Powered Intrusion Detection System", layout="wide")

st.markdown(
    """
    <style>
      body {
        background: #0b1220;
        color: #e8eefc;
      }
      .stApp {
        background: #0b1220;
      }
      .stSidebar {
        background: #0f1b33;
      }
      .stMetric {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 10px;
        padding: 0.75rem;
      }
      .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
      }
      .block-container {
        padding-top: 1.5rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts() -> Tuple[Dict[str, object], object, object, Dict]:
    models_dir = Path("models")
    processed_dir = Path("processed")

    model_paths = {
        "Best Model": models_dir / "best_model.pkl",
        "LogisticRegression": models_dir / "LogisticRegression.pkl",
        "RandomForest": models_dir / "RandomForest.pkl",
        "XGBoost": models_dir / "XGBoost.pkl",
    }
    models = {}
    for name, path in model_paths.items():
        if path.exists():
            models[name] = joblib.load(path)

    scaler = joblib.load(processed_dir / "scaler.pkl")
    encoder = joblib.load(processed_dir / "encoder.pkl")
    with open(processed_dir / "preprocessing_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return models, scaler, encoder, metadata


def _extract_metadata(meta_dict: Dict) -> Dict:
    return meta_dict


def preprocess_uploaded_data(upload_df: pd.DataFrame, scaler, encoder, metadata: Dict) -> pd.DataFrame:
    df = upload_df.copy()
    known_targets = ["label", "attack_cat", "target"]
    for col in known_targets:
        if col in df.columns:
            df = df.drop(columns=[col], errors="ignore")

    for col in metadata.get("dropped_irrelevant_columns", []):
        if col in df.columns:
            df = df.drop(columns=[col], errors="ignore")

    categorical_cols: List[str] = metadata.get("categorical_columns", [])
    imputation = metadata.get("imputation", {})
    numeric_medians = imputation.get("numeric_medians", {})
    categorical_modes = imputation.get("categorical_modes", {})

    # Ensure all known categorical columns exist.
    for col in categorical_cols:
        if col not in df.columns:
            df[col] = categorical_modes.get(col, "missing")

    # Fill numeric columns from train medians.
    for col, median_val in numeric_medians.items():
        if col not in df.columns:
            df[col] = median_val
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(median_val)

    # Fill categorical columns from train modes.
    for col in categorical_cols:
        df[col] = df[col].astype(str).replace({"nan": np.nan}).fillna(categorical_modes.get(col, "missing"))

    # If upload appears already preprocessed (same final feature set), skip OHE.
    expected_columns = list(getattr(scaler, "feature_names_in_", []))
    if expected_columns and set(expected_columns).issubset(set(df.columns)):
        X = df.reindex(columns=expected_columns, fill_value=0.0)
    else:
        cat_existing = [c for c in categorical_cols if c in df.columns]
        numeric_df = df.drop(columns=cat_existing, errors="ignore")
        cat_encoded = encoder.transform(df[cat_existing])
        cat_cols = encoder.get_feature_names_out(cat_existing)
        cat_df = pd.DataFrame(cat_encoded, columns=cat_cols, index=df.index)
        X = pd.concat([numeric_df, cat_df], axis=1)

        dropped_corr = metadata.get("dropped_high_corr_columns", [])
        X = X.drop(columns=dropped_corr, errors="ignore")
        if expected_columns:
            X = X.reindex(columns=expected_columns, fill_value=0.0)

    scaled = scaler.transform(X)
    X_scaled = pd.DataFrame(scaled, columns=X.columns, index=X.index)
    return X_scaled


def decode_predictions(preds: np.ndarray, metadata: Dict) -> pd.Series:
    mapping = metadata.get("target_mapping", {})
    if mapping == {"0": 0, "1": 1} or mapping == {0: 0, 1: 1}:
        return pd.Series(np.where(preds == 1, "Attack", "Normal"), name="prediction")

    inv = {v: k for k, v in mapping.items()}
    decoded = [inv.get(int(p), f"Class_{p}") for p in preds]
    return pd.Series(decoded, name="prediction")


def is_binary_target(metadata: Dict) -> bool:
    mapping = metadata.get("target_mapping", {})
    return mapping == {"0": 0, "1": 1} or mapping == {0: 0, 1: 1}


def render_class_distribution(counts: pd.Series, title_suffix: str = "") -> None:
    counts_sorted = counts.sort_values(ascending=False)
    palette = sns.color_palette("viridis", n_colors=max(len(counts_sorted), 2))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(counts_sorted.index.astype(str).tolist(), counts_sorted.values.tolist(), color=palette)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title(f"Predicted Distribution {title_suffix}".strip())
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    st.pyplot(fig)

    fig2, ax2 = plt.subplots(figsize=(6.5, 6.5))
    ax2.pie(
        counts_sorted.values,
        labels=counts_sorted.index.astype(str).tolist(),
        autopct="%1.1f%%",
        startangle=140,
        colors=palette,
    )
    ax2.set_title("Prediction Share by Class")
    plt.tight_layout()
    st.pyplot(fig2)


def main() -> None:
    st.markdown("<h2 style='margin-bottom: 0;'>AI-Powered Intrusion Detection System</h2>", unsafe_allow_html=True)
    st.caption("Detect whether network traffic is normal or malicious using trained ML models.")

    models, scaler, encoder, metadata_obj = load_artifacts()
    metadata = _extract_metadata(metadata_obj)

    if not models:
        st.error("No models found in 'models/'. Run: python main.py")
        return

    st.sidebar.header("Controls")
    selected_model_name = st.sidebar.radio("Select model", list(models.keys()), horizontal=False)
    uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    preview_rows = st.sidebar.slider("Preview rows", min_value=10, max_value=100, value=30, step=10)

    with st.sidebar.expander("Prediction meaning", expanded=True):
        st.markdown(
            """
            - **Normal**: benign network behavior
            - **Attack**: suspicious or malicious traffic requiring investigation
            - For multiclass setups, attack categories (e.g. Reconnaissance, DoS, etc.) are shown as classes.
            """
        )

    if uploaded_file is None:
        st.info("Upload a CSV file from the sidebar to run predictions.")
        return

    uploaded_df = pd.read_csv(uploaded_file)

    tabs = st.tabs(["Upload & Preview", "Predictions", "Distributions"])

    with tabs[0]:
        st.subheader("Uploaded Data")
        st.write(f"Rows: {len(uploaded_df):,} | Columns: {len(uploaded_df.columns):,}")
        st.dataframe(uploaded_df.head(preview_rows))

    with tabs[1]:
        st.subheader("Prediction Results")
        with st.spinner("Running predictions..."):
            X_infer = preprocess_uploaded_data(uploaded_df, scaler=scaler, encoder=encoder, metadata=metadata)
            model = models[selected_model_name]
            preds = model.predict(X_infer)
            pred_series = decode_predictions(preds, metadata)

        result_df = uploaded_df.copy()
        result_df["prediction"] = pred_series.values

        counts = pred_series.value_counts()

        col_a, col_b, col_c = st.columns(3)
        total = int(len(pred_series))
        if is_binary_target(metadata):
            normal_count = int(counts.get("Normal", 0))
            attack_count = total - normal_count
            col_a.metric("Normal", f"{normal_count:,} ({(normal_count/total*100):.1f}%)")
            col_b.metric("Attack", f"{attack_count:,} ({(attack_count/total*100):.1f}%)")
            col_c.metric("Total", f"{total:,}")
        else:
            top_label = str(counts.sort_values(ascending=False).index[0]) if len(counts) else "-"
            col_a.metric("Top predicted", top_label)
            col_b.metric("Total classes", f"{len(counts)}")
            col_c.metric("Total", f"{total:,}")

        st.markdown("**Predictions (preview)**")
        st.dataframe(result_df.head(preview_rows))

        st.markdown("**Counts by class**")
        st.dataframe(counts.rename("count").reset_index().rename(columns={"index": "class"}))

        st.download_button(
            label="Download predictions CSV",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )

    with tabs[2]:
        st.subheader("Attack Distribution")
        if len(counts) == 0:
            st.info("No predictions to display.")
        else:
            render_class_distribution(counts, title_suffix=f"({selected_model_name})")


if __name__ == "__main__":
    main()
