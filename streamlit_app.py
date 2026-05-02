from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from customer_churn.churn_classifier import (  # noqa: E402
    TARGET_COLUMN,
    candidate_classifiers,
    get_feature_names,
    inspect_training_data,
    make_preprocessor,
    run_model_competition,
    screen_features_with_xgboost,
    split_xy,
    tune_champion,
)
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix  # noqa: E402


plt.style.use("dark_background")

st.set_page_config(page_title="Customer Churn Classifier", layout="wide")
st.title("Customer Churn Classifier")
st.caption("Upload train and test CSVs. The app runs the same pipeline as the project: median / mode imputation, XGBoost feature screening, sklearn model competition (optimizing for minimum false negatives), grid-search tuning, and a live what-if explorer with sliders.")


def map_screened_to_originals(x_train: pd.DataFrame, selected_features: list[str]) -> list[str]:
    originals: list[str] = []
    for name in selected_features:
        if name in x_train.columns:
            if name not in originals:
                originals.append(name)
            continue
        for column in x_train.columns:
            if name.startswith(column + "_"):
                if column not in originals:
                    originals.append(column)
                break
    return originals


def build_baseline_row(x_train: pd.DataFrame) -> dict[str, object]:
    baseline: dict[str, object] = {}
    for column in x_train.columns:
        series = x_train[column]
        if pd.api.types.is_numeric_dtype(series):
            baseline[column] = float(series.median(skipna=True))
        else:
            mode = series.mode(dropna=True)
            baseline[column] = mode.iloc[0] if not mode.empty else ""
    return baseline


def predict_probability(bundle: dict, overrides: dict[str, object]) -> float:
    baseline = build_baseline_row(bundle["x_train"])
    baseline.update(overrides)
    row = pd.DataFrame([baseline], columns=bundle["x_train"].columns)
    prepared = bundle["preprocessor"].transform(row)
    selected = prepared[:, bundle["screened_indices"]]
    model = bundle["champion_model"]
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(selected)[0, 1])
    if hasattr(model, "decision_function"):
        value = float(model.decision_function(selected)[0])
        return 1.0 / (1.0 + np.exp(-value))
    return float(model.predict(selected)[0])


def make_screening_plot(train: pd.DataFrame, column: str, bins: int = 12) -> plt.Figure:
    overall_rate = train[TARGET_COLUMN].mean()
    series = train[column]
    if pd.api.types.is_numeric_dtype(series):
        if series.nunique() <= bins:
            grouped = train.groupby(column)[TARGET_COLUMN].agg(["mean", "count"]).reset_index()
            x_labels = grouped[column].astype(str).tolist()
        else:
            binned = pd.qcut(series, q=bins, duplicates="drop")
            grouped = train.groupby(binned, observed=True)[TARGET_COLUMN].agg(["mean", "count"]).reset_index()
            x_labels = [f"{iv.left:.0f}–{iv.right:.0f}" for iv in grouped[column]]
        churn_rate = grouped["mean"].to_numpy()
        counts = grouped["count"].to_numpy()
    else:
        grouped = train.groupby(column, dropna=False)[TARGET_COLUMN].agg(["mean", "count"]).reset_index()
        grouped = grouped.sort_values("mean", ascending=False)
        x_labels = grouped[column].astype(str).tolist()
        churn_rate = grouped["mean"].to_numpy()
        counts = grouped["count"].to_numpy()
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.bar(x_labels, counts, color="#4C78A8", alpha=0.7, label="Customer count")
    ax1.set_ylabel("Customer count")
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(x_labels, churn_rate, color="#D62728", marker="o", linewidth=2, label="Churn rate")
    ax2.axhline(overall_rate, color="#AAAAAA", linestyle="--", linewidth=1, label=f"Overall rate ({overall_rate:.2f})")
    ax2.set_ylabel("Churn rate")
    ax2.set_ylim(0, 1)
    ax1.set_title(f"{column}")
    ax1.set_xlabel(column)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7)
    fig.tight_layout()
    return fig


@st.cache_data(show_spinner=False)
def run_pipeline(train_bytes: bytes, test_bytes: bytes, optimize_hyperparameters: bool):
    train = pd.read_csv(io.BytesIO(train_bytes))
    test = pd.read_csv(io.BytesIO(test_bytes))
    inspection = inspect_training_data(train)
    x_train, y_train, x_test, y_test = split_xy(train, test)
    selected_features, importance, x_train_screened, x_test_screened = screen_features_with_xgboost(x_train, y_train, x_test)
    competition = run_model_competition(x_train_screened, y_train, x_test_screened, y_test)
    champion_name = competition.iloc[0]["model"]
    if optimize_hyperparameters:
        search = tune_champion(champion_name, x_train_screened, y_train)
        champion_model = search.best_estimator_
        best_params = search.best_params_
    else:
        champion_model = candidate_classifiers()[champion_name]
        champion_model.fit(x_train_screened, y_train)
        best_params = {"note": "hyperparameter optimization skipped"}
    predictions = champion_model.predict(x_test_screened)
    cm = confusion_matrix(y_test, predictions)
    preprocessor = make_preprocessor(x_train)
    preprocessor.fit(x_train)
    feature_names = get_feature_names(preprocessor)
    screened_indices = [feature_names.index(name) for name in selected_features]
    originals = map_screened_to_originals(x_train, selected_features)
    train_with_target = x_train.copy()
    train_with_target[TARGET_COLUMN] = y_train.values
    return {
        "train": train,
        "test": test,
        "inspection": inspection,
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "importance": importance,
        "selected_features": selected_features,
        "competition": competition,
        "champion_name": champion_name,
        "best_params": best_params,
        "optimized": optimize_hyperparameters,
        "champion_model": champion_model,
        "confusion_matrix": cm,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "screened_indices": screened_indices,
        "originals": originals,
        "train_with_target": train_with_target,
    }




with st.sidebar:
    st.header("1. Upload Data")
    train_file = st.file_uploader("Training CSV", type=["csv"], key="train_csv")
    test_file = st.file_uploader("Test CSV", type=["csv"], key="test_csv")
    st.header("2. Options")
    optimize_hyperparameters = st.checkbox(
        "Optimize hyperparameters (grid search)",
        value=False,
        help="Runs GridSearchCV on the champion model. Hint: this will take noticeably longer to run.",
    )
    if optimize_hyperparameters:
        st.caption("Hyperparameter tuning will take longer to run.")
    run_button = st.button("Run analysis", type="primary", disabled=not (train_file and test_file))

if run_button and train_file and test_file:
    st.session_state["bundle"] = None
    spinner_text = (
        "Running pipeline: imputation, XGBoost screening, model competition, grid search..."
        if optimize_hyperparameters
        else "Running pipeline: imputation, XGBoost screening, model competition..."
    )
    with st.spinner(spinner_text):
        st.session_state["bundle"] = run_pipeline(
            train_file.getvalue(), test_file.getvalue(), optimize_hyperparameters
        )

bundle = st.session_state.get("bundle")

if not bundle:
    st.info("Upload a training CSV and test CSV in the sidebar, then click **Run analysis**. Expect a column named `Churn`.")
    st.stop()

st.success("Analysis complete.")

col1, col2, col3 = st.columns(3)
col1.metric("Training rows", f"{bundle['inspection']['shape'][0]:,}")
col2.metric("Features in raw data", bundle["inspection"]["shape"][1])
col3.metric("Champion", bundle["champion_name"])

st.subheader("Training data inspection")
st.json(bundle["inspection"], expanded=False)
st.markdown(
    "**Imputation methods used**: numeric predictors imputed with the training median; categorical predictors imputed with the most frequent category; rows with missing `Churn` are dropped."
)

st.subheader("XGBoost feature screening")
importance_top = bundle["importance"].head(20)
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.bar(importance_top["feature"], importance_top["importance"], color="#4C78A8")
ax1.set_ylabel("Importance")
ax1.tick_params(axis="x", rotation=70)
ax2 = ax1.twinx()
ax2.plot(importance_top["feature"], importance_top["cumulative_importance"], color="#F58518", marker="o")
ax2.set_ylabel("Cumulative")
ax2.set_ylim(0, 1.05)
fig.tight_layout()
st.pyplot(fig)
st.caption(f"Selected {len(bundle['selected_features'])} features: {', '.join(bundle['selected_features'])}")

st.subheader("Model competition (test metrics)")
st.dataframe(bundle["competition"].reset_index(drop=True), use_container_width=True)
st.caption("Selection prioritizes minimum false negatives, then recall and balanced accuracy.")

st.subheader("Champion confusion matrix (test set)")
st.json({"optimized": bundle["optimized"], "best_params": bundle["best_params"]}, expanded=False)
fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(bundle["confusion_matrix"], display_labels=["No Churn", "Churn"]).plot(ax=ax_cm, cmap="Blues", values_format="d")
ax_cm.set_title("Optimized Champion on Test Data")
st.pyplot(fig_cm)

st.subheader("What-if explorer: live churn probability")
st.caption("Adjust any feature to see its effect on the predicted churn probability.")

originals = bundle["originals"]
baseline = build_baseline_row(bundle["x_train"])

if "overrides" not in st.session_state or set(st.session_state["overrides"].keys()) != set(originals):
    st.session_state["overrides"] = {name: baseline[name] for name in originals}

overrides = st.session_state["overrides"]

slider_cols = st.columns(min(3, len(originals)))
for idx, feature in enumerate(originals):
    column_widget = slider_cols[idx % len(slider_cols)]
    series = bundle["x_train"][feature]
    with column_widget:
        if pd.api.types.is_numeric_dtype(series):
            lo = float(series.quantile(0.01))
            hi = float(series.quantile(0.99))
            current = float(overrides.get(feature, baseline[feature]))
            current = min(max(current, lo), hi)
            overrides[feature] = st.slider(
                label=feature,
                min_value=float(round(lo, 2)),
                max_value=float(round(hi, 2)),
                value=float(round(current, 2)),
                key=f"slider_{feature}",
            )
        else:
            options = sorted(series.dropna().unique().tolist())
            current = overrides.get(feature, baseline[feature])
            if current not in options and options:
                current = options[0]
            overrides[feature] = st.selectbox(
                label=feature,
                options=options,
                index=options.index(current) if current in options else 0,
                key=f"select_{feature}",
            )

live_probability = predict_probability(bundle, overrides)
st.metric("Live predicted churn probability", f"{live_probability:.1%}")

st.markdown("---")
st.markdown("### Feature screening plots")
st.caption("Bars = customer count per bin/category · Red line = observed churn rate · Dashed line = overall churn rate baseline. Built on training data.")
screen_cols = st.columns(min(3, len(originals)))
for idx, feature in enumerate(originals):
    with screen_cols[idx % len(screen_cols)]:
        fig_screen = make_screening_plot(bundle["train_with_target"], feature)
        st.pyplot(fig_screen)
        plt.close(fig_screen)
