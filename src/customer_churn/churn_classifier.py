from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from customer_churn.data import RAW_DATA_DIR


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
TARGET_COLUMN = "Churn"
ID_COLUMN = "CustomerID"
RANDOM_STATE = 42


def find_dataset_files() -> tuple[Path, Path]:
    csv_files = list(RAW_DATA_DIR.glob("*.csv"))
    train_files = [path for path in csv_files if "train" in path.name.lower()]
    test_files = [path for path in csv_files if "test" in path.name.lower()]
    if len(train_files) != 1 or len(test_files) != 1:
        raise FileNotFoundError("Expected exactly one train CSV and one test CSV in data/raw.")
    return train_files[0], test_files[0]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_path, test_path = find_dataset_files()
    return pd.read_csv(train_path), pd.read_csv(test_path)


def inspect_training_data(train: pd.DataFrame) -> dict[str, object]:
    return {
        "shape": train.shape,
        "columns": list(train.columns),
        "dtypes": {column: str(dtype) for column, dtype in train.dtypes.items()},
        "missing_values": train.isna().sum().to_dict(),
        "target_distribution": train[TARGET_COLUMN].value_counts(dropna=False).to_dict(),
    }


def split_xy(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train = train.dropna(subset=[TARGET_COLUMN]).copy()
    test = test.dropna(subset=[TARGET_COLUMN]).copy()
    y_train = train[TARGET_COLUMN].astype(int)
    y_test = test[TARGET_COLUMN].astype(int)
    drop_columns = [TARGET_COLUMN]
    if ID_COLUMN in train.columns:
        drop_columns.append(ID_COLUMN)
    return train.drop(columns=drop_columns), y_train, test.drop(columns=drop_columns), y_test


def make_preprocessor(x_train: pd.DataFrame, scale_numeric: bool = False) -> ColumnTransformer:
    categorical_columns = x_train.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_columns = [column for column in x_train.columns if column not in categorical_columns]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), numeric_columns),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_columns,
            ),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    feature_names = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "categorical":
            encoder = transformer.named_steps["encoder"]
            feature_names.extend(encoder.get_feature_names_out(columns).tolist())
        elif name != "remainder" and transformer != "drop":
            feature_names.extend(list(columns))
    return feature_names


def screen_features_with_xgboost(x_train: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame) -> tuple[list[str], pd.DataFrame, np.ndarray, np.ndarray]:
    from xgboost import XGBClassifier

    preprocessor = make_preprocessor(x_train)
    x_train_prepared = preprocessor.fit_transform(x_train)
    x_test_prepared = preprocessor.transform(x_test)
    feature_names = get_feature_names(preprocessor)
    xgb = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1)
    xgb.fit(x_train_prepared, y_train)
    importance = pd.DataFrame({"feature": feature_names, "importance": xgb.feature_importances_}).sort_values("importance", ascending=False)
    importance["cumulative_importance"] = importance["importance"].cumsum() / importance["importance"].sum()
    selected_count = max(3, int((importance["cumulative_importance"] <= 0.8).sum()) + 1)
    selected_features = importance.head(selected_count)["feature"].tolist()
    selected_indices = [feature_names.index(feature) for feature in selected_features]
    return selected_features, importance, x_train_prepared[:, selected_indices], x_test_prepared[:, selected_indices]


def save_pareto_chart(importance: pd.DataFrame) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / "xgboost_feature_pareto.png"
    top = importance.head(20).copy()
    fig, ax1 = plt.subplots(figsize=(12, 7))
    ax1.bar(top["feature"], top["importance"], color="#4C78A8")
    ax1.set_ylabel("XGBoost importance")
    ax1.tick_params(axis="x", rotation=70)
    ax2 = ax1.twinx()
    ax2.plot(top["feature"], top["cumulative_importance"], color="#F58518", marker="o")
    ax2.set_ylabel("Cumulative importance")
    ax2.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def candidate_classifiers() -> dict[str, object]:
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "DecisionTreeClassifier": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        "RandomForestClassifier": RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }


def evaluate_model(name: str, model: object, x_train: np.ndarray, y_train: pd.Series, x_test: np.ndarray, y_test: pd.Series) -> dict[str, object]:
    fitted = clone(model)
    fitted.fit(x_train, y_train)
    predictions = fitted.predict(x_test)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions).ravel()
    result = {
        "model": name,
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "true_positives": int(tp),
        "recall_churn": recall_score(y_test, predictions, pos_label=1, zero_division=0),
        "precision_churn": precision_score(y_test, predictions, pos_label=1, zero_division=0),
        "f1_churn": f1_score(y_test, predictions, pos_label=1, zero_division=0),
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
    }
    if hasattr(fitted, "predict_proba"):
        result["roc_auc"] = roc_auc_score(y_test, fitted.predict_proba(x_test)[:, 1])
    return result


def run_model_competition(x_train: np.ndarray, y_train: pd.Series, x_test: np.ndarray, y_test: pd.Series) -> pd.DataFrame:
    results = []
    for name, model in candidate_classifiers().items():
        try:
            results.append(evaluate_model(name, model, x_train, y_train, x_test, y_test))
        except Exception as exc:
            results.append({"model": name, "error": str(exc)})
    successful = pd.DataFrame([result for result in results if "error" not in result])
    return successful.sort_values(["false_negatives", "recall_churn", "balanced_accuracy"], ascending=[True, False, False])


def tune_champion(champion_name: str, x_train: np.ndarray, y_train: pd.Series) -> GridSearchCV:
    grids = {
        "DecisionTreeClassifier": {"max_depth": [None, 6, 10, 16], "min_samples_leaf": [1, 5, 20], "criterion": ["gini", "entropy"]},
        "RandomForestClassifier": {"n_estimators": [150, 300], "max_depth": [None, 8, 16], "min_samples_leaf": [1, 5]},
        "ExtraTreesClassifier": {"n_estimators": [150, 300], "max_depth": [None, 8, 16], "min_samples_leaf": [1, 5]},
        "LogisticRegression": {"C": [0.1, 1.0, 10.0]},
        "HistGradientBoostingClassifier": {"max_iter": [100, 200], "max_leaf_nodes": [15, 31], "learning_rate": [0.05, 0.1]},
    }
    base_model = candidate_classifiers()[champion_name]
    param_grid = grids.get(champion_name, {})
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(base_model, param_grid=param_grid, scoring="recall", cv=cv, n_jobs=-1, refit=True)
    search.fit(x_train, y_train)
    return search


def save_confusion_matrix(model: object, x_test: np.ndarray, y_test: pd.Series) -> tuple[Path, dict[str, int]]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / "optimized_model_confusion_matrix.png"
    predictions = model.predict(x_test)
    cm = confusion_matrix(y_test, predictions)
    display = ConfusionMatrixDisplay(cm, display_labels=["No Churn", "Churn"])
    display.plot(cmap="Blues", values_format="d")
    plt.title("Optimized Model Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    tn, fp, fn, tp = cm.ravel()
    return output_path, {"true_negatives": int(tn), "false_positives": int(fp), "false_negatives": int(fn), "true_positives": int(tp)}


def main() -> None:
    train, test = load_data()
    inspection = inspect_training_data(train)
    x_train, y_train, x_test, y_test = split_xy(train, test)
    selected_features, importance, x_train_screened, x_test_screened = screen_features_with_xgboost(x_train, y_train, x_test)
    pareto_path = save_pareto_chart(importance)
    competition = run_model_competition(x_train_screened, y_train, x_test_screened, y_test)
    champion_name = competition.iloc[0]["model"]
    search = tune_champion(champion_name, x_train_screened, y_train)
    cm_path, cm_values = save_confusion_matrix(search.best_estimator_, x_test_screened, y_test)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    competition_path = REPORTS_DIR / "model_competition.csv"
    importance_path = REPORTS_DIR / "xgboost_feature_importance.csv"
    summary_path = REPORTS_DIR / "analysis_summary.json"
    competition.to_csv(competition_path, index=False)
    importance.to_csv(importance_path, index=False)
    summary = {
        "training_inspection": inspection,
        "imputation_methods": {
            "numeric_predictors": "median imputation",
            "categorical_predictors": "most frequent category imputation",
            "target": "rows with missing Churn were dropped",
        },
        "selected_feature_count": len(selected_features),
        "selected_features": selected_features,
        "pareto_chart": str(pareto_path),
        "model_competition": str(competition_path),
        "champion_model": champion_name,
        "best_parameters": search.best_params_,
        "optimized_confusion_matrix": cm_values,
        "confusion_matrix_chart": str(cm_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
