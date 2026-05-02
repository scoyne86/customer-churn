from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from customer_churn.churn_classifier import (
    RANDOM_STATE,
    get_feature_names,
    load_data,
    make_preprocessor,
    screen_features_with_xgboost,
    split_xy,
    tune_champion,
    run_model_competition,
)


FEATURES_OF_INTEREST = ["Total Spend", "Support Calls", "Payment Delay"]


def build_baseline(x_train: pd.DataFrame) -> dict[str, object]:
    baseline: dict[str, object] = {}
    for column in x_train.columns:
        series = x_train[column]
        if pd.api.types.is_numeric_dtype(series):
            baseline[column] = float(series.median(skipna=True))
        else:
            mode = series.mode(dropna=True)
            baseline[column] = mode.iloc[0] if not mode.empty else ""
    return baseline


def main() -> None:
    train, test = load_data()
    x_train, y_train, x_test, y_test = split_xy(train, test)
    selected_features, importance, x_train_screened, x_test_screened = screen_features_with_xgboost(x_train, y_train, x_test)
    competition = run_model_competition(x_train_screened, y_train, x_test_screened, y_test)
    champion_name = competition.iloc[0]["model"]
    search = tune_champion(champion_name, x_train_screened, y_train)
    model = search.best_estimator_

    preprocessor = make_preprocessor(x_train)
    preprocessor.fit(x_train)
    feature_names = get_feature_names(preprocessor)
    screened_indices = [feature_names.index(name) for name in selected_features]

    grids = {
        "Total Spend": np.linspace(x_train["Total Spend"].quantile(0.01), x_train["Total Spend"].quantile(0.99), 12),
        "Support Calls": np.arange(int(x_train["Support Calls"].min()), int(x_train["Support Calls"].max()) + 1),
        "Payment Delay": np.arange(int(x_train["Payment Delay"].min()), int(x_train["Payment Delay"].max()) + 1),
    }

    baseline = build_baseline(x_train)
    rows = []
    for ts, sc, pd_ in itertools.product(grids["Total Spend"], grids["Support Calls"], grids["Payment Delay"]):
        row = dict(baseline)
        row["Total Spend"] = float(ts)
        row["Support Calls"] = float(sc)
        row["Payment Delay"] = float(pd_)
        rows.append(row)
    probe = pd.DataFrame(rows, columns=x_train.columns)
    prepared = preprocessor.transform(probe)
    screened = prepared[:, screened_indices]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(screened)[:, 1]
    else:
        proba = model.predict(screened).astype(float)
    probe["prob_churn"] = proba

    min_row = probe.loc[probe["prob_churn"].idxmin()]
    max_row = probe.loc[probe["prob_churn"].idxmax()]
    low_examples = probe.sort_values("prob_churn").head(5)[FEATURES_OF_INTEREST + ["prob_churn"]]
    high_examples = probe.sort_values("prob_churn", ascending=False).head(5)[FEATURES_OF_INTEREST + ["prob_churn"]]

    result = {
        "champion": champion_name,
        "baseline_non_interest_features": {k: v for k, v in baseline.items() if k not in FEATURES_OF_INTEREST},
        "lowest_probability": {
            "Total Spend": float(min_row["Total Spend"]),
            "Support Calls": float(min_row["Support Calls"]),
            "Payment Delay": float(min_row["Payment Delay"]),
            "prob_churn": float(min_row["prob_churn"]),
        },
        "highest_probability": {
            "Total Spend": float(max_row["Total Spend"]),
            "Support Calls": float(max_row["Support Calls"]),
            "Payment Delay": float(max_row["Payment Delay"]),
            "prob_churn": float(max_row["prob_churn"]),
        },
        "top5_lowest": low_examples.to_dict(orient="records"),
        "top5_highest": high_examples.to_dict(orient="records"),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
