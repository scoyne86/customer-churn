from __future__ import annotations

import json

import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

from customer_churn.churn_classifier import (
    REPORTS_DIR,
    RANDOM_STATE,
    load_data,
    screen_features_with_xgboost,
    split_xy,
)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((REPORTS_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    selected_features = summary["selected_features"]
    top3 = selected_features[:3]

    train, test = load_data()
    x_train, y_train, x_test, _ = split_xy(train, test)
    _, _, x_train_screened, _ = screen_features_with_xgboost(x_train, y_train, x_test)
    indices = [selected_features.index(name) for name in top3]
    x_train_top3 = x_train_screened[:, indices]

    model = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(x_train_top3, y_train)

    output_path = REPORTS_DIR / "decision_tree_top3_features_depth5.png"
    fig, ax = plt.subplots(figsize=(28, 14))
    plot_tree(
        model,
        feature_names=top3,
        class_names=["No Churn", "Churn"],
        filled=True,
        rounded=True,
        impurity=False,
        proportion=True,
        ax=ax,
    )
    ax.set_title("Decision Tree (top 3 features, depth 5)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)

    print(json.dumps({"plot": str(output_path), "features": top3}, indent=2))


if __name__ == "__main__":
    main()
