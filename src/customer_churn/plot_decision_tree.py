from __future__ import annotations

import json

import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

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
    best_params = summary["best_parameters"]
    selected_features = summary["selected_features"]

    train, test = load_data()
    x_train, y_train, x_test, _ = split_xy(train, test)
    _, _, x_train_screened, _ = screen_features_with_xgboost(x_train, y_train, x_test)

    model = DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE, **best_params)
    model.fit(x_train_screened, y_train)

    top_path = REPORTS_DIR / "decision_tree_top_levels.png"
    fig, ax = plt.subplots(figsize=(22, 12))
    plot_tree(
        model,
        max_depth=3,
        feature_names=selected_features,
        class_names=["No Churn", "Churn"],
        filled=True,
        rounded=True,
        impurity=False,
        proportion=True,
        ax=ax,
    )
    ax.set_title("Champion Decision Tree (top 3 levels)")
    fig.tight_layout()
    fig.savefig(top_path, dpi=150)
    plt.close(fig)

    depth5_path = REPORTS_DIR / "decision_tree_top5_levels.png"
    fig, ax = plt.subplots(figsize=(36, 18))
    plot_tree(
        model,
        max_depth=5,
        feature_names=selected_features,
        class_names=["No Churn", "Churn"],
        filled=True,
        rounded=True,
        impurity=False,
        proportion=True,
        ax=ax,
    )
    ax.set_title("Champion Decision Tree (top 5 levels)")
    fig.tight_layout()
    fig.savefig(depth5_path, dpi=120)
    plt.close(fig)

    text_path = REPORTS_DIR / "decision_tree_full_rules.txt"
    rules = export_text(model, feature_names=selected_features)
    text_path.write_text(rules, encoding="utf-8")

    print(json.dumps({
        "top_levels_plot": str(top_path),
        "top5_levels_plot": str(depth5_path),
        "full_tree_text": str(text_path),
        "tree_depth": model.get_depth(),
        "tree_leaves": model.get_n_leaves(),
    }, indent=2))


if __name__ == "__main__":
    main()
