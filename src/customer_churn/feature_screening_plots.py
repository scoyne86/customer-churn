from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from customer_churn.churn_classifier import REPORTS_DIR, TARGET_COLUMN, ID_COLUMN, load_data


ORIGINAL_FEATURE_MAP = {
    "Total Spend": ("numeric", "Total Spend"),
    "Support Calls": ("numeric", "Support Calls"),
    "Payment Delay": ("numeric", "Payment Delay"),
    "Contract Length_Monthly": ("categorical", "Contract Length"),
    "Gender_Female": ("categorical", "Gender"),
}


def load_summary_features() -> list[str]:
    summary_path = REPORTS_DIR / "analysis_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return summary["selected_features"]


def prepare_training_frame() -> pd.DataFrame:
    train, _ = load_data()
    train = train.dropna(subset=[TARGET_COLUMN]).copy()
    train[TARGET_COLUMN] = train[TARGET_COLUMN].astype(int)
    if ID_COLUMN in train.columns:
        train = train.drop(columns=[ID_COLUMN])
    return train


def plot_numeric_feature(df: pd.DataFrame, column: str, output_path: Path, bins: int = 15) -> None:
    series = df[column]
    if series.nunique() <= bins:
        df_grouped = df.groupby(column)[TARGET_COLUMN].agg(["mean", "count"]).reset_index()
        x_labels = df_grouped[column].astype(str).tolist()
        churn_rate = df_grouped["mean"].to_numpy()
        counts = df_grouped["count"].to_numpy()
    else:
        binned = pd.qcut(series, q=bins, duplicates="drop")
        df_grouped = df.groupby(binned, observed=True)[TARGET_COLUMN].agg(["mean", "count"]).reset_index()
        x_labels = [f"{interval.left:.0f}-{interval.right:.0f}" for interval in df_grouped[column]]
        churn_rate = df_grouped["mean"].to_numpy()
        counts = df_grouped["count"].to_numpy()
    overall_rate = df[TARGET_COLUMN].mean()
    fig, ax1 = plt.subplots(figsize=(11, 6))
    ax1.bar(x_labels, counts, color="#B0C4DE", alpha=0.7, label="Customer count")
    ax1.set_ylabel("Customer count")
    ax1.tick_params(axis="x", rotation=45)
    ax2 = ax1.twinx()
    ax2.plot(x_labels, churn_rate, color="#D62728", marker="o", linewidth=2, label="Churn rate")
    ax2.axhline(overall_rate, color="#444444", linestyle="--", linewidth=1, label=f"Overall churn rate ({overall_rate:.2f})")
    ax2.set_ylabel("Churn probability")
    ax2.set_ylim(0, 1)
    ax1.set_title(f"Churn probability by {column}")
    ax1.set_xlabel(column)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_categorical_feature(df: pd.DataFrame, column: str, output_path: Path) -> None:
    grouped = df.groupby(column, dropna=False)[TARGET_COLUMN].agg(["mean", "count"]).reset_index()
    grouped = grouped.sort_values("mean", ascending=False)
    x_labels = grouped[column].astype(str).tolist()
    churn_rate = grouped["mean"].to_numpy()
    counts = grouped["count"].to_numpy()
    overall_rate = df[TARGET_COLUMN].mean()
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.bar(x_labels, counts, color="#B0C4DE", alpha=0.7, label="Customer count")
    ax1.set_ylabel("Customer count")
    ax2 = ax1.twinx()
    ax2.plot(x_labels, churn_rate, color="#D62728", marker="o", linewidth=2, label="Churn rate")
    ax2.axhline(overall_rate, color="#444444", linestyle="--", linewidth=1, label=f"Overall churn rate ({overall_rate:.2f})")
    ax2.set_ylabel("Churn probability")
    ax2.set_ylim(0, 1)
    ax1.set_title(f"Churn probability by {column}")
    ax1.set_xlabel(column)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def safe_filename(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = REPORTS_DIR / "feature_screening_plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_features = load_summary_features()
    train = prepare_training_frame()
    generated: list[str] = []
    seen_originals: set[str] = set()
    for feature in selected_features:
        kind, original = ORIGINAL_FEATURE_MAP.get(feature, ("numeric", feature))
        if original in seen_originals:
            continue
        seen_originals.add(original)
        output_path = output_dir / f"{safe_filename(original)}_churn_screening.png"
        if kind == "numeric":
            plot_numeric_feature(train, original, output_path)
        else:
            plot_categorical_feature(train, original, output_path)
        generated.append(str(output_path))
    print(json.dumps({"generated_plots": generated}, indent=2))


if __name__ == "__main__":
    main()
