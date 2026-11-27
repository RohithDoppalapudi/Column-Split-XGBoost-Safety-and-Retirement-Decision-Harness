
import pickle
from pathlib import Path

import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split


def main():
    data_path = Path("data/processed/credit_default_cleaned.csv")
    model_path = Path("models/baseline_xgboost.pkl")

    output_dir = Path("outputs/figures")
    results_dir = Path("outputs/results")

    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned dataset...")
    data = pd.read_csv(data_path)

    X = data.drop(columns=["DEFAULT"])
    y = data["DEFAULT"]

    # Reproduce the baseline test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Loading baseline XGBoost model...")
    with open(model_path, "rb") as file:
        model = pickle.load(file)

    # Use a sample of test data for explainability
    X_sample = X_test.sample(
        n=min(500, len(X_test)),
        random_state=42
    )

    print("Calculating SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Handle possible SHAP output formats
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]

    if getattr(shap_values, "ndim", 2) == 3:
        shap_values = shap_values[:, :, -1]

    # Save SHAP summary plot
    plt.figure()
    shap.summary_plot(
        shap_values,
        X_sample,
        show=False
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / "shap_summary_plot.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # Save SHAP feature importance plot
    plt.figure()
    shap.summary_plot(
        shap_values,
        X_sample,
        plot_type="bar",
        show=False
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / "shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # Save mean absolute SHAP values as CSV
    importance = pd.DataFrame({
        "feature": X_sample.columns,
        "mean_abs_shap_value": abs(shap_values).mean(axis=0)
    })

    importance = importance.sort_values(
        by="mean_abs_shap_value",
        ascending=False
    )

    importance.to_csv(
        results_dir / "shap_feature_importance.csv",
        index=False
    )

    print("\nTop 10 SHAP Features")
    print(importance.head(10).to_string(index=False))

    print("\nSHAP explainability completed.")
    print("Figures saved in:", output_dir)
    print("Feature importance saved in:", results_dir)


if __name__ == "__main__":
    main()
