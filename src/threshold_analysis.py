
import json
import pickle
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


def main():
    data_path = Path("data/processed/credit_default_cleaned.csv")
    results_dir = Path("outputs/results")
    figures_dir = Path("outputs/figures")
    models_dir = Path("models")

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    data = pd.read_csv(data_path)

    X = data.drop(columns=["DEFAULT"])
    y = data["DEFAULT"]

    # First split: 80% training portion, 20% final test set
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Second split: training and validation
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.25,
        random_state=42,
        stratify=y_train_full
    )

    # Create XGBoost model
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    print("Training XGBoost model...")
    model.fit(X_train, y_train)

    # Get validation probabilities
    valid_probabilities = model.predict_proba(X_valid)[:, 1]

    # Test decision thresholds
    thresholds = [
        0.10, 0.15, 0.20, 0.25, 0.30,
        0.35, 0.40, 0.45, 0.50
    ]

    threshold_rows = []

    for threshold in thresholds:
        valid_predictions = (
            valid_probabilities >= threshold
        ).astype(int)

        threshold_rows.append({
            "threshold": threshold,
            "precision": precision_score(
                y_valid,
                valid_predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_valid,
                valid_predictions,
                zero_division=0
            ),
            "f1_score": f1_score(
                y_valid,
                valid_predictions,
                zero_division=0
            )
        })

    threshold_table = pd.DataFrame(threshold_rows)

    # Select threshold with highest validation F1-score
    best_row = threshold_table.loc[
        threshold_table["f1_score"].idxmax()
    ]

    best_threshold = float(best_row["threshold"])

    print("\nValidation Threshold Results")
    print(threshold_table.to_string(index=False))

    print("\nSelected threshold:", best_threshold)

    # Retrain model using the complete 80% training portion
    print("\nRetraining model on full training data...")
    model.fit(X_train_full, y_train_full)

    # Evaluate on untouched test set
    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    test_metrics = {
        "selected_threshold": best_threshold,
        "test_precision": precision_score(
            y_test,
            test_predictions,
            zero_division=0
        ),
        "test_recall": recall_score(
            y_test,
            test_predictions,
            zero_division=0
        ),
        "test_f1_score": f1_score(
            y_test,
            test_predictions,
            zero_division=0
        ),
        "test_roc_auc": roc_auc_score(
            y_test,
            test_probabilities
        )
    }

    # Save validation threshold results
    threshold_table.to_csv(
        results_dir / "threshold_validation_results.csv",
        index=False
    )

    # Save test metrics
    with open(
        results_dir / "threshold_test_metrics.json",
        "w"
    ) as file:
        json.dump(test_metrics, file, indent=4)

    # Save threshold analysis plot
    plt.figure(figsize=(8, 5))

    plt.plot(
        threshold_table["threshold"],
        threshold_table["f1_score"],
        marker="o"
    )

    plt.xlabel("Decision Threshold")
    plt.ylabel("Validation F1-score")
    plt.title("F1-score by Decision Threshold")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        figures_dir / "threshold_f1_analysis.png",
        dpi=300
    )

    plt.close()

    # Save final threshold model
    with open(
        models_dir / "threshold_xgboost.pkl",
        "wb"
    ) as file:
        pickle.dump(model, file)

    # Save selected threshold
    with open(
        results_dir / "selected_threshold.json",
        "w"
    ) as file:
        json.dump(
            {"selected_threshold": best_threshold},
            file,
            indent=4
        )

    print("\nFinal threshold model saved.")

    print("\nTest Results at Selected Threshold")
    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nThreshold analysis completed.")


if __name__ == "__main__":
    main()
