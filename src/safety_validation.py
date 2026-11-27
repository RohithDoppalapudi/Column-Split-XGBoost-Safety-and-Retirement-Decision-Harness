
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


def main():
    data_path = Path("data/processed/credit_default_cleaned.csv")
    model_path = Path("models/baseline_xgboost.pkl")
    report_path = Path("outputs/results/safety_validation_report.json")

    report = {
        "checks": {},
        "overall_status": "PASS"
    }

    def record_check(name, passed, details):
        report["checks"][name] = {
            "status": "PASS" if passed else "FAIL",
            "details": details
        }

        if not passed:
            report["overall_status"] = "FAIL"

        print(f"{name}: {'PASS' if passed else 'FAIL'}")
        print(f"  {details}")

    # Check required files
    record_check(
        "dataset_exists",
        data_path.exists(),
        str(data_path)
    )

    record_check(
        "model_exists",
        model_path.exists(),
        str(model_path)
    )

    if not data_path.exists() or not model_path.exists():
        report_path.parent.mkdir(parents=True, exist_ok=True)

        with open(report_path, "w") as file:
            json.dump(report, file, indent=4)

        print("\nValidation stopped because a required file is missing.")
        return

    # Load dataset
    data = pd.read_csv(data_path)

    record_check(
        "target_column_exists",
        "DEFAULT" in data.columns,
        "DEFAULT target column is present."
    )

    if "DEFAULT" not in data.columns:
        report["overall_status"] = "FAIL"

        with open(report_path, "w") as file:
            json.dump(report, file, indent=4)

        print("\nValidation stopped because DEFAULT is missing.")
        return

    X = data.drop(columns=["DEFAULT"])
    y = data["DEFAULT"]

    # Validate target labels
    valid_target = set(y.unique()).issubset({0, 1})

    record_check(
        "target_labels_valid",
        valid_target,
        f"Observed target values: {sorted(y.unique().tolist())}"
    )

    # Validate missing values
    missing_count = int(data.isnull().sum().sum())

    record_check(
        "no_missing_values",
        missing_count == 0,
        f"Missing values found: {missing_count}"
    )

    # Validate numeric values are finite
    numeric_data = data.select_dtypes(include=[np.number])
    finite_values = np.isfinite(numeric_data.to_numpy()).all()

    record_check(
        "numeric_values_finite",
        finite_values,
        "Numeric columns contain no NaN or infinite values."
    )

    # Load model
    with open(model_path, "rb") as file:
        model = pickle.load(file)

    # Reproduce baseline test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Validate prediction probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    probabilities_valid = (
        np.isfinite(probabilities).all()
        and (probabilities >= 0).all()
        and (probabilities <= 1).all()
    )

    record_check(
        "prediction_probabilities_valid",
        probabilities_valid,
        "Probabilities are finite and within [0, 1]."
    )

    # Validate binary predictions
    predictions = model.predict(X_test)

    predictions_valid = set(np.unique(predictions)).issubset({0, 1})

    record_check(
        "predictions_binary",
        predictions_valid,
        f"Observed prediction labels: {np.unique(predictions).tolist()}"
    )

    # Save validation report
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    print("\nOverall Safety Validation:", report["overall_status"])
    print("Report saved to:", report_path)


if __name__ == "__main__":
    main()
