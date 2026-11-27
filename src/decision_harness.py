
import json
import os

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "threshold_xgboost.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "credit_default_cleaned.csv"
)

THRESHOLD_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "results",
    "selected_threshold.json"
)


# --------------------------------------------------
# Load model, dataset, and threshold
# --------------------------------------------------

def load_decision_harness():
    """Load the trained model, dataset, and threshold."""

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    if not os.path.exists(THRESHOLD_PATH):
        raise FileNotFoundError(
            f"Threshold file not found: {THRESHOLD_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    data = pd.read_csv(DATA_PATH)

    with open(THRESHOLD_PATH, "r") as file:
        threshold_data = json.load(file)

    threshold = float(
        threshold_data["selected_threshold"]
    )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Selected threshold must be between 0 and 1."
        )

    return model, data, threshold


# --------------------------------------------------
# Input validation
# --------------------------------------------------

def validate_input(input_data, required_features):
    """Validate input features before prediction."""

    missing_features = [
        feature
        for feature in required_features
        if feature not in input_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    input_data = input_data[
        required_features
    ].copy()

    input_data = input_data.apply(
        pd.to_numeric,
        errors="coerce"
    )

    values = input_data.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Input contains missing, non-numeric, "
            "or infinite values."
        )

    return input_data


# --------------------------------------------------
# Prediction function
# --------------------------------------------------

def predict_default(sample_index=0):
    """Predict default risk for one dataset sample."""

    model, data, threshold = load_decision_harness()

    if "DEFAULT" not in data.columns:
        raise ValueError(
            "Target column DEFAULT is missing."
        )

    required_features = list(
        model.feature_names_in_
    )

    if sample_index < 0 or sample_index >= len(data):
        raise IndexError(
            "Sample index is out of range."
        )

    sample = data.drop(
        columns=["DEFAULT"]
    ).iloc[[sample_index]]

    validated_sample = validate_input(
        sample,
        required_features
    )

    probability = float(
        model.predict_proba(
            validated_sample
        )[0][1]
    )

    if not np.isfinite(probability):
        raise ValueError(
            "Model returned an invalid probability."
        )

    if not 0 <= probability <= 1:
        raise ValueError(
            "Probability must be between 0 and 1."
        )

    prediction = int(
        probability >= threshold
    )

    if prediction == 1:
        decision = "Higher default risk"
    else:
        decision = "Lower default risk"

    result = {
        "sample_index": sample_index,
        "default_probability": round(
            probability, 4
        ),
        "selected_threshold": threshold,
        "predicted_default": prediction,
        "decision": decision,
        "prototype_warning": (
            "Research prototype only. "
            "Not for real banking or lending decisions."
        ),
    }

    return result


# --------------------------------------------------
# Run the decision harness on multiple samples
# --------------------------------------------------

if __name__ == "__main__":

    sample_indices = [0, 1, 2, 3, 4]

    print("\nPrototype Decision Harness")
    print("=" * 40)

    for sample_index in sample_indices:

        result = predict_default(
            sample_index=sample_index
        )

        print(f"\nSample: {result['sample_index']}")
        print(
            "Default probability:",
            result["default_probability"]
        )
        print(
            "Threshold:",
            result["selected_threshold"]
        )
        print(
            "Predicted default:",
            result["predicted_default"]
        )
        print(
            "Decision:",
            result["decision"]
        )

    print("\n" + "=" * 40)
    print(
        "Research prototype only. "
        "Not for real banking decisions."
    )
