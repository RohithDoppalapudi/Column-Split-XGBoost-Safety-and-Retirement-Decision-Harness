
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap


# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Trained XGBoost model
MODEL_PATH = PROJECT_DIR / "models" / "threshold_xgboost.pkl"

# Classification threshold selected during validation
THRESHOLD = 0.25

# Exact input feature order used by the model
FEATURES = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]


def load_model():
    """Load the trained model from the project models folder."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def explain_prediction(model, input_df):
    """
    Explain the prediction using SHAP.

    Positive SHAP values increase the model output.
    Negative SHAP values decrease the model output.
    """
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_df)

        # SHAP output for a single input row
        values = np.asarray(shap_values)

        # Handle possible multi-class / multi-output format
        if values.ndim == 3:
            values = values[0, :, -1]
        elif values.ndim == 2:
            values = values[0]

        contributions = []

        for feature, value in zip(FEATURES, values):
            contributions.append({
                "feature": feature,
                "shap_value": round(float(value), 6),
                "impact": (
                    "INCREASES_RISK" if value > 0
                    else "DECREASES_RISK" if value < 0
                    else "NO_IMPACT"
                )
            })

        # Sort by absolute SHAP contribution
        contributions.sort(
            key=lambda item: abs(item["shap_value"]),
            reverse=True
        )

        return {
            "status": "success",
            "top_features": contributions[:5],
            "all_features": contributions
        }

    except Exception as error:
        return {
            "status": "unavailable",
            "message": str(error),
            "top_features": [],
            "all_features": []
        }


def predict_default(input_data):
    """
    Predict default probability from customer feature values.

    input_data must be a dictionary containing all 23 features.
    """
    missing_features = [
        feature for feature in FEATURES
        if feature not in input_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Arrange features in the model's expected order
    values = [input_data[feature] for feature in FEATURES]

    try:
        values = [float(value) for value in values]
    except (TypeError, ValueError):
        raise ValueError(
            "All feature values must be numeric."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Feature values must be finite numbers."
        )

    input_df = pd.DataFrame(
        [values],
        columns=FEATURES
    )

    model = load_model()

    probability = float(
        model.predict_proba(input_df)[0][1]
    )

    prediction = int(probability >= THRESHOLD)

    # Generate SHAP explanation
    explanation = explain_prediction(
        model,
        input_df
    )

    return {
        "default_probability": round(probability, 4),
        "prediction": prediction,
        "risk_level": (
            "HIGH_RISK" if prediction == 1
            else "LOW_RISK"
        ),
        "threshold": THRESHOLD,
        "explanation": explanation
    }
