
import json
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# --------------------------------------------------
# Paths
# --------------------------------------------------

DATA_PATH = Path("data/processed/credit_default_cleaned.csv")
MODEL_DIR = Path("models/column_split")
RESULT_DIR = Path("outputs/results")
FIGURE_DIR = Path("outputs/figures")

RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["DEFAULT"])
y = df["DEFAULT"]


# --------------------------------------------------
# Same train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# Feature groups
# --------------------------------------------------

feature_groups = {
    "customer_profile": [
        "LIMIT_BAL", "SEX", "EDUCATION",
        "MARRIAGE", "AGE"
    ],

    "repayment_status": [
        "PAY_0", "PAY_2", "PAY_3",
        "PAY_4", "PAY_5", "PAY_6"
    ],

    "financial_history": [
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
        "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
        "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]
}


# --------------------------------------------------
# Load group models and predict probabilities
# --------------------------------------------------

group_probabilities = []

for group_name, columns in feature_groups.items():

    model_path = MODEL_DIR / f"{group_name}.pkl"

    print("Loading model:", group_name)

    model = joblib.load(model_path)

    X_test_group = X_test[columns]

    probabilities = model.predict_proba(
        X_test_group
    )[:, 1]

    group_probabilities.append(probabilities)


# --------------------------------------------------
# Combine probabilities
# --------------------------------------------------

combined_probabilities = sum(
    group_probabilities
) / len(group_probabilities)

# Use the default 0.50 threshold
combined_predictions = (
    combined_probabilities >= 0.50
).astype(int)


# --------------------------------------------------
# Evaluate combined model
# --------------------------------------------------

metrics = {
    "accuracy": accuracy_score(
        y_test, combined_predictions
    ),
    "precision": precision_score(
        y_test, combined_predictions,
        zero_division=0
    ),
    "recall": recall_score(
        y_test, combined_predictions,
        zero_division=0
    ),
    "f1_score": f1_score(
        y_test, combined_predictions,
        zero_division=0
    ),
    "roc_auc": roc_auc_score(
        y_test, combined_probabilities
    )
}

print("\nCombined Column-Split Ensemble Results")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")


# --------------------------------------------------
# Confusion matrix
# --------------------------------------------------

cm = confusion_matrix(
    y_test, combined_predictions
)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Default", "Default"]
)

disp.plot()
plt.title("Column-Split Ensemble Confusion Matrix")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "column_split_ensemble_confusion_matrix.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# Save results
# --------------------------------------------------

with open(
    RESULT_DIR / "column_split_ensemble_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

print("\nEnsemble evaluation completed.")
print(
    "Metrics saved to:",
    RESULT_DIR / "column_split_ensemble_metrics.json"
)
