
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from xgboost import XGBClassifier


# --------------------------------------------------
# Paths
# --------------------------------------------------

DATA_PATH = Path("data/processed/credit_default_cleaned.csv")
MODEL_DIR = Path("models/column_split")
RESULT_DIR = Path("outputs/results")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load data
# --------------------------------------------------

print("Loading cleaned dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["DEFAULT"])
y = df["DEFAULT"]


# --------------------------------------------------
# Define feature groups
# --------------------------------------------------

feature_groups = {
    "customer_profile": [
        "LIMIT_BAL",
        "SEX",
        "EDUCATION",
        "MARRIAGE",
        "AGE"
    ],

    "repayment_status": [
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6"
    ],

    "financial_history": [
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
        "PAY_AMT6"
    ]
}


# --------------------------------------------------
# Same train-test split as baseline
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# Model configuration
# --------------------------------------------------

def create_model():
    return XGBClassifier(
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


# --------------------------------------------------
# Train and evaluate each feature group
# --------------------------------------------------

results = []

for group_name, columns in feature_groups.items():

    print(f"\nTraining feature group: {group_name}")
    print("Number of features:", len(columns))

    X_train_group = X_train[columns]
    X_test_group = X_test[columns]

    model = create_model()

    model.fit(X_train_group, y_train)

    y_pred = model.predict(X_test_group)
    y_prob = model.predict_proba(X_test_group)[:, 1]

    metrics = {
        "model": group_name,
        "feature_count": len(columns),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    results.append(metrics)

    model_path = MODEL_DIR / f"{group_name}.pkl"
    joblib.dump(model, model_path)

    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Precision:", round(metrics["precision"], 4))
    print("Recall:", round(metrics["recall"], 4))
    print("F1-score:", round(metrics["f1_score"], 4))
    print("ROC-AUC:", round(metrics["roc_auc"], 4))

    print("Saved model:", model_path)


# --------------------------------------------------
# Save comparison results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR / "column_split_metrics.csv",
    index=False
)

with open(
    RESULT_DIR / "column_split_metrics.json",
    "w"
) as file:
    json.dump(results, file, indent=4)

print("\nColumn-split evaluation completed.")
print("\nComparison table:")
print(results_df.to_string(index=False))

print("\nResults saved to:", RESULT_DIR)
