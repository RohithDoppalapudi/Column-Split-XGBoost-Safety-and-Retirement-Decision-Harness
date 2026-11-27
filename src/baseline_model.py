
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
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from xgboost import XGBClassifier


# --------------------------------------------------
# Paths
# --------------------------------------------------

DATA_PATH = Path("data/processed/credit_default_cleaned.csv")
MODEL_PATH = Path("models/baseline_xgboost.pkl")
RESULT_PATH = Path("outputs/results")
FIGURE_PATH = Path("outputs/figures")

RESULT_PATH.mkdir(parents=True, exist_ok=True)
FIGURE_PATH.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

print("Loading cleaned dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["DEFAULT"])
y = df["DEFAULT"]

print("Dataset shape:", df.shape)
print("Features:", X.shape[1])


# --------------------------------------------------
# Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# Build baseline XGBoost model
# --------------------------------------------------

print("\nTraining baseline XGBoost model...")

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

model.fit(X_train, y_train)


# --------------------------------------------------
# Predictions
# --------------------------------------------------

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# Evaluation metrics
# --------------------------------------------------

metrics = {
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

print("\nBaseline XGBoost Results")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")


# --------------------------------------------------
# Classification report
# --------------------------------------------------

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# --------------------------------------------------
# Confusion matrix
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Default", "Default"]
)

disp.plot()
plt.title("Baseline XGBoost Confusion Matrix")
plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "baseline_confusion_matrix.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# ROC curve
# --------------------------------------------------

RocCurveDisplay.from_predictions(y_test, y_prob)

plt.title("Baseline XGBoost ROC Curve")
plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "baseline_roc_curve.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# Save model and results
# --------------------------------------------------

joblib.dump(model, MODEL_PATH)

with open(
    RESULT_PATH / "baseline_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

print("\nModel saved to:", MODEL_PATH)
print(
    "Metrics saved to:",
    RESULT_PATH / "baseline_metrics.json"
)

print("\nBaseline training completed successfully.")
