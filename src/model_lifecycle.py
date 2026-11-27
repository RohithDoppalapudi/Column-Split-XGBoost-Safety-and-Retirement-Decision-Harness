
import json
import os

import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "results"
)

BASELINE_PATH = os.path.join(
    RESULTS_DIR,
    "baseline_metrics.json"
)

THRESHOLD_PATH = os.path.join(
    RESULTS_DIR,
    "threshold_test_metrics.json"
)

LIFECYCLE_REPORT_PATH = os.path.join(
    RESULTS_DIR,
    "model_lifecycle_report.json"
)

LIFECYCLE_COMPARISON_PATH = os.path.join(
    RESULTS_DIR,
    "model_lifecycle_comparison.csv"
)


# --------------------------------------------------
# Load evaluation metrics
# --------------------------------------------------

def load_metrics():
    """Load baseline and threshold-tuned test metrics."""

    if not os.path.exists(BASELINE_PATH):
        raise FileNotFoundError(
            f"Baseline metrics not found: {BASELINE_PATH}"
        )

    if not os.path.exists(THRESHOLD_PATH):
        raise FileNotFoundError(
            f"Threshold metrics not found: {THRESHOLD_PATH}"
        )

    with open(BASELINE_PATH, "r") as file:
        baseline = json.load(file)

    with open(THRESHOLD_PATH, "r") as file:
        tuned = json.load(file)

    return baseline, tuned


# --------------------------------------------------
# Validate metrics
# --------------------------------------------------

def validate_metrics(baseline, tuned):
    """Check that required metrics are present and valid."""

    required_baseline = [
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
    ]

    required_tuned = [
        "test_precision",
        "test_recall",
        "test_f1_score",
        "test_roc_auc",
        "selected_threshold",
    ]

    for metric in required_baseline:
        if metric not in baseline:
            raise ValueError(
                f"Missing baseline metric: {metric}"
            )

    for metric in required_tuned:
        if metric not in tuned:
            raise ValueError(
                f"Missing tuned metric: {metric}"
            )

    values = [
        baseline["precision"],
        baseline["recall"],
        baseline["f1_score"],
        baseline["roc_auc"],
        tuned["test_precision"],
        tuned["test_recall"],
        tuned["test_f1_score"],
        tuned["test_roc_auc"],
        tuned["selected_threshold"],
    ]

    for value in values:
        if not isinstance(value, (int, float)):
            raise ValueError(
                "Metrics must contain numeric values."
            )

        if not 0 <= value <= 1:
            raise ValueError(
                "Metric values must be between 0 and 1."
            )


# --------------------------------------------------
# Compare baseline and tuned decision policies
# --------------------------------------------------

def compare_policies(baseline, tuned):
    """Compare baseline threshold policy with tuned policy."""

    baseline_metrics = {
        "precision": baseline["precision"],
        "recall": baseline["recall"],
        "f1_score": baseline["f1_score"],
        "roc_auc": baseline["roc_auc"],
    }

    tuned_metrics = {
        "precision": tuned["test_precision"],
        "recall": tuned["test_recall"],
        "f1_score": tuned["test_f1_score"],
        "roc_auc": tuned["test_roc_auc"],
    }

    comparison = []

    for metric in baseline_metrics:

        baseline_value = baseline_metrics[metric]
        tuned_value = tuned_metrics[metric]

        comparison.append({
            "metric": metric,
            "baseline_policy": baseline_value,
            "tuned_policy": tuned_value,
            "change": tuned_value - baseline_value,
        })

    return comparison


# --------------------------------------------------
# Lifecycle recommendation
# --------------------------------------------------

def make_lifecycle_recommendation(
    baseline,
    tuned,
    comparison,
):
    """Recommend whether the tuned policy merits further validation."""

    changes = {
        item["metric"]: item["change"]
        for item in comparison
    }

    f1_improved = (
        changes["f1_score"] > 0
    )

    recall_improved = (
        changes["recall"] > 0
    )

    auc_within_tolerance = (
        changes["roc_auc"] >= -0.01
    )

    precision_decreased = (
        changes["precision"] < 0
    )

    if (
        f1_improved
        and recall_improved
        and auc_within_tolerance
    ):
        recommendation = (
            "PROMOTE_FOR_FURTHER_VALIDATION"
        )
        explanation = (
            "The tuned threshold policy improves F1-score "
            "and recall, while ROC-AUC remains within "
            "the allowed tolerance. It may proceed to "
            "additional validation."
        )
    else:
        recommendation = (
            "RETAIN_BASELINE_POLICY"
        )
        explanation = (
            "The tuned policy did not satisfy all "
            "promotion criteria. Retain the baseline "
            "policy for this prototype comparison."
        )

    return {
        "baseline_threshold": 0.50,
        "candidate_threshold": tuned[
            "selected_threshold"
        ],
        "f1_improved": f1_improved,
        "recall_improved": recall_improved,
        "roc_auc_within_tolerance": (
            auc_within_tolerance
        ),
        "precision_decreased": precision_decreased,
        "recommendation": recommendation,
        "explanation": explanation,
        "requires_human_review": True,
        "automatic_model_retirement": False,
        "prototype_warning": (
            "Research prototype only. "
            "This recommendation does not authorize "
            "deployment or real banking decisions."
        ),
    }


# --------------------------------------------------
# Save lifecycle report
# --------------------------------------------------

def save_lifecycle_report(
    comparison,
    recommendation,
):
    """Save lifecycle comparison and recommendation."""

    comparison_df = pd.DataFrame(comparison)

    comparison_df.to_csv(
        LIFECYCLE_COMPARISON_PATH,
        index=False,
    )

    with open(
        LIFECYCLE_REPORT_PATH,
        "w",
    ) as file:
        json.dump(
            recommendation,
            file,
            indent=4,
        )


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def run_model_lifecycle():

    baseline, tuned = load_metrics()

    validate_metrics(baseline, tuned)

    comparison = compare_policies(
        baseline,
        tuned,
    )

    recommendation = make_lifecycle_recommendation(
        baseline,
        tuned,
        comparison,
    )

    save_lifecycle_report(
        comparison,
        recommendation,
    )

    print("\nModel Lifecycle Validation")
    print("=" * 45)

    print("\nPolicy Comparison:")

    for item in comparison:
        print(
            f"{item['metric']}: "
            f"Baseline={item['baseline_policy']:.4f}, "
            f"Tuned={item['tuned_policy']:.4f}, "
            f"Change={item['change']:+.4f}"
        )

    print("\nLifecycle Recommendation:")
    print(
        recommendation["recommendation"]
    )

    print("\nExplanation:")
    print(
        recommendation["explanation"]
    )

    print("\nPrecision decreased:")
    print(
        recommendation["precision_decreased"]
    )

    print("\nHuman review required:")
    print(
        recommendation["requires_human_review"]
    )

    print("\nAutomatic model retirement:")
    print(
        recommendation["automatic_model_retirement"]
    )

    print("\nSaved report:")
    print(
        LIFECYCLE_REPORT_PATH
    )

    print("\nModel lifecycle validation completed.")


if __name__ == "__main__":
    run_model_lifecycle()
