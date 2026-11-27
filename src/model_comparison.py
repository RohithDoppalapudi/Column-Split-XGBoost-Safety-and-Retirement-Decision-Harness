
import json
from pathlib import Path

import pandas as pd


def main():
    results_dir = Path("outputs/results")
    output_file = results_dir / "model_comparison.csv"

    # Load baseline metrics
    with open(results_dir / "baseline_metrics.json", "r") as file:
        baseline = json.load(file)

    # Load column-split model metrics
    with open(results_dir / "column_split_metrics.json", "r") as file:
        column_split = json.load(file)

    # Load ensemble metrics
    with open(
        results_dir / "column_split_ensemble_metrics.json", "r"
    ) as file:
        ensemble = json.load(file)

    rows = []

    rows.append({
        "model": "Baseline XGBoost",
        **baseline
    })

    # column_split is a list, so iterate over its records
    for metrics in column_split:
        rows.append(metrics)

    rows.append({
        "model": "Column-Split Ensemble",
        **ensemble
    })

    comparison = pd.DataFrame(rows)

    comparison.to_csv(output_file, index=False)

    print("\nModel Comparison")
    print("=" * 70)
    print(comparison.to_string(index=False))

    print("\nComparison saved to:")
    print(output_file)


if __name__ == "__main__":
    main()
