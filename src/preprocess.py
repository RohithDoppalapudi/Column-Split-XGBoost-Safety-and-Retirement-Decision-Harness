
import pandas as pd
from pathlib import Path

# Project paths
RAW_PATH = Path("data/raw/credit_default.csv")
PROCESSED_PATH = Path("data/processed/credit_default_cleaned.csv")

# Original feature names from the UCI dataset
column_mapping = {
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
    "Y": "DEFAULT"
}


def preprocess_dataset():
    print("Loading raw dataset...")

    df = pd.read_csv(RAW_PATH)

    original_rows = len(df)

    # Rename columns
    df = df.rename(columns=column_mapping)

    # Check required target column
    if "DEFAULT" not in df.columns:
        raise ValueError("Target column DEFAULT is missing.")

    # Check target values
    if not set(df["DEFAULT"].unique()).issubset({0, 1}):
        raise ValueError("Target contains unexpected values.")

    # Check missing values
    missing_values = df.isnull().sum().sum()

    if missing_values > 0:
        print(f"Missing values found: {missing_values}")
        df = df.dropna()

    # Remove exact duplicate rows
    duplicates = df.duplicated().sum()
    df = df.drop_duplicates()

    # Save cleaned dataset
    PROCESSED_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(PROCESSED_PATH, index=False)

    print("\nPreprocessing completed.")
    print(f"Original rows: {original_rows}")
    print(f"Duplicate rows removed: {duplicates}")
    print(f"Final rows: {len(df)}")
    print(f"Final columns: {len(df.columns)}")
    print(f"Missing values remaining: {df.isnull().sum().sum()}")
    print(f"Saved to: {PROCESSED_PATH}")

    print("\nTarget distribution:")
    print(df["DEFAULT"].value_counts())

    print("\nFirst five rows:")
    print(df.head())


if __name__ == "__main__":
    preprocess_dataset()
