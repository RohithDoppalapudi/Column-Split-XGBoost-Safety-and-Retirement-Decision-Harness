
import json
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import pandas as pd


# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Cleaned dataset
DATASET_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "credit_default_cleaned.csv"
)

# Load one real customer record
df = pd.read_csv(DATASET_PATH)

# Use the first record for testing
sample = df.iloc[0].drop("DEFAULT").to_dict()

# Convert NumPy values to standard Python values
sample = {
    key: value.item() if hasattr(value, "item") else value
    for key, value in sample.items()
}

# Send data to Flask prediction endpoint
payload = json.dumps(sample).encode("utf-8")

request = Request(
    "http://127.0.0.1:5000/api/predict",
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST"
)

try:
    with urlopen(request) as response:
        result = json.loads(response.read().decode("utf-8"))

    print("\nPrediction API response:")
    print(json.dumps(result, indent=4))

except HTTPError as error:
    print("HTTP Error:", error.code)
    print(error.read().decode("utf-8"))

except URLError as error:
    print("Could not connect to Flask:")
    print(error.reason)
