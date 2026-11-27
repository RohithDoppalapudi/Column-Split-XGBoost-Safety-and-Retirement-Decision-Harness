
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA_PATH = Path("data/processed/credit_default_cleaned.csv")
FIGURE_PATH = Path("outputs/figures")
RESULT_PATH = Path("outputs/results")

FIGURE_PATH.mkdir(parents=True, exist_ok=True)
RESULT_PATH.mkdir(parents=True, exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

sns.set_theme(style="whitegrid")

print("Dataset shape:", df.shape)

# --------------------------------------------------
# 1. Target distribution
# --------------------------------------------------

target_counts = df["DEFAULT"].value_counts().sort_index()

print("\nTarget distribution:")
print(target_counts)

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="DEFAULT")

plt.title("Credit Card Default Distribution")
plt.xlabel("Default (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig(FIGURE_PATH / "target_distribution.png", dpi=300)
plt.close()

# --------------------------------------------------
# 2. Default rate by age group
# --------------------------------------------------

df["AGE_GROUP"] = pd.cut(
    df["AGE"],
    bins=[20, 30, 40, 50, 60, 70, 80],
    labels=["21-30", "31-40", "41-50", "51-60", "61-70", "71-79"],
    right=True
)

age_default_rate = df.groupby(
    "AGE_GROUP", observed=False
)["DEFAULT"].mean() * 100

print("\nDefault rate by age group (%):")
print(age_default_rate)

age_default_rate.to_csv(
    RESULT_PATH / "default_rate_by_age.csv"
)

plt.figure(figsize=(8, 5))
age_default_rate.plot(kind="bar")

plt.title("Default Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig(FIGURE_PATH / "default_rate_by_age.png", dpi=300)
plt.close()

# --------------------------------------------------
# 3. Credit limit distribution by default status
# --------------------------------------------------

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="DEFAULT",
    y="LIMIT_BAL"
)

plt.title("Credit Limit by Default Status")
plt.xlabel("Default (0 = No, 1 = Yes)")
plt.ylabel("Credit Limit")

plt.tight_layout()
plt.savefig(FIGURE_PATH / "credit_limit_by_default.png", dpi=300)
plt.close()

# --------------------------------------------------
# 4. Feature correlation with target
# --------------------------------------------------

correlations = df.drop(columns=["AGE_GROUP"]).corr()["DEFAULT"]
correlations = correlations.drop("DEFAULT")
correlations = correlations.sort_values(
    key=abs, ascending=False
)

print("\nFeature correlation with DEFAULT:")
print(correlations)

correlations.to_csv(
    RESULT_PATH / "feature_target_correlations.csv"
)

plt.figure(figsize=(10, 8))
correlations.head(15).sort_values().plot(kind="barh")

plt.title("Top 15 Features Correlated with Default")
plt.xlabel("Correlation with DEFAULT")
plt.ylabel("Feature")

plt.tight_layout()
plt.savefig(FIGURE_PATH / "feature_target_correlation.png", dpi=300)
plt.close()

# --------------------------------------------------
# 5. Save descriptive statistics
# --------------------------------------------------

df.describe().to_csv(
    RESULT_PATH / "descriptive_statistics.csv"
)

print("\nEDA completed successfully.")
print("Graphs saved in:", FIGURE_PATH)
print("Results saved in:", RESULT_PATH)
