
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "processed"

# Load master dataset
file = DATA_DIR / "master_dataset_raw.csv"
df = pd.read_csv(file, parse_dates=["date"])

print("\nMASTER DATASET VALIDATION")
print("=" * 60)

# 1. Dimensions
print("\n1. Dataset dimensions")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# 2. Date range
print("\n2. Date range")
print("First date:", df["date"].min())
print("Last date:", df["date"].max())

# 3. Duplicate dates
print("\n3. Duplicate dates")
print("Number of duplicated dates:", df["date"].duplicated().sum())

# 4. Missing values
print("\n4. Missing values")
missing = pd.DataFrame({
    "Missing observations": df.isna().sum(),
    "Percentage (%)": (df.isna().mean() * 100).round(2)
})
print(missing)

# 5. Check Swiss yield variables
print("\n5. Swiss yield variables")
swiss_columns = ["CH_2Y", "CH_5Y", "CH_10Y"]
print(df[swiss_columns].describe())

# 6. Check date ordering
print("\n6. Date ordering")
print("Dates correctly ordered:", df["date"].is_monotonic_increasing)

# 7. First and last observations
print("\n7. First five observations")
print(df.head().to_string(index=False))

print("\n8. Last five observations")
print(df.tail().to_string(index=False))

print("\nVALIDATION COMPLETED")
