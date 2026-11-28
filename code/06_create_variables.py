
from pathlib import Path
import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. LOAD MASTER DATASET
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "processed"

df = pd.read_csv(
    DATA_DIR / "master_dataset_raw.csv",
    parse_dates=["date"]
)

df = df.sort_values("date").reset_index(drop=True)

print("\nCREATING MODEL VARIABLES")
print("=" * 60)

# --------------------------------------------------
# 2. HANDLE FOREIGN-MARKET MISSING VALUES
# --------------------------------------------------

foreign_columns = [
    "DE_2Y",
    "DE_10Y",
    "US_2Y",
    "US_10Y",
    "VIX",
    "EUR_CHF"
]

# Carry forward the latest available observation
df[foreign_columns] = df[foreign_columns].ffill()

print("\nMissing values after forward-filling:")
print(df[foreign_columns].isna().sum())

# --------------------------------------------------
# 3. CALCULATE SWISS YIELD CHANGES
# --------------------------------------------------

# Swiss yields are expressed in percentage points.
# Multiplying differences by 100 converts them into basis points.

for col in ["CH_2Y", "CH_5Y", "CH_10Y"]:
    df["d_" + col] = df[col].diff() * 100

# --------------------------------------------------
# 4. CALCULATE GERMAN YIELD CHANGES
# --------------------------------------------------

for col in ["DE_2Y", "DE_10Y"]:
    df["d_" + col] = df[col].diff() * 100

# --------------------------------------------------
# 5. CALCULATE US YIELD CHANGES
# --------------------------------------------------

for col in ["US_2Y", "US_10Y"]:
    df["d_" + col] = df[col].diff() * 100

# --------------------------------------------------
# 6. CALCULATE VIX CHANGES
# --------------------------------------------------

df["d_VIX"] = df["VIX"].diff()

# --------------------------------------------------
# 7. CALCULATE EUR/CHF PERCENTAGE CHANGES
# --------------------------------------------------

df["d_EUR_CHF"] = (
    np.log(df["EUR_CHF"]).diff() * 100
)

# --------------------------------------------------
# 8. CREATE NEXT-DAY FORECASTING TARGET
# --------------------------------------------------

# Predict the change in the Swiss 10-year yield
# on the next Swiss trading observation.

df["d_CH_10Y_next"] = df["d_CH_10Y"].shift(-1)
# --------------------------------------------------
# 9. SAVE MODEL DATASET
# --------------------------------------------------

output_columns = [
    "date",

    # Original yield levels
    "CH_2Y", "CH_5Y", "CH_10Y",
    "DE_2Y", "DE_10Y",
    "US_2Y", "US_10Y",
    "VIX", "EUR_CHF",

    # Daily changes
    "d_CH_2Y", "d_CH_5Y", "d_CH_10Y",
    "d_DE_2Y", "d_DE_10Y",
    "d_US_2Y", "d_US_10Y",
    "d_VIX", "d_EUR_CHF",

    # Forecasting target
    "d_CH_10Y_next"
]

model_df = df[output_columns].copy()

# Remove observations without a complete target or predictor set.
# This removes the initial differences and final unavailable target.
model_df = model_df.dropna().reset_index(drop=True)

output_file = DATA_DIR / "master_dataset_model.csv"

model_df.to_csv(output_file, index=False)

# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("\nMODEL DATASET CREATED SUCCESSFULLY")
print("=" * 60)

print("\nDataset dimensions:")
print(model_df.shape)

print("\nDate range:")
print("First date:", model_df["date"].min())
print("Last date:", model_df["date"].max())

print("\nMissing values:")
print(model_df.isna().sum())

print("\nDescriptive statistics of daily changes:")
change_columns = [
    "d_CH_2Y", "d_CH_5Y", "d_CH_10Y",
    "d_DE_2Y", "d_DE_10Y",
    "d_US_2Y", "d_US_10Y",
    "d_VIX", "d_EUR_CHF",
    "d_CH_10Y_next"
]

print(model_df[change_columns].describe().round(4))

print("\nFirst five observations:")
print(model_df.head().to_string(index=False))

print("\nSaved to:", output_file)
