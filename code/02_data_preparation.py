
from pathlib import Path
import pandas as pd

# 1 - PREPARE SWISS DATA

# 1. Define folders
PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "Raw"
OUTPUT_DIR = PROJECT_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Read the Excel workbook
file = RAW_DIR / "CH2y5y10y.xlsx"
df = pd.read_excel(file, header=None)

# 3. Extract the actual observations (starting at row 20)
swiss = df.iloc[20:, :4].copy()

# 4. Rename columns
swiss.columns = [
    "date",
    "CH_2Y",
    "CH_5Y",
    "CH_10Y"
]

# 5. Convert variables to the correct formats
swiss["date"] = pd.to_datetime(swiss["date"], errors="coerce")

for col in ["CH_2Y", "CH_5Y", "CH_10Y"]:
    swiss[col] = pd.to_numeric(swiss[col], errors="coerce")

# 6. Remove rows without a valid date or without any yield observation
swiss = swiss.dropna(subset=["date"])
swiss = swiss.dropna(
    subset=["CH_2Y", "CH_5Y", "CH_10Y"],
    how="all"
)

# 7. Sort dates and remove duplicates
swiss = swiss.sort_values("date")
swiss = swiss.drop_duplicates(subset="date")

# 8. Save cleaned dataset
output_file = OUTPUT_DIR / "swiss_yields_daily.csv"
swiss.to_csv(output_file, index=False)

# 9. Display summary
print("\nSWISS DATA CLEANED SUCCESSFULLY")
print("=" * 60)
print("Observations:", len(swiss))
print("First date:", swiss["date"].min())
print("Last date:", swiss["date"].max())
print("Missing values:")
print(swiss.isna().sum())

print("\nFirst five observations:")
print(swiss.head().to_string(index=False))

print("\nSaved to:", output_file)

# 2 - PREPARE US DATA


# 1. Define project folders
PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "Raw"
OUTPUT_DIR = PROJECT_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Read US Treasury workbooks
us2 = pd.read_excel(
    RAW_DIR / "US2Y.xlsx",
    sheet_name="Daily"
)

us10 = pd.read_excel(
    RAW_DIR / "US10Y.xlsx",
    sheet_name="Daily"
)

# 3. Keep and rename relevant columns
us2 = us2[["observation_date", "DGS2"]].copy()
us10 = us10[["observation_date", "DGS10"]].copy()

us2.columns = ["date", "US_2Y"]
us10.columns = ["date", "US_10Y"]

# 4. Convert dates and yields
for df in [us2, us10]:
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

us2["US_2Y"] = pd.to_numeric(us2["US_2Y"], errors="coerce")
us10["US_10Y"] = pd.to_numeric(us10["US_10Y"], errors="coerce")

# 5. Remove invalid dates
us2 = us2.dropna(subset=["date"])
us10 = us10.dropna(subset=["date"])

# 6. Check for duplicate dates
print("US 2Y duplicate dates:", us2["date"].duplicated().sum())
print("US 10Y duplicate dates:", us10["date"].duplicated().sum())

us2 = us2.drop_duplicates(subset="date")
us10 = us10.drop_duplicates(subset="date")

# 7. Merge both datasets by date
us = pd.merge(
    us2,
    us10,
    on="date",
    how="outer"
)

# 8. Sort chronologically
us = us.sort_values("date").reset_index(drop=True)

# 9. Save cleaned dataset
output_file = OUTPUT_DIR / "us_treasury_daily.csv"
us.to_csv(output_file, index=False)

# 10. Display results
print("\nUS TREASURY DATA CLEANED SUCCESSFULLY")
print("=" * 60)

print("Observations:", len(us))
print("First date:", us["date"].min())
print("Last date:", us["date"].max())

print("\nMissing values:")
print(us.isna().sum())

print("\nFirst five observations:")
print(us.head().to_string(index=False))

print("\nLast five observations:")
print(us.tail().to_string(index=False))

print("\nSaved to:", output_file)

# 3 - PREPARE GERMAN DATA

# Project folders
PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "Raw"
OUTPUT_DIR = PROJECT_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def prepare_german_series(file, maturity):
    # Read the German workbook
    df = pd.read_excel(
        file,
        sheet_name=0,
        header=None,
        dtype=str
    )

    # The first column contains comma-separated data
    split_data = df.iloc[:, 0].str.split(",", expand=True)

    # Keep date and yield columns
    german = split_data.iloc[9:, :2].copy()
    german.columns = ["date", f"DE_{maturity}Y"]

    # Clean dates
    german["date"] = pd.to_datetime(
        german["date"].str.strip(),
        errors="coerce"
    )

    # Clean yields: "." and text become missing values
    german[f"DE_{maturity}Y"] = pd.to_numeric(
        german[f"DE_{maturity}Y"].str.strip(),
        errors="coerce"
    )

    # Remove invalid dates and duplicate dates
    german = german.dropna(subset=["date"])
    german = german.drop_duplicates(subset="date")
    german = german.sort_values("date")

    return german


# Prepare 2-year and 10-year German yields
de2 = prepare_german_series(
    RAW_DIR / "DE2Y.xlsx", 2
)

de10 = prepare_german_series(
    RAW_DIR / "DE10y.xlsx", 10
)

# Merge both maturities
german = pd.merge(
    de2,
    de10,
    on="date",
    how="outer"
)

german = german.sort_values("date").reset_index(drop=True)

# Save cleaned dataset
output_file = OUTPUT_DIR / "german_yields_daily.csv"
german.to_csv(output_file, index=False)

# Report results
print("\nGERMAN DATA CLEANED SUCCESSFULLY")
print("=" * 50)

print("Observations:", len(german))
print("First date:", german["date"].min())
print("Last date:", german["date"].max())

print("\nMissing values:")
print(german.isna().sum())

print("\nFirst five observations:")
print(german.head().to_string(index=False))

print("\nLast five observations:")
print(german.tail().to_string(index=False))

print("\nSaved to:", output_file)

# 4 - PREPARE VIX DATA


# Project folders
PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "Raw"
OUTPUT_DIR = PROJECT_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Read VIX data
file = RAW_DIR / "VIXCLS.xlsx"

vix = pd.read_excel(
    file,
    sheet_name="Daily, Close"
)

# Keep relevant columns
vix = vix[["observation_date", "VIXCLS"]].copy()

# Rename columns
vix.columns = ["date", "VIX"]

# Convert data types
vix["date"] = pd.to_datetime(vix["date"], errors="coerce")
vix["VIX"] = pd.to_numeric(vix["VIX"], errors="coerce")

# Remove invalid dates and duplicates
vix = vix.dropna(subset=["date"])
vix = vix.drop_duplicates(subset="date")
vix = vix.sort_values("date").reset_index(drop=True)

# Save cleaned dataset
output_file = OUTPUT_DIR / "vix_daily.csv"
vix.to_csv(output_file, index=False)

# Display results
print("\nVIX DATA CLEANED SUCCESSFULLY")
print("=" * 50)

print("Observations:", len(vix))
print("First date:", vix["date"].min())
print("Last date:", vix["date"].max())

print("\nMissing values:")
print(vix.isna().sum())

print("\nFirst five observations:")
print(vix.head().to_string(index=False))

print("\nLast five observations:")
print(vix.tail().to_string(index=False))

print("\nSaved to:", output_file)

# 5 - PREPARE EUR/CHF DATA

# Project folders
PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "Raw"
OUTPUT_DIR = PROJECT_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Read EUR/CHF workbook
file = RAW_DIR / "EUR CHF Time Series.xlsx"

df = pd.read_excel(
    file,
    sheet_name="Obs"
)

# Keep date and exchange-rate columns
eurchf = df[["@TIME_PERIOD", "@OBS_VALUE"]].copy()

# Rename columns
eurchf.columns = ["date", "EUR_CHF"]

# Convert data types
eurchf["date"] = pd.to_datetime(
    eurchf["date"], errors="coerce"
)

eurchf["EUR_CHF"] = pd.to_numeric(
    eurchf["EUR_CHF"], errors="coerce"
)

# Remove invalid dates and duplicates
eurchf = eurchf.dropna(subset=["date"])
eurchf = eurchf.drop_duplicates(subset="date")
eurchf = eurchf.sort_values("date").reset_index(drop=True)

# Save cleaned dataset
output_file = OUTPUT_DIR / "eurchf_daily.csv"
eurchf.to_csv(output_file, index=False)

# Display results
print("\nEUR/CHF DATA CLEANED SUCCESSFULLY")
print("=" * 50)

print("Observations:", len(eurchf))
print("First date:", eurchf["date"].min())
print("Last date:", eurchf["date"].max())

print("\nMissing values:")
print(eurchf.isna().sum())

print("\nFirst five observations:")
print(eurchf.head().to_string(index=False))

print("\nLast five observations:")
print(eurchf.tail().to_string(index=False))

print("\nSaved to:", output_file)

# 6 - CLEAN AND MERGE DATASET

# --------------------------------------------------
# 1. Project folders
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "processed"

# --------------------------------------------------
# 2. Load all cleaned datasets
# --------------------------------------------------

swiss = pd.read_csv(
    DATA_DIR / "swiss_yields_daily.csv",
    parse_dates=["date"]
)

german = pd.read_csv(
    DATA_DIR / "german_yields_daily.csv",
    parse_dates=["date"]
)

us = pd.read_csv(
    DATA_DIR / "us_treasury_daily.csv",
    parse_dates=["date"]
)

vix = pd.read_csv(
    DATA_DIR / "vix_daily.csv",
    parse_dates=["date"]
)

eurchf = pd.read_csv(
    DATA_DIR / "eurchf_daily.csv",
    parse_dates=["date"]
)

# --------------------------------------------------
# 3. Sort datasets by date
# --------------------------------------------------

datasets = [swiss, german, us, vix, eurchf]

for df in datasets:
    df.sort_values("date", inplace=True)
    df.drop_duplicates(subset="date", inplace=True)

# --------------------------------------------------
# 4. Use Swiss trading calendar as reference
# --------------------------------------------------

master = swiss.copy()

# --------------------------------------------------
# 5. Merge German data
# --------------------------------------------------

master = pd.merge(
    master,
    german,
    on="date",
    how="left"
)

# --------------------------------------------------
# 6. Merge US Treasury data
# --------------------------------------------------

master = pd.merge(
    master,
    us,
    on="date",
    how="left"
)

# --------------------------------------------------
# 7. Merge VIX data
# --------------------------------------------------

master = pd.merge(
    master,
    vix,
    on="date",
    how="left"
)

# --------------------------------------------------
# 8. Merge EUR/CHF data
# --------------------------------------------------

master = pd.merge(
    master,
    eurchf,
    on="date",
    how="left"
)

# --------------------------------------------------
# 9. Sort and restrict sample to 2000 onwards
# --------------------------------------------------

master = master.sort_values("date").reset_index(drop=True)

# Keep observations from January 2000 onwards
master = master[
    master["date"] >= "2000-01-01"
].copy()

master = master.reset_index(drop=True)

# --------------------------------------------------
# 10. Save master dataset
# --------------------------------------------------

output_file = DATA_DIR / "master_dataset_raw.csv"
master.to_csv(output_file, index=False)

# --------------------------------------------------
# 11. Display results
# --------------------------------------------------

print("\nMASTER DATASET CREATED SUCCESSFULLY")
print("=" * 60)

print("Total observations:", len(master))
print("First date:", master["date"].min())
print("Last date:", master["date"].max())

print("\nDataset dimensions:")
print(master.shape)

print("\nVariables:")
print(master.columns.tolist())

print("\nMissing values:")
print(master.isna().sum())

print("\nFirst five observations:")
print(master.head().to_string(index=False))

print("\nLast five observations:")
print(master.tail().to_string(index=False))

print("\nSaved to:", output_file)

# 7 - CREATE VARIABLES FOR MODELING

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

# 8 - CREATE SAMPLES 


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "processed"

INPUT_FILE = DATA_DIR / "master_dataset_model.csv"

# Sample split dates
TRAIN_END = "2017-12-31"
VALIDATION_END = "2021-12-31"


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["date"]
)

print("=" * 65)
print("CREATING TRAINING, VALIDATION AND TEST SAMPLES")
print("=" * 65)

print(f"\nOriginal dataset: {df.shape}")
print(f"First date: {df['date'].min().date()}")
print(f"Last date:  {df['date'].max().date()}")


# ============================================================
# 3. CHECK TARGET VARIABLE
# ============================================================

TARGET = "d_CH_10Y_next"

if TARGET not in df.columns:
    raise ValueError(
        f"Target variable '{TARGET}' not found. "
        "Check 13_create_variables.py."
    )

# The target is the next Swiss trading day's yield change.
# Therefore, target_date identifies when the predicted
# change actually occurs.

df["target_date"] = df["date"].shift(-1)

# Remove the final observation because it has no next-day target.
df = df.dropna(subset=[TARGET, "target_date"]).copy()

df["target_date"] = pd.to_datetime(df["target_date"])


# ============================================================
# 4. CREATE CHRONOLOGICAL SAMPLES
# ============================================================

train = df[
    df["target_date"] <= TRAIN_END
].copy()

validation = df[
    (df["target_date"] > TRAIN_END) &
    (df["target_date"] <= VALIDATION_END)
].copy()

test = df[
    df["target_date"] > VALIDATION_END
].copy()


# ============================================================
# 5. CHECK SAMPLE SIZES
# ============================================================

samples = {
    "Training": train,
    "Validation": validation,
    "Test": test
}

print("\nSAMPLE SUMMARY")
print("=" * 65)

for name, sample in samples.items():

    print(f"\n{name} sample")
    print("-" * 40)

    print(f"Observations: {len(sample)}")

    if len(sample) > 0:
        print(
            f"Forecast origin dates: "
            f"{sample['date'].min().date()} "
            f"to {sample['date'].max().date()}"
        )

        print(
            f"Target dates: "
            f"{sample['target_date'].min().date()} "
            f"to {sample['target_date'].max().date()}"
        )


# ============================================================
# 6. CHECK FOR MISSING VALUES
# ============================================================

print("\nMISSING VALUES")
print("=" * 65)

for name, sample in samples.items():

    missing = sample.isnull().sum().sum()

    print(f"{name}: {missing} missing values")


# ============================================================
# 7. SAVE SAMPLES
# ============================================================

train.to_csv(DATA_DIR / "train_sample.csv", index=False)

validation.to_csv(
    DATA_DIR / "validation_sample.csv",
    index=False
)

test.to_csv(DATA_DIR / "test_sample.csv", index=False)


# ============================================================
# 8. FINAL VALIDATION
# ============================================================

assert len(train) > 0, "Training sample is empty."
assert len(validation) > 0, "Validation sample is empty."
assert len(test) > 0, "Test sample is empty."

assert train["target_date"].max() < validation["target_date"].min()
assert validation["target_date"].max() < test["target_date"].min()

print("\n" + "=" * 65)
print("SAMPLES CREATED SUCCESSFULLY")
print("=" * 65)

print("\nFiles saved in the processed folder:")
print("- train_sample.csv")
print("- validation_sample.csv")
print("- test_sample.csv")

print("\nAll samples are chronologically separated.")
print("The target variable is:", TARGET)
