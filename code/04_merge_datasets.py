
from pathlib import Path
import pandas as pd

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
